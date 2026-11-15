// SPDX-License-Identifier: MIT
use modelos_gpu_native::{
    channel::{Aliases, Channel, Pending, Table},
    Error,
};
fn aliases(
    fifo: &mut [u64],
    userd: &mut [u32],
    doorbell: &mut [u32],
    pending: &mut [Pending],
) -> Aliases {
    Aliases {
        fifo: fifo.as_mut_ptr(),
        entries: fifo.len() as u32,
        userd: userd.as_mut_ptr(),
        userd_bytes: userd.len() * 4,
        doorbell: doorbell.as_mut_ptr(),
        doorbell_bytes: doorbell.len() * 4,
        token: 0x40000005,
        pending: pending.as_mut_ptr(),
        pending_len: pending.len(),
    }
}
fn channel(
    fifo: &mut [u64],
    userd: &mut [u32],
    doorbell: &mut [u32],
    pending: &mut [Pending],
) -> Result<Channel, Error> {
    unsafe {
        Channel::inherit_fenced(
            aliases(fifo, userd, doorbell, pending),
            Table::from_raw_parts(pending.as_mut_ptr(), pending.len()),
        )
    }
}
#[test]
fn wrapped_fifo_and_gpu_release_define_completion() {
    let (mut fifo, mut userd, mut doorbell) = ([0u64; 8], [0u32; 64], [0u32; 64]);
    let mut pending = [Pending::FREE; 7];
    userd[0x88 / 4] = u32::MAX; // absent GPGet writeback is never consulted
    userd[0x8c / 4] = 7;
    let mut channel =
        unsafe { channel(&mut fifo, &mut userd, &mut doorbell, &mut pending) }.unwrap();
    let mut release = 73;
    let first = unsafe { channel.post(0x4008000, 8, &mut release, 73) }.unwrap();
    assert_eq!(release, !73);
    assert_eq!(channel.put(), 0);
    assert!(channel.in_flight());
    assert_eq!(fifo[7], 0x4008000 | (8 << 42) | (1 << 41));
    assert_eq!(userd[0x8c / 4], 0);
    assert_eq!(doorbell[0x90 / 4], 0x40000005);
    assert_eq!(
        unsafe { channel.post(0x4009000, 8, &mut release, 74) },
        Err(Error::Busy)
    );
    userd[0x88 / 4] = 0; // a changing cursor still does not complete the Op
    assert_eq!(channel.poll(first), Ok(false));
    release = 73;
    std::hint::black_box(&mut release);
    assert_eq!(channel.poll(first + 1), Err(Error::Invalid));
    assert!(channel.in_flight());
    assert_eq!(channel.poll(first), Ok(true));
    assert!(!channel.in_flight());
    let second = unsafe { channel.post(0x4009000, 8, &mut release, 74) }.unwrap();
    assert_ne!(first, second);
    assert_eq!(channel.poll(first), Err(Error::Invalid));
    assert_eq!(userd[0x8c / 4], 1);
    assert_eq!(fifo[0], 0x4009000 | (8 << 42) | (1 << 41));
}
#[test]
fn busy_and_invalid_submissions_do_not_publish_or_clobber_release() {
    let (mut fifo, mut userd, mut doorbell) = ([0u64; 8], [0u32; 64], [0u32; 64]);
    let mut pending = [Pending::FREE; 7];
    userd[0x8c / 4] = 8;
    assert!(matches!(
        unsafe { channel(&mut fifo, &mut userd, &mut doorbell, &mut pending) },
        Err(Error::Invalid)
    ));
    userd[0x8c / 4] = 0;
    let mut channel =
        unsafe { channel(&mut fifo, &mut userd, &mut doorbell, &mut pending) }.unwrap();
    let mut release = 99;
    for (push, words) in [(1 << 40, 8), (7, 8), (0x4008000, 0), (0x4008000, 1 << 21)] {
        assert_eq!(
            unsafe { channel.post(push, words, &mut release, 73) },
            Err(Error::Invalid)
        );
    }
    assert_eq!(release, 99);
    assert_eq!(fifo, [0; 8]);
    assert_eq!(doorbell, [0; 64]);
    assert_eq!(channel.put(), 0);
    // Each release retires exactly one entry. The ring wraps repeatedly even
    // though the observed Blackwell USERD GPGet word never advances from zero.
    for i in 0..25u32 {
        let value = 100 + i;
        let ticket = unsafe { channel.post(0x4008000, 8, &mut release, value) }.unwrap();
        let before = fifo;
        assert_eq!(channel.poll(ticket), Ok(false));
        assert_eq!(
            unsafe { channel.post(0x4009000, 8, &mut release, value + 1) },
            Err(Error::Busy)
        );
        assert_eq!(fifo, before);
        assert_eq!(release, !value);
        release = value;
        std::hint::black_box(&mut release);
        assert_eq!(channel.poll(ticket), Ok(true));
        assert_eq!(channel.put(), (i + 1) % 8);
        assert_eq!(userd[0x88 / 4], 0);
    }
}
