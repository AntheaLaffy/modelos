// SPDX-License-Identifier: MIT
//! Decode the complete command stream and verify its VA/fence semantics.
//! CPU packet checks only; no claim that CAB5 execution has passed.
use modelos_gpu_native::{dma::DmaCopy, ffi::mos_native_dma_pushbuffer};

#[test]
fn high_address_copy_keeps_virtual_mode_and_finishes_with_sys_release() {
    let config = DmaCopy {
        source: 0x123456789ab,
        destination: 0x3456789abcd,
        release: 0x56789abcdf0,
        bytes: 1_192_429_568,
        value: 91,
    };
    let words = config.build().unwrap();
    let mut registers = std::collections::BTreeMap::new();
    let mut launches = Vec::new();
    let mut at = 0;
    while at < words.len() {
        let header = words[at];
        assert_eq!(header >> 29, 1); // incrementing method
        assert_eq!((header >> 13) & 7, 4); // CE, distinct from compute
        let count = ((header >> 16) & 0x1fff) as usize;
        assert!(count > 0 && at + count < words.len());
        let method = (header & 0x1fff) * 4;
        for i in 0..count {
            let offset = method + i as u32 * 4;
            registers.insert(offset, words[at + 1 + i]);
            if offset == 0x300 {
                launches.push(registers.clone());
            }
        }
        at += count + 1;
    }
    assert_eq!(launches.len(), 2);
    let transfer = &launches[0];
    let address = |r: &std::collections::BTreeMap<u32, u32>, upper| {
        (u64::from(r[&upper]) << 32) | u64::from(r[&(upper + 4)])
    };
    assert_eq!(transfer[&0], 0xcab5);
    assert_eq!(address(transfer, 0x400), config.source);
    assert_eq!(address(transfer, 0x408), config.destination);
    assert_eq!(transfer[&0x418], config.bytes);
    let flags = transfer[&0x300];
    assert_eq!(flags & 3, 2); // non-pipelined
    assert_eq!((flags >> 7) & 3, 3); // pitch layouts
    assert_eq!(flags & ((1 << 9) | (1 << 10) | (3 << 12)), 0); // no multiline/remap/physical
    let release = &launches[1];
    assert_eq!(address(release, 0x240), config.release);
    assert_eq!(release[&0x248], config.value);
    let flags = release[&0x300];
    assert_eq!(flags & 3, 0); // no second transfer
    assert_eq!((flags >> 3) & 3, 1); // one-word release
    assert_eq!((flags >> 2) & 1, 1); // flush enabled
    assert_eq!((flags >> 25) & 1, 0); // SYS, not GL scope
    assert_eq!((flags >> 27) & 1, 0); // four-byte payload
    let mut out = [0; 17];
    unsafe { assert_eq!(mos_native_dma_pushbuffer(&config, out.as_mut_ptr()), 0) };
    assert_eq!(out, words);
}

#[test]
fn bad_intervals_never_publish_commands() {
    for (source, destination, release, bytes) in [
        (0, 0x2000, 0x4000, 16),
        (0x1000, 0x2000, 0x4000, 0),
        (0x1000, 0x1008, 0x4000, 16),
        (0x1000, 0x2000, 0x1004, 16),
        (0x1000, 0x2000, 0x200c, 16),
        (0x1000, 0x2000, 0x4001, 16),
        ((1 << 57) - 8, 0x2000, 0x4000, 16),
        (0x1000, u64::MAX - 4, 0x4000, 16),
        (0x1000, 0x2000, 1 << 57, 16),
    ] {
        let config = DmaCopy {
            source,
            destination,
            release,
            bytes,
            value: 0,
        };
        let mut out = [0xa5a5a5a5; 17];
        unsafe { assert_ne!(mos_native_dma_pushbuffer(&config, out.as_mut_ptr()), 0) };
        assert_eq!(out, [0xa5a5a5a5; 17]);
    }
    // Exact upper address limit and adjacent (non-overlapping) ranges work.
    assert!(DmaCopy {
        source: 0x1000,
        destination: 0x1010,
        release: (1 << 57) - 4,
        bytes: 16,
        value: u32::MAX
    }
    .build()
    .is_ok());
}

#[test]
fn exchange_batch_has_ordered_transfers_and_only_the_final_release() {
    use modelos_gpu_native::dma::batch;
    use modelos_gpu_native::ffi::mos_native_dma_batch_pushbuffer;
    let copies = [
        DmaCopy { source: 0x80000, destination: 0x40000, release: 0x60000, bytes: 4096, value: 2 },
        DmaCopy { source: 0x20000, destination: 0x80000, release: 0x60000, bytes: 4096, value: 1 },
    ];
    let mut words = [0xa5a5a5a5; 64];
    let count = batch(&copies, &mut words).unwrap();
    assert_eq!(count, 28);
    assert_eq!(&words[..11], &copies[0].build().unwrap()[..11]);
    assert_eq!(&words[11..22], &copies[1].build().unwrap()[..11]);
    assert_eq!(&words[22..count], &copies[1].build().unwrap()[11..]);
    assert!(words[count..].iter().all(|&v| v == 0xa5a5a5a5));
    let mut actual = [0; 64]; let mut written = 0;
    unsafe { assert_eq!(mos_native_dma_batch_pushbuffer(copies.as_ptr(), copies.len(), actual.as_mut_ptr(), actual.len(), &mut written), 0); }
    assert_eq!(written,count);assert_eq!(&actual[..count],&words[..count]);
}

#[test]
fn batch_validates_every_transfer_against_the_tail_before_writing() {
    use modelos_gpu_native::dma::batch;
    let mut copies = [
        DmaCopy { source: 0x80000, destination: 0x40000, release: 0x60000, bytes: 4096, value: 2 },
        DmaCopy { source: 0x20000, destination: 0x80000, release: 0x60000, bytes: 4096, value: 1 },
    ];
    let mut words = [0xa5a5a5a5; 64];
    assert!(batch(&copies, &mut words[..27]).is_err());
    assert_eq!(words,[0xa5a5a5a5;64]);
    copies[1].release = 0x40000;
    assert!(batch(&copies,&mut words).is_err()); // actual final release aliases the first destination
    assert_eq!(words,[0xa5a5a5a5;64]);
    copies[1].release = 0x60000;copies[1].bytes = 0;
    assert!(batch(&copies,&mut words).is_err());
    assert_eq!(words,[0xa5a5a5a5;64]);
}

#[test]
fn pipelined_batch_differs_from_the_ordered_batch_only_in_the_transfer_type() {
    use modelos_gpu_native::dma::{batch, batch_pipelined};
    let copies = [
        DmaCopy { source: 0x80000, destination: 0x40000, release: 0x60000, bytes: 4096, value: 2 },
        DmaCopy { source: 0x20000, destination: 0x90000, release: 0x60000, bytes: 4096, value: 1 },
    ];
    let (mut ordered, mut pipelined) = ([0u32; 64], [0u32; 64]);
    let n = batch(&copies, &mut ordered).unwrap();
    assert_eq!(batch_pipelined(&copies, &mut pipelined).unwrap(), n);
    for i in 0..n {
        let launch = i == 10 || i == 21;
        if launch { assert_eq!(pipelined[i] & 3, 1); assert_eq!(ordered[i] & 3, 2); assert_eq!(pipelined[i] & !3, ordered[i] & !3); }
        else { assert_eq!(pipelined[i], ordered[i]); }
    }
}
