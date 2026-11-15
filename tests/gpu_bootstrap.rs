// SPDX-License-Identifier: MIT
//! CPU control/Step checks. Mock PCI/MMIO/coherence/clock/GSP responses are
//! explicit simulations; no physical boot, firmware or model qualification.
use modelos_core::{
    engine::{Device, Node, Op, Posted, Status, Step, Ticket},
    gpu::{
        bootstrap::execution::{Access, Executor, Hardware, Program, Space},
        execution::Key,
        gsp::{Frame, Received},
        Error, Result,
    },
};
use std::{
    cell::RefCell,
    collections::{BTreeMap, VecDeque},
    rc::Rc,
};
fn word(p: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(p[at..at + 4].try_into().unwrap())
}
fn u64at(p: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(p[at..at + 8].try_into().unwrap())
}
fn p32(p: &mut [u8], at: usize, x: u32) {
    p[at..at + 4].copy_from_slice(&x.to_le_bytes());
}
fn p64(p: &mut [u8], at: usize, x: u64) {
    p[at..at + 8].copy_from_slice(&x.to_le_bytes());
}
fn record(t: &mut Vec<u8>, k: u32, a: u64, v: u64, p: &[u8]) {
    t.extend(k.to_le_bytes());
    t.extend((p.len() as u32).to_le_bytes());
    t.extend(a.to_le_bytes());
    t.extend(v.to_le_bytes());
    t.extend(p);
}
fn frame(p: &[u8]) -> Vec<u8> {
    let mut b = vec![0; (p.len() + 24).div_ceil(4096) * 4096];
    Frame::encode(0x25, p, &mut b).unwrap();
    b
}
fn original_context() -> (Vec<u8>, Vec<u8>) {
    let t = std::fs::read("/workspaces/modelos/assets/native-capacity-boot-r3/compiled/plan.bin")
        .unwrap();
    let (mut at, mut owner) = (0, None);
    while at < t.len() {
        let k = word(&t, at);
        let n = word(&t, at + 4) as usize;
        let p = &t[at + 24..at + 24 + n];
        if k == 29 {
            owner = Some(p.to_vec());
        }
        if k == 30 {
            return (owner.unwrap(), p.to_vec());
        }
        at += 24 + n;
    }
    panic!("no context")
}
fn tape(
    before: &[(u32, u64, u64, Vec<u8>)],
    ack_result: u32,
    duplicate: bool,
) -> (Vec<u8>, VecDeque<Vec<u8>>) {
    let (owner, context) = original_context();
    let (client, vas) = (u64at(&context, 8) as u32, u64at(&context, 32) as u32);
    let mut t = Vec::new();
    record(&mut t, 3, 0x400200000, 0, &vec![0; 0x81000]);
    record(&mut t, 6, 0, 0, &[]);
    for (k, a, v, p) in before {
        record(&mut t, *k, *a, *v, p);
    }
    let mut alloc = vec![0; 120];
    p32(&mut alloc, 12, 0x67);
    p32(&mut alloc, 24, 1);
    p32(&mut alloc, 32, client);
    p32(&mut alloc, 40, vas);
    p32(&mut alloc, 44, 0x90f1);
    p64(&mut alloc, 72, (1 << 47) - 4096);
    p64(&mut alloc, 104, 4096);
    record(&mut t, 10, 0x25, 0, &frame(&alloc));
    let mut ack = vec![0; 32];
    p32(&mut ack, 12, 0x67);
    p32(&mut ack, 24, 1);
    p32(&mut ack, 16, ack_result);
    record(&mut t, 5, 0x25, 0, &ack);
    let mut replies = VecDeque::from([ack.clone()]);
    if duplicate {
        record(&mut t, 5, 0x25, 0, &ack);
        replies.push_back(ack);
    }
    let mut root = vec![0; 136];
    p32(&mut root, 12, 0x4c);
    p32(&mut root, 24, 2);
    p32(&mut root, 32, client);
    p32(&mut root, 36, vas);
    p32(&mut root, 40, 0x90f10106);
    p64(&mut root, 80, 4096);
    p64(&mut root, 88, 4096);
    p64(&mut root, 96, 8191);
    p32(&mut root, 104, 1);
    p64(&mut root, 112, 0x40000);
    p64(&mut root, 120, 16);
    p32(&mut root, 128, 1);
    root[132] = 56;
    record(&mut t, 10, 0x25, 0, &frame(&root));
    let mut ack = vec![0; 32];
    p32(&mut ack, 12, 0x4c);
    p32(&mut ack, 24, 2);
    record(&mut t, 5, 0x25, 0, &ack);
    replies.push_back(ack);
    record(&mut t, 29, 0, 0, &owner);
    record(&mut t, 27, 0x40000, 1, &[]);
    let domain = [
        1,
        client as u64,
        vas as u64,
        0x40000,
        1,
        4096,
        (1 << 47) - 4096,
        4096,
        4096,
    ];
    let b: Vec<u8> = domain.iter().flat_map(|v| v.to_le_bytes()).collect();
    record(&mut t, 31, 0, 0, &b);
    record(&mut t, 30, 0, 0, &context);
    record(&mut t, 28, 0, 0, &[]);
    record(&mut t, 0, 0, 0, &[]);
    (t, replies)
}
#[derive(Default)]
struct State {
    memory: BTreeMap<u64, u8>,
    registers: BTreeMap<u64, u32>,
    reads: BTreeMap<u64, usize>,
    writes: Vec<(u64, u32)>,
    reply: VecDeque<Vec<u8>>,
    posts: Vec<Vec<u8>>,
    max_write: usize,
    deny: bool,
    busy: bool,
    fail_post: bool,
    wait: u32,
    hold_rx: bool,
}
#[derive(Clone, Default)]
struct Mock(Rc<RefCell<State>>);
// Simulation only: this implementation deliberately does not access hardware.
unsafe impl Hardware for Mock {
    fn admit(&self, _: Access) -> Result<()> {
        if self.0.borrow().deny {
            Err(Error::Missing)
        } else {
            Ok(())
        }
    }
    fn read32(&mut self, a: u64) -> Result<u32> {
        let mut s = self.0.borrow_mut();
        *s.reads.entry(a).or_default() += 1;
        if a == 0xb830b0 && s.wait != 0 {
            s.wait -= 1;
            return Ok(0x80000000);
        }
        Ok(*s.registers.get(&a).unwrap_or(&0))
    }
    fn write32(&mut self, a: u64, v: u32) -> Result<()> {
        let mut s = self.0.borrow_mut();
        s.writes.push((a, v));
        if a != 0xb830b0 {
            s.registers.insert(a, v);
        }
        Ok(())
    }
    fn read(&mut self, _: Space, a: u64, out: &mut [u8]) -> Result<()> {
        let s = self.0.borrow();
        for (i, x) in out.iter_mut().enumerate() {
            *x = *s.memory.get(&(a + i as u64)).unwrap_or(&0);
        }
        Ok(())
    }
    fn write(&mut self, _: Space, a: u64, b: &[u8]) -> Result<()> {
        let mut s = self.0.borrow_mut();
        s.max_write = s.max_write.max(b.len());
        if (0x100000..0x110000).contains(&a) {
            for (i, v) in b.iter().enumerate() {
                s.memory.insert(a + i as u64, *v);
            }
        }
        Ok(())
    }
    fn flush(&mut self, _: u64, _: u64) -> Result<()> {
        Ok(())
    }
    fn pci_write(&mut self, _: u64, _: u64, _: u64, _: u64) -> Result<()> {
        Ok(())
    }
    fn realtime_ns(&mut self) -> Result<u64> {
        Ok(0x12345678)
    }
    fn gsp_post(&mut self, ring: u64, f: Frame<'_>) -> Result<()> {
        assert_eq!(ring, 0x400200000);
        let mut s = self.0.borrow_mut();
        if s.busy {
            s.busy = false;
            return Err(Error::Busy);
        }
        s.posts.push(f.bytes().to_vec());
        if s.fail_post {
            return Err(Error::Invalid);
        }
        Ok(())
    }
    fn gsp_receive(&mut self, ring: u64, out: &mut [u8]) -> Result<Option<Received>> {
        assert_eq!(ring, 0x400200000);
        let mut s = self.0.borrow_mut();
        if s.hold_rx {
            return Ok(None);
        }
        let Some(p) = s.reply.pop_front() else {
            return Ok(None);
        };
        out[..p.len()].copy_from_slice(&p);
        Ok(Some(Received {
            kind: 0x25,
            bytes: p.len(),
        }))
    }
}
fn key() -> Key {
    Key {
        program: 71,
        segment: 0,
        bindings: 91,
    }
}
fn op() -> Op<'static> {
    let k = key();
    Op::Gpu {
        program: k.program,
        segment: k.segment,
        bindings: k.bindings,
    }
}
fn step() -> Step<'static, 1> {
    Step::new(
        91,
        &[Node {
            device: 0,
            op: op(),
            after: &[],
        }],
        &[],
    )
    .unwrap()
}
fn run(ex: &mut Executor<'_, Mock>, s: &mut Step<'_, 1>) -> bool {
    for _ in 0..2000 {
        match ex.poll() {
            Ok(Some(c)) => {
                s.complete(0, c).unwrap();
                return true;
            }
            Ok(None) => {}
            Err(_) => return false,
        }
    }
    panic!("CPU fixture progress bound exceeded")
}
#[test]
fn original_complete_tape_has_supported_checked_operations() {
    let t = std::fs::read("/workspaces/modelos/assets/native-capacity-boot-r3/compiled/plan.bin")
        .unwrap();
    let p = Program::parse(&t).unwrap();
    assert_eq!(p.contexts().len(), 4);
    println!(
        "actual tape {} bytes, scratch {:?}; metadata only, not replay",
        t.len(),
        p.scratch()
    );
}
#[test]
fn actual_step_requires_live_acks_handles_overlap_and_keeps_cancelled_owner() {
    let data: Vec<u8> = (0..9000).map(|i| (i % 251) as u8).collect();
    let mut copy = vec![0; 32];
    p64(&mut copy, 0, 0x100000);
    p64(&mut copy, 8, 8990);
    let (t, replies) = tape(
        &[
            (3, 0x100000, 0, data.clone()),
            (24, 0x100020, 0, copy),
            (1, 0xb830b0, 0x800000c1, vec![]),
        ],
        0,
        false,
    );
    let p = Program::parse(&t).unwrap();
    let mock = Mock::default();
    {
        let mut m = mock.0.borrow_mut();
        m.reply = replies;
        m.busy = true;
        m.wait = 2;
    }
    let (mut tx, mut rx, mut scratch) = (
        vec![0xa5; p.scratch().0],
        vec![0xa5; p.scratch().1],
        vec![0xa5; 4096],
    );
    let mut ex = Executor::new(p, key(), mock.clone(), &mut tx, &mut rx, &mut scratch)
        .ok()
        .unwrap();
    let mut s = step();
    assert_eq!(s.post_ready(&mut [&mut ex]), Ok(1));
    assert_eq!(
        ex.post(Ticket { step: 92, op: 0 }, &op(), &[]),
        Ok(Posted::Busy)
    );
    let empty = Step::<1>::new(91, &[], &[]).unwrap();
    ex = ex.finish(&empty, 0, 0).err().unwrap();
    assert_eq!(ex.poll(), Ok(None));
    assert!(mock.0.borrow().max_write <= 4096);
    assert!(run(&mut ex, &mut s));
    assert_eq!(s.status(), Status::Complete);
    let mut wrong = step();
    wrong.cancel();
    ex = ex.finish(&wrong, 0, 0).err().unwrap();
    let boot = ex.finish(&s, 0, 0).ok().unwrap();
    assert_eq!(boot.domain().root(), (0x40000, 1));
    assert_eq!(boot.next_sequence(), 3);
    assert_eq!(boot.contexts().len(), 1);
    let m = mock.0.borrow();
    assert_eq!(m.posts.len(), 2);
    assert_eq!(m.reads.get(&0xb830b0), Some(&3));
    assert_eq!(m.writes[0], (0x118df8, 0));
    assert_eq!(m.writes[1], (0x118df4, 0x12345679));
    assert_eq!(
        (0..8990)
            .map(|i| m.memory[&(0x100020 + i)])
            .collect::<Vec<_>>(),
        data[..8990]
    );
    assert!(m.max_write <= 4096);
    drop(m);
    drop(boot.into_parts());
    // Cancellation drains the accepted protocol but cannot yield Booted success.
    let (t, replies) = tape(&[], 0, false);
    let p = Program::parse(&t).unwrap();
    let mock = Mock::default();
    mock.0.borrow_mut().reply = replies;
    let (mut tx, mut rx, mut scratch) = (
        vec![0; p.scratch().0],
        vec![0; p.scratch().1],
        vec![0; 4096],
    );
    let mut ex = Executor::new(p, key(), mock, &mut tx, &mut rx, &mut scratch)
        .ok()
        .unwrap();
    let mut s = step();
    s.post_ready(&mut [&mut ex]).unwrap();
    s.cancel();
    assert_eq!(s.status(), Status::Draining);
    assert!(run(&mut ex, &mut s));
    assert_eq!(s.status(), Status::Cancelled);
    let ex = ex.finish(&s, 0, 0).err().unwrap();
    unsafe { ex.after_reset() }; // Explicit simulated reset, not timeout reclamation.
}
#[test]
fn failed_or_duplicate_live_ack_read_once_and_unknown_post_never_complete() {
    for (result, dup) in [(7, false), (0, true)] {
        let (t, replies) = tape(&[], result, dup);
        let p = Program::parse(&t).unwrap();
        let mock = Mock::default();
        mock.0.borrow_mut().reply = replies;
        let (mut tx, mut rx, mut scratch) = (
            vec![0; p.scratch().0],
            vec![0; p.scratch().1],
            vec![0; 4096],
        );
        let mut ex = Executor::new(p, key(), mock, &mut tx, &mut rx, &mut scratch)
            .ok()
            .unwrap();
        let mut s = step();
        s.post_ready(&mut [&mut ex]).unwrap();
        assert!(!run(&mut ex, &mut s));
        assert!(ex.uncertain());
        assert_ne!(s.status(), Status::Complete);
        assert!(ex.poll().is_err());
        unsafe { ex.after_reset() };
    }
    let (t, replies) = tape(&[(7, 0x8f2ac4, 1, vec![])], 0, false);
    let p = Program::parse(&t).unwrap();
    let mock = Mock::default();
    mock.0.borrow_mut().reply = replies;
    let (mut tx, mut rx, mut scratch) = (
        vec![0; p.scratch().0],
        vec![0; p.scratch().1],
        vec![0; 4096],
    );
    let mut ex = Executor::new(p, key(), mock.clone(), &mut tx, &mut rx, &mut scratch)
        .ok()
        .unwrap();
    let mut s = step();
    s.post_ready(&mut [&mut ex]).unwrap();
    assert!(!run(&mut ex, &mut s));
    assert_eq!(mock.0.borrow().reads[&0x8f2ac4], 1);
    assert!(mock.0.borrow().posts.is_empty());
    unsafe { ex.after_reset() };
    let (t, replies) = tape(&[], 0, false);
    let p = Program::parse(&t).unwrap();
    let mock = Mock::default();
    {
        let mut m = mock.0.borrow_mut();
        m.reply = replies;
        m.fail_post = true;
    }
    let (mut tx, mut rx, mut scratch) = (
        vec![0; p.scratch().0],
        vec![0; p.scratch().1],
        vec![0; 4096],
    );
    let mut ex = Executor::new(p, key(), mock.clone(), &mut tx, &mut rx, &mut scratch)
        .ok()
        .unwrap();
    let mut s = step();
    s.post_ready(&mut [&mut ex]).unwrap();
    assert!(!run(&mut ex, &mut s));
    assert!(ex.uncertain());
    assert_eq!(mock.0.borrow().posts.len(), 1);
    assert_eq!(mock.0.borrow().reply.len(), 2);
    unsafe { ex.after_reset() };
}
#[test]
fn full_preflight_refuses_unknown_tail_and_range_before_any_mutation() {
    let (mut t, _) = tape(&[], 0, false);
    let n = t.len();
    p32(&mut t, n - 24, 21);
    assert!(matches!(Program::parse(&t), Err(Error::Unsupported)));
    let (t, _) = tape(&[], 0, false);
    let p = Program::parse(&t).unwrap();
    let m = Mock::default();
    m.0.borrow_mut().deny = true;
    let (mut tx, mut rx, mut copy) = (
        vec![0xa5; p.scratch().0],
        vec![0xa5; p.scratch().1],
        vec![0xa5; 4096],
    );
    let (e, _, _, tx, rx, copy) = Executor::new(p, key(), m.clone(), &mut tx, &mut rx, &mut copy)
        .err()
        .unwrap();
    assert_eq!(e, Error::Missing);
    assert!(tx
        .iter()
        .chain(rx.iter())
        .chain(copy.iter())
        .all(|v| *v == 0xa5));
    assert!(m.0.borrow().writes.is_empty());
    assert!(m.0.borrow().posts.is_empty());
}
