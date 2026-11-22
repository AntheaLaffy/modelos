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
#[path = "support/paths.rs"]
mod paths;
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
    let t = std::fs::read(paths::present(paths::boot_asset("compiled/plan.bin"))).unwrap();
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
    p32(&mut alloc, 52, 56);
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
    p32(&mut root, 48, 64);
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
    clock_busy: bool,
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
        let mut state = self.0.borrow_mut();
        if state.clock_busy {
            state.clock_busy = false;
            return Err(Error::Busy);
        }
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
    let t = std::fs::read(paths::present(paths::boot_asset("compiled/plan.bin"))).unwrap();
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
    assert!(
        boot.channel_allocation(0).is_none(),
        "metadata does not supply a live allocation acknowledgement"
    );
    assert_eq!(
        boot.runlists().get(0).unwrap().preemption,
        modelos_core::gpu::runlist::Preemption::Fence,
        "a completed bootstrap without an acknowledged mode supplies no CTA claim"
    );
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
    let refusal = ex.refusal().unwrap();
    assert_eq!(refusal.error, Error::Invalid);
    assert_eq!(
        (refusal.part, refusal.kind, refusal.address, refusal.value),
        (0, 7, 0x8f2ac4, 1)
    );
    assert_eq!(word(&t, refusal.offset), 7);
    assert_eq!(u64at(&t, refusal.offset + 8), 0x8f2ac4);
    assert_eq!(refusal.reply, None);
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
    p32(&mut t, n - 48, 21);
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

use modelos_core::{
    gpu::bootstrap::{
        ports::{Bar, Clock, Mapped, Pci},
        Ram,
    },
    memory::{Kind, ObjectMemory, Range, Tier},
};
use std::cell::UnsafeCell;
struct ClockFixture;
unsafe impl Clock for ClockFixture {
    fn realtime_ns(&mut self) -> Result<u64> {
        Ok(0x12345678)
    }
}
struct PciFixture;
unsafe impl Pci for PciFixture {
    fn admit(&self, bdf: u64, offset: u64, width: u64) -> Result<()> {
        if bdf == 0x18 && offset < 256 && matches!(width, 1 | 2 | 4) {
            Ok(())
        } else {
            Err(Error::Invalid)
        }
    }
    fn write(&mut self, bdf: u64, offset: u64, width: u64, _: u64) -> Result<()> {
        self.admit(bdf, offset, width)
    }
}
unsafe fn byte_cells(words: &[UnsafeCell<u64>]) -> &[UnsafeCell<u8>] {
    std::slice::from_raw_parts(words.as_ptr().cast(), words.len() * 8)
}
fn read_register(words: &[UnsafeCell<u64>], at: usize) -> u32 {
    unsafe { std::ptr::read_volatile(words.as_ptr().cast::<u32>().add(at / 4)) }
}
fn device_register(words: &[UnsafeCell<u64>], at: usize, value: u32) {
    unsafe { std::ptr::write_volatile(words.as_ptr().cast::<u32>().cast_mut().add(at / 4), value) }
}
fn device_reply(words: &[UnsafeCell<u64>], index: u32, p: &[u8]) {
    let f = frame(p);
    assert_eq!(f.len(), 4096);
    let at = 0x42000 + (index % 63) as usize * 4096;
    let dst = unsafe { byte_cells(words) };
    for (c, b) in dst[at..at + 4096].iter().zip(f) {
        unsafe { std::ptr::write_volatile(c.get(), b) }
    }
}
#[test]
fn mapped_actual_memory_and_same_gsp_queue_drive_the_executor_step() {
    let (mut memory, ringwords) = (
        ObjectMemory::<8, 16>::new(83),
        (0..0x81000 / 8)
            .map(|_| UnsafeCell::new(0u64))
            .collect::<Vec<_>>(),
    );
    memory
        .add_range(
            Tier::Ram,
            Range {
                address: 0x400200000,
                bytes: 0x100000,
            },
        )
        .unwrap();
    let id = memory
        .allocate(Kind::Program, Tier::Ram, 0x81000, 4096)
        .unwrap();
    let lease = memory.pin(id).unwrap();
    let ram = unsafe { Ram::after_mapping(&memory, &lease, byte_cells(&ringwords)) }.unwrap();
    let rams = [ram];
    let barwords = (0..(0xb830b8 / 8))
        .map(|_| UnsafeCell::new(0u64))
        .collect::<Vec<_>>();
    let bars = [unsafe { Bar::after_mapping(0x80000000, byte_cells(&barwords)) }.unwrap()];
    let mmio = RefCell::new(bars[0].mmio().unwrap());
    let (mut clock, mut pci) = (ClockFixture, PciFixture);
    // All physical BAR/DMA/bootstrap/clock proofs are explicitly EMULATED. RAM
    // allocation/pin/generation, volatile port, Queue and Step code are actual.
    let mut h =
        unsafe { Mapped::after_resources(&mmio, &bars, &rams, 64 << 30, &mut clock, &mut pci) }
            .unwrap();
    assert_eq!(
        h.admit(Access::Memory {
            space: Space::Ram,
            address: 0x400200000,
            bytes: 0x81000
        }),
        Ok(())
    );
    assert_eq!(
        h.admit(Access::Memory {
            space: Space::Ram,
            address: 0x400200000 - 1,
            bytes: 1
        }),
        Err(Error::Missing)
    );
    assert!(h
        .admit(Access::Pci {
            bdf: 0x19,
            offset: 0,
            width: 4
        })
        .is_err());
    // Bootstrap byte access and the MMU share the same PRAMIN helper. Partial
    // writes retain untouched lanes, restore the actual selector, drain PRAMIN.
    device_register(&barwords, 0x10fd40, 9);
    device_register(&barwords, 0x700000, 0x11223344);
    h.write(Space::Vram, 1, &[0xa5, 0xb6]).unwrap();
    assert_eq!(read_register(&barwords, 0x700000), 0x11b6a544);
    assert_eq!(read_register(&barwords, 0x10fd40), 9);
    let mut out = [0; 2];
    h.read(Space::Vram, 1, &mut out).unwrap();
    assert_eq!(out, [0xa5, 0xb6]);
    let (t, mut replies) = tape(&[], 0, false);
    let p = Program::parse(&t).unwrap();
    let (mut tx, mut rx, mut copy) = (
        vec![0; p.scratch().0],
        vec![0; p.scratch().1],
        vec![0; 4096],
    );
    let mut ex = Executor::new(p, key(), h, &mut tx, &mut rx, &mut copy)
        .ok()
        .unwrap();
    let mut s = step();
    s.post_ready(&mut [&mut ex]).unwrap();
    let mut injected = 0;
    for _ in 0..2000 {
        let posted = read_register(&barwords, 0x110c00);
        if posted > injected {
            let p = replies.pop_front().unwrap();
            device_reply(&ringwords, injected, &p);
            injected += 1;
            device_register(&barwords, 0x110c04, posted);
            device_register(&barwords, 0x110c80, injected);
        }
        if let Some(c) = ex.poll().unwrap() {
            s.complete(0, c).unwrap();
            break;
        }
    }
    assert_eq!(s.status(), Status::Complete);
    assert_eq!(injected, 2);
    assert!(replies.is_empty());
    assert_eq!(read_register(&barwords, 0x110c84), 2);
    assert_eq!(memory.free(id), Err(modelos_core::memory::Error::Busy));
    let mut boot = ex.finish(&s, 0, 0).ok().unwrap();
    assert_eq!(boot.domain().root(), (0x40000, 1));
    // Same original mapped MMIO/GSP/arena owners; only TRIGGER clearing below
    // is explicitly simulated by this CPU fixture, not a physical MMU fence.
    use modelos_core::gpu::page_tables::Hardware as MmuHardware;
    let mut mmu = boot.take_mmu().unwrap();
    assert!(matches!(boot.take_mmu(), Err(Error::Busy)));
    let root = modelos_core::memory::Location {
        tier: Tier::Vram,
        address: 0x40000,
    };
    let ticket = mmu.invalidate(root).unwrap();
    assert_eq!(mmu.completed(&ticket), Ok(false));
    device_register(&barwords, 0xb830b0, 0);
    assert_eq!(mmu.completed(&ticket), Ok(true));
    assert_eq!(
        mmu.read(modelos_core::memory::Location {
            tier: Tier::Ram,
            address: 0x300000000
        }),
        Err(modelos_core::memory::Error::Invalid)
    );
    drop(mmu);
    let (mut h, _, _, _) = boot.into_parts();
    // No raw store may overwrite a LIVE ring after its first publication.
    assert_eq!(h.write(Space::Ram, 0x400200000, &[0; 4]), Err(Error::Busy));
    assert!(!h.uncertain());
    drop(h);
    drop(rams);
    memory.unpin(lease).unwrap();
    memory.free(id).unwrap(); // Simulated firmware quiescence at test end.
}

// Original corpus is a protocol/control-flow oracle ONLY. Recorded replies
// below are deliberately fed by a CPU simulator; the live production port
// never receives the expected tape payload as a reply source.
struct Corpus {
    mock: Mock,
    reads: VecDeque<(u64, u32)>,
    kinds: VecDeque<u8>,
}
unsafe impl Hardware for Corpus {
    fn admit(&self, a: Access) -> Result<()> {
        self.mock.admit(a)
    }
    fn read32(&mut self, a: u64) -> Result<u32> {
        let (expected, value) = self.reads.pop_front().expect("unexpected read");
        assert_eq!(a, expected, "read-once/poll order changed");
        Ok(value)
    }
    fn write32(&mut self, a: u64, v: u32) -> Result<()> {
        self.mock.write32(a, v)
    }
    fn read(&mut self, s: Space, a: u64, out: &mut [u8]) -> Result<()> {
        self.mock.read(s, a, out)
    }
    fn write(&mut self, s: Space, a: u64, b: &[u8]) -> Result<()> {
        self.mock.write(s, a, b)
    }
    fn flush(&mut self, a: u64, n: u64) -> Result<()> {
        self.mock.flush(a, n)
    }
    fn pci_write(&mut self, b: u64, a: u64, w: u64, v: u64) -> Result<()> {
        self.mock.pci_write(b, a, w, v)
    }
    fn realtime_ns(&mut self) -> Result<u64> {
        self.mock.realtime_ns()
    }
    fn gsp_post(&mut self, r: u64, f: Frame<'_>) -> Result<()> {
        self.mock.gsp_post(r, f)
    }
    fn gsp_receive(&mut self, r: u64, out: &mut [u8]) -> Result<Option<Received>> {
        let result = self.mock.gsp_receive(r, out)?;
        Ok(result.map(|mut received| {
            received.kind = self.kinds.pop_front().unwrap();
            received
        }))
    }
}
#[test]
fn original_full_control_flow_and_domain_transcript_execute_only_with_simulated_device() {
    let t = std::fs::read(paths::present(paths::boot_asset("compiled/plan.bin"))).unwrap();
    let p = Program::parse(&t).unwrap();
    let mut reads = VecDeque::new();
    let mut kinds = VecDeque::new();
    let mock = Mock::default();
    let (mut at, mut pair, mut sends, mut receives) = (0, None, 0, 0);
    while at < t.len() {
        let (k, n, a, v) = (
            word(&t, at),
            word(&t, at + 4) as usize,
            u64at(&t, at + 8),
            u64at(&t, at + 16),
        );
        let payload = &t[at + 24..at + 24 + n];
        match k {
            1 if a == 0xb830b0 && v & 0x80000000 != 0 => reads.push_back((a, 0)),
            2 | 7 | 17 => reads.push_back((a, v as u32)),
            5 => {
                mock.0.borrow_mut().reply.push_back(payload.to_vec());
                kinds.push_back(a as u8);
                receives += 1;
            }
            6 => reads.extend([(0x118f58, 0), (0x118f54, 0), (0x118f58, 0)]),
            10 => sends += 1,
            14 if pair != Some(a & !7) => {
                pair = Some(a & !7);
                reads.extend([(0xbb0084, 0), (0xbb0080, 0), (0xbb0084, 0)]);
            }
            16 => reads.push_back((0, 0)),
            20 => reads.push_back((0xb8300c, word(payload, 20))),
            _ => {}
        }
        at += 24 + n;
    }
    let read_count = reads.len();
    let (mut tx, mut rx, mut copy) = (
        vec![0; p.scratch().0],
        vec![0; p.scratch().1],
        vec![0; 4096],
    );
    let h = Corpus {
        mock: mock.clone(),
        reads,
        kinds,
    };
    let mut ex = Executor::new(p, key(), h, &mut tx, &mut rx, &mut copy)
        .ok()
        .unwrap();
    let mut s = step();
    s.post_ready(&mut [&mut ex]).unwrap();
    let mut polls = 0;
    while s.status() != Status::Complete && polls < 1_000_000 {
        polls += 1;
        if let Some(c) = ex
            .poll()
            .unwrap_or_else(|e| panic!("simulated corpus failed at offset {}: {e:?}", ex.offset()))
        {
            s.complete(0, c).unwrap();
        }
    }
    assert_eq!(s.status(), Status::Complete);
    let boot = ex.finish(&s, 0, 0).ok().unwrap();
    assert_eq!(boot.contexts().len(), 4);
    for (at, instance) in [0x4b0000, 0x910000, 0x920000, 0x930000]
        .into_iter()
        .enumerate()
    {
        let allocation = boot.channel_allocation(at).unwrap();
        assert_eq!(
            allocation.channel(),
            boot.contexts().get(at).unwrap().channel()
        );
        assert_eq!(allocation.framebuffer_instance().unwrap().address, instance);
        assert_eq!(allocation.instance_bytes(), 4096);
        assert!(allocation.privileged_methods());
    }
    assert!(boot.channel_allocation(4).is_none());
    let runlists = boot.runlists();
    use modelos_core::gpu::runlist::{Engine, Preemption};
    assert_eq!(runlists.get(0).unwrap().preemption, Preemption::Cta);
    assert_eq!(runlists.get(1).unwrap().preemption, Preemption::Cta);
    assert!(runlists.get(1).unwrap().preempts(&runlists.get(0).unwrap()));
    assert_eq!(runlists.get(2).unwrap().engine, Engine::Copy(0));
    assert_eq!(runlists.get(3).unwrap().engine, Engine::Copy(1));
    assert!(runlists.get(4).is_none());
    // Values of THIS retained capture's static-GR reply, not a live GPU claim.
    let geometry = boot.compute().unwrap();
    assert_eq!(
        (geometry.tpcs(), geometry.sms_per_tpc(), geometry.units()),
        (85, 2, 170)
    );
    let (h, _, _, _) = boot.into_parts();
    assert!(h.reads.is_empty());
    assert!(mock.0.borrow().reply.is_empty());
    assert_eq!(mock.0.borrow().posts.len(), sends);
    assert_eq!((sends, receives), (219, 235));
    println!("original control flow simulated: {polls} bounded polls, {read_count} ordered register reads, {sends} TX/{receives} RX; NOT physical firmware/bootstrap");
}

#[test]
fn implicit_allocation_parameters_require_their_declared_typed_extent() {
    for (size, flags, success) in [(56, 0, true), (0, 0, false), (56, 1, false)] {
        let (mut t, replies) = tape(&[], 0, false);
        let mut at = 0;
        while at < t.len() {
            let (k, n) = (word(&t, at), word(&t, at + 4) as usize);
            if k == 10 && word(&t, at + 24 + 24 + 12) == 0x67 {
                // SAME original RM_ALLOC layout: only fixed64 logical bytes, with params
                // copied in the whole published page and separately declared paramsSize.
                p32(&mut t, at + 24 + 4, 88);
                p32(&mut t, at + 24 + 16, 64);
                p32(&mut t, at + 24 + 24 + 8, 64);
                p32(&mut t, at + 24 + 24 + 52, size);
                p32(&mut t, at + 24 + 24 + 56, flags);
                break;
            }
            at += 24 + n;
        }
        let p = Program::parse(&t).unwrap();
        let mock = Mock::default();
        mock.0.borrow_mut().reply = replies;
        let (mut tx, mut rx, mut copy) = (
            vec![0; p.scratch().0],
            vec![0; p.scratch().1],
            vec![0; 4096],
        );
        let mut ex = Executor::new(p, key(), mock, &mut tx, &mut rx, &mut copy)
            .ok()
            .unwrap();
        let mut s = step();
        s.post_ready(&mut [&mut ex]).unwrap();
        assert_eq!(run(&mut ex, &mut s), success);
        if success {
            assert_eq!(s.status(), Status::Complete);
            let boot = ex.finish(&s, 0, 0).ok().unwrap();
            drop(boot.into_parts());
        } else {
            assert!(ex.uncertain());
            assert_ne!(s.status(), Status::Complete);
            unsafe { ex.after_reset() };
        }
    }
}

// These are metadata/CPU checks. Actual PCI BAR reads and mappings are NOT run.
fn hardware_tape(t: &[u8], bdf: u64) -> Vec<u8> {
    let mut result = Vec::new();
    let words = [1, 0x10de, 0x2b85, bdf, 0x80000000, 0x380000000000, 32 << 30];
    let bytes: Vec<u8> = words.into_iter().flat_map(u64::to_le_bytes).collect();
    record(&mut result, 33, 0, 0, &bytes);
    result.extend(t);
    result
}
#[test]
fn original_hardware_identity_is_required_by_physical_plan_and_checked_without_writes() {
    use modelos_core::{gpu::bootstrap::hardware::Plan, resources::Range};
    let (t, _) = tape(&[(18, 0x380000001000, 0, vec![0; 4])], 0, false);
    let legacy = Program::parse(&t).unwrap();
    assert_eq!(legacy.hardware(), None);
    assert!(matches!(
        Plan::for_program(&legacy, [None; 6]),
        Err(Error::Missing)
    ));
    let t = hardware_tape(&t, 24);
    let program = Program::parse(&t).unwrap();
    let facts = program.hardware().unwrap();
    assert_eq!(
        (facts.identity(), facts.bdf(), facts.vram_bytes()),
        (0x2b8510de, 24, 32 << 30)
    );
    let mut bars = [None; 6];
    bars[0] = Some(Range {
        address: facts.bar0(),
        bytes: 16 << 20,
    });
    bars[4] = Some(Range {
        address: facts.bar2(),
        bytes: 64 << 30,
    });
    let p = Plan::for_program(&program, bars).unwrap();
    let bell = program.contexts().get(0).unwrap().doorbell();
    assert_eq!(
        p.window(0),
        Some(Range {
            address: facts.bar0(),
            bytes: 0xbc0000
        })
    );
    assert_eq!(
        p.window(4),
        Some(Range {
            address: facts.bar2() + 4096,
            bytes: 4096
        })
    );
    assert!(
        bell.address >= p.window(0).unwrap().address
            && bell.address + bell.bytes
                <= p.window(0).unwrap().address + p.window(0).unwrap().bytes
    );
    assert_eq!(p.window(2), None);
    let mut wrong = bars;
    wrong[0].as_mut().unwrap().address += 4096;
    assert!(matches!(
        Plan::for_program(&program, wrong),
        Err(Error::Invalid)
    ));
    let mut small = bars;
    small[4].as_mut().unwrap().bytes = 4096;
    assert!(Plan::for_program(&program, small).is_err());
    let mut overlap = bars;
    overlap[1] = bars[0];
    assert!(matches!(
        Plan::for_program(&program, overlap),
        Err(Error::Invalid)
    ));
}
#[test]
fn hardware_descriptor_is_unique_first_and_does_not_override_original_pci_function() {
    let (t, _) = tape(&[], 0, false);
    let good = hardware_tape(&t, 24);
    assert!(Program::parse(&good).is_ok());
    assert!(Program::parse(&hardware_tape(&good, 24)).is_err());
    let mut middle = good.clone();
    middle.drain(..80);
    middle.splice(24 + 0x81000..24 + 0x81000, good[..80].iter().copied());
    assert!(Program::parse(&middle).is_err());
    let payload = [24u64.to_le_bytes(), 7u64.to_le_bytes()].concat();
    let (t, _) = tape(&[(11, 0xac, 4, payload)], 0, false);
    assert!(Program::parse(&hardware_tape(&t, 24)).is_ok());
    assert!(matches!(
        Program::parse(&hardware_tape(&t, 25)),
        Err(Error::Invalid)
    ));
    let mut capacity = good.clone();
    p64(&mut capacity, 24 + 6 * 8, 4096);
    assert!(matches!(Program::parse(&capacity), Err(Error::Bounds)));
}

#[test]
fn live_clock_busy_yields_without_timer_publication_or_quarantine() {
    let (t, replies) = tape(&[], 0, false);
    let p = Program::parse(&t).unwrap();
    let mock = Mock::default();
    {
        let mut state = mock.0.borrow_mut();
        state.clock_busy = true;
        state.reply = replies;
    }
    let (mut tx, mut rx, mut copy) = (
        vec![0; p.scratch().0],
        vec![0; p.scratch().1],
        vec![0; 4096],
    );
    let mut executor = Executor::new(p, key(), mock.clone(), &mut tx, &mut rx, &mut copy)
        .ok()
        .unwrap();
    let mut step = step();
    step.post_ready(&mut [&mut executor]).unwrap();
    for _ in 0..200 {
        assert_eq!(executor.poll(), Ok(None));
        if !mock.0.borrow().clock_busy {
            break;
        }
    }
    assert!(!mock.0.borrow().clock_busy);
    assert!(mock.0.borrow().writes.is_empty());
    assert!(!executor.uncertain());
    assert_eq!(executor.poll(), Ok(None));
    assert_eq!(mock.0.borrow().writes.len(), 2);
    assert!(!executor.uncertain());
    assert!(run(&mut executor, &mut step));
    assert_eq!(step.status(), Status::Complete);
    assert!(executor.finish(&step, 0, 0).is_ok());
}

#[test]
fn canonical_named_program_publishes_hardware_facts_without_executing_a_device() {
    // Read the ONE actual generated input. This does NOT read PCI/MMIO, claim
    // a function, replay firmware or count as a guest/device first-use check.
    let path = "/workspaces/core/mtp-build/boot/named-boot.bin";
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(word(&bytes, 0), 33);
    let program = Program::parse(&bytes).unwrap();
    let facts = program.hardware().unwrap();
    let mut pci = 0;
    program
        .visit_accesses(|access| {
            if let Access::Pci { bdf, .. } = access {
                assert_eq!(bdf, facts.bdf() as u64);
                pci += 1;
            }
            Ok(())
        })
        .unwrap();
    assert!(pci > 0);
    assert!(!program.contexts().is_empty());
    println!("canonical named metadata ONLY: bytes={} identity={:#x} bdf={:#x} bar0={:#x} named_bar2={:#x} declared_vram={} contexts={} pci={} scratch={:?}",bytes.len(),facts.identity(),facts.bdf(),facts.bar0(),facts.bar2(),facts.vram_bytes(),program.contexts().len(),pci,program.scratch());
}

#[test]
fn live_reply_mismatch_keeps_its_actual_byte_and_never_completes_the_step() {
    let (t, mut replies) = tape(&[], 0, false);
    let expected = replies.front().unwrap()[0];
    replies.front_mut().unwrap()[0] ^= 0x80;
    let program = Program::parse(&t).unwrap();
    let mock = Mock::default();
    mock.0.borrow_mut().reply = replies;
    let (mut tx, mut rx, mut copy) = (
        vec![0; program.scratch().0],
        vec![0; program.scratch().1],
        vec![0; 4096],
    );
    let mut executor = Executor::new(program, key(), mock, &mut tx, &mut rx, &mut copy)
        .ok()
        .unwrap();
    let mut step = step();
    step.post_ready(&mut [&mut executor]).unwrap();
    assert!(!run(&mut executor, &mut step));
    let refusal = executor.refusal().unwrap();
    assert_eq!(refusal.error, Error::Invalid);
    assert_eq!(refusal.kind, 5);
    assert_eq!(
        refusal.reply.unwrap().difference,
        Some((0, expected, expected ^ 0x80))
    );
    assert!(executor.uncertain());
    assert_ne!(step.status(), Status::Complete);
    assert!(executor.poll().is_err());
    assert_eq!(executor.refusal(), Some(refusal));
    unsafe {
        executor.after_reset();
    }
}

#[test]
fn channel_inst_facts_require_the_owned_context_and_its_live_success_reply() {
    let (_, context) = original_context();
    let client = u64at(&context, 8) as u32;
    let channel = u64at(&context, 40) as u32;
    for case in 0..5 {
        let mut request = vec![0; 64 + 376];
        for (at, value) in [
            (12, 0x67),
            (24, 77),
            (32, client + u32::from(case == 2)),
            (36, 0xcb000004),
            (40, channel),
            (44, 0xc96f),
            (52, if case == 3 { 175 } else { 376 }),
        ] {
            p32(&mut request, at, value);
        }
        p32(&mut request, 64 + 20, 1 << 5);
        p64(&mut request, 64 + 152, 0x4b0000 + u64::from(case == 4));
        p64(&mut request, 64 + 160, 4096);
        p32(&mut request, 64 + 168, 2);
        let mut submitted = frame(&request);
        // Original RM sends the full declared typed parameters in the actual
        // selected page while retaining a logical 64-byte allocation header.
        p32(&mut submitted, 16, 64);
        p32(&mut submitted, 4, 24 + 64);
        let mut reply = vec![0; 64];
        p32(&mut reply, 12, 0x67);
        p32(&mut reply, 24, 77);
        p32(&mut reply, 16, u32::from(case == 1));
        let (t, mut replies) = tape(
            &[(10, 0x25, 0, submitted), (5, 0x25, 0, reply.clone())],
            0,
            false,
        );
        replies.push_front(reply);
        let program = Program::parse(&t).unwrap();
        let mock = Mock::default();
        mock.0.borrow_mut().reply = replies;
        let (mut tx, mut rx, mut scratch) = (
            vec![0; program.scratch().0],
            vec![0; program.scratch().1],
            vec![0; 4096],
        );
        let mut executor = Executor::new(program, key(), mock, &mut tx, &mut rx, &mut scratch)
            .ok()
            .unwrap();
        let mut step = step();
        step.post_ready(&mut [&mut executor]).unwrap();
        assert!(run(&mut executor, &mut step));
        let boot = executor.finish(&step, 0, 0).ok().unwrap();
        if case == 0 {
            let allocation = boot.channel_allocation(0).unwrap();
            assert_eq!(
                (allocation.client(), allocation.channel()),
                (client, channel)
            );
            assert_eq!(allocation.framebuffer_instance().unwrap().address, 0x4b0000);
        } else {
            assert!(
                boot.channel_allocation(0).is_none(),
                "case {case}: observation failure adds no boot gate or INST fact"
            );
        }
    }
}
