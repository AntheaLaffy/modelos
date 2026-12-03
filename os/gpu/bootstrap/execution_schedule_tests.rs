// SPDX-License-Identifier: MIT
//! Same retained tape and an emulated live Hardware queue, not firmware.
extern crate std;
use super::*;
use crate::gpu::{rm, runlist::Runlists};
use std::{boxed::Box, collections::VecDeque, fs, vec::Vec};
mod paths {
    extern crate std;
    include!("../../../tests/support/paths.rs");
}

#[derive(Default)]
struct Recorder {
    posted: Vec<Vec<u8>>,
    replies: VecDeque<(u8, Vec<u8>)>,
    busy_at: Option<usize>,
    post_error: Option<Error>,
    receive_error: Option<Error>,
}
// Host-only emulation: all accepted frames and supplied replies stay owned by
// this fixture. No method maps, publishes to, or releases a physical device.
unsafe impl Hardware for Recorder {
    fn read32(&mut self, _: u64) -> Result<u32> {
        Ok(0)
    }
    fn write32(&mut self, _: u64, _: u32) -> Result<()> {
        Ok(())
    }
    fn read(&mut self, _: Space, _: u64, out: &mut [u8]) -> Result<()> {
        out.fill(0);
        Ok(())
    }
    fn write(&mut self, _: Space, _: u64, _: &[u8]) -> Result<()> {
        Ok(())
    }
    fn flush(&mut self, _: u64, _: u64) -> Result<()> {
        Ok(())
    }
    fn pci_write(&mut self, _: u64, _: u64, _: u64, _: u64) -> Result<()> {
        Ok(())
    }
    fn realtime_ns(&mut self) -> Result<u64> {
        Ok(1)
    }
    fn gsp_post(&mut self, _: u64, frame: Frame<'_>) -> Result<()> {
        if self.busy_at == Some(self.posted.len()) {
            self.busy_at = None;
            return Err(Error::Busy);
        }
        if let Some(e) = self.post_error {
            return Err(e);
        }
        self.posted.push(frame.bytes().to_vec());
        Ok(())
    }
    fn gsp_receive(&mut self, _: u64, out: &mut [u8]) -> Result<Option<Received>> {
        if let Some(e) = self.receive_error {
            return Err(e);
        }
        let Some((kind, p)) = self.replies.pop_front() else {
            return Ok(None);
        };
        out[..p.len()].copy_from_slice(&p);
        Ok(Some(Received {
            kind,
            bytes: p.len(),
        }))
    }
}
fn booted() -> Booted<'static, Recorder> {
    let tape = Box::leak(
        fs::read(paths::present(paths::boot_asset("compiled/plan.bin")))
            .unwrap()
            .into_boxed_slice(),
    );
    let program = Program::parse(tape).unwrap();
    let mut scheduling = super::super::schedule::Trace::default();
    let mut preemption = super::super::preemption::Trace::default();
    let mut at = 0;
    while at < tape.len() {
        let (kind, address, _, bytes, next) = record(tape, at).unwrap();
        at = next;
        if address != 0x25 {
            continue;
        }
        match kind {
            4 | 10 => {
                let mut storage = [0; 8192];
                let frame = if kind == 10 {
                    Frame::parse(bytes).unwrap()
                } else {
                    Frame::encode(0x25, bytes, &mut storage).unwrap()
                };
                scheduling.request(frame, &program.contexts);
                preemption.request(frame);
            }
            5 => {
                scheduling.reply(bytes);
                preemption.reply(bytes);
            }
            _ => {}
        }
    }
    let [tx, rx, copy] = Box::leak(Box::new([[0; 8192]; 3]));
    Booted {
        ring: program.domain.root().0,
        program,
        hardware: Recorder::default(),
        compute: None,
        identities: super::super::identity::Trace::default(),
        scheduling,
        preemption,
        posting: None,
        cache: None,
        tx,
        rx,
        copy,
        next_sequence: 700,
    }
}
fn put(p: &mut [u8], at: usize, value: u32) {
    p[at..at + 4].copy_from_slice(&value.to_le_bytes());
}
fn success(b: &Booted<'_, Recorder>) -> Vec<u8> {
    let mut p = Frame::parse(b.hardware.posted.last().unwrap())
        .unwrap()
        .payload()
        .to_vec();
    put(&mut p, 16, 0);
    put(&mut p, 20, 0);
    p
}
fn acknowledge(b: &mut Booted<'_, Recorder>) {
    let p = success(b);
    b.hardware.replies.push_back((0x25, p));
}
fn finish(b: &mut Booted<'_, Recorder>, lists: &Runlists) {
    // Five posts and five replies, plus no-op completion calls.
    for _ in 0..12 {
        if b.schedule_ready() {
            break;
        }
        if b.posting.as_ref().is_some_and(|p| p.waiting) {
            acknowledge(b);
        }
        b.post_schedule(lists).unwrap();
    }
    assert!(b.schedule_ready());
}

#[test]
fn original_handles_and_wire_headers_reach_the_live_queue_once() {
    let mut b = booted();
    let handles = b.scheduling.handles();
    let lists = b.runlists();
    assert!(!b.schedule_ready());
    finish(&mut b, &lists);
    assert_eq!(b.hardware.posted.len(), 5);
    assert_eq!(b.next_sequence(), 705);
    let expected = [
        rm::CMD_FIFO_RUNLIST_SET_SCHED_POLICY,
        rm::CMD_SET_INTERLEAVE_LEVEL,
        rm::CMD_GR_SET_CTXSW_PREEMPTION_MODE,
        rm::CMD_SET_INTERLEAVE_LEVEL,
        rm::CMD_GR_SET_CTXSW_PREEMPTION_MODE,
    ];
    // Independent ABI evidence: the retained producer's original controls,
    // read by the bootstrap's existing readers. Only live sequence differs.
    let mut original = Vec::new();
    let mut at = 0;
    while at < b.program.tape.len() {
        let (kind, address, _, bytes, next) = record(b.program.tape, at).unwrap();
        at = next;
        if kind != 10 || address != 0x25 {
            continue;
        }
        let frame = Frame::parse(bytes).unwrap();
        let p = frame.payload();
        if p.len() >= rm::CONTROL_HEAD
            && word(p, 12) == rm::FUNCTION_RM_CONTROL
            && expected.contains(&word(p, 40))
        {
            original.push(p.to_vec());
        }
    }
    assert_eq!(original.len(), 5);
    for (i, bytes) in b.hardware.posted.iter().enumerate() {
        let frame = Frame::parse(bytes).unwrap();
        let p = frame.payload();
        put(&mut original[i], 24, 700 + i as u32);
        assert_eq!(p, original[i], "original RM control {i}");
        assert_eq!(word(p, 0), 0x03000000);
        assert_eq!(word(p, 4), 0x43505256);
        assert_eq!(word(p, 8) as usize, p.len());
        assert_eq!(word(p, 12), rm::FUNCTION_RM_CONTROL);
        assert_eq!(word(p, 16), u32::MAX);
        assert_eq!(word(p, 20), u32::MAX);
        assert_eq!(word(p, 24), 700 + i as u32);
        assert_eq!(word(p, 32), handles.client().unwrap());
        assert_eq!(word(p, 40), expected[i]);
        assert_eq!(
            word(p, 36),
            if i == 1 || i == 3 {
                handles.group((i - 1) / 2).unwrap()
            } else {
                handles.subdevice().unwrap()
            }
        );
        if i == 2 || i == 4 {
            let at = (i - 2) / 2;
            assert_eq!(word(p, 76), handles.channel(at).unwrap());
            assert_eq!(
                b.preemption.mode(handles.channel(at).unwrap()),
                Some(crate::gpu::runlist::Preemption::Cta)
            );
        }
    }
    for _ in 0..2 {
        assert_eq!(b.post_schedule(&lists), Ok(true));
    }
    assert_eq!(b.hardware.posted.len(), 5);
    assert!(b.hardware.replies.is_empty());
    let key = (0x200000, 4096, true, true);
    b.hardware.busy_at = Some(b.hardware.posted.len());
    assert!(!b.peer_fence(key).unwrap());
    assert!(!b.peer_fence(key).unwrap());
    let frame = Frame::parse(b.hardware.posted.last().unwrap()).unwrap();
    let payload = frame.payload();
    assert_eq!((word(payload, 40), word(payload, 48), word(payload, 4088)), (0x2080130e, 4024, 0x78));
    assert!(!b.replace_schedule(&lists).unwrap());
    let mut reply = success(&b);
    put(&mut reply, 24, 99);
    b.hardware.replies.push_back((0x25, reply));
    assert!(!b.peer_fence(key).unwrap());
    acknowledge(&mut b);
    assert!(!b.peer_fence((key.0, key.1, true, false)).unwrap());
    assert!(b.peer_fence(key).unwrap());
    assert!(b.replace_schedule(&lists).unwrap());
    let after = (key.0, key.1, true, false);
    assert!(!b.peer_fence(after).unwrap());
    let mut reply = success(&b);
    put(&mut reply, 44, 1);
    b.hardware.replies.push_back((0x25, reply));
    assert!(b.peer_fence(after).is_err());
    assert!(b.peer_fence(after).is_err());
    assert!(b.cache.is_some());
}
#[test]
fn disabling_preemption_posts_wfi_and_reports_only_collected_modes() {
    let mut b = booted();
    let handles = b.scheduling.handles();
    // The initial policy is frozen before any new control is accepted.
    assert_eq!(b.post_initial_schedule(false), Ok(false));
    for _ in 0..12 {
        if b.schedule_ready() {
            break;
        }
        if b.posting.as_ref().is_some_and(|p| p.waiting) {
            acknowledge(&mut b);
        }
        // A later policy refresh cannot change the accepted initial plan.
        b.post_initial_schedule(true).unwrap();
    }
    assert!(b.schedule_ready());
    for i in [2, 4] {
        let p = Frame::parse(&b.hardware.posted[i]).unwrap();
        assert_eq!(word(p.payload(), 84), rm::COMPUTE_WFI);
        let at = (i - 2) / 2;
        assert_eq!(
            b.preemption.mode(handles.channel(at).unwrap()),
            Some(crate::gpu::runlist::Preemption::Fence)
        );
        assert_eq!(
            b.runlists().get(at).unwrap().preemption,
            crate::gpu::runlist::Preemption::Fence
        );
    }
}

fn tape_record(kind: u32, payload: &[u8]) -> Vec<u8> {
    let mut r = Vec::new();
    r.extend_from_slice(&kind.to_le_bytes());
    r.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    r.extend_from_slice(&[0; 16]);
    r.extend_from_slice(payload);
    r
}
fn words(w: &[u64]) -> Vec<u8> {
    w.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn owner_words() -> Vec<u8> {
    words(&[0, 0x4000, 0x8000, 0, 0, 0, 0, 7])
}
#[test]
fn program_parse_reads_scratch_sizes_owner_and_domain() {
    let mut tape = tape_record(4, &[0; 5000]);
    tape.extend(tape_record(10, &[0; 100]));
    tape.extend(tape_record(5, &[0; 300]));
    tape.extend(tape_record(5, &[0; 200]));
    tape.extend(tape_record(29, &owner_words()));
    tape.extend(tape_record(31, &words(&[0; 9])));
    let program = Program::parse(&tape).unwrap();
    // Kind 4 rounds payload plus its 24-byte header up to a page; the largest
    // reply wins for the receive side.
    assert_eq!(program.scratch(), (8192, 300));
    let vram = program.owner.vram();
    assert_eq!((vram.address, vram.bytes), (0x4000, 0x8000));
    assert_eq!(program.owner.channel(), 7);
    assert!(program.contexts().is_empty());
    assert!(program.hardware().is_none());
}
#[test]
fn program_parse_rejects_missing_owner_or_domain_and_bad_records() {
    let owner = tape_record(29, &owner_words());
    let domain = tape_record(31, &words(&[0; 9]));
    assert_eq!(Program::parse(&domain).err(), Some(Error::Missing));
    assert_eq!(Program::parse(&owner).err(), Some(Error::Missing));
    let short_owner = [tape_record(29, &[0; 56]), domain.clone()].concat();
    assert_eq!(Program::parse(&short_owner).err(), Some(Error::Invalid));
    let short_domain = [owner.clone(), tape_record(31, &[0; 64])].concat();
    assert_eq!(Program::parse(&short_domain).err(), Some(Error::Invalid));
    let mut truncated = [owner, domain].concat();
    truncated.pop();
    assert_eq!(Program::parse(&truncated).err(), Some(Error::Bounds));
}
