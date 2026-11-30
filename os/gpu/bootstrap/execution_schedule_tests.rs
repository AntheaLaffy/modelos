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
    fn admit(&self, _: Access) -> Result<()> {
        Ok(())
    }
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
    let handles = b.schedule_handles();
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
            && w32(p, 12) == rm::FUNCTION_RM_CONTROL
            && expected.contains(&w32(p, 40))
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
        assert_eq!(w32(p, 0), 0x03000000);
        assert_eq!(w32(p, 4), 0x43505256);
        assert_eq!(w32(p, 8) as usize, p.len());
        assert_eq!(w32(p, 12), rm::FUNCTION_RM_CONTROL);
        assert_eq!(w32(p, 16), u32::MAX);
        assert_eq!(w32(p, 20), u32::MAX);
        assert_eq!(w32(p, 24), 700 + i as u32);
        assert_eq!(w32(p, 32), handles.client().unwrap());
        assert_eq!(w32(p, 40), expected[i]);
        assert_eq!(
            w32(p, 36),
            if i == 1 || i == 3 {
                handles.group((i - 1) / 2).unwrap()
            } else {
                handles.subdevice().unwrap()
            }
        );
        if i == 2 || i == 4 {
            let at = (i - 2) / 2;
            assert_eq!(w32(p, 76), handles.channel(at).unwrap());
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
}
#[test]
fn disabling_preemption_posts_wfi_and_reports_only_collected_modes() {
    let mut b = booted();
    let handles = b.schedule_handles();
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
        assert_eq!(w32(p.payload(), 84), rm::COMPUTE_WFI);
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
