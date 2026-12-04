// SPDX-License-Identifier: MIT
//! Existing compiled tape and simulated RM replies; no firmware execution.
extern crate std;
use super::*;
use std::{collections::BTreeMap, fs, vec, vec::Vec};
mod paths {
    extern crate std;
    include!("../../../tests/support/paths.rs");
}

fn original() -> Vec<u8> {
    fs::read(paths::present(paths::boot_asset("compiled/plan.bin"))).unwrap()
}
fn request(trace: &mut Trace, contexts: &[Context], p: &[u8]) {
    let mut frame = vec![0; 4096];
    trace.request(Frame::encode(0x25, p, &mut frame).unwrap(), contexts);
}
fn reply(p: &[u8], result: u32) -> Vec<u8> {
    let mut ack = vec![0; 32];
    ack[12..16].copy_from_slice(&0x67u32.to_le_bytes());
    ack[24..28].copy_from_slice(&p[24..28]);
    ack[16..20].copy_from_slice(&result.to_le_bytes());
    ack
}
fn allocation(tape: &[u8], contexts: &[Context], class: u32) -> Vec<u8> {
    let mut at = 0;
    while at < tape.len() {
        let (kind, address, _, bytes, next) = super::super::record(tape, at).unwrap();
        at = next;
        if kind != 10 || address != 0x25 {
            continue;
        }
        let frame = Frame::parse(bytes).unwrap();
        let p = frame.payload();
        if p.len() >= 64
            && word(p, 12) == 0x67
            && word(p, 44) == class
            && word(p, 32) as u64 == contexts.get(0).unwrap().words[1]
        {
            return p.to_vec();
        }
    }
    panic!("original allocation class {class:x} absent")
}

#[test]
fn original_native_groups_and_subdevice_follow_the_recorded_allocation_transactions() {
    let tape = original();
    let (program, mut trace) = (super::super::execution::Program::parse(&tape).unwrap(), Trace::default());
    let contexts = program.contexts();
    let first = contexts.get(0).unwrap();
    let mut expected = BTreeMap::new();
    let mut groups = Vec::new();
    let mut subdevice = None;
    let mut at = 0;
    while at < tape.len() {
        // Reuse the SAME checked record/Frame readers as the Executor.
        let (kind, address, _, bytes, next) = super::super::record(&tape, at).unwrap();
        at = next;
        if address != 0x25 {
            continue;
        }
        match kind {
            4 | 10 => {
                let mut storage = vec![0; bytes.len() + 4096];
                let frame = if kind == 10 {
                    Frame::parse(bytes).unwrap()
                } else {
                    Frame::encode(0x25, bytes, &mut storage).unwrap()
                };
                let p = frame.payload();
                if p.len() >= 64 && word(p, 12) == 0x67 && word(p, 32) as u64 == first.words[1] {
                    match word(p, 44) {
                        0x2080 => subdevice = Some(word(p, 40)),
                        0xa06c => groups.push(word(p, 40)),
                        0xc96f => {
                            expected.insert(word(p, 40), word(p, 36));
                        }
                        _ => {}
                    }
                }
                trace.request(frame, contexts);
            }
            5 => trace.reply(bytes), // Recorded replies are emulated live input here only.
            _ => {}
        }
    }
    let handles = trace.handles();
    assert_eq!(handles.client(), Some(first.words[1] as u32));
    assert_eq!(handles.subdevice(), subdevice);
    assert!(subdevice.is_some());
    for at in 0..contexts.len() {
        let channel = contexts.get(at).unwrap().channel();
        let group = expected[&channel];
        assert!(
            groups.contains(&group),
            "parent must actually be allocated as a TSG"
        );
        assert_eq!(handles.channel(at), Some(channel));
        assert_eq!(handles.group(at), Some(group));
    }
    assert_eq!(handles.channel(Runlists::MAX), None);
    assert_eq!(handles.group(Runlists::MAX), None);
}
