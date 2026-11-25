// SPDX-License-Identifier: MIT
//! The one diagnostic trace of native execution (Cargo feature `trace`,
//! `tools/build.py --trace`): the window, Commit and Version positions a
//! Step publishes, and for every Object a Step reads or writes its owner,
//! tier and physical range.
//!
//! Off by default. `ON` is then false, every entry returns before it formats
//! anything, and the compiler drops the calls, so a production build pays
//! nothing. On, each line goes to the deferred RAM ring and the serial line
//! as `log::note` lines do. It replaces the temporary notes a correctness
//! investigation added and removed (`0126b6309`, `8854d30f0`, `e926d7e86`).
use crate::gpu::page_tables::Mapping;
use crate::memory::Object;

/// Whether this build carries the trace.
pub const ON: bool = cfg!(feature = "trace");

/// Room for the widest trace line and its newline: `TRACE_WINDOW`, 22 bytes
/// of label, 53 of names and eight sixteen-digit values, is 204.
pub const LINE: usize = 256;

/// One positions line: `label`, then each ` name=` and its value in hex.
pub fn positions(label: &[u8], values: &[(&[u8], u64)]) {
    record(ON, label, values);
}

/// An Object line's fields after its `TRACE_OBJECT step=` label: the Step,
/// its owner (the activation whose Step it is), the Object's slot and kind,
/// its tier (0 RAM, 1 VRAM, 2 disk), its physical range
/// `[address, address + bytes)` and its placement version, which a Move
/// advances.
pub fn object_fields(step: u64, owner: u64, object: &Object) -> [(&'static [u8], u64); 8] {
    [
        (b"", step),
        (b" owner=", owner),
        (b" object=", u64::from(object.id.slot)),
        (b" kind=", object.kind as u64),
        (b" tier=", object.location.tier as u64),
        (b" address=", object.location.address),
        (b" bytes=", object.bytes),
        (b" version=", object.version),
    ]
}

/// One `TRACE_OBJECT` line for each distinct Object behind `mappings`, the
/// operand mappings through which a Step's Programs read and write, placed
/// as the canonical table holds it now.
/// # Safety
/// The owner core, as `platform::objects::with_memory` requires.
pub unsafe fn step_objects(step: u64, owner: u64, mappings: &[&Mapping]) {
    if !ON {
        return;
    }
    for (i, mapping) in mappings.iter().enumerate() {
        let id = mapping.object();
        if mappings[..i].iter().any(|m| m.object() == id) {
            continue;
        }
        if let Ok(object) = crate::platform::objects::with_memory(|memory| memory.get(id)) {
            record(
                true,
                b"TRACE_OBJECT step=",
                &object_fields(step, owner, &object),
            );
        }
    }
}

/// Format and keep one line when `on`; nothing at all when off. A host has
/// no serial port, so there the line stays in the ring for a test to read.
pub(crate) fn record(on: bool, label: &[u8], values: &[(&[u8], u64)]) {
    if !on {
        return;
    }
    let mut line = [0u8; LINE];
    let at = super::fields(&mut line, label, values);
    super::ring::record(&line[..at]);
    #[cfg(all(feature = "kernel", target_os = "none"))]
    {
        // Safety: the owner core, as every trace caller.
        unsafe { super::ring::flush() };
    }
}
