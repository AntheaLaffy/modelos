// SPDX-License-Identifier: MIT
//! A policy built as the shared object `os/engine/policy/loaded.rs` loads
//! (docs/todo.md 4a): `#![no_std]`, built against `modelos-policy-abi`, one
//! `extern "C"` entry and the ABI version it was built for.
//!
//! It is the loader's fixture: `loaded`'s host test builds this crate and
//! loads the result, and nothing in the image links it. What it writes is
//! deliberately visible in a table: the fixed PCIe share 3, the RAM walk in
//! LRU order, no tail skip.

#![no_std]

use modelos_policy_abi::{Context, OK};

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}

/// The ABI this object was built against.
#[no_mangle]
pub static mos_policy_version: u32 = modelos_policy_abi::VERSION;

#[no_mangle]
pub extern "C" fn mos_policy(context: *mut Context) -> i32 {
    if context.is_null() {
        return modelos_policy_abi::INVALID;
    }
    // Safety: the loader hands a live context for the call's duration.
    let context = unsafe { &mut *context };
    if context.version != modelos_policy_abi::VERSION {
        return modelos_policy_abi::UNSUPPORTED;
    }
    context.placement_out.lru = 1;
    context.placement_out.pcie_num = 3;
    context.placement_out.pcie_auto = -1;
    // The two optional inputs, made visible in a table rather than acted on:
    // `prefill` says whether the model published a native KV observation, and
    // `tail_skip` carries how many state-view rows it published. A loader
    // test reads them back, so both cross the ABI boundary.
    context.placement_out.prefill = u32::from(context.kv_present != 0);
    context.placement_out.tail_skip = context.state_len.min(u32::from(u8::MAX));
    OK
}
