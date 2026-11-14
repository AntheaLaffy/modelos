// SPDX-License-Identifier: MIT
//! Fenced linear copies on an owner-selected channel and the existing CE lease.
//! Cancellation drains the exact posted chunk; errors never release mappings.
use crate::gpu::{
    channel::{Aliases, Channel},
    dma::DmaCopy,
};
use core::{ffi::c_void,ptr};
#[repr(C)]
pub struct Linear {
    channel: *mut Channel,
    source: u64,
    destination: u64,
    bytes: u64,
    completed: u64,
    push: u64,
    release: u64,
    ticket: u64,
    commands: *mut u32,
    release_cpu: *mut u32,
    chunk_bytes: u32,
    value: u32,
    error: i32,
    cancel: i32,
}
#[repr(C)]
pub struct Transfer {
    channel: Channel,
    movement: Linear,
    lease: u64,
    initialized: i32,
}
unsafe extern "C" {
    fn mos_native_dma_pushbuffer(copy: *const DmaCopy, words: *mut u32) -> i32;
    fn mos_native_post(
        c: *mut c_void,
        push: u64,
        words: u32,
        release: *mut u32,
        value: u32,
        ticket: *mut u64,
    ) -> i32;
    fn mos_native_poll(c: *mut c_void, ticket: u64) -> i32;
    fn mos_native_channel_init(c: *mut Channel, aliases: *const Aliases) -> i32;
    fn mos_native_put(c: *const Channel) -> u32;
    fn m3_native_copy_channel() -> u32;
    fn m3_native_channel_acquire_on(index: u32, aliases: *mut Aliases, lease: *mut u64) -> i32;
    fn m3_native_channel_release(lease: u64, put: u32) -> i32;
}
unsafe fn post(m: *mut Linear) -> i32 {
    (*m).chunk_bytes = ((*m).bytes - (*m).completed).min(1 << 30) as u32;
    let copy = DmaCopy {
        source: (*m).source + (*m).completed,
        destination: (*m).destination + (*m).completed,
        release: (*m).release,
        bytes: (*m).chunk_bytes,
        value: (*m).value,
    };
    let mut rc = mos_native_dma_pushbuffer(&copy, (*m).commands);
    if rc == 0 {
        rc = mos_native_post(
            (*m).channel.cast(),
            (*m).push,
            17,
            (*m).release_cpu,
            (*m).value,
            ptr::addr_of_mut!((*m).ticket),
        );
    }
    if rc != 0 {
        (*m).error = rc
    }
    rc
}
/// Storage starts zeroed. Source/destination, commands, completion and channel
/// stay exclusively borrowed until the whole move fences or cancels and drains.
#[no_mangle]
pub unsafe extern "C" fn mos_ce_linear_start(
    m: *mut Linear,
    c: *mut Channel,
    source: u64,
    destination: u64,
    bytes: u64,
    push: u64,
    commands: *mut u32,
    release: u64,
    release_cpu: *mut u32,
    value: u32,
) -> i32 {
    if m.is_null() || c.is_null() || commands.is_null() || release_cpu.is_null() || bytes == 0 {
        return -22;
    }
    if (*m).ticket != 0 {
        return -16;
    }
    let limit = 1u64 << 57;
    if source == 0
        || destination == 0
        || source >= limit
        || destination >= limit
        || bytes > limit - source
        || bytes > limit - destination
        || (source < destination + bytes && destination < source + bytes)
        || release == 0
        || release & 3 != 0
        || release > limit - 4
        || (source < release + 4 && release < source + bytes)
        || (destination < release + 4 && release < destination + bytes)
    {
        return -22;
    }
    ptr::write_bytes(m, 0, 1);
    (*m).channel = c;
    (*m).source = source;
    (*m).destination = destination;
    (*m).bytes = bytes;
    (*m).push = push;
    (*m).commands = commands;
    (*m).release = release;
    (*m).release_cpu = release_cpu;
    (*m).value = value;
    post(m)
}
#[no_mangle]
pub unsafe extern "C" fn mos_ce_linear_poll(m: *mut Linear) -> i32 {
    if m.is_null() || (*m).channel.is_null() {
        return -22;
    }
    if (*m).ticket == 0 {
        return if (*m).error != 0 {
            (*m).error
        } else if (*m).completed == (*m).bytes {
            1
        } else {
            -22
        };
    }
    let rc = mos_native_poll((*m).channel.cast(), (*m).ticket);
    if rc < 0 {
        (*m).error = rc;
        return rc;
    }
    if rc == 0 {
        return 0;
    }
    (*m).ticket = 0;
    (*m).completed += u64::from((*m).chunk_bytes);
    if (*m).error != 0 {
        return (*m).error;
    }
    if (*m).cancel != 0 {
        (*m).error = -125;
        return -125;
    }
    if (*m).completed == (*m).bytes {
        return 1;
    }
    post(m)
}
#[no_mangle]
pub unsafe extern "C" fn mos_ce_linear_cancel(m: *mut Linear) {
    if !m.is_null() {
        (*m).cancel = 1
    }
}

/// The platform pool owns allocation/runlist choice; this retains its exact
/// generation-bearing lease through initialization, posted work and return.
#[no_mangle]
pub unsafe extern "C" fn mos_ce_transfer_acquire(t: *mut Transfer) -> i32 {
    if t.is_null() {
        return -22;
    }
    if (*t).lease != 0 {
        return if (*t).initialized != 0 { 0 } else { -22 };
    }
    let index = m3_native_copy_channel();
    if index == u32::MAX {
        return -19;
    }
    let mut aliases = core::mem::MaybeUninit::<Aliases>::uninit();
    let rc =
        m3_native_channel_acquire_on(index, aliases.as_mut_ptr(), ptr::addr_of_mut!((*t).lease));
    if rc != 0 {
        return if (*t).lease != 0 { -117 } else { rc };
    }
    if (*t).lease == 0 { return -117; }
    let rc = mos_native_channel_init(ptr::addr_of_mut!((*t).channel), aliases.as_ptr());
    if rc == 0 {
        (*t).initialized = 1
    }
    rc
}
/// Borrow this owner's initialized channel for a caller-built native batch.
/// Keep this owner and every batch operand alive through exact native poll.
/// release() also checks the channel's own credit, independently of Linear.
#[no_mangle]
pub unsafe extern "C" fn mos_ce_transfer_channel(t: *mut Transfer) -> *mut Channel {
    if t.is_null() || (*t).lease == 0 || (*t).initialized == 0 {
        return ptr::null_mut();
    }
    ptr::addr_of_mut!((*t).channel)
}

#[no_mangle]
pub unsafe extern "C" fn mos_ce_transfer_start(
    t: *mut Transfer,
    source: u64,
    destination: u64,
    bytes: u64,
    push: u64,
    commands: *mut u32,
    release: u64,
    release_cpu: *mut u32,
    value: u32,
) -> i32 {
    if t.is_null() || (*t).lease == 0 || (*t).initialized == 0 {
        return -22;
    }
    mos_ce_linear_start(
        ptr::addr_of_mut!((*t).movement),
        ptr::addr_of_mut!((*t).channel),
        source,
        destination,
        bytes,
        push,
        commands,
        release,
        release_cpu,
        value,
    )
}
#[no_mangle]
pub unsafe extern "C" fn mos_ce_transfer_poll(t: *mut Transfer) -> i32 {
    if t.is_null() || (*t).lease == 0 || (*t).initialized == 0 {
        return -22;
    }
    mos_ce_linear_poll(ptr::addr_of_mut!((*t).movement))
}
#[no_mangle]
pub unsafe extern "C" fn mos_ce_transfer_cancel(t: *mut Transfer) {
    if !t.is_null() {
        mos_ce_linear_cancel(ptr::addr_of_mut!((*t).movement))
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_ce_transfer_release(t: *mut Transfer) -> i32 {
    if t.is_null() {
        return -22;
    }
    if (*t).lease == 0 {
        return 0;
    }
    if (*t).movement.ticket != 0 || (*t).channel.in_flight() {
        return -16;
    }
    if (*t).initialized == 0 {
        return -22;
    }
    let rc = m3_native_channel_release((*t).lease, mos_native_put(ptr::addr_of!((*t).channel)));
    if rc == 0 {
        ptr::write_bytes(t, 0, 1)
    }
    rc
}
