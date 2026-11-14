// SPDX-License-Identifier: MIT
//! A posted GPU Program and its CPU service retire together. Native queue
//! tails do not substitute for the Program's independent MODEL fences.
use crate::window::{
    mos_strata_window_poll, mos_strata_window_retire, mos_strata_window_start,
    Binding as WindowBinding, Window,
};
use core::{
    ffi::c_void,
    ptr,
    sync::atomic::{AtomicU32, AtomicU64, Ordering},
};
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Submission {
    channel: *mut c_void,
    push: u64,
    words: u32,
    release: *mut u32,
    value: u32,
    work: u32,
}
#[repr(C)]
pub struct Fence {
    cpu: *const c_void,
    value: u64,
    width: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Binding {
    submissions: *const Submission,
    count: u32,
    fences: *const Fence,
    fence_count: u32,
    cpu: WindowBinding,
    publication_prepare: Option<unsafe extern "C" fn(*mut c_void, u32) -> i32>,
    publication_owner: *mut c_void,
}
#[repr(C)]
pub struct Graph {
    binding: Binding,
    window: Window,
    ticket: u64,
    cursor: u32,
    window_live: u32,
    cpu_complete: u32,
    fence_cursor: u32,
    publication_ready: u32,
    state: i32,
    result: i32,
    cpu_error: i32,
    gpu_error: i32,
}
const IDLE: i32 = 0;
const POST: i32 = 1;
const POLL: i32 = 2;
const COMPLETE: i32 = 3;
const FAILED: i32 = 4;
const QUARANTINED: i32 = 5;
unsafe extern "C" {
    fn mos_native_post(
        c: *mut c_void,
        push: u64,
        words: u32,
        release: *mut u32,
        value: u32,
        ticket: *mut u64,
    ) -> i32;
    fn mos_native_poll(c: *mut c_void, ticket: u64) -> i32;
}
unsafe fn fail(g: *mut Graph, rc: i32) -> i32 {
    (*g).result = if rc < 0 { rc } else { -5 };
    if (*g).ticket != 0 || (*g).window_live != 0 || (*g).result == -117 {
        (*g).state = QUARANTINED;
        (*g).result = -117;
    } else {
        (*g).state = FAILED
    }
    (*g).result
}
unsafe fn fence_value(f: *const Fence) -> u64 {
    if (*f).width == 4 {
        (*(*f).cpu.cast::<AtomicU32>()).load(Ordering::Acquire) as u64
    } else {
        (*(*f).cpu.cast::<AtomicU64>()).load(Ordering::Acquire)
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_strata_graph_start(g: *mut Graph, b: *const Binding) -> i32 {
    if g.is_null() || b.is_null() {
        return -22;
    }
    let b = *b;
    if b.submissions.is_null() || b.count == 0 || b.fences.is_null() || b.fence_count == 0 {
        return -22;
    }
    if (*g).state != IDLE {
        return -16;
    }
    let mut work = 0;
    for n in 0..b.count as usize {
        let s = *b.submissions.add(n);
        if s.channel.is_null()
            || s.push == 0
            || s.push & 3 != 0
            || s.push >= 1 << 40
            || s.words == 0
            || s.words >= 1 << 21
            || s.release.is_null()
            || s.release as usize & 3 != 0
            || s.work > 1
        {
            return -22;
        }
        work |= s.work;
    }
    if work == 0 {
        return -22;
    }
    for n in 0..b.fence_count as usize {
        let f = b.fences.add(n);
        let address = (*f).cpu as usize;
        let width = (*f).width as usize;
        if address == 0
            || (width != 4 && width != 8)
            || address & (width - 1) != 0
            || address.checked_add(width).is_none()
            || (width == 4 && (*f).value > u32::MAX as u64)
        {
            return -22;
        }
        for k in 0..b.count as usize {
            let release = (*b.submissions.add(k)).release as usize;
            if let Some(end) = release.checked_add(4) {
                if address < end && release < address + width {
                    return -22;
                }
            }
        }
        if fence_value(f) == (*f).value {
            return -84;
        }
    }
    let mut window = core::mem::MaybeUninit::<Window>::zeroed();
    let rc = mos_strata_window_start(window.as_mut_ptr(), ptr::addr_of!(b.cpu));
    if rc != 0 {
        return rc;
    }
    ptr::write_bytes(g, 0, 1);
    (*g).binding = b;
    ptr::write(ptr::addr_of_mut!((*g).window), window.assume_init());
    (*g).state = POST;
    0
}
#[no_mangle]
pub unsafe extern "C" fn mos_strata_graph_poll(g: *mut Graph) -> i32 {
    if g.is_null() {
        return -22;
    }
    match (*g).state {
        COMPLETE => return 1,
        FAILED | QUARANTINED => return (*g).result,
        POST | POLL => {}
        _ => return -16,
    }
    if (*g).window_live != 0 && (*g).cpu_complete == 0 {
        let rc = mos_strata_window_poll(ptr::addr_of_mut!((*g).window));
        if rc < 0 {
            (*g).cpu_error = rc;
            return fail(g, rc);
        }
        if rc == 1 {
            (*g).cpu_complete = 1
        }
    }
    let b = (*g).binding;
    if (*g).cursor == b.count {
        if (*g).cpu_complete == 0 {
            return 0;
        }
        if (*g).fence_cursor < b.fence_count {
            let f = b.fences.add((*g).fence_cursor as usize);
            if fence_value(f) != (*f).value {
                return 0;
            }
            (*g).fence_cursor += 1;
            return 0;
        }
        (*g).state = COMPLETE;
        return 1;
    }
    let s = *b.submissions.add((*g).cursor as usize);
    if (*g).state == POST {
        if (*g).publication_ready == 0 {
            if let Some(prepare) = b.publication_prepare {
                let rc = prepare(b.publication_owner, (*g).cursor);
                if rc < 0 {
                    return fail(g, rc);
                }
                if rc == 0 {
                    return 0;
                }
                if rc != 1 {
                    return fail(g, -22);
                }
                (*g).publication_ready = 1;
            }
        }
        if s.work != 0 && (*g).window_live == 0 {
            (*g).window_live = 1
        }
        (*g).ticket = 0;
        let rc = mos_native_post(
            s.channel,
            s.push,
            s.words,
            s.release,
            s.value,
            ptr::addr_of_mut!((*g).ticket),
        );
        if (rc == -11 || rc == -16) && (*g).ticket == 0 {
            return 0;
        }
        if rc != 0 {
            (*g).gpu_error = rc;
            return fail(g, rc);
        }
        if (*g).ticket == 0 {
            return fail(g, -117);
        }
        (*g).state = POLL;
        return 0;
    }
    let rc = mos_native_poll(s.channel, (*g).ticket);
    if rc == 0 {
        return 0;
    }
    if rc != 1 {
        (*g).gpu_error = rc;
        return fail(g, rc);
    }
    (*g).ticket = 0;
    (*g).cursor += 1;
    (*g).publication_ready = 0;
    (*g).state = POST;
    0
}
#[no_mangle]
pub unsafe extern "C" fn mos_strata_graph_retire(g: *mut Graph) -> i32 {
    if g.is_null() {
        return -22;
    }
    if ((*g).state != COMPLETE && (*g).state != FAILED) || (*g).ticket != 0 {
        return -16;
    }
    if (*g).window_live != 0 {
        let rc = mos_strata_window_retire(ptr::addr_of_mut!((*g).window));
        if rc != 0 {
            return rc;
        }
    }
    ptr::write_bytes(g, 0, 1);
    0
}
