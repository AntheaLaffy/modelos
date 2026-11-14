// SPDX-License-Identifier: MIT
//! One Step publication/retirement protocol, independent of model and shape.
//! Ports borrow Instance-owned operands; a queue tail and a full graph fence
//! are distinct. No allocations, host waits or model arithmetic occur here.
use core::{ffi::c_void, ptr};
type Owner = *mut c_void;
type Action = Option<unsafe extern "C" fn(Owner) -> i32>;
#[repr(C)]
pub struct Execution {
    phase: u32,
    error: i32,
    ticket: u64,
    retired: u32,
}
#[repr(C)]
pub struct Ports {
    owner: Owner,
    upload_post: Option<unsafe extern "C" fn(Owner, *mut u64) -> i32>,
    upload_poll: Option<unsafe extern "C" fn(Owner, u64) -> i32>,
    start: Action,
    poll: Action,
    observe: Action,
    placement_poll: Action,
    retire: Action,
    release: Action,
}
const IDLE: u32 = 0;
const UPLOAD: u32 = 1;
const UPLOAD_POLL: u32 = 2;
const START: u32 = 3;
const RUN: u32 = 4;
const COMPLETE: u32 = 5;
const PLACEMENT: u32 = 6;
unsafe fn fail(s: *mut Execution, rc: i32) -> i32 {
    (*s).error = if rc < 0 { rc } else { -5 };
    (*s).error
}
unsafe fn start(s: *mut Execution, p: &Ports) -> i32 {
    let rc = (p.start.unwrap())(p.owner);
    if rc == -16 || rc == -11 {
        return 0;
    }
    if rc != 0 {
        return fail(s, rc);
    }
    (*s).phase = RUN;
    0
}
unsafe fn valid(s: *mut Execution, p: *const Ports) -> bool {
    !s.is_null()
        && !p.is_null()
        && (*p).upload_post.is_some()
        && (*p).upload_poll.is_some()
        && (*p).start.is_some()
        && (*p).poll.is_some()
        && (*p).observe.is_some()
        && (*p).placement_poll.is_some()
        && (*p).retire.is_some()
        && (*p).release.is_some()
}
#[no_mangle]
pub unsafe extern "C" fn mos_execution_begin(s: *mut Execution) -> i32 {
    if s.is_null() {
        return -22;
    }
    if (*s).phase != IDLE {
        return -16;
    }
    ptr::write_bytes(s, 0, 1);
    (*s).phase = UPLOAD;
    0
}
#[no_mangle]
pub unsafe extern "C" fn mos_execution_poll(s: *mut Execution, p: *const Ports) -> i32 {
    if !valid(s, p) {
        return -22;
    }
    if (*s).error != 0 {
        return (*s).error;
    }
    // No exclusive Rust reference spans a C port: ports may access their owner.
    let p = &*p;
    match (*s).phase {
        UPLOAD => {
            let rc = (p.upload_post.unwrap())(p.owner, ptr::addr_of_mut!((*s).ticket));
            if (rc == -16 || rc == -11) && (*s).ticket == 0 {
                return 0;
            }
            if rc == 1 && (*s).ticket == 0 {
                // A provider with no upload has already fenced its CPU inputs.
                (*s).phase = START;
                return start(s, p);
            }
            if rc != 0 {
                return fail(s, if (*s).ticket != 0 { -117 } else { rc });
            }
            if (*s).ticket == 0 {
                return fail(s, -117);
            }
            (*s).phase = UPLOAD_POLL;
            0
        }
        UPLOAD_POLL => {
            let rc = (p.upload_poll.unwrap())(p.owner, (*s).ticket);
            if rc == 0 {
                return 0;
            }
            if rc != 1 {
                return fail(s, rc);
            }
            (*s).ticket = 0;
            (*s).phase = START;
            0
        }
        START => start(s, p),
        RUN => {
            let rc = (p.poll.unwrap())(p.owner);
            if rc == 0 {
                return 0;
            }
            if rc != 1 {
                return fail(s, rc);
            }
            let rc = (p.observe.unwrap())(p.owner);
            if rc < 0 {
                return fail(s, rc);
            }
            (*s).phase = if rc != 0 { PLACEMENT } else { COMPLETE };
            if rc != 0 {
                0
            } else {
                1
            }
        }
        PLACEMENT => {
            let rc = (p.placement_poll.unwrap())(p.owner);
            if rc == 0 {
                return 0;
            }
            if rc != 1 {
                return fail(s, rc);
            }
            (*s).phase = COMPLETE;
            1
        }
        COMPLETE => 1,
        _ => -22,
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_execution_retire(s: *mut Execution, p: *const Ports) -> i32 {
    if !valid(s, p) {
        return -22;
    }
    if (*s).error != 0 {
        return (*s).error;
    }
    if (*s).phase != COMPLETE || (*s).ticket != 0 {
        return -16;
    }
    let p = &*p;
    if (*s).retired == 0 {
        let rc = (p.retire.unwrap())(p.owner);
        if rc == -16 || rc == -11 {
            return 0;
        }
        if rc != 0 {
            return fail(s, rc);
        }
        (*s).retired = 1;
    }
    let rc = (p.release.unwrap())(p.owner);
    if rc == -16 || rc == -11 {
        return 0;
    }
    if rc != 0 {
        return fail(s, rc);
    }
    ptr::write_bytes(s, 0, 1);
    1
}

/// Cancel only a proven rejected submission before compute publication.
/// Accepted/uncertain device work and observation failures remain owned.
#[no_mangle]
pub unsafe extern "C" fn mos_execution_cancel(s: *mut Execution, p: *const Ports) -> i32 {
    if !valid(s, p) {
        return -22;
    }
    if ((*s).phase != UPLOAD && (*s).phase != START)
        || (*s).ticket != 0
        || (*s).error >= 0
        || (*s).error == -117
    {
        return -16;
    }
    let p = &*p;
    let rc = (p.release.unwrap())(p.owner);
    if rc == -16 || rc == -11 {
        return 0;
    }
    if rc != 0 {
        return fail(s, -117);
    }
    ptr::write_bytes(s, 0, 1);
    1
}

#[cfg(test)]
#[path = "execution_tests.rs"]
mod tests;
