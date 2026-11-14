// SPDX-License-Identifier: MIT
//! CPU service of a posted GPU window; all borrows outlive its final GPU fence.
use core::{
    ffi::c_void,
    ptr,
    sync::atomic::{AtomicU32, Ordering},
};
type Owner = *mut c_void;
type Layer = Option<unsafe extern "C" fn(Owner, u32) -> i32>;
type Poll = Option<unsafe extern "C" fn(Owner) -> i32>;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Plan {
    counts: *mut i32,
    start: *mut i32,
    dst: *mut i32,
    tok: *mut i32,
    start2: *mut i32,
    ptr: *mut u64,
    ptr2: *mut u64,
    dst2: *mut u64,
    staging: u64,
    cache_base: u64,
    cache_blob: u64,
    staging_cap: u32,
    cap: u32,
    pcie_mode: u32,
    pcie_num: u32,
    owner: Owner,
    publish: Option<unsafe extern "C" fn(Owner)>,
    fetch_complete: Option<unsafe extern "C" fn(Owner)>,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Binding {
    dispatch: Owner,
    seq: *mut u32,
    flag: *mut u32,
    a: *mut u32,
    b: *mut u32,
    input: *const f32,
    ids: *const i32,
    output: *mut f32,
    layers: u32,
    rows: u32,
    top_k: u32,
    owner: Owner,
    bind: Option<unsafe extern "C" fn(Owner, u32, *mut Plan) -> i32>,
    inputs_post: Layer,
    inputs_poll: Layer,
    inputs_put: Layer,
    ple_post: Poll,
    ple_poll: Poll,
    now: Option<unsafe extern "C" fn(Owner) -> u64>,
    greedy: u32,
}
#[repr(C)]
pub struct Window {
    binding: Binding,
    plan: Plan,
    ticket: u64,
    served: u32,
    state: i32,
    result: i32,
    cpu_result: i32,
    seen_at: u64,
    start_at: u64,
    plan_at: u64,
    done_at: u64,
    flag_at: u64,
    hop_in_ns: u64,
    plan_ns: u64,
    expert_ns: u64,
    hop_out_ns: u64,
    device_ns: u64,
    poll_at: u64,
    waits: u64,
    gap_max: u64,
}
const IDLE: i32 = 0;
const READY: i32 = 1;
const INPUT_POST: i32 = 2;
const INPUT_POLL: i32 = 3;
const CPU_POST: i32 = 4;
const CPU_POLL: i32 = 5;
const INPUT_PUT: i32 = 6;
const PLE_POST: i32 = 7;
const PLE_POLL: i32 = 8;
const PUBLISH: i32 = 9;
const COMPLETE: i32 = 10;
const FAILED: i32 = 11;
const QUARANTINED: i32 = 12;
unsafe extern "C" {
    fn mos_offload_coordinator_post(
        task: unsafe extern "C" fn(Owner, u32) -> i32,
        context: Owner,
        ticket: *mut u64,
    ) -> i32;
    fn mos_offload_coordinator_poll(ticket: u64) -> i32;
    fn mos_strata_dispatch_run(
        dispatch: Owner,
        layer: u32,
        input: *const f32,
        ids: *const i32,
        rows: u32,
        top_k: u32,
        output: *mut f32,
        plan: *mut Plan,
    ) -> i32;
}
unsafe fn load(p: *mut u32) -> u32 {
    (*p.cast::<AtomicU32>()).load(Ordering::Acquire)
}
unsafe fn store(p: *mut u32, value: u32) {
    (*p.cast::<AtomicU32>()).store(value, Ordering::Release)
}
unsafe fn now(b: Binding) -> u64 {
    (b.now.unwrap())(b.owner)
}
unsafe extern "C" fn publish(opaque: Owner) {
    let w = opaque.cast::<Window>();
    let b = (*w).binding;
    store(b.a, (*w).served + 1);
    (*w).plan_at = now(b);
}
unsafe extern "C" fn fetched(opaque: Owner) {
    let w = opaque.cast::<Window>();
    store((*w).binding.b, (*w).served + 1);
}
unsafe extern "C" fn compute(opaque: Owner, first: u32) -> i32 {
    let w = opaque.cast::<Window>();
    let b = (*w).binding;
    (*w).start_at = now(b);
    let rc = if first != 0 {
        -22
    } else {
        mos_strata_dispatch_run(
            b.dispatch,
            (*w).served,
            b.input,
            b.ids,
            b.rows,
            b.top_k,
            b.output,
            ptr::addr_of_mut!((*w).plan),
        )
    };
    (*w).done_at = now(b);
    (*w).cpu_result = rc;
    rc
}
unsafe fn fail(w: *mut Window, rc: i32) -> i32 {
    (*w).result = if rc < 0 { rc } else { -5 };
    (*w).state = if (*w).result == -117 {
        QUARANTINED
    } else {
        FAILED
    };
    (*w).result
}
/// Owner calls are serialized. Coordinator callbacks use raw pointers: no
/// exclusive Rust reference may span a port call while the callback runs.
#[no_mangle]
pub unsafe extern "C" fn mos_strata_window_start(w: *mut Window, b: *const Binding) -> i32 {
    if w.is_null() || b.is_null() {
        return -22;
    }
    if (*w).state != IDLE {
        return -16;
    }
    let b = *b;
    if b.dispatch.is_null()
        || b.input.is_null()
        || b.ids.is_null()
        || b.output.is_null()
        || b.layers == 0
        || b.layers == u32::MAX
        || b.rows == 0
        || b.top_k == 0
        || b.bind.is_none()
        || b.inputs_post.is_some() != b.inputs_poll.is_some()
        || b.inputs_post.is_some() != b.inputs_put.is_some()
        || b.ple_post.is_some() != b.ple_poll.is_some()
        || b.now.is_none()
    {
        return -22;
    }
    let words = [b.seq, b.flag, b.a, b.b];
    for (i, &word) in words.iter().enumerate() {
        if word.is_null() || word as usize & 3 != 0 || words[..i].contains(&word) {
            return -22;
        }
        if load(word) != 0 {
            return -84;
        }
    }
    ptr::write_bytes(w, 0, 1);
    (*w).binding = b;
    (*w).state = READY;
    0
}
unsafe fn step(w: *mut Window) -> i32 {
    let b = (*w).binding;
    match (*w).state {
        READY => {
            if load(b.seq) < (*w).served + 1 {
                let t = now(b);
                if (*w).poll_at != 0 {
                    (*w).gap_max = (*w).gap_max.max(t.wrapping_sub((*w).poll_at));
                }
                (*w).poll_at = t;
                (*w).waits = (*w).waits.wrapping_add(1);
                return 0;
            }
            let t = now(b);
            if (*w).served != 0 {
                (*w).device_ns = (*w).device_ns.wrapping_add(t.wrapping_sub((*w).flag_at));
            }
            (*w).seen_at = t;
            (*w).plan_at = 0;
            (*w).poll_at = 0;
            ptr::write_bytes(ptr::addr_of_mut!((*w).plan), 0, 1);
            let rc = (b.bind.unwrap())(b.owner, (*w).served, ptr::addr_of_mut!((*w).plan));
            if rc != 0 {
                return fail(w, rc);
            }
            (*w).plan.owner = w.cast();
            (*w).plan.publish = Some(publish);
            (*w).plan.fetch_complete = Some(fetched);
            (*w).state = if b.inputs_post.is_some() {
                INPUT_POST
            } else {
                CPU_POST
            };
            0
        }
        INPUT_POST => {
            let rc = (b.inputs_post.unwrap())(b.owner, (*w).served);
            if rc == -16 {
                return 0;
            }
            if rc != 0 {
                return fail(w, rc);
            }
            (*w).state = INPUT_POLL;
            0
        }
        INPUT_POLL => {
            let rc = (b.inputs_poll.unwrap())(b.owner, (*w).served);
            if rc == 0 {
                return 0;
            }
            if rc != 1 {
                return fail(w, rc);
            }
            (*w).state = CPU_POST;
            0
        }
        CPU_POST => {
            (*w).cpu_result = 0;
            (*w).ticket = 0;
            let rc =
                mos_offload_coordinator_post(compute, w.cast(), ptr::addr_of_mut!((*w).ticket));
            if rc == -16 && (*w).ticket == 0 {
                return 0;
            }
            if rc != 0 {
                return fail(w, if (*w).ticket != 0 { -117 } else { rc });
            }
            if (*w).ticket == 0 {
                return fail(w, -117);
            }
            (*w).state = CPU_POLL;
            0
        }
        CPU_POLL => {
            let rc = mos_offload_coordinator_poll((*w).ticket);
            if rc == 0 {
                return 0;
            }
            // Only the matching parent/children fence releases the CPU borrow.
            if (rc != 1 && rc != -5) || (*w).cpu_result == -117 {
                return fail(w, -117);
            }
            (*w).ticket = 0;
            (*w).hop_in_ns = (*w)
                .hop_in_ns
                .wrapping_add((*w).start_at.wrapping_sub((*w).seen_at));
            if (*w).plan_at != 0 {
                (*w).plan_ns = (*w)
                    .plan_ns
                    .wrapping_add((*w).plan_at.wrapping_sub((*w).start_at));
                (*w).expert_ns = (*w)
                    .expert_ns
                    .wrapping_add((*w).done_at.wrapping_sub((*w).plan_at));
            } else {
                (*w).expert_ns = (*w)
                    .expert_ns
                    .wrapping_add((*w).done_at.wrapping_sub((*w).start_at));
            }
            (*w).result = if (*w).cpu_result != 0 {
                (*w).cpu_result
            } else if rc == -5 {
                -5
            } else if load(b.a) != (*w).served + 1 || load(b.b) != (*w).served + 1 {
                -84
            } else {
                0
            };
            (*w).state = INPUT_PUT;
            0
        }
        INPUT_PUT => {
            let rc = b.inputs_put.map_or(0, |f| f(b.owner, (*w).served));
            if rc == -16 {
                return 0;
            }
            if rc != 0 {
                return fail(w, -117);
            }
            if (*w).result != 0 {
                return fail(w, (*w).result);
            }
            (*w).state = if (*w).served == 0 && b.ple_post.is_some() {
                PLE_POST
            } else {
                PUBLISH
            };
            0
        }
        PLE_POST => {
            let rc = (b.ple_post.unwrap())(b.owner);
            if rc == -16 {
                return 0;
            }
            if rc != 0 {
                return fail(w, rc);
            }
            (*w).state = PLE_POLL;
            0
        }
        PLE_POLL => {
            let rc = (b.ple_poll.unwrap())(b.owner);
            if rc == 0 {
                return 0;
            }
            if rc != 1 {
                return fail(w, rc);
            }
            (*w).state = PUBLISH;
            0
        }
        PUBLISH => {
            store(b.flag, (*w).served + 1);
            (*w).flag_at = now(b);
            (*w).hop_out_ns = (*w)
                .hop_out_ns
                .wrapping_add((*w).flag_at.wrapping_sub((*w).done_at));
            (*w).served += 1;
            (*w).state = if (*w).served == b.layers {
                COMPLETE
            } else {
                READY
            };
            if (*w).state == COMPLETE {
                1
            } else {
                0
            }
        }
        COMPLETE => 1,
        FAILED | QUARANTINED => (*w).result,
        _ => -16,
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_strata_window_poll(w: *mut Window) -> i32 {
    if w.is_null() {
        return -22;
    }
    if (*w).binding.greedy == 0 {
        return step(w);
    }
    for _ in 0..16 {
        let before = (*w).state;
        let rc = step(w);
        if rc != 0 || (*w).state == before {
            return rc;
        }
    }
    0
}
/// Caller must separately fence the GPU; unknown CPU ownership cannot retire.
#[no_mangle]
pub unsafe extern "C" fn mos_strata_window_retire(w: *mut Window) -> i32 {
    if w.is_null() {
        return -22;
    }
    if (*w).state != COMPLETE && (*w).state != FAILED {
        return -16;
    }
    ptr::write_bytes(w, 0, 1);
    0
}
