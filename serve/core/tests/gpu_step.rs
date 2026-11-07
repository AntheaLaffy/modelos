// SPDX-License-Identifier: MIT
//! Execute the actual production GPU adapter against a copied-descriptor C
//! boundary. These are ownership/fence tests, not device arithmetic.
use modelos_core::{step, Error, Phase, Result, Work, SLOTS};
use std::sync::Mutex;
fn checked(status: i32) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(Error::Engine)
    }
}
#[path = "../../gpu-l1/generic/gpu-step.rs"]
mod gpu_step;
struct Backend {
    work: Option<std::vec::Vec<Work>>,
    ready: bool,
    fail: bool,
    phase: u32,
}
static BACKEND: Mutex<Backend> = Mutex::new(Backend {
    work: None,
    ready: false,
    fail: false,
    phase: 0,
});
#[no_mangle]
unsafe extern "C" fn mos_engine_submit(phase: u32, count: u32, work: *const Work) -> i32 {
    let mut backend = BACKEND.lock().unwrap();
    if backend.fail {
        return -5;
    }
    assert!(backend.work.is_none() && count > 0 && count as usize <= SLOTS);
    backend.phase = phase;
    backend.work = Some(core::slice::from_raw_parts(work, count as usize).to_vec());
    backend.ready = false;
    0
}
#[no_mangle]
unsafe extern "C" fn mos_engine_poll(output: *mut u32) -> i32 {
    let mut backend = BACKEND.lock().unwrap();
    if !backend.ready {
        return 0;
    }
    let work = backend.work.take().unwrap();
    for (i, item) in work.iter().enumerate() {
        output.add(i).write(item.token);
    }
    backend.ready = false;
    1
}
#[test]
fn actual_adapter_owns_each_round_and_retains_uncertain_tasks() {
    use modelos_core::Handle;
    let mut a = gpu_step::Gpu::new();
    let mut b = gpu_step::Gpu::new();
    let mut work = [Work {
        handle: Handle {
            slot: 0,
            generation: 1,
        },
        request: 7,
        position: 0,
        token: 11,
        count: 1,
    }];
    let mut output = [0];
    assert_eq!(a.post_gpu(Phase::Prefill, &work), Ok(false));
    work[0].token = 22;
    assert_eq!(a.post_gpu(Phase::Decode, &work), Err(Error::State));
    assert_eq!(a.poll_gpu(&mut output), Ok(false));
    assert_eq!(a.poll_gpu(&mut []), Err(Error::Invalid));
    BACKEND.lock().unwrap().ready = true;
    assert_eq!(a.poll_gpu(&mut output), Ok(true));
    assert_eq!(output, [11]);
    assert_eq!(b.post_gpu(Phase::Decode, &work), Ok(false));
    assert_eq!(BACKEND.lock().unwrap().phase, 1);
    work[0].token = 33;
    BACKEND.lock().unwrap().ready = true;
    assert_eq!(b.poll_gpu(&mut output), Ok(true));
    assert_eq!(output, [22]);
    assert_eq!(a.post_gpu(Phase::Prefill, &work), Ok(false));
    BACKEND.lock().unwrap().ready = true;
    assert_eq!(a.poll_gpu(&mut output), Ok(true));
    assert_eq!(output, [33]);
    BACKEND.lock().unwrap().fail = true;
    assert_eq!(a.post_gpu(Phase::Decode, &work), Err(Error::Quarantined));
    BACKEND.lock().unwrap().fail = false;
    assert_eq!(a.post_gpu(Phase::Decode, &work), Err(Error::State));
}
