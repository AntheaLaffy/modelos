// SPDX-License-Identifier: MIT
//! Host fixture binding of the production forward builder. No CUDA/runtime
//! implementation is linked: the existing stock guest executes emitted Ops.
use core::ffi::c_void;
use modelos_gpu_native::{ffi::ModelOp, model::Forward};

/// # Safety
/// Same borrowed-input/unpublished-callback contract as the production ABI.
#[no_mangle]
pub unsafe extern "C" fn modelos_fixture_forward(
    forward: *const Forward,
    last: *const u32,
    count: usize,
    context: *mut c_void,
    emit: Option<unsafe extern "C" fn(*mut c_void, *const ModelOp) -> i32>,
) -> i32 {
    unsafe {
        modelos_gpu_native::ffi::mos_native_model_forward(forward, last, count, context, emit)
    }
}
