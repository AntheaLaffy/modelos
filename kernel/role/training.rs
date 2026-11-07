// SPDX-License-Identifier: MIT
//! Single-owner binding of actual Tensor IDs to the canonical training Job.
//! Storage is embedded in its C Instance, never a second object table or heap.
use super::memory;
use core::{mem::{align_of, size_of}, ptr};
use modelos_core::{memory::ObjectId, training::{Job, Parameter}};
const PARAMETERS: usize = 112;
type TrainingJob = Job<PARAMETERS>;
const _: () = assert!(size_of::<TrainingJob>() <= 680 * 8 && align_of::<TrainingJob>() <= 8);

/// Caller supplies fresh,8-byte-aligned Instance storage and exactly336 live
/// IDs (weight,moment1,moment2 per parameter). Caller retains exclusive mutable
/// ownership until release. No gradients or device completion are fabricated.
#[no_mangle]
pub unsafe extern "C" fn mos_role_training_bind(
    storage: *mut u64, bytes: usize, ids: *const ObjectId, count: usize,
) -> i32 {
    if storage.is_null() || storage as usize % 8 != 0 || bytes < size_of::<TrainingJob>()
        || ids.is_null() || ids as usize % align_of::<ObjectId>() != 0 || count != PARAMETERS * 3 {
        return -22;
    }
    let parameters = core::array::from_fn(|i| Parameter {
        weight: ids.add(i * 3).read(), first_moment: ids.add(i * 3 + 1).read(),
        second_moment: ids.add(i * 3 + 2).read(),
    });
    let job = match TrainingJob::bind(memory(), parameters) {
        Ok(job) => job, Err(_) => return -22,
    };
    ptr::write(storage.cast::<TrainingJob>(), job);
    0
}
/// Only a previously successful bind may be released, exactly once. A live
/// Round retains the Job and operands; failure must never authorize reuse.
#[no_mangle]
pub unsafe extern "C" fn mos_role_training_release(storage: *mut u64) -> i32 {
    if storage.is_null() || storage as usize % 8 != 0 { return -22; }
    let job = &mut *storage.cast::<TrainingJob>();
    if job.active() { return -16; }
    ptr::drop_in_place(job);
    0
}
