// SPDX-License-Identifier: MIT
//! Original Qwen calls -> private CB/QMD chain -> one Engine GPU Op.
//! No allocator, device submission, alternate owner loop or new GPU arithmetic.
use crate::qwen::binding::Model;
use modelos_core::gpu;
mod staging;
type Result<T> = gpu::Result<T>;

/// Borrow the original model through its live binding lifetime.
/// Only model recipes differ; Storage, Submission and Step remain shared.
#[derive(Clone, Copy)]
pub(crate) enum Source<'a, 'image> {
    Qwen(&'a Model<'image>),
    Hybrid(&'a crate::qwen::binding::Model<'image, crate::qwen::binding::Hybrid<'image>>),
}
impl Source<'_, '_> {
    pub(crate) fn hybrid(&self) -> bool {
        matches!(self, Self::Hybrid(_))
    }
    pub(crate) fn facts(&self) -> modelos_core::image::Header {
        match self {
            Self::Qwen(m) => m.binding.directory().metadata(),
            Self::Hybrid(m) => m.schema().facts(),
        }
    }
}
