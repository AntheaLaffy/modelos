// SPDX-License-Identifier: MIT
//! Original Qwen calls -> private CB/QMD chain -> one Engine GPU Op.
//! No allocator, device submission, alternate owner loop or new GPU arithmetic.
use super::Model;
use modelos_core::{
    gpu::{self, program::Storage},
    image::modules::Registry,
    memory::state::transfer::MappedRange,
};
mod native_program;
mod staging;
type Result<T> = gpu::Result<T>;

/// Borrow the original model through its live binding lifetime.
/// Only model recipes differ; Storage, Submission and Step remain shared.
#[derive(Clone, Copy)]
pub(crate) enum Source<'a, 'image> {
    Qwen(&'a Model<'image>),
    Hybrid(&'a crate::qwen3_5::Model<'image>),
}
impl Source<'_, '_> {
    pub(crate) fn hybrid(&self) -> bool {
        matches!(self, Self::Hybrid(_))
    }
    pub(crate) fn facts(&self) -> modelos_core::image::Header {
        match self {
            Self::Qwen(m) => m.facts(),
            Self::Hybrid(m) => m.facts(),
        }
    }
    pub(crate) fn envelope(&self) -> modelos_core::image::Result<modelos_core::image::Envelope> {
        match self {
            Self::Qwen(m) => m.envelope(),
            Self::Hybrid(m) => m.envelope(),
        }
    }
    pub(crate) fn name(&self) -> modelos_core::image::Result<&[u8]> {
        match self {
            Self::Qwen(m) => m.name(),
            Self::Hybrid(m) => m.name(),
        }
    }

}
/// Current metadata publication, borrowed from the original input owners.
/// It is neither a tier Move nor an Op completion; the enclosing GPU Program
/// initializes this separate operand before any kernel consumes it.
pub(crate) struct InputUpload<'a> {
    pub source: MappedRange<'a>,
    pub destination: MappedRange<'a>,
    pub bytes: u32,
}
impl Model<'_> {
}
