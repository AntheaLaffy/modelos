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
    pub(crate) fn validate_registry(&self, r: Registry<'_>) -> Result<()> {
        match self {
            Self::Qwen(m) => m.validate_registry(r),
            Self::Hybrid(m) => m.validate_registry(r),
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
    pub(crate) fn validate_registry(&self, registry: Registry<'_>) -> Result<()> {
        // An uploaded kernel can call any callable-only module admitted by
        // this Image. Retain the entire immutable function dependency set;
        // omitting one must not shorten the lifetime of linked call targets.
        for source in self.programs() {
            let source = source.map_err(|_| gpu::Error::Invalid)?;
            if source.function_only
                && registry
                    .functions
                    .iter()
                    .filter(|f| f.source() == source)
                    .count()
                    != 1
            {
                return Err(gpu::Error::Missing);
            }
        }
        for function in registry.functions {
            if self
                .program(function.source().role)
                .map_err(|_| gpu::Error::Missing)?
                != function.source()
            {
                return Err(gpu::Error::Invalid);
            }
            if registry.functions.iter().any(|other| {
                other.source().entry == function.source().entry
                    && other.address() != function.address()
            }) {
                return Err(gpu::Error::Invalid);
            }
        }
        for entry in registry.entries {
            if self
                .program(entry.source().role)
                .map_err(|_| gpu::Error::Missing)?
                != entry.source()
            {
                return Err(gpu::Error::Invalid);
            }
        }
        Ok(())
    }
}
