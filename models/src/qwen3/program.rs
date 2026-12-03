// SPDX-License-Identifier: MIT
//! Original Qwen calls -> private CB/QMD chain -> one Engine GPU Op.
//! No allocator, device submission, alternate owner loop or new GPU arithmetic.
use crate::{qwen3::execution::NativeRounds, qwen3_5::rounds::Rounds};

/// Each backend owns its model and live rounds together.
/// Storage, Submission and Step remain shared.
#[derive(Clone, Copy)]
pub enum Source<'a> {
    Qwen(NativeRounds<'a>),
    Hybrid(Rounds<'a>),
}
impl Source<'_> {
    pub(crate) fn hybrid(&self) -> bool {
        matches!(self, Self::Hybrid(_))
    }
    pub(crate) fn architecture(&self) -> modelos_core::model::graph::Graph<'_> {
        match self { Self::Qwen(rounds) => rounds.model.architecture(), Self::Hybrid(rounds) => rounds.model.architecture() }
    }
    pub(crate) fn facts(&self) -> modelos_core::image::Header {
        match self {
            Self::Qwen(rounds) => rounds.model.binding.directory().metadata(),
            Self::Hybrid(rounds) => rounds.model.schema().facts(),
        }
    }
}
