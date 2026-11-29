// SPDX-License-Identifier: MIT
//! Parsed Image facts returned to the Engine before it registers an Instance.
//! All byte views borrow the original pinned metadata. This is an outcome,
//! not an Instance registry, text service or an activation completion proof.
use crate::image::{Envelope, Header};

pub(crate) enum Description {
    Native(Envelope),
    Graph(Header),
}
impl Description {
    pub fn key(&self) -> u64 {
        match self {
            Self::Native(h) => h.key,
            Self::Graph(h) => h.key,
        }
    }
    pub fn native(&self) -> bool {
        matches!(self, Self::Native(_))
    }
}
pub(crate) struct Registration {
    pub source: u64,
    pub operation: Option<u64>,
    pub instance: Option<u64>,
    pub description: Description,
    pub name: &'static [u8],
    pub weights: u64,
    pub tokenizer: &'static [u8],
}

/// Original catalogue source geometry; Engine publishes it for control clients.
pub(crate) struct Source {
    pub slot: u64,
    pub device: u64,
    pub bytes: u64,
}
/// Whether the original stage owners can accept one explicit creation input.
pub(crate) enum CreationState {
    Catalogue,
    Occupied(Option<u64>),
    Vacant,
}
/// A failed Image keeps all accepted stages; Engine changes its control view.
pub(crate) struct Failure {
    pub operation: Option<u64>,
    pub instance: Option<u64>,
    pub error: crate::Error,
}

/// The exact prepared command owner and resource fence, borrowed for Engine's
/// binding handoff. Image keeps all backing; a refused Binding returns here.
pub(crate) struct PreparedBinding<'a> {
    pub acceptance: &'a mut super::acceptance::Acceptance,
    pub step: &'a dyn crate::ActivationStep,
    /// The exact C7 reservation that reached Ready beside this binding.
    /// Synthetic compatibility fixtures leave it absent; Image handoff never
    /// reconstructs it from the registry or from the runtime binding.
    pub resource_progress: Option<&'a super::resources::ActivationProgress>,
    pub reactivation: Option<u64>,
}
impl<'a> PreparedBinding<'a> {
    pub(crate) fn new(
        acceptance: &'a mut super::acceptance::Acceptance,
        resources: &'a super::resources::Resources<'static>,
        reactivation: Option<u64>,
    ) -> crate::Result<Self> {
        if acceptance.instance() != resources.instance() {
            return Err(crate::Error::Stale);
        }
        Ok(Self {
            acceptance,
            step: resources.completed_step()?,
            resource_progress: Some(resources.activation_progress()),
            reactivation,
        })
    }

    /// Snapshot the exact resource grant at the binding publication point.
    /// The snapshot is not an owner: C4 must recheck a later seal against a
    /// value republished by the live Resources owner.
    pub(crate) fn ready_facts(&self) -> Option<super::resources::ReadyFacts> {
        let instance = self.acceptance.instance();
        self.resource_progress
            .map(|progress| progress.ready_facts(instance, instance))
    }
}
