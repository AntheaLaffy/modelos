// SPDX-License-Identifier: MIT
//! Parsed Image facts returned to the Engine before it registers an Instance.
//! All byte views borrow the original pinned metadata. This is an outcome,
//! not an Instance registry, text service or an activation completion proof.
use crate::image::Envelope;

pub(crate) struct Registration {
    pub source: u64,
    pub operation: Option<u64>,
    pub instance: Option<u64>,
    /// The Image's declared envelope, the same description for either
    /// format; `native` says whether it publishes a KV prefix.
    pub description: Envelope,
    pub native: bool,
    pub name: &'static [u8],
    pub weights: u64,
    pub tokenizer: &'static [u8],
}

/// Original catalogue source geometry; Engine publishes it for control clients.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Source {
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
    pub step: u64,
    pub reactivation: Option<u64>,
}
