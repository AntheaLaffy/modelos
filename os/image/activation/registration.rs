// SPDX-License-Identifier: MIT
//! Parsed Image facts returned to the Engine before it registers an Instance.
//! All byte views borrow the original pinned metadata. This is an outcome,
//! not an Instance registry, text service or an activation completion proof.
use crate::image::{Envelope, Header};

pub(crate) enum Description { Native(Envelope), Graph(Header) }
impl Description {
    pub fn key(&self) -> u64 { match self { Self::Native(h)=>h.key, Self::Graph(h)=>h.key } }
    pub fn native(&self) -> bool { matches!(self,Self::Native(_)) }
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
