// SPDX-License-Identifier: MIT
//! Activation is an owner-built Step, not a second polling loop in Image.
//! This plan contains disk ranges; Memory reserves their destinations and the
//! Engine posts the Move/Program/state Ops on its existing devices.
use super::{FileRange, NativeHeader};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadKind { Weights, Rotary, Programs }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Load { pub kind: LoadKind, pub source: FileRange }
#[derive(Clone, Copy)]
pub struct ActivationPlan { header: NativeHeader }
impl ActivationPlan {
    pub fn new(header: NativeHeader) -> Self { Self { header } }
    pub fn loads(&self) -> [Load; 3] {
        [Load { kind: LoadKind::Weights, source: self.header.weights() },
         Load { kind: LoadKind::Rotary, source: self.header.rotary() },
         Load { kind: LoadKind::Programs, source: self.header.programs() }]
    }
    pub fn header(&self) -> NativeHeader { self.header }
}
