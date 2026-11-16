// SPDX-License-Identifier: MIT
//! Engine-facing model compiler ports. Architecture adapters retain their own
//! operands/compiler; every variant uses the same GpuDevice and Engine Step.
//! Adding a model requires a real fenced binding, never metadata-only readiness.
use crate::{
    gpu::{execution::GpuDevice, execution::Key},
    memory::state::Version,
    step::{Node, Step},
    ActivationStep, Error, Image, Phase, Result, Work,
};
use super::qwen3::execution as qwen;

/// Original model resources, still recoverable if Instance admission refuses.
pub enum Binding<'a> { Qwen3(qwen::Binding<'a>) }
impl<'a> From<qwen::Binding<'a>> for Binding<'a> {
    fn from(value: qwen::Binding<'a>) -> Self { Self::Qwen3(value) }
}
impl<'a> Binding<'a> {
    pub(crate) fn activation_id(&self) -> u64 {
        match self { Self::Qwen3(b) => b.activation_id() }
    }
    pub(crate) fn load(self, image: &Image) -> core::result::Result<Native<'a>, (Error, Self)> {
        match self { Self::Qwen3(b) => b.load(image).map(Native::Qwen3)
            .map_err(|(e, b)| (e, Self::Qwen3(b))) }
    }
}
/// Architecture arguments for one immutable owner-selected Work batch.
#[derive(Clone, Copy)]
pub enum Round<'a> { Qwen3(qwen::Round<'a>) }
impl<'a> From<qwen::Round<'a>> for Round<'a> {
    fn from(value: qwen::Round<'a>) -> Self { Self::Qwen3(value) }
}
/// Prepared Program counts, not a physical execution receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramInfo {
    pub key: Key,
    pub kernels: u32,
    pub roots: u32,
    pub copies: u32,
}
/// The existing compiler and actual device owner, without a new owner loop.
pub(crate) enum Native<'a> { Qwen3(qwen::Native<'a>) }
impl<'a> Native<'a> {
    pub(crate) fn queue_id(&self) -> u32 {
        match self { Self::Qwen3(n) => n.queue_id }
    }
    pub(crate) fn into_binding(self, activation_id: u64) -> Binding<'a> {
        match self { Self::Qwen3(n) => Binding::Qwen3(n.into_binding(activation_id)) }
    }
    pub(crate) fn device_mut(&mut self) -> &mut GpuDevice<'a, 'a> {
        match self { Self::Qwen3(n) => &mut n.device }
    }
    pub(crate) unsafe fn queue(&mut self, round: Round<'a>) -> Result<()> {
        match (self, round) { (Self::Qwen3(n), Round::Qwen3(r)) => n.queue(r) }
    }
    pub(crate) fn validate_image(&self, image: &Image) -> Result<()> {
        match self { Self::Qwen3(n) => n.validate_image(image) }
    }
    pub(crate) fn reserve(&mut self, w: Work, prompt: &[u32], budget: u32) -> Result<()> {
        match self { Self::Qwen3(n) => n.reserve(w, prompt, budget) }
    }
    pub(crate) fn prompt(&self, w: Work) -> Result<&[u32]> {
        match self { Self::Qwen3(n) => n.prompt(w) }
    }
    pub(crate) fn release(&mut self, w: Work) -> Result<()> {
        match self { Self::Qwen3(n) => n.release(w) }
    }
    pub(crate) fn normalize(&self, batch: &mut [Work], quantum: u32) -> Result<()> {
        match self { Self::Qwen3(n) => n.normalize(batch, quantum) }
    }
    pub(crate) fn mixed(&self) -> bool {
        match self { Self::Qwen3(n) => n.mixed() }
    }
    pub(crate) fn prepare(&mut self, phase: Phase, batch: &'a [Work], serial: u64) -> Result<Node<'static>> {
        match self { Self::Qwen3(n) => n.prepare(phase, batch, serial) }
    }
    pub(crate) fn retire(&mut self, step: &Step<'_, 1>, out: &mut [u32], publish: bool) -> Result<()> {
        match self { Self::Qwen3(n) => n.retire(step, out, publish) }
    }
    pub(crate) unsafe fn restore(&self, work: Work, version: &Version, step: &dyn ActivationStep) -> Result<()> {
        match self { Self::Qwen3(n) => n.restore(work, version, step) }
    }
    pub(crate) fn version(&self, work: Work) -> Result<Version> {
        match self { Self::Qwen3(n) => n.version(work) }
    }
    pub(crate) fn info(&self) -> Option<ProgramInfo> {
        match self { Self::Qwen3(n) => n.info() }
    }
    pub(crate) fn descriptors(&self) -> Option<&[u8]> {
        match self { Self::Qwen3(n) => n.descriptors() }
    }
    pub(crate) fn is_idle(&self) -> bool {
        match self { Self::Qwen3(n) => n.is_idle() }
    }
}
