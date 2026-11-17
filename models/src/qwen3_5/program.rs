// SPDX-License-Identifier: MIT
//! Architecture call frames over the one native Program recorder.
use modelos_core::gpu::{program::{KernelBinding,Sequence},Error,Result};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op { Convolution, Recurrence, GatedNorm, Fp8Quant, Fp8Gemv, Fp4Gemm, Fp4Quant, Fp4SiluQuant, PagedAttention, AttentionMerge, Fp8Gemm, KvStore, GateVector, GateMatrix, GateReduction, QkRopeGate, SigmoidGate, RmsNorm, ResidualNorm, KvDivide, KvFloat8, LogitsFloat32, SiluMul, Embedding }
/// Exact by-value ABI payload, including Triton's two null scratch arguments.
/// It contains no captured address or CUDA context; views provide every VA.
pub struct Invocation<const N: usize = 96> {
    pub op: Op,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
    pub(super) data: [u8; N],
    pub(super) used: usize,
}
impl<const N: usize> Invocation<N> {
    pub fn parameters(&self) -> &[u8] { &self.data[..self.used] }
    pub(super) fn wide(&mut self, at: usize, value: u64) { self.data[at..at+8].copy_from_slice(&value.to_le_bytes()); }
    pub(super) fn word(&mut self, at: usize, value: u32) { self.data[at..at+4].copy_from_slice(&value.to_le_bytes()); }
    /// The Image's role binding supplies this Op's original entry. The common
    /// recorder validates its admitted resources and retains the command DAG.
    pub fn record(&self, entry: &KernelBinding<'_>, sequence: &mut Sequence<'_>) -> Result<()> {
        if entry.resources().parameter_bytes as usize != self.used { return Err(Error::Arguments); }
        sequence.kernel(&entry.resources(), entry.template(), self.parameters(), self.grid, self.block, self.shared)
    }
}
