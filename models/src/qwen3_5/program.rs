// SPDX-License-Identifier: MIT
//! Architecture call frames over the one native Program recorder.
use modelos_core::gpu::{
    program::{KernelBinding, Sequence},
    Error, Result,
};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Op {
    Convolution = 0,
    Recurrence = 1,
    GatedNorm = 2,
    Fp8Quant = 3,
    Fp8Gemv = 4,
    Fp4Gemm = 5,
    Fp4Quant = 6,
    Fp4SiluQuant = 7,
    PagedAttention = 8,
    AttentionMerge = 9,
    Fp8Gemm = 10,
    KvStore = 11,
    GateVector = 12,
    GateMatrix = 13,
    GateReduction = 14,
    QkRopeGate = 15,
    SigmoidGate = 16,
    RmsNorm = 17,
    ResidualNorm = 18,
    KvDivide = 19,
    KvFloat8 = 20,
    LogitsFloat32 = 21,
    SiluMul = 22,
    Embedding = 23,
    ArgMax = 24,
    ReferenceCacheTrack = 25,
    PrefillConvolution = 26,
    PrefillGating = 27,
    PrefillL2 = 28,
    PrefillCumsum = 29,
    PrefillKkt = 30,
    PrefillRecompute = 31,
    PrefillState = 32,
    PrefillOutput = 33,
    PrefillNorm = 34,
    PrefillQkv = 35,
    Fp8Nvjet = 36,
    Fp4QuantTma = 37,
    GateTensor = 38,
    PrefillAttention = 39,
    MtpInput = 40,
    MtpRope = 41,
    MtpVector = 42,
    MtpMatrix = 43,
    MtpTensor = 44,
    MtpReduction = 45,
    MtpGdn = 46,
}
impl Op {
    pub(super) fn from_word(word: u32) -> Result<Self> {
        const OPS: [Op; 47] = [
            Op::Convolution,
            Op::Recurrence,
            Op::GatedNorm,
            Op::Fp8Quant,
            Op::Fp8Gemv,
            Op::Fp4Gemm,
            Op::Fp4Quant,
            Op::Fp4SiluQuant,
            Op::PagedAttention,
            Op::AttentionMerge,
            Op::Fp8Gemm,
            Op::KvStore,
            Op::GateVector,
            Op::GateMatrix,
            Op::GateReduction,
            Op::QkRopeGate,
            Op::SigmoidGate,
            Op::RmsNorm,
            Op::ResidualNorm,
            Op::KvDivide,
            Op::KvFloat8,
            Op::LogitsFloat32,
            Op::SiluMul,
            Op::Embedding,
            Op::ArgMax,
            Op::ReferenceCacheTrack,
            Op::PrefillConvolution,
            Op::PrefillGating,
            Op::PrefillL2,
            Op::PrefillCumsum,
            Op::PrefillKkt,
            Op::PrefillRecompute,
            Op::PrefillState,
            Op::PrefillOutput,
            Op::PrefillNorm,
            Op::PrefillQkv,
            Op::Fp8Nvjet,
            Op::Fp4QuantTma,
            Op::GateTensor,
            Op::PrefillAttention,
            Op::MtpInput,
            Op::MtpRope,
            Op::MtpVector,
            Op::MtpMatrix,
            Op::MtpTensor,
            Op::MtpReduction,
            Op::MtpGdn,
        ];
        OPS.get(word as usize).copied().ok_or(Error::Unsupported)
    }
}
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
    pub fn parameters(&self) -> &[u8] {
        &self.data[..self.used]
    }
    pub(super) fn wide(&mut self, at: usize, value: u64) {
        self.data[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }
    pub(super) fn word(&mut self, at: usize, value: u32) {
        self.data[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    /// The Image's role binding supplies this Op's original entry. The common
    /// recorder validates its admitted resources and retains the command DAG.
    pub fn record(&self, entry: &KernelBinding<'_>, sequence: &mut Sequence<'_>) -> Result<()> {
        if entry.resources().parameter_bytes as usize != self.used {
            return Err(Error::Arguments);
        }
        sequence.kernel(
            entry.resources(),
            entry.template(),
            self.parameters(),
            self.grid,
            self.block,
            self.shared,
            None,
        )
        .map(|_| ())
    }
}
