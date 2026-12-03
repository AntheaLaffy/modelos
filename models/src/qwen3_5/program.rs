// SPDX-License-Identifier: MIT
//! Architecture call frames over the one native Program recorder.
use modelos_core::gpu::{Error, Result};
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
        if word > Self::MtpGdn as u32 {
            return Err(Error::Unsupported);
        }
        // SAFETY: Op is repr(u32), with every discriminant from 0 through
        // MtpGdn defined without holes. The bound above excludes other values.
        Ok(unsafe { core::mem::transmute::<u32, Self>(word) })
    }
}
