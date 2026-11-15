// SPDX-License-Identifier: MIT
//! Source-composed cross entropy derivative. All three kernels are unmodified
//! TorchInductor programs; bindings are this Step's leased objects, not capture.
use crate::models::qwen3::native::{model::{Kernel, Role}, Error, Result};
#[repr(C)]
pub struct LossGradient {
    pub logits: u64,
    pub labels: u64,
    pub gradient: u64,
    pub workspace: u64,
}
impl LossGradient {
    pub const BYTES: u64 = 64 * 151936 * 2;
    pub const WORKSPACE_BYTES: u64 = 8192;
    pub fn build(&self, mut sink: impl FnMut(Kernel<'_>) -> Result<()>) -> Result<()> {
        let ranges = [(self.logits, Self::BYTES), (self.labels, 512),
            (self.gradient, Self::BYTES), (self.workspace, Self::WORKSPACE_BYTES)];
        for (i, &(a, n)) in ranges.iter().enumerate() {
            let end = a.checked_add(n).ok_or(Error::Bounds)?;
            if a == 0 || a & 15 != 0 || end > 1 << 57 { return Err(Error::Bounds); }
            if ranges[..i].iter().any(|&(b, m)| a < b + m && b < end) {
                return Err(Error::Invalid);
            }
        }
        let a = self.workspace;
        for (role, pointers, scalars, grid, threads, shared) in [
            (Role::LossPartial, &[self.logits,a,a+2560][..], &[640u32,15194][..],640,256,32),
            (Role::LossReduce, &[a,a+2560,a+5120,a+5376][..], &[64,10][..],64,64,0),
            (Role::LossGradient, &[self.logits,a+5120,a+5376,self.labels,self.gradient][..], &[9723904][..],9496,128,0),
        ] {
            let mut p = [0u8; 64];
            for (i, value) in pointers.iter().enumerate() {
                p[i*8..i*8+8].copy_from_slice(&value.to_le_bytes());
            }
            let mut at = pointers.len()*8;
            for value in scalars {p[at..at+4].copy_from_slice(&value.to_le_bytes());at+=4;}
            // Two implicit null global/profile scratch arguments, CUDA alignment8.
            at = (at + 7) & !7;
            sink(Kernel {role,parameters:&p[..at+16],grid:[grid,1,1],
                block:[threads,1,1],shared})?;
        }
        Ok(())
    }
}

/// Frozen output projection derivative: d_hidden = d_logits * tied_head.
/// The owner supplies its current mapped objects and retains both gradients
/// until the compute and readback releases have completed.
#[repr(C)]
pub struct HeadGradient {
    pub loss_gradient: u64,
    pub head_weight: u64,
    pub hidden_gradient: u64,
}
impl HeadGradient {
    pub const BYTES: u64 = 64 * 1024 * 2;
    pub fn build(&self, mut sink: impl FnMut(Kernel<'_>) -> Result<()>) -> Result<()> {
        let mut parameters = [0u8; 40];
        for (i, address) in [self.loss_gradient, self.head_weight, self.hidden_gradient].iter().enumerate() {
            parameters[i*8..i*8+8].copy_from_slice(&address.to_le_bytes());
        }
        // The last two arguments are the compiler's null scratch pointers.
        sink(Kernel {role: Role::HeadGradient, parameters: &parameters,
            grid: [64,1,1], block: [64,1,1], shared: 2048})
    }
}

/// Autograd derivative of the actual fused add/RMSNorm forward. The two BF16
/// pre-fusion inputs survive in a separate Tensor; normalization uses their
/// FP32 sum before the forward helper's residual store rounds it to BF16.
#[repr(C)]
pub struct FinalNormGradient {
    pub hidden_gradient: u64,
    pub inputs: u64,
    pub norm_weight: u64,
    pub gradient: u64,
}
impl FinalNormGradient {
    pub const BYTES: u64 = 64 * 1024 * 2;
    pub fn build(&self, mut sink: impl FnMut(Kernel<'_>) -> Result<()>) -> Result<()> {
        let mut parameters = [0u8; 64];
        for (i,address) in [self.inputs,self.inputs+Self::BYTES,
            self.hidden_gradient,self.norm_weight,self.gradient].iter().enumerate() {
            parameters[i*8..i*8+8].copy_from_slice(&address.to_le_bytes());
        }
        parameters[40..44].copy_from_slice(&64u32.to_le_bytes());
        parameters[44..48].copy_from_slice(&1024u32.to_le_bytes());
        sink(Kernel {role:Role::FinalNormGradient,parameters:&parameters,
            grid:[64,1,1],block:[256,1,1],shared:32})
    }
}

/// Frozen last-layer down projection: d_activation = d_hidden * down_weight.
#[repr(C)]
pub struct MlpDownGradient {pub upstream:u64,pub weight:u64,pub gradient:u64}
impl MlpDownGradient {
    pub const BYTES:u64=64*3072*2;
    pub fn build(&self,mut sink:impl FnMut(Kernel<'_>)->Result<()>)->Result<()> {
        let mut parameters=[0u8;40];
        for (i,address) in [self.upstream,self.weight,self.gradient].iter().enumerate() {
            parameters[i*8..i*8+8].copy_from_slice(&address.to_le_bytes());
        }
        sink(Kernel {role:Role::MlpDownGradient,parameters:&parameters,
            grid:[192,1,1],block:[64,1,1],shared:2048})
    }
}

/// Autograd derivative of the actual FP32 SiLU/multiply, stored as BF16.
#[repr(C)]
pub struct SiluGradient {pub upstream:u64,pub gate_up:u64,pub gradient:u64}
impl SiluGradient {
    pub const BYTES:u64=64*6144*2;
    pub fn build(&self,mut sink:impl FnMut(Kernel<'_>)->Result<()>)->Result<()> {
        let mut parameters=[0u8;48];
        for (i,address) in [self.upstream,self.gate_up,self.gradient].iter().enumerate() {
            parameters[i*8..i*8+8].copy_from_slice(&address.to_le_bytes());
        }
        parameters[24..28].copy_from_slice(&393216u32.to_le_bytes());
        sink(Kernel {role:Role::SiluGradient,parameters:&parameters,
            grid:[768,1,1],block:[256,1,1],shared:0})
    }
}

/// Frozen last-layer gate/up projection: d_input = d_gate_up * gate_up_weight.
#[repr(C)]
pub struct GateUpGradient {pub upstream:u64,pub weight:u64,pub gradient:u64}
impl GateUpGradient {
    pub const BYTES:u64=64*1024*2;
    pub fn build(&self,mut sink:impl FnMut(Kernel<'_>)->Result<()>)->Result<()> {
        let mut parameters=[0u8;40];
        for (i,address) in [self.upstream,self.weight,self.gradient].iter().enumerate() {
            parameters[i*8..i*8+8].copy_from_slice(&address.to_le_bytes());
        }
        sink(Kernel {role:Role::GateUpGradient,parameters:&parameters,
            grid:[64,1,1],block:[64,1,1],shared:2048})
    }
}

