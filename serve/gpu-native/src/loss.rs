// SPDX-License-Identifier: MIT
//! Source-composed cross entropy derivative. All three kernels are unmodified
//! TorchInductor programs; bindings are this Step's leased objects, not capture.
use crate::{model::{Kernel, Role}, Error, Result};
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
