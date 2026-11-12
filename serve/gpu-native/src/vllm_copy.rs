// SPDX-License-Identifier: MIT
//! Fresh CPU TensorIterator operands for the unchanged original PyTorch copy.
//! No device instructions. OffsetCalculator<2,uint32_t> uses MAX_DIMS=25;
//! get() stops at dims, so only its four initialized dimensions are meaningful.
use crate::{Error, Result};
pub const CUBIN_SHA256: &str = "5a7f7ff96d876629b116e11220316070a13b1bfd12e363305d1785c3ef9c6585";
pub const ENTRY: &str = "_ZN2at6native18elementwise_kernelILi128ELi4EZNS0_22gpu_kernel_impl_nocastIZZZNS0_23direct_copy_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE1_clEvENKUlvE10_clEvEUlN3c108BFloat16EE_EEvS4_RKT_EUliE_EEviT1_";
#[derive(Clone, Copy)]
pub enum Direction {
    ToGroupMajor,
    ToHeadMajor,
}
pub struct GroupCopy {
    pub direction: Direction,
    pub sequences: u32,
    pub source: u64,
    pub destination: u64,
}
pub struct Launch {
    pub parameters: [u8; 544],
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_shared: u32,
}
impl GroupCopy {
    /// Original B16 [16,8,4,128] <-> [16,4,8,128] BF16 layout copies.
    /// Inputs must be distinct full tensors held through the completion fence.
    /// Only this witnessed shape is admitted; no overlapping in-place copy.
    pub fn build(&self) -> Result<Launch> {
        if self.sequences != 16 {
            return Err(Error::Unsupported);
        }
        const BYTES: u64 = 16 * 32 * 128 * 2;
        for p in [self.source, self.destination] {
            if p == 0 || p & 15 != 0 {
                return Err(Error::Invalid);
            }
            if p.checked_add(BYTES).ok_or(Error::Bounds)? > 1 << 57 {
                return Err(Error::Bounds);
            }
        }
        if self.source < self.destination + BYTES && self.destination < self.source + BYTES {
            return Err(Error::Invalid);
        }
        // Kernel arg0=N at0. Arg1 at8 captures OffsetCalculator at0,
        // data[output,input] at504, and an unused callable capture at520.
        let mut p = [0u8; 544];
        p[..4].copy_from_slice(&65536u32.to_le_bytes());
        p[8..12].copy_from_slice(&4u32.to_le_bytes());
        let (sizes, strides) = match self.direction {
            Direction::ToGroupMajor => (
                [128u32, 8, 4, 16],
                [[2u32, 2], [256, 1024], [2048, 256], [8192, 8192]],
            ),
            Direction::ToHeadMajor => (
                [128u32, 4, 8, 16],
                [[2u32, 2], [256, 2048], [1024, 256], [8192, 8192]],
            ),
        };
        for (i, size) in sizes.into_iter().enumerate() {
            // Exact producer IntDivider for these power-of-two dimensions:
            // divisor=size, magic=1, shift=ceil(log2(size)).
            let at = 12 + i * 12;
            for (j, v) in [size, 1, size.trailing_zeros()].into_iter().enumerate() {
                p[at + j * 4..at + j * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            for (j, v) in strides[i].into_iter().enumerate() {
                let at = 312 + i * 8 + j * 4;
                p[at..at + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        p[512..520].copy_from_slice(&self.destination.to_le_bytes());
        p[520..528].copy_from_slice(&self.source.to_le_bytes());
        Ok(Launch {
            parameters: p,
            grid: [128, 1, 1],
            block: [128, 1, 1],
            dynamic_shared: 0,
        })
    }
}
