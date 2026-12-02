// SPDX-License-Identifier: MIT
//! Borrowed Expert storage and the unchanged production CPU kernels.
//!
//! The owner registers buffers before posting Ops and retains the table until
//! every completion is consumed. `args` is a table index, never a raw pointer.
//! Row phases permit several workers to partition projections without changing
//! their arithmetic. A full Expert Op interprets Rows as a range of tokens.
pub mod dispatch;
mod ffi;
mod support;
#[allow(dead_code)]
mod abi {
    include!(concat!(env!("OUT_DIR"), "/cpu_abi.rs"));
}
use crate::{engine::CpuKernels, step::Rows, Error, Result};
use core::{ffi::c_void, ptr};

/// Operations in the registered production CPU backend.
#[repr(u64)]
#[derive(Clone, Copy)]
pub enum Kernel {
    QuantizeInput = 1,
    GateUp = 2,
    QuantizeHidden = 3,
    Down = 4,
    Expert = 5,
}

/// GGUF block format and projection dimensions from an admitted Image.
#[derive(Clone, Copy)]
pub struct Format {
    pub input: usize,
    pub hidden: usize,
    pub gate_up: u32,
    pub down: u32,
}

/// Scratch geometry, derived from the production ABI and Image dimensions.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub activation_bytes: usize,
    pub activation_alignment: usize,
    pub hidden_bytes: usize,
    pub hidden_alignment: usize,
    pub gate_up_row_bytes: usize,
    pub down_row_bytes: usize,
    pub blob_bytes: usize,
}
impl Format {
    pub fn layout(self) -> Result<Layout> {
        use abi::*;
        let n = self.input;
        let h = self.hidden;
        if n == 0 || h == 0 || n > i32::MAX as usize || h > i32::MAX as usize {
            return Err(Error::Invalid);
        }
        let (gu, act, aa) = if self.gate_up == 40 && self.down == 40 {
            // This vendor entry has a fixed stack cache for 64 NVFP4 blocks.
            if !unsafe { ffi::nvfp4_fits(n as i32) && ffi::nvfp4_fits(h as i32) } {
                return Err(Error::Invalid);
            }
            (
                row(n, NVFP4_BLOCK, NVFP4_BYTES)?,
                row(n, Q8_0_BLOCK, Q8_0_BYTES)?,
                Q8_0_ALIGN,
            )
        } else {
            let bytes = match self.gate_up {
                16 => IQ2_XXS_BYTES,
                17 => IQ2_XS_BYTES,
                18 => IQ3_XXS_BYTES,
                21 => IQ3_S_BYTES,
                22 => IQ2_S_BYTES,
                23 => IQ4_XS_BYTES,
                _ => return Err(Error::Invalid),
            };
            (
                row(n, Q8_K_BLOCK, bytes)?,
                row(n, Q8_K_BLOCK, Q8_K_BYTES)?,
                Q8_K_ALIGN,
            )
        };
        let (down, hidden, ha) = match self.down {
            40 if self.gate_up == 40 => (
                row(h, NVFP4_BLOCK, NVFP4_BYTES)?,
                row(h, Q8_0_BLOCK, Q8_0_BYTES)?,
                Q8_0_ALIGN,
            ),
            20 if self.gate_up != 40 => (
                row(h, IQ4_NL_BLOCK, IQ4_NL_BYTES)?,
                row(h, Q8_0_BLOCK, Q8_0_BYTES)?,
                Q8_0_ALIGN,
            ),
            42 if self.gate_up != 40 && h <= Q2_CAPACITY => {
                (row(h, Q2_BLOCK, Q2_BLOCK_BYTES)?, Q2_BYTES, Q2_ALIGN)
            }
            _ => return Err(Error::Invalid),
        };
        let blob = gu
            .checked_mul(h)
            .and_then(|x| x.checked_mul(2))
            .and_then(|x| down.checked_mul(n).and_then(|y| x.checked_add(y)))
            .and_then(|x| {
                x.checked_add(if self.gate_up == 40 {
                    4 * size_of::<f32>()
                } else {
                    0
                })
            })
            .ok_or(Error::Invalid)?;
        Ok(Layout {
            activation_bytes: act,
            activation_alignment: aa,
            hidden_bytes: hidden,
            hidden_alignment: ha,
            gate_up_row_bytes: gu,
            down_row_bytes: down,
            blob_bytes: blob,
        })
    }
}
fn row(n: usize, block: usize, bytes: usize) -> Result<usize> {
    if n % block != 0 {
        return Err(Error::Invalid);
    }
    (n / block).checked_mul(bytes).ok_or(Error::Invalid)
}

/// Exclusive per-Expert output and workspace; input and weight bytes are shared.
/// Mutable slices prove that concurrently registered Experts cannot overlap.
pub struct Expert<'a> {
    format: Format,
    layout: Layout,
    blob: &'a [u8],
    input: &'a [f32],
    activation: &'a mut [u8],
    hidden_quantized: &'a mut [u8],
    hidden: &'a mut [f32],
    output: &'a mut [f32],
    tokens: usize,
    routed_tokens: Option<usize>,
}
impl<'a> Expert<'a> {
    pub fn new(
        format: Format,
        blob: &'a [u8],
        input: &'a [f32],
        output: &'a mut [f32],
        activation: &'a mut [u8],
        hidden_quantized: &'a mut [u8],
        hidden: &'a mut [f32],
    ) -> Result<Self> {
        if !available() {
            return Err(Error::Engine);
        }
        let layout = format.layout()?;
        if input.len() % format.input != 0 {
            return Err(Error::Invalid);
        }
        let tokens = input.len() / format.input;
        let fits = |len: usize, stride: usize| tokens.checked_mul(stride).is_some_and(|n| len >= n);
        if tokens == 0
            || blob.len() != layout.blob_bytes
            || !fits(output.len(), format.input)
            || !fits(hidden.len(), format.hidden)
            || !fits(activation.len(), layout.activation_bytes)
            || !fits(hidden_quantized.len(), layout.hidden_bytes)
            || blob.as_ptr() as usize % 2 != 0
            || activation.as_ptr() as usize % layout.activation_alignment != 0
            || hidden_quantized.as_ptr() as usize % layout.hidden_alignment != 0
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            format,
            layout,
            blob,
            input,
            activation,
            hidden_quantized,
            hidden,
            output,
            tokens,
            routed_tokens: None,
        })
    }
    pub fn set_routed_tokens(&mut self, tokens: usize) {
        self.routed_tokens = Some(tokens);
    }
    pub fn tokens(&self) -> usize {
        self.tokens
    }
    pub fn output(&self) -> &[f32] {
        &self.output[..self.tokens * self.format.input]
    }
    pub fn hidden(&self) -> &[f32] {
        &self.hidden[..self.tokens * self.format.hidden]
    }

    fn quantize(&mut self, hidden: bool, first: usize, end: usize) {
        for token in first..end {
            // Safety: new checked all lengths, alignments and vendor capacity.
            // These are disjoint borrowed scratch buffers, retained for the Op.
            unsafe {
                if hidden {
                    let x = self.hidden.as_ptr().add(token * self.format.hidden);
                    let q = self
                        .hidden_quantized
                        .as_mut_ptr()
                        .add(token * self.layout.hidden_bytes)
                        .cast();
                    if self.format.down == 42 {
                        ffi::quantize_q2(x, self.format.hidden as i32, q);
                    } else {
                        ffi::quantize_q8_0(x, q, self.format.hidden as i64);
                    }
                } else {
                    let x = self.input.as_ptr().add(token * self.format.input);
                    let q = self
                        .activation
                        .as_mut_ptr()
                        .add(token * self.layout.activation_bytes)
                        .cast();
                    if self.format.gate_up == 40 {
                        ffi::quantize_q8_0(x, q, self.format.input as i64);
                    } else {
                        ffi::quantize_q8_k(x, q, self.format.input as i64);
                    }
                }
            }
        }
    }
    fn project(&mut self, down: bool, first_token: usize, end_token: usize, r0: i32, r1: i32) {
        // Eight is the production kernel's token width, not a model/batch cap.
        const WIDTH: usize = 8;
        for first in (first_token..end_token).step_by(WIDTH) {
            let count = (end_token - first).min(WIDTH);
            let mut input = [ptr::null::<c_void>(); WIDTH];
            let mut output = [ptr::null_mut::<f32>(); WIDTH];
            // Safety: new checked byte spans; count <= vendor token width.
            // Each output pointer names a distinct token's exclusive row.
            unsafe {
                for t in 0..count {
                    let token = first + t;
                    if down {
                        input[t] = self
                            .hidden_quantized
                            .as_ptr()
                            .add(token * self.layout.hidden_bytes)
                            .cast();
                        output[t] = self.output.as_mut_ptr().add(token * self.format.input);
                    } else {
                        input[t] = self
                            .activation
                            .as_ptr()
                            .add(token * self.layout.activation_bytes)
                            .cast();
                        output[t] = self.hidden.as_mut_ptr().add(token * self.format.hidden);
                    }
                }
                let up = self.layout.gate_up_row_bytes * self.format.hidden;
                let blob = self.blob.as_ptr();
                if self.format.gate_up == 40 {
                    let tail = self.layout.blob_bytes - 4 * size_of::<f32>();
                    let scale =
                        |i: usize| ptr::read_unaligned(blob.add(tail + i * 4).cast::<f32>());
                    if down {
                        ffi::nvfp4_down(
                            blob.add(2 * up),
                            self.layout.down_row_bytes,
                            self.format.hidden as i32,
                            input.as_ptr(),
                            count as i32,
                            output.as_ptr(),
                            r0,
                            r1,
                            scale(2),
                        );
                    } else {
                        ffi::nvfp4_gate(
                            blob,
                            self.layout.gate_up_row_bytes,
                            up,
                            self.format.input as i32,
                            input.as_ptr(),
                            count as i32,
                            output.as_ptr(),
                            r0,
                            r1,
                            scale(0),
                            scale(1),
                        );
                    }
                } else if down {
                    if self.format.down == 42 {
                        ffi::q2_down(
                            false,
                            blob.add(2 * up),
                            self.layout.down_row_bytes,
                            (self.format.hidden / abi::Q2_BLOCK) as i32,
                            input.as_ptr(),
                            count as i32,
                            output.as_ptr(),
                            r0,
                            r1,
                        );
                    } else if self.routed_tokens == Some(1) {
                        for t in 0..count {
                            for r in r0..r1 {
                                ffi::iq_down_one(
                                    self.format.hidden as i32,
                                    output[t].add(r as usize),
                                    0,
                                    blob.add(2 * up + r as usize * self.layout.down_row_bytes)
                                        .cast(),
                                    0,
                                    input[t],
                                    0,
                                    1,
                                );
                            }
                        }
                    } else {
                        ffi::iq_down(
                            0,
                            blob.add(2 * up),
                            self.layout.down_row_bytes,
                            self.format.hidden as i32,
                            input.as_ptr(),
                            count as i32,
                            output.as_ptr(),
                            r0,
                            r1,
                        );
                    }
                } else if count == 1 && self.format.gate_up != 23 {
                    ffi::iq_gate_one(
                        self.format.gate_up as i32,
                        blob,
                        self.layout.gate_up_row_bytes,
                        up,
                        self.format.input as i32,
                        input[0],
                        output[0],
                        r0,
                        r1,
                    );
                } else {
                    ffi::iq_gate(
                        0,
                        self.format.gate_up as i32,
                        blob,
                        self.layout.gate_up_row_bytes,
                        up,
                        self.format.input as i32,
                        input.as_ptr(),
                        count as i32,
                        output.as_ptr(),
                        r0,
                        r1,
                    );
                }
            }
        }
    }
}

/// A worker owns its registered table exclusively through the last completion.
pub struct ProductionKernels<'a, 'buffers> {
    experts: &'a mut [Expert<'buffers>],
}
impl<'a, 'buffers> ProductionKernels<'a, 'buffers> {
    pub fn new(experts: &'a mut [Expert<'buffers>]) -> Self {
        Self { experts }
    }
}
impl CpuKernels for ProductionKernels<'_, '_> {
    fn run(&mut self, kernel: u64, args: u64, rows: Rows) -> core::task::Poll<Result<()>> {
        let job = self
            .experts
            .get_mut(usize::try_from(args).map_err(|_| Error::Invalid)?)
            .ok_or(Error::Invalid)?;
        let first = rows.first as usize;
        let end = first
            .checked_add(rows.count as usize)
            .ok_or(Error::Invalid)?;
        let limit = match kernel {
            x if x == Kernel::GateUp as u64 => job.format.hidden,
            x if x == Kernel::Down as u64 => job.format.input,
            x if x == Kernel::Expert as u64
                || x == Kernel::QuantizeInput as u64
                || x == Kernel::QuantizeHidden as u64 =>
            {
                job.tokens
            }
            _ => return core::task::Poll::Ready(Err(Error::Invalid)),
        };
        if end > limit {
            return core::task::Poll::Ready(Err(Error::Invalid));
        }
        match kernel {
            x if x == Kernel::QuantizeInput as u64 => job.quantize(false, first, end),
            x if x == Kernel::GateUp as u64 => {
                job.project(false, 0, job.tokens, first as i32, end as i32)
            }
            x if x == Kernel::QuantizeHidden as u64 => job.quantize(true, first, end),
            x if x == Kernel::Down as u64 => {
                job.project(true, 0, job.tokens, first as i32, end as i32)
            }
            _ => {
                job.quantize(false, first, end);
                job.project(false, first, end, 0, job.format.hidden as i32);
                job.quantize(true, first, end);
                job.project(true, first, end, 0, job.format.input as i32);
            }
        }
        core::task::Poll::Ready(Ok(()))
    }
}

/// The production objects require AVX2, FMA, F16C and BMI2 with enabled YMM state.
pub fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use core::arch::x86_64::{__cpuid_count, _xgetbv};
        if __cpuid_count(0, 0).eax < 7 {
            return false;
        }
        let ecx = __cpuid_count(1, 0).ecx;
        let required = (1 << 12) | (1 << 26) | (1 << 27) | (1 << 28) | (1 << 29);
        let ebx = __cpuid_count(7, 0).ebx;
        return ecx & required == required
            && ebx & ((1 << 5) | (1 << 8)) == ((1 << 5) | (1 << 8))
            && _xgetbv(0) & 6 == 6;
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

// Platform policy only. The explicit AVX2 variants need no TLS, environment or
// constructors. These names satisfy the unchanged singleton/prefetch entries.
#[export_name = "_ZN6strata7kernels3cpu20iq256_gather_settingEv"]
extern "C" fn gather_setting() -> i32 {
    0
}
#[export_name = "_ZN6strata7kernels3cpu20cpu_gather_fast_hereEv"]
extern "C" fn gather_fast() -> bool {
    false
}
#[no_mangle]
extern "C" fn mos_cpu_getenv(_: *const core::ffi::c_char) -> *const core::ffi::c_char {
    ptr::null()
}

#[cfg(test)]
mod tests {
    use super::{abi::*, *};

    fn iq2_iq4(input: usize, hidden: usize) -> Format {
        Format {
            input,
            hidden,
            gate_up: 16,
            down: 20,
        }
    }

    #[test]
    fn the_layout_of_an_iq2_gate_up_and_iq4_down_pair_sizes_each_row_and_the_blob() {
        let n = Q8_K_BLOCK * IQ4_NL_BLOCK;
        let h = Q8_K_BLOCK * IQ4_NL_BLOCK;
        let layout = iq2_iq4(n, h).layout().unwrap();
        let gate_up = n / Q8_K_BLOCK * IQ2_XXS_BYTES;
        let down = h / IQ4_NL_BLOCK * IQ4_NL_BYTES;
        assert_eq!(layout.gate_up_row_bytes, gate_up);
        assert_eq!(layout.down_row_bytes, down);
        assert_eq!(layout.activation_bytes, n / Q8_K_BLOCK * Q8_K_BYTES);
        assert_eq!(layout.activation_alignment, Q8_K_ALIGN);
        assert_eq!(layout.hidden_bytes, h / Q8_0_BLOCK * Q8_0_BYTES);
        assert_eq!(layout.hidden_alignment, Q8_0_ALIGN);
        assert_eq!(layout.blob_bytes, gate_up * h * 2 + down * n);
    }

    #[test]
    fn a_dimension_that_is_zero_or_not_a_whole_number_of_blocks_is_invalid() {
        let n = Q8_K_BLOCK * IQ4_NL_BLOCK;
        assert!(matches!(iq2_iq4(0, n).layout(), Err(Error::Invalid)));
        assert!(matches!(iq2_iq4(n, 0).layout(), Err(Error::Invalid)));
        assert!(matches!(iq2_iq4(n + 1, n).layout(), Err(Error::Invalid)));
        assert!(matches!(iq2_iq4(n, n + 1).layout(), Err(Error::Invalid)));
        assert!(matches!(
            iq2_iq4(i32::MAX as usize + 1, n).layout(),
            Err(Error::Invalid)
        ));
    }

    #[test]
    fn an_unknown_gate_up_format_or_an_unpaired_down_format_is_invalid() {
        let n = Q8_K_BLOCK * IQ4_NL_BLOCK;
        let unknown = Format {
            gate_up: 99,
            ..iq2_iq4(n, n)
        };
        assert!(matches!(unknown.layout(), Err(Error::Invalid)));
        let down = Format {
            down: 99,
            ..iq2_iq4(n, n)
        };
        assert!(matches!(down.layout(), Err(Error::Invalid)));
        // The NVFP4 gate/up entry only pairs with an NVFP4 down projection,
        // and the other gate/up entries never accept it.
        let mixed = Format {
            down: 40,
            ..iq2_iq4(n, n)
        };
        assert!(matches!(mixed.layout(), Err(Error::Invalid)));
        let mixed = Format {
            gate_up: 40,
            ..iq2_iq4(n, n)
        };
        assert!(matches!(mixed.layout(), Err(Error::Invalid)));
    }

    #[test]
    fn every_supported_gate_up_format_has_a_row_of_its_own_block_size() {
        let n = Q8_K_BLOCK * IQ4_NL_BLOCK;
        for (code, bytes) in [
            (16, IQ2_XXS_BYTES),
            (17, IQ2_XS_BYTES),
            (18, IQ3_XXS_BYTES),
            (21, IQ3_S_BYTES),
            (22, IQ2_S_BYTES),
            (23, IQ4_XS_BYTES),
        ] {
            let format = Format {
                gate_up: code,
                ..iq2_iq4(n, n)
            };
            assert_eq!(
                format.layout().unwrap().gate_up_row_bytes,
                n / Q8_K_BLOCK * bytes
            );
        }
    }

    #[test]
    fn a_q2_down_projection_uses_its_own_block_and_fixed_hidden_scratch_within_capacity() {
        let n = Q8_K_BLOCK * Q2_BLOCK;
        let format = |hidden| Format {
            hidden,
            down: 42,
            ..iq2_iq4(n, n)
        };
        let h = Q2_BLOCK * Q8_K_BLOCK;
        if h <= Q2_CAPACITY {
            let layout = format(h).layout().unwrap();
            assert_eq!(layout.down_row_bytes, h / Q2_BLOCK * Q2_BLOCK_BYTES);
            assert_eq!(layout.hidden_bytes, Q2_BYTES);
            assert_eq!(layout.hidden_alignment, Q2_ALIGN);
        }
        let over = (Q2_CAPACITY / Q2_BLOCK + 1) * Q2_BLOCK;
        assert!(matches!(format(over).layout(), Err(Error::Invalid)));
    }
}
