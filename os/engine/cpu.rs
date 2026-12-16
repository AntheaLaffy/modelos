// SPDX-License-Identifier: MIT
//! Borrowed Expert storage and the unchanged production CPU kernels.
//!
//! Layers share quantized inputs; workers retain private intermediate scratch
//! and output rows through completion, preserving the original CPU kernels.
pub mod dispatch;
mod ffi;
mod support;
#[allow(dead_code)]
mod abi {
    include!(concat!(env!("OUT_DIR"), "/cpu_abi.rs"));
}
use crate::{Error, Result};
use core::{ffi::c_void, ptr, sync::atomic::{AtomicU32, Ordering}};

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
    pub fn activation(self) -> Result<(usize, usize)> {
        use abi::*;
        if self.gate_up == 40 { Ok((row(self.input, Q8_0_BLOCK, Q8_0_BYTES)?, Q8_0_ALIGN)) }
        else { Ok((row(self.input, Q8_K_BLOCK, Q8_K_BYTES)?, Q8_K_ALIGN)) }
    }
    pub fn layout(self) -> Result<Layout> {
        use abi::*;
        let n = self.input;
        let h = self.hidden;
        if n == 0 || h == 0 || n > i32::MAX as usize || h > i32::MAX as usize {
            return Err(Error::Invalid);
        }
        let (act, aa) = self.activation()?;
        let gu = if self.gate_up == 40 && self.down == 40 {
            // This vendor entry has a fixed stack cache for 64 NVFP4 blocks.
            if !unsafe { ffi::nvfp4_fits(n as i32) && ffi::nvfp4_fits(h as i32) } {
                return Err(Error::Invalid);
            }
            row(n, NVFP4_BLOCK, NVFP4_BYTES)?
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
            row(n, Q8_K_BLOCK, bytes)?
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
            12 if self.gate_up != 40 => {
                (row(h, Q8_K_BLOCK, Q4_K_BYTES)?, row(h, Q8_K_BLOCK, Q8_K_BYTES)?, Q8_K_ALIGN)
            }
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

/// Execute one routed Expert over shared weights and exclusive output/scratch.
/// # Safety
/// CPU capability, format/layout, lengths, alignments and vendor capacities
/// were admitted at startup. Each row names valid retained input/output storage;
/// output and scratch are exclusive and disjoint from input and weights.
/// Ready words start at zero after preceding readers drain. The first reader
/// quantizes each input row; all Experts retain its bytes through completion.
/// `singleton` describes the complete group, including across scratch batches.
pub unsafe fn expert(
    format: Format,
    layout: Layout,
    blob: &[u8],
    input_rows: *const f32,
    activation: *mut u8,
    ready: &[AtomicU32],
    output_rows: *mut f32,
    rows: &[(usize, usize)],
    singleton: bool,
    hidden_quantized: &mut [u8],
    hidden: &mut [f32],
) {
    // Eight is the production kernel's token width, not a model/batch cap.
    const WIDTH: usize = 8;
    for down in [false, true] {
        if down {
            for token in 0..rows.len() {
                let x = hidden.as_ptr().add(token * format.hidden);
                let q = hidden_quantized.as_mut_ptr().add(token * layout.hidden_bytes).cast();
                if format.down == 42 { ffi::quantize_q2(x, format.hidden as i32, q); }
                else if format.down == 12 { ffi::quantize_q8_k(x, q, format.hidden as i64); }
                else { ffi::quantize_q8_0(x, q, format.hidden as i64); }
            }
        } else {
            for &(source, _) in rows {
                let word = ready.get_unchecked(source);
                if word.load(Ordering::Acquire) == 2 { continue; }
                if word.compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire).is_ok() {
                    let (x, q) = (input_rows.add(source * format.input), activation.add(source * layout.activation_bytes).cast());
                    if format.gate_up == 40 { ffi::quantize_q8_0(x, q, format.input as i64); }
                    else { ffi::quantize_q8_k(x, q, format.input as i64); }
                    word.store(2, Ordering::Release);
                }
                while word.load(Ordering::Acquire) != 2 { crate::platform::wait::mos_role_wait_word(word.as_ptr(), 2, 4096); }
            }
        }
        let (r0, r1) = (0, if down { format.input } else { format.hidden } as i32);
        for first in (0..rows.len()).step_by(WIDTH) {
            let count = (rows.len() - first).min(WIDTH);
            let mut input = [ptr::null::<c_void>(); WIDTH];
            let mut output = [ptr::null_mut::<f32>(); WIDTH];
            for t in 0..count {
                let token = first + t;
                input[t] = if down { hidden_quantized.as_ptr().add(token * layout.hidden_bytes) }
                    else { activation.add(rows[token].0 * layout.activation_bytes) }.cast();
                output[t] = if down {
                    output_rows.add(rows[token].1 * format.input)
                } else {
                    hidden.as_mut_ptr().add(token * format.hidden)
                };
            }
            let up = layout.gate_up_row_bytes * format.hidden;
            let blob = blob.as_ptr();
            if format.gate_up == 40 {
                let tail = layout.blob_bytes - 4 * size_of::<f32>();
                let scale =
                    |i: usize| ptr::read_unaligned(blob.add(tail + i * 4).cast::<f32>());
                if down {
                    ffi::nvfp4_down(
                        blob.add(2 * up),
                        layout.down_row_bytes,
                        format.hidden as i32,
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
                        layout.gate_up_row_bytes,
                        up,
                        format.input as i32,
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
                if format.down == 42 {
                    ffi::q2_down(
                        false,
                        blob.add(2 * up),
                        layout.down_row_bytes,
                        (format.hidden / abi::Q2_BLOCK) as i32,
                        input.as_ptr(),
                        count as i32,
                        output.as_ptr(),
                        r0,
                        r1,
                    );
                } else if singleton || format.down == 12 {
                    let one = if format.down == 12 { ffi::q4_k_down_one } else { ffi::iq_down_one };
                    for t in 0..count {
                        for r in r0..r1 {
                            one(
                                format.hidden as i32,
                                output[t].add(r as usize),
                                0,
                                blob.add(2 * up + r as usize * layout.down_row_bytes)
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
                        layout.down_row_bytes,
                        format.hidden as i32,
                        input.as_ptr(),
                        count as i32,
                        output.as_ptr(),
                        r0,
                        r1,
                    );
                }
            } else if count == 1 && format.gate_up != 23 {
                ffi::iq_gate_one(
                    format.gate_up as i32,
                    blob,
                    layout.gate_up_row_bytes,
                    up,
                    format.input as i32,
                    input[0],
                    output[0],
                    r0,
                    r1,
                );
            } else {
                ffi::iq_gate(
                    0,
                    format.gate_up as i32,
                    blob,
                    layout.gate_up_row_bytes,
                    up,
                    format.input as i32,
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
