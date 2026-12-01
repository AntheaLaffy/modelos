// SPDX-License-Identifier: MIT
//! The hybrid model's CuTe norm and SiLU argument layouts. The dense model
//! launches the same kernels through the Image's `modelos.recipe`.
use crate::qwen3::native::{Error, Result};

pub const RMS_NORM: u32 = 0;
pub const ADD_RMS_NORM: u32 = 1;

/// Each range identifies one argument to the SAME cubin loader. Padding starts
/// zero; ranges preserve .nv.info's by-value argument boundaries.
#[repr(C)]
pub struct HelperLaunch {
    pub data: [u8; 104],
    pub ranges: [[u32; 2]; 5],
    pub count: u32,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_shared: u32,
}
impl HelperLaunch {
    fn word(&mut self, at: usize, value: u32) {
        self.data[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    fn wide(&mut self, at: usize, value: u64) {
        self.data[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }
}
fn pointer(address: u64, alignment: u64) -> Result<()> {
    if address == 0 || address >= 1 << 57 || address & (alignment - 1) != 0 {
        return Err(Error::Invalid);
    }
    Ok(())
}
/// The shared 52-byte CuTe argument ABI. Launch tiling/shared storage belongs
/// to the selected original specialization, not this tensor serializer.
pub(crate) fn cute_norm_arguments(
    kind: u32,
    rows: u32,
    epsilon_bits: u32,
    bindings: [u64; 3],
) -> Result<HelperLaunch> {
    let fused = match kind {
        RMS_NORM => false,
        ADD_RMS_NORM => true,
        _ => return Err(Error::Unsupported),
    };
    let eps = f32::from_bits(epsilon_bits);
    if rows == 0 || !eps.is_finite() || eps <= 0.0 {
        return Err(Error::Invalid);
    }
    for (i, &address) in bindings.iter().enumerate() {
        let writable = i == 0 || (fused && i == 1) || (!fused && i == 2);
        let alignment = if writable { 128 } else { 16 };
        pointer(address, alignment)?;
    }
    let [a, b, c] = bindings;
    let mut l = HelperLaunch {
        data: [0; 104],
        ranges: [[0; 2]; 5],
        count: 5,
        grid: [rows, 1, 1],
        block: [128, 1, 1],
        dynamic_shared: 0,
    };
    l.wide(0, a);
    l.wide(8, rows as u64);
    if fused {
        l.ranges = [[0, 16], [16, 16], [32, 8], [40, 8], [48, 4]];
        l.wide(16, b);
        l.wide(24, rows as u64);
        l.wide(32, c);
    } else {
        l.ranges = [[0, 16], [16, 8], [24, 16], [40, 8], [48, 4]];
        l.wide(16, b);
        l.wide(24, c);
        l.wide(32, rows as u64);
    }
    l.wide(40, rows as u64);
    l.word(48, epsilon_bits);
    Ok(l)
}
/// Original BF16 ActivationParams, SiLU/mul, no routing/clamp/reuse flags.
pub(crate) fn silu_arguments(
    rows: u32,
    columns: u32,
    input: u64,
    output: u64,
) -> Result<HelperLaunch> {
    if rows == 0 || columns == 0 || columns % 16 != 0 {
        return Err(Error::Bounds);
    }
    let vectors = rows as u64 * (columns as u64 / 16);
    if vectors.checked_mul(2).is_none_or(|n| n > u32::MAX as u64) {
        return Err(Error::Bounds);
    }
    pointer(input, 32)?;
    pointer(output, 32)?;
    let mut l = HelperLaunch {
        data: [0; 104],
        ranges: [[0; 2]; 5],
        count: 1,
        grid: [vectors.div_ceil(256) as u32, 1, 1],
        block: [256, 1, 1],
        dynamic_shared: 0,
    };
    l.ranges[0] = [0, 64];
    l.wide(0, input);
    l.wide(8, output);
    l.word(16, columns);
    l.word(20, rows);
    l.word(32, 1);
    Ok(l)
}
