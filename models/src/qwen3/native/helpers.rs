// SPDX-License-Identifier: MIT
//! Upstream SGLang BF16 Qwen helper launches. No captured parameter images.
//! Each argument layout is the vendored upstream struct or signature under
//! kernels/capture/recording/upstream/sglang/kernels/jit/csrc/elementwise/, unchanged.
use crate::qwen3::native::{Error, Result};

pub const RMS_NORM: u32 = 0;
pub const ADD_RMS_NORM: u32 = 1;
pub const QK_NORM: u32 = 2;
pub const ROPE: u32 = 3;
pub const KV_STORE: u32 = 4;
pub const SILU_MUL: u32 = 5;
/// `Helper.reserved` selects the norm argument layout. 0 is the FlashInfer
/// CuTe norm kernels a retained Image carries; 1 is the vendored upstream
/// SGLang rmsnorm/fused_add_rmsnorm sources.
pub const NORM_ABI_FLASHINFER: u32 = 0;
pub const NORM_ABI_UPSTREAM: u32 = 1;

/// Binding order:
/// RMS: input, weight, output; ADD_RMS: hidden, residual, weight;
/// QK: packed QKV, Q weight, K weight; ROPE: QKV, cos/sin, positions(i64);
/// KV: QKV, K cache, V cache, slots(i64); SiLU: gate/up, output.
/// KV bound is the owner's cache-slot count, including reserved sink slot0.
/// Rows is the actual token extent, including flattened prefill tokens.
#[repr(C)]
pub struct Helper {
    pub kind: u32,
    pub rows: u32,
    pub bindings: [u64; 5],
    pub kv_slots: u64,
    pub epsilon_bits: u32,
    pub reserved: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub query_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
}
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
    pub fn argument(&self, index: usize) -> Result<&[u8]> {
        if index >= self.count as usize {
            return Err(Error::Arguments);
        }
        let [start, size] = *self.ranges.get(index).ok_or(Error::Arguments)?;
        self.data
            .get(start as usize..start.checked_add(size).ok_or(Error::Bounds)? as usize)
            .ok_or(Error::Bounds)
    }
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
pub fn cute_norm_arguments(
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
pub fn silu_arguments(rows: u32, columns: u32, input: u64, output: u64) -> Result<HelperLaunch> {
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
impl Helper {
    /// Retained Images carry FlashInfer's CuTe norm kernels; a source-compiled
    /// Image carries the vendored upstream SGLang ones.
    pub fn upstream_norm(&self) -> bool {
        self.reserved == NORM_ABI_UPSTREAM
    }
    pub fn build(&self) -> Result<HelperLaunch> {
        let r = self.rows;
        let query = self
            .query_heads
            .checked_mul(self.head_dim)
            .ok_or(Error::Bounds)?;
        let kv = self
            .kv_heads
            .checked_mul(self.head_dim)
            .ok_or(Error::Bounds)?;
        let qkv = query
            .checked_add(kv.checked_mul(2).ok_or(Error::Bounds)?)
            .ok_or(Error::Bounds)?;
        // QK/RoPE source uses u32 num_heads*num_tokens, activation uses
        // u32 row*192 vector indexing; constrain arithmetic, not batch buckets.
        if r == 0
            || self.head_dim == 0
            || self.kv_heads == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || r as u64 * qkv as u64 * 2 > i32::MAX as u64
            || self.reserved > NORM_ABI_UPSTREAM
        {
            return Err(Error::Invalid);
        }
        if self.kind > SILU_MUL {
            return Err(Error::Unsupported);
        }
        let n = if self.kind == KV_STORE {
            4
        } else if self.kind == SILU_MUL {
            2
        } else {
            3
        };
        for (i, &p) in self.bindings[..n].iter().enumerate() {
            let alignment = match (self.kind, i) {
                (RMS_NORM, 0 | 2) | (ADD_RMS_NORM, 0 | 1) => 128,
                (ROPE, 2) | (KV_STORE, 3) => 8,
                // Blackwell activation uses 32-byte vector loads/stores.
                (SILU_MUL, _) => 32,
                _ => 16,
            };
            pointer(p, alignment)?;
        }
        if self.kind <= QK_NORM {
            let eps = f32::from_bits(self.epsilon_bits);
            if !eps.is_finite() || eps <= 0.0 {
                return Err(Error::Invalid);
            }
        }
        // sglang::RMSNormKernel kDim support and the fused add's 16-value
        // vector width both stop at 8192 for a 256-multiple hidden size.
        if self.kind <= ADD_RMS_NORM
            && self.upstream_norm()
            && (self.hidden_size % 256 != 0 || self.hidden_size > 8192)
        {
            return Err(Error::Unsupported);
        }
        let [a, b, c, d, _] = self.bindings;
        let mut l = HelperLaunch {
            data: [0; 104],
            ranges: [[0; 2]; 5],
            count: 1,
            grid: [r, 1, 1],
            block: [128, 1, 1],
            dynamic_shared: 0,
        };
        match self.kind {
            // upstream RMSNormParams{input,weight,output,input_stride,
            // output_stride,num_tokens,eps}; both strides are in elements.
            RMS_NORM if self.upstream_norm() => {
                let h = self.hidden_size as u64;
                l.ranges[0] = [0, 48];
                l.block = [self.hidden_size / 8, 1, 1];
                l.wide(0, a);
                l.wide(8, b);
                l.wide(16, c);
                l.wide(24, h);
                l.wide(32, h);
                l.word(40, r);
                l.word(44, self.epsilon_bits);
            }
            // upstream fused_add_rmsnorm_reg_kernel(input,residual,weight,
            // vec_hidden_size,eps): three pointers, then two scalars.
            ADD_RMS_NORM if self.upstream_norm() => {
                l.count = 5;
                l.ranges = [[0, 8], [8, 8], [16, 8], [24, 4], [28, 4]];
                let vectors = self.hidden_size / 16;
                l.block = [(vectors + 31) / 32 * 32, 1, 1];
                l.wide(0, a);
                l.wide(8, b);
                l.wide(16, c);
                l.word(24, vectors);
                l.word(28, self.epsilon_bits);
            }
            RMS_NORM | ADD_RMS_NORM => {
                let args = cute_norm_arguments(self.kind, r, self.epsilon_bits, [a, b, c])?;
                l.data = args.data;
                l.ranges = args.ranges;
                l.count = args.count;
                l.dynamic_shared =
                    self.hidden_size * (if self.kind == RMS_NORM { 8 } else { 16 }) + 16;
            }
            QK_NORM => {
                l.ranges[0] = [0, 72];
                l.grid[0] = (self.query_heads + self.kv_heads) * r * self.head_dim / 1024;
                // k is pre-offset by -Q_heads*head_dim in engine source.
                l.wide(0, a);
                l.wide(8, a);
                l.wide(16, qkv as u64);
                l.wide(24, qkv as u64);
                l.word(32, self.query_heads);
                l.word(36, self.kv_heads);
                l.word(40, self.epsilon_bits);
                l.wide(48, b);
                l.wide(56, c);
                l.word(64, r);
            }
            ROPE => {
                l.ranges[0] = [0, 72];
                l.grid[0] = (self.query_heads + self.kv_heads) * r * self.head_dim / 1024;
                l.wide(0, a);
                l.wide(8, a);
                l.wide(16, b);
                l.wide(24, c);
                l.wide(32, qkv as u64 * 2);
                l.wide(40, qkv as u64 * 2);
                l.wide(48, self.head_dim as u64 * 2);
                l.word(56, self.query_heads);
                l.word(60, self.kv_heads);
                l.word(64, r);
            }
            KV_STORE => {
                if self.kv_slots < 2 || self.kv_slots > i64::MAX as u64 {
                    return Err(Error::Invalid);
                }
                // Adding packed Q/K offsets must retain a valid global VA.
                let v = a
                    .checked_add((query + kv) as u64 * 2)
                    .ok_or(Error::Bounds)?;
                if v >= 1 << 57 {
                    return Err(Error::Bounds);
                }
                l.ranges[0] = [0, 104];
                l.block = [32, 4, 1];
                l.wide(0, a + query as u64 * 2);
                l.wide(8, v);
                l.wide(16, b);
                l.wide(24, c);
                l.wide(32, d);
                l.wide(40, qkv as u64 * 2);
                l.wide(48, qkv as u64 * 2);
                l.wide(56, kv as u64 * 2);
                l.wide(64, kv as u64 * 2);
                l.wide(72, 1);
                l.word(80, r);
                l.wide(88, self.kv_slots);
                // reserved_skip_index=0; kernel asserts 0<=slot<kv_slots.
            }
            SILU_MUL => {
                l = silu_arguments(r, self.intermediate_size, a, b)?;
            }
            _ => return Err(Error::Unsupported),
        }
        Ok(l)
    }
}
