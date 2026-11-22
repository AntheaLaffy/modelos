// SPDX-License-Identifier: MIT
//! Qwen BF16 Triton grouped decode attention, PAGE_SIZE=1, 16 Q/8 KV
//! heads, head128, MAX_KV_SPLITS=8, no sink/score modifier/forced splits.
//! Both stages index the batch from CTAID.X, not a captured batch constant.
use crate::qwen3::native::{Error, Result};
/// Partition capacity the decode and metadata kernels were compiled with
/// (MAX_KV_SPLITS); an Image's split policy may ask for at most this many.
pub const MAX_KV_SPLITS: u32 = 8;
pub(crate) fn scale(dim: u32) -> f32 {
    let x = dim as f64;
    let mut root = x;
    for _ in 0..32 {
        root = (root + x / root) * 0.5;
    }
    (1.0 / root) as f32
}
#[repr(C)]
pub struct DecodeAttention {
    pub rows: u32,
    pub reserved: u32,
    pub query_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub qkv: u64,
    pub k: u64,
    pub v: u64,
    pub indptr: u64,
    pub indices: u64,
    pub mid: u64,
    pub lse: u64,
    pub splits: u64,
    pub uneven: u64,
    pub output: u64,
}
#[repr(C)]
pub struct AttentionLaunch {
    pub data: [u8; 168],
    pub ranges: [[u32; 2]; 29],
    pub count: u32,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_shared: u32,
}
impl AttentionLaunch {
    pub fn argument(&self, index: usize) -> Result<&[u8]> {
        if index >= self.count as usize {
            return Err(Error::Arguments);
        }
        let [at, len] = *self.ranges.get(index).ok_or(Error::Arguments)?;
        self.data
            .get(at as usize..at.checked_add(len).ok_or(Error::Bounds)? as usize)
            .ok_or(Error::Bounds)
    }
    fn word(&mut self, at: usize, v: u32) {
        self.data[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn wide(&mut self, at: usize, v: u64) {
        self.data[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }
}
impl DecodeAttention {
    /// Caller owns complete extents, indptr/indices and initialized KV. Every
    /// row has positive sequence length and 1<=splits[row]<=8, as generated
    /// by the same engine metadata kernel. Stage2 follows stage1's GPU fence.
    pub fn build(&self, stage: u32) -> Result<AttentionLaunch> {
        self.build_with_maximum(stage, MAX_KV_SPLITS)
    }
    /// The owner guarantees splits[row]<=maximum from the same metadata
    /// policy. Eight is the compiled storage capacity, not a requirement to
    /// launch empty CTAs. Keep all partial/reduction strides unchanged.
    pub fn build_with_maximum(&self, stage: u32, maximum: u32) -> Result<AttentionLaunch> {
        let q = self
            .query_heads
            .checked_mul(self.head_dim)
            .ok_or(Error::Bounds)?;
        let kv = self
            .kv_heads
            .checked_mul(self.head_dim)
            .ok_or(Error::Bounds)?;
        let packed = q
            .checked_add(kv.checked_mul(2).ok_or(Error::Bounds)?)
            .ok_or(Error::Bounds)?;
        if self.head_dim == 0 || self.kv_heads == 0 || self.query_heads % self.kv_heads != 0 {
            return Err(Error::Invalid);
        }
        if maximum == 0 || maximum > MAX_KV_SPLITS {
            return Err(Error::Invalid);
        }
        if stage != 1 && stage != 2 {
            return Err(Error::Unsupported);
        }
        if self.rows == 0 || self.rows > i32::MAX as u32 || self.reserved != 0 {
            return Err(Error::Invalid);
        }
        let bindings = [
            self.qkv,
            self.k,
            self.v,
            self.indptr,
            self.indices,
            self.mid,
            self.lse,
            self.splits,
            self.uneven,
            self.output,
        ];
        let alignments = [16, 16, 16, 4, 8, 16, 4, 4, 4, 16];
        for (i, (&p, &a)) in bindings.iter().zip(alignments.iter()).enumerate() {
            let needed = if stage == 1 {
                i != 9
            } else {
                matches!(i, 3 | 5 | 6 | 7 | 9)
            };
            if needed && (p == 0 || p >= 1 << 57 || p & (a - 1) != 0) {
                return Err(Error::Invalid);
            }
        }
        let mut l = AttentionLaunch {
            data: [0; 168],
            ranges: [[0; 2]; 29],
            count: 0,
            grid: [
                self.rows,
                if stage == 1 {
                    self.kv_heads
                } else {
                    self.query_heads
                },
                if stage == 1 { maximum } else { 1 },
            ],
            block: [128, 1, 1],
            dynamic_shared: if stage == 1 { 21504 } else { 0 },
        };
        if stage == 1 {
            l.count = 29;
            for (i, at) in [0, 8, 16].into_iter().enumerate() {
                l.ranges[i] = [at, 8];
            }
            l.ranges[3] = [24, 4];
            for i in 4..=8 {
                l.ranges[i] = [32 + (i as u32 - 4) * 8, 8];
            }
            for i in 9..=25 {
                l.ranges[i] = [72 + (i as u32 - 9) * 4, 4];
            }
            for i in 26..=28 {
                l.ranges[i] = [144 + (i as u32 - 26) * 8, 8];
            }
            for (at, p) in [
                (0, self.qkv),
                (8, self.k),
                (16, self.v),
                (32, self.indptr),
                (40, self.indices),
                (48, self.mid),
                (56, self.lse),
                (64, self.splits),
                (144, self.uneven),
            ] {
                l.wide(at, p);
            }
            l.word(24, scale(self.head_dim).to_bits()); // float32(1/sqrt(128)), model attention scale
                                                        // Strides in elements, not bytes. Page strides are unused at
                                                        // PAGE_SIZE1 but initialized as in the source's contiguous views.
            for (i, v) in [
                packed,
                self.head_dim,
                kv,
                self.head_dim,
                kv,
                self.head_dim,
                kv,
                kv,
                kv,
                kv,
                self.query_heads * MAX_KV_SPLITS * self.head_dim,
                MAX_KV_SPLITS * self.head_dim,
                self.head_dim,
            ]
            .into_iter()
            .enumerate()
            {
                l.word(72 + 4 * i, v);
            }
            // Disabled score modifier/forced-split arguments stay zero.
        } else {
            l.count = 13;
            l.ranges[..13].copy_from_slice(&[
                [0, 8],
                [8, 8],
                [16, 8],
                [24, 4],
                [32, 8],
                [40, 8],
                [48, 4],
                [52, 4],
                [56, 4],
                [60, 4],
                [64, 4],
                [72, 8],
                [80, 8],
            ]);
            for (at, p) in [
                (0, self.mid),
                (8, self.lse),
                (16, self.output),
                (32, self.indptr),
                (40, self.splits),
            ] {
                l.wide(at, p);
            }
            l.word(24, 1.0f32.to_bits()); // v_scale
            for (i, v) in [
                self.query_heads * MAX_KV_SPLITS * self.head_dim,
                MAX_KV_SPLITS * self.head_dim,
                self.head_dim,
                q,
                self.head_dim,
            ]
            .into_iter()
            .enumerate()
            {
                l.word(48 + 4 * i, v);
            }
        }
        Ok(l)
    }
}

/// The engine metadata program is compiled once with MAX_NUM_SEQ at least
/// rows (a power of two). That capacity is a program property, not captured
/// shape dispatch. `num_group=1` is the build-side constexpr specialization.
#[repr(C)]
pub struct Metadata {
    pub rows: u32,
    pub max_sequences: u32,
    pub device_cores: u32,
    pub reserved: u32,
    pub splits: u64,
    pub lengths: u64,
    pub uneven: u64,
    pub query_heads: u32,
    pub kv_heads: u32,
}
pub const METADATA_RANGES: [[u32; 2]; 10] = [
    [0, 8],
    [8, 8],
    [16, 4],
    [20, 4],
    [24, 4],
    [28, 4],
    [32, 4],
    [40, 8],
    [48, 8],
    [56, 8],
];
impl Metadata {
    pub fn parameters(&self) -> Result<[u8; 64]> {
        self.parameters_with_maximum(MAX_KV_SPLITS)
    }
    /// The maximum is model numerical configuration, bounded by this
    /// admitted kernel's eight-partition capacity. It is not a captured shape.
    pub fn parameters_with_maximum(&self, maximum: u32) -> Result<[u8; 64]> {
        if maximum == 0 || maximum > MAX_KV_SPLITS {
            return Err(Error::Invalid);
        }
        if self.rows == 0
            || self.rows > self.max_sequences
            || !self.max_sequences.is_power_of_two()
            || self.max_sequences > i32::MAX as u32
            || self.device_cores == 0
            || self.device_cores > i32::MAX as u32
            || self.reserved != 0
        {
            return Err(Error::Invalid);
        }
        for p in [self.splits, self.lengths, self.uneven] {
            if p == 0 || p >= 1 << 57 || p & 3 != 0 {
                return Err(Error::Invalid);
            }
        }
        let mut p = [0; 64];
        for (at, v) in [(0, self.splits), (8, self.lengths), (40, self.uneven)] {
            p[at..at + 8].copy_from_slice(&v.to_le_bytes());
        }
        for (at, v) in [
            (16, self.rows),
            (20, self.query_heads),
            (24, self.kv_heads),
            (28, maximum),
            (32, self.device_cores),
        ] {
            p[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        // Trailing compiler global/profile scratch pointers are unused/NULL.
        Ok(p)
    }
}
