// SPDX-License-Identifier: MIT
//! CPU lowering for unchanged vLLM FA2 Qwen3-8B entries, never device code.
//! Contract: paged_kernels-project/flash-attention@9cd61de3 flash.h, flash_api.cpp,
//! and flash_fwd_launch_template.h; verified against the original r7 calls.
use crate::models::qwen3::native::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Decode { sequences: u32 },
    Prefill { tokens: u32 },
    /// Current query rows after a fenced prefix in the same paged KV.
    /// Actual context lengths come from used_key_lengths, bounded by8192.
    ChunkedPrefill { tokens: u32 },
    /// Sixteen independent, equal-length fresh queries in one varlen batch.
    PackedPrefill { tokens_per_sequence: u32 },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageLayout {
    /// Contiguous [tokens, 8 KV heads, 4 groups, 128 channels].
    HeadMajor,
    /// Contiguous [sequences, 4 groups, 8 KV heads, 128 channels].
    /// The producer must transpose the query into this layout and restore the
    /// attention output with the original production copy before a linear Op.
    GroupMajor,
}
#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub shape: Shape,
    pub layout: StorageLayout,
    pub splits: u32,
    pub query_output_bytes: u64,
    pub lse_bytes: u64,
    pub partial_output_bytes: u64,
    pub partial_lse_bytes: u64,
}

/// Existing compiled/planner split upper bound; not an execution setting.
pub const MAX_SPLITS: u32 = 128;

// The producer's CPU num_splits_heuristic, with its 2 CTA/SM accounting.
// This is the original engine's planner, not an experimental parameter sweep.
fn split_count(batch_heads: u32, sms: u32, n_blocks: u32) -> u32 {
    if batch_heads as f32 >= 0.8f32 * sms as f32 {
        return 1;
    }
    let limit = MAX_SPLITS.min(sms).min(n_blocks);
    let eligible = |s| s == 1 || n_blocks.div_ceil(s) != n_blocks.div_ceil(s - 1);
    let efficiency = |s: u32| {
        let ctas = batch_heads * s;
        (ctas as f32 / sms as f32) / ctas.div_ceil(sms) as f32
    };
    let mut best = 0f32;
    for s in 1..=limit {
        if eligible(s) {
            best = best.max(efficiency(s));
        }
    }
    for s in 1..=limit {
        if eligible(s) && f64::from(efficiency(s)) >= 0.85 * f64::from(best) {
            return s;
        }
    }
    1
}
impl Shape {
    /// Original varlen prefill uses real query lengths and predicated tiles;
    /// the owner staging admits1..2048 tokens. Decode retains its original
    /// B1/B16 storage contracts on this170-SM device.
    pub fn plan(self, device_sms: u32) -> Result<Plan> {
        if device_sms != 170 {
            return Err(Error::Unsupported);
        }
        let (tokens, splits, layout) = match self {
            Self::Decode { sequences: 1 | 16 } => {
                let Self::Decode { sequences } = self else {
                    unreachable!()
                };
                (
                    sequences,
                    split_count(sequences * 8, device_sms * 2, 8192u32.div_ceil(128)),
                    if sequences == 1 {
                        StorageLayout::HeadMajor
                    } else {
                        StorageLayout::GroupMajor
                    },
                )
            }
            Self::Prefill { tokens: 1..=2048 } => {
                let Self::Prefill{tokens}=self else {unreachable!()};
                (tokens, 0, StorageLayout::HeadMajor)
            },
            Self::ChunkedPrefill { tokens: 1..=2048 } => {
                let Self::ChunkedPrefill{tokens}=self else {unreachable!()};
                (tokens,0,StorageLayout::HeadMajor)
            },
            Self::PackedPrefill { tokens_per_sequence: 1..=128 } => {
                let Self::PackedPrefill{tokens_per_sequence}=self else {unreachable!()};
                (tokens_per_sequence*16,0,StorageLayout::HeadMajor)
            },
            _ => return Err(Error::Unsupported),
        };
        let elements = u64::from(tokens) * 32;
        Ok(Plan {
            shape: self,
            layout,
            splits,
            query_output_bytes: elements * 128 * 2,
            lse_bytes: elements * 4,
            partial_output_bytes: u64::from(splits) * elements * 128 * 4,
            partial_lse_bytes: u64::from(splits) * elements * 4,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entry {
    Decode,
    Prefill,
    Combine32,
    Combine8,
}
impl Entry {
    pub fn identity(self) -> (&'static str, &'static str) {
        let common = "vllm032-r8/module-326-89.cubin";
        match self {
            Self::Decode => ("vllm032-r8/module-326-121.cubin", "_ZN5flash24flash_fwd_splitkv_kernelI23Flash_fwd_kernel_traitsILi128ELi64ELi128ELi4ELb0ELb0EN7cutlass10bfloat16_tE19Flash_kernel_traitsILi128ELi64ELi128ELi4ES3_EELb0ELb0ELb0ELb0ELb1ELb0ELb1ELb0EEEvNS_16Flash_fwd_paramsE"),
            Self::Prefill => (common,"_ZN5flash24flash_fwd_splitkv_kernelI23Flash_fwd_kernel_traitsILi128ELi64ELi128ELi4ELb0ELb0EN7cutlass10bfloat16_tE19Flash_kernel_traitsILi128ELi64ELi128ELi4ES3_EELb1ELb0ELb0ELb0ELb1ELb0ELb0ELb0EEEvNS_16Flash_fwd_paramsE"),
            Self::Combine32 => (common,"_ZN5flash32flash_fwd_splitkv_combine_kernelI23Flash_fwd_kernel_traitsILi128ELi64ELi128ELi4ELb0ELb0EN7cutlass10bfloat16_tE19Flash_kernel_traitsILi128ELi64ELi128ELi4ES3_EELi4ELi5ELb1EEEvNS_16Flash_fwd_paramsE"),
            Self::Combine8 => (common,"_ZN5flash32flash_fwd_splitkv_combine_kernelI23Flash_fwd_kernel_traitsILi128ELi64ELi128ELi4ELb0ELb0EN7cutlass10bfloat16_tE19Flash_kernel_traitsILi128ELi64ELi128ELi4ES3_EELi4ELi3ELb1EEEvNS_16Flash_fwd_paramsE"),
        }
    }
}
pub struct Dispatch {
    pub entry: Entry,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_shared: u32,
}
/// Fresh device objects supplied and leased by the owner. Query/output MUST
/// have Plan::layout. Cache is BF16 LBNHC interleaved K/V, page16, H8/D128.
/// Metadata is i32: cumulative query/key lengths and actual used key lengths.
/// Owner validates their contents, table indices and full allocation leases.
#[derive(Clone, Copy)]
pub struct Buffers {
    pub query: u64,
    pub cache: u64,
    pub cache_blocks: u32,
    pub output: u64,
    pub lse: u64,
    pub partial_output: u64,
    pub partial_lse: u64,
    /// NULL for GQA-swapped decode; b+1 entries for varlen prefill.
    pub query_cu_lengths: u64,
    pub key_cu_lengths: u64,
    pub used_key_lengths: u64,
    /// [sequences, 512] i32 page indices, not SGLang's indptr/indices.
    pub block_table: u64,
}
#[derive(Clone,Copy)]
pub struct Attention {
    pub shape: Shape,
    pub device_sms: u32,
    pub buffers: Buffers,
}
pub struct Launches {
    pub plan: Plan,
    pub parameters: [u8; 472],
    pub forward: Dispatch,
    /// Must follow forward on the same ordered stream. Both use parameters.
    pub combine: Option<Dispatch>,
}
fn span(pointer: u64, bytes: u64, alignment: u64) -> Result<()> {
    if pointer == 0 || pointer & (alignment - 1) != 0 {
        return Err(Error::Invalid);
    }
    if pointer.checked_add(bytes).ok_or(Error::Bounds)? > 1 << 57 {
        return Err(Error::Bounds);
    }
    Ok(())
}
impl Attention {
    /// Packs fresh operands into the original Flash_fwd_params ABI. Does not
    /// post GPU work or synthesize query/output transpose kernels. Callers must
    /// retain the original producer copies and all state version dependencies.
    pub fn build(&self) -> Result<Launches> {
        let plan = self.shape.plan(self.device_sms)?;
        let b = self.buffers;
        let (batch, qlen, klen, heads, total, batch_stride, row_stride, head_stride, causal) =
            match self.shape {
                Shape::Decode { sequences } => (
                    sequences,
                    4,
                    8192,
                    8,
                    sequences * 4,
                    if sequences == 1 { 512 } else { 4096 },
                    if sequences == 1 { 128 } else { 1024 },
                    if sequences == 1 { 512 } else { 128 },
                    false,
                ),
                Shape::Prefill { tokens } => (1, tokens, tokens, 32, tokens, 0, 4096, 128, true),
                Shape::ChunkedPrefill { tokens } => (1,tokens,8192,32,tokens,0,4096,128,true),
                Shape::PackedPrefill { tokens_per_sequence } =>
                    (16,tokens_per_sequence,tokens_per_sequence,32,tokens_per_sequence*16,0,4096,128,true),
            };
        span(b.query, plan.query_output_bytes, 16)?;
        span(b.output, plan.query_output_bytes, 16)?;
        span(b.lse, plan.lse_bytes, 4)?;
        if b.cache_blocks == 0 {
            return Err(Error::Invalid);
        }
        span(b.cache, u64::from(b.cache_blocks) * 32768 * 2, 16)?;
        span(b.key_cu_lengths, u64::from(batch + 1) * 4, 4)?;
        span(b.used_key_lengths, u64::from(batch) * 4, 4)?;
        span(b.block_table, u64::from(batch) * 512 * 4, 4)?;
        if causal {
            span(b.query_cu_lengths, u64::from(batch+1)*4, 4)?;
        } else if b.query_cu_lengths != 0 {
            return Err(Error::Invalid);
        }
        if plan.splits > 1 {
            span(b.partial_output, plan.partial_output_bytes, 16)?;
            span(b.partial_lse, plan.partial_lse_bytes, 4)?;
        } else if b.partial_output != 0 || b.partial_lse != 0 {
            return Err(Error::Invalid);
        }
        // Original aggregate padding is canonical zero; disassembly qualifies
        // all13 padding bytes as unread for these four entries. No stack replay.
        let mut p = [0u8; 472];
        for (at, value) in [
            (0, b.query),
            (8, b.cache),
            (16, b.cache + 256),
            (24, batch_stride),
            (32, 32768),
            (40, 32768),
            (48, row_stride),
            (56, 2048),
            (64, 2048),
            (72, head_stride),
            (80, 256),
            (88, 256),
            (112, b.output),
            (120, b.partial_output),
            (128, batch_stride),
            (136, row_stride),
            (144, head_stride),
            (160, b.lse),
            (168, b.partial_lse),
            (224, b.query_cu_lengths),
            (232, b.key_cu_lengths),
            (248, b.used_key_lengths),
            (352, b.block_table),
            (360, 512),
        ] {
            p[at..at + 8].copy_from_slice(&value.to_le_bytes());
        }
        for (at, value) in [
            (96, heads),
            (100, 8),
            (104, heads / 8),
            (176, batch),
            (180, qlen),
            (184, klen),
            (192, 128),
            (196, qlen.div_ceil(128) * 128),
            (200, klen.div_ceil(128) * 128),
            (204, 128),
            (212, total),
            (216, 0x3db504f3),
            (220, 0x3e0293ee),
            (368, 16),
            (372, 1f32.to_bits()),
            (380, 1f32.to_bits()),
            (384, 0x3db504f3),
            (388, if causal { klen } else { u32::MAX }),
            (392, if causal { 0 } else { u32::MAX }),
            (444, plan.splits),
        ] {
            p[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        p[376] = 255;
        p[440] = 1;
        p[441] = u8::from(causal);
        p[442] = 1;
        p[464] = 1;
        p[465] = u8::from(!causal);
        let forward = Dispatch {
            entry: if causal {
                Entry::Prefill
            } else {
                Entry::Decode
            },
            grid: [
                qlen.div_ceil(64),
                if plan.splits > 1 { plan.splits } else { batch },
                if plan.splits > 1 {
                    batch * heads
                } else {
                    heads
                },
            ],
            block: [128, 1, 1],
            dynamic_shared: 81920,
        };
        let combine = if plan.splits > 1 {
            Some(Dispatch {
                entry: if plan.splits <= 8 {
                    Entry::Combine8
                } else {
                    Entry::Combine32
                },
                grid: [(batch * heads * qlen).div_ceil(4), 1, 1],
                block: [128, 1, 1],
                dynamic_shared: 0,
            })
        } else {
            None
        };
        Ok(Launches {
            plan,
            parameters: p,
            forward,
            combine,
        })
    }
}
