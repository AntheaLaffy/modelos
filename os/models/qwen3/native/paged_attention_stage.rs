// SPDX-License-Identifier: MIT
//! Original cache-write/attention substage, composed from admitted binaries.
//! No GPU code or captured launch/address input; caller stages emitted calls
//! privately and publishes only on success, retaining objects until its fence.
use crate::models::qwen3::native::{
    paged_kernels::{FlashKvCache, FLASH_KV_ENTRY},
    paged_attention::{Attention, Shape, StorageLayout},
    group_copy::{self, Direction, GroupCopy},
    Error, Result,
};

pub const KV_CUBIN_ORIGIN: &str =
    "vllm032-r8/module-326-88.cubin";
pub struct Call<'a> {
    pub module_origin: &'static str,
    pub entry: &'static str,
    pub parameters: &'a [u8],
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_shared: u32,
}
pub struct Stage {
    pub cache_write: FlashKvCache,
    pub attention: Attention,
    /// Canonical QK/RoPE producer output and following linear input. For B16
    /// these differ from attention's group-major query/output temporaries.
    pub canonical_query: u64,
    pub canonical_output: u64,
}
impl Stage {
    /// Validates all parameter construction before the first call. The sink
    /// must copy borrowed parameters while called; on sink error discard the
    /// entire private stage. Owner still validates metadata contents, object
    /// aliases/leases and original cross-stream/host dependencies.
    pub fn build(&self, mut sink: impl FnMut(Call<'_>) -> Result<()>) -> Result<()> {
        let rows = match self.attention.shape {
            Shape::Decode { sequences } => sequences,
            Shape::Prefill { tokens } | Shape::ChunkedPrefill { tokens } => tokens,
            Shape::PackedPrefill { tokens_per_sequence } => tokens_per_sequence*16,
        };
        let kv = self.cache_write;
        if kv.rows != rows
            || kv.kv_heads != 8
            || kv.head_dim != 128
            || kv.block_size != 16
            || kv.cache != self.attention.buffers.cache
        {
            return Err(Error::Invalid);
        }
        let a = self.attention.build()?;
        let (input_copy, output_copy) = if a.plan.layout == StorageLayout::GroupMajor {
            (
                Some(
                    GroupCopy {
                        direction: Direction::ToGroupMajor,
                        sequences: rows,
                        source: self.canonical_query,
                        destination: self.attention.buffers.query,
                    }
                    .build()?,
                ),
                Some(
                    GroupCopy {
                        direction: Direction::ToHeadMajor,
                        sequences: rows,
                        source: self.attention.buffers.output,
                        destination: self.canonical_output,
                    }
                    .build()?,
                ),
            )
        } else {
            if self.canonical_query != self.attention.buffers.query
                || self.canonical_output != self.attention.buffers.output
            {
                return Err(Error::Invalid);
            }
            (None, None)
        };
        let k = kv.build()?;
        sink(Call {
            module_origin: KV_CUBIN_ORIGIN,
            entry: FLASH_KV_ENTRY,
            parameters: &k.parameters,
            grid: k.grid,
            block: k.block,
            dynamic_shared: k.dynamic_shared,
        })?;
        if let Some(c) = input_copy {
            sink(Call {
                module_origin: group_copy::CUBIN_ORIGIN,
                entry: group_copy::ENTRY,
                parameters: &c.parameters,
                grid: c.grid,
                block: c.block,
                dynamic_shared: c.dynamic_shared,
            })?;
        }
        let mut dispatch = |d: &crate::models::qwen3::native::paged_attention::Dispatch| {
            let (module_origin, entry) = d.entry.identity();
            sink(Call {
                module_origin,
                entry,
                parameters: &a.parameters,
                grid: d.grid,
                block: d.block,
                dynamic_shared: d.dynamic_shared,
            })
        };
        dispatch(&a.forward)?;
        if let Some(c) = a.combine {
            dispatch(&c)?;
        }
        if let Some(c) = output_copy {
            sink(Call {
                module_origin: group_copy::CUBIN_ORIGIN,
                entry: group_copy::ENTRY,
                parameters: &c.parameters,
                grid: c.grid,
                block: c.block,
                dynamic_shared: c.dynamic_shared,
            })?;
        }
        Ok(())
    }
}
