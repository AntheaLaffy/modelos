// SPDX-License-Identifier: MIT
//! Qwen activation recipes over caller-owned, charged storage.
//! These layouts bind tensor/KV operands and live round arguments. They do not
//! allocate, map, upload, post, poll or grant readiness to an Instance.
use crate::qwen::binding::Model;
use super::InputsLayout;
use crate::qwen3::{
    native::{model::Layer, workspace::WorkspaceLayout},
};
use core::{alloc::Layout, fmt::Write};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{model as port, Error, Result};

impl Model<'_> {
    /// Contiguous BF16 state geometry for the owner's capacity, bounded by the
    /// immutable Image ceiling rather than by one Request's sequence length.
    /// Slot zero is the native sentinel; this reserves no Request or Version.
    pub fn state_layout(&self, tokens: u32) -> Result<port::StateLayout> {
        let f = self.binding.directory().metadata();
        let kv_tokens = tokens.min(f.kv_slots.saturating_sub(1));
        if kv_tokens == 0 {
            return Err(Error::Capacity);
        }
        let physical_tokens = u64::from(kv_tokens) + 1;
        let kv_stride =
            ((physical_tokens * u64::from(f.kv_heads) * u64::from(f.head_dim) * 2) + 255) & !255;
        // Active index total is bounded by the same physical token pool,
        // rather than a fabricated batch*context reservation.
        let metadata_bytes =
            crate::qwen3::native::metadata::Layout::capacity(f.rows, f.batch, kv_tokens);
        Ok(port::StateLayout {
            kv_tokens,
            kv_stride,
            kv_prefix: 0,
            kv_bytes: kv_stride * 2 * u64::from(f.layers),
            input_bytes: InputsLayout::new(f.sequence, f.batch as usize, 8)?.bytes,
            metadata_bytes: metadata_bytes.next_multiple_of(8) + u64::from(f.batch) * u64::from(f.vocab) * 4,
            metadata_source_bytes: 0,
            page_tokens: 1,
        })
    }
}

/// Private CPU argument frame and device staging/scratch requirements.
/// Alignment/offsets describe the model ABI, not a second storage allocator.
#[derive(Clone, Copy)]
pub struct ExecutionLayout<L> {
    layer: core::marker::PhantomData<L>,
    pub frame: Layout,
    pub workspace_bytes: u64,
    runtime: usize,
}
impl<L> ExecutionLayout<L> {
    pub(crate) fn new(layers: usize, workspace_bytes: u64) -> Result<Self> {
        let (frame, runtime) = Layout::array::<L>(layers)
            .and_then(|layers| layers.extend(Layout::new::<Option<super::Binding>>()))
            .map_err(|_| Error::Capacity)?;
        Ok(Self { frame, workspace_bytes, runtime, layer: core::marker::PhantomData })
    }
    /// Initialize the shared layer table and empty runtime slot in fresh,
    /// exclusive storage that stays pinned through all accepted readers.
    pub(crate) unsafe fn arguments<'a>(
        &self, frame: &'a mut [u8], count: usize,
        layers: impl IntoIterator<Item = Result<L>>,
    ) -> Result<Arguments<'a, L>> {
        let cpu = frame.as_mut_ptr();
        let table = cpu.cast::<L>();
        for (i, layer) in layers.into_iter().enumerate() { table.add(i).write(layer?); }
        let runtime = cpu.add(self.runtime).cast::<Option<super::Binding<'a>>>();
        runtime.write(None);
        Ok(Arguments { runtime, layers: core::slice::from_raw_parts(table, count) })
    }
}
impl ExecutionLayout<Layer> {
    /// Read only the actual Image facts and Code's largest constant bank.
    pub fn for_model(model: &Model<'_>) -> Result<Self> {
        let f = model.binding.directory().metadata();
        let workspace_bytes = WorkspaceLayout::for_model(model).bytes;
        Self::new(f.layers as usize, workspace_bytes)
    }
    /// Initialize live model arguments in the owner's one immovable frame.
    /// Every K/V pair is bounded by its actual retained Mapping.
    /// # Safety
    /// `frame` is fresh untyped private charged storage, with no live old
    /// records; it stays pinned through all round readers.
    /// Its coherent alias and the KV Mapping have their real MMU fences. No
    /// other writer/retirement may touch them until all accepted Steps drain.
    pub unsafe fn initialize<'a>(
        &self,
        model: &Model<'_>,
        frame: &'a mut [u8],
        kv: MappedRange<'a>,
        stride: u64,
    ) -> Result<Arguments<'a, Layer>> {
        let count = model.binding.directory().metadata().layers as usize;
        self.arguments(frame, count, (0..count).map(|i| {
            let mut name = heapless::String::<96>::new();
            write!(&mut name, "model.layers.{i}.").map_err(|_| Error::Invalid)?;
            let prefix = name.len();
            let mut tensor = |suffix: &str| -> Result<u64> {
                name.truncate(prefix);
                name.write_str(suffix).map_err(|_| Error::Invalid)?;
                model.binding.tensor_named(name.as_bytes())
                    .map(|tensor| tensor.address)
                    .map_err(|_| Error::Invalid)
            };
            let k = kv.address() + i as u64 * 2 * stride;
            Ok(Layer {
                input_norm: tensor("input_layernorm.weight")?,
                post_norm: tensor("post_attention_layernorm.weight")?,
                q_norm: tensor("self_attn.q_norm.weight")?,
                k_norm: tensor("self_attn.k_norm.weight")?,
                output_weight: tensor("self_attn.o_proj.weight")?,
                down_weight: tensor("mlp.down_proj.weight")?,
                qkv_weight: tensor("self_attn.qkv_proj.weight")?,
                gate_up_weight: tensor("mlp.gate_up_proj.weight")?,
                k,
                v: k + stride,
            })
        }))
    }
}
/// Views into one owner-retained model argument frame, never owned allocations.
pub struct Arguments<'a, L> {
    pub(crate) runtime: *mut Option<super::Binding<'a>>,
    pub layers: &'a [L],
}
