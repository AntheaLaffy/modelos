// SPDX-License-Identifier: MIT
//! Qwen activation recipes over caller-owned, charged storage.
//! These layouts bind tensor/KV operands and live round arguments. They do not
//! allocate, map, upload, post, poll or grant readiness to an Instance.
use crate::qwen::binding::Model;
use super::{InputsLayout, NativeInputs, NativeRounds};
use crate::qwen3::{
    native::{model::Layer, workspace::WorkspaceLayout},
};
use core::{
    alloc::Layout,
    mem::{align_of, size_of},
    ptr,
};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    image::modules::Registry,
    model as port,
    Error, Result,
};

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
            crate::qwen3::native::metadata::Layout::capacity(f.rows, f.batch, kv_tokens)
                .map_err(|_| Error::Capacity)?;
        Ok(port::StateLayout {
            kv_tokens,
            kv_stride,
            kv_bytes: kv_stride * 2 * u64::from(f.layers),
            input_bytes: InputsLayout::new(f.sequence, f.batch as usize)?.bytes,
            metadata_bytes,
            metadata_source_bytes: 0,
            page_tokens: 1,
        })
    }
}

/// Private CPU argument frame and device staging/scratch requirements.
/// Alignment/offsets describe the model ABI, not a second storage allocator.
#[derive(Clone, Copy)]
pub struct ExecutionLayout {
    pub frame: Layout,
    pub workspace_bytes: u64,
    layers: usize,
    last: usize,
    runtime: usize,
    layer_count: usize,
    batch: usize,
}
pub(super) fn append(at: &mut usize, count: usize, bytes: usize, alignment: usize) -> Result<usize> {
    let start = (*at + alignment - 1) & !(alignment - 1);
    *at = count
        .checked_mul(bytes)
        .and_then(|n| start.checked_add(n))
        .filter(|n| *n <= isize::MAX as usize)
        .ok_or(Error::Capacity)?;
    Ok(start)
}
impl ExecutionLayout {
    /// Read only the actual Image facts and Code's largest constant bank.
    pub fn for_model(model: &Model<'_>) -> Result<Self> {
        let f = model.binding.directory().metadata();
        let workspace_bytes = WorkspaceLayout::for_model(model)
            .map_err(|_| Error::Invalid)?
            .bytes;
        let mut at = 0;
        let layers = append(
            &mut at,
            f.layers as usize,
            size_of::<Layer>(),
            align_of::<Layer>(),
        )?;
        let last = append(
            &mut at,
            f.batch as usize,
            size_of::<u32>(),
            align_of::<u32>(),
        )?;
        let runtime = append(
            &mut at,
            1,
            size_of::<Option<super::Binding>>(),
            align_of::<Option<super::Binding>>(),
        )?;
        let frame = Layout::from_size_align(
            at,
            align_of::<Layer>()
                .max(align_of::<u32>())
                .max(align_of::<Option<super::Binding>>()),
        )
        .map_err(|_| Error::Capacity)?;
        Ok(Self {
            frame,
            workspace_bytes,
            layers,
            last,
            runtime,
            layer_count: f.layers as usize,
            batch: f.batch as usize,
        })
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
    ) -> Result<Arguments<'a>> {
        let cpu = frame.as_mut_ptr();
        let layers = cpu.add(self.layers).cast::<Layer>();
        for i in 0..self.layer_count {
            let l = model.layer(i as u32).map_err(|_| Error::Invalid)?;
            let k = kv.address() + i as u64 * 2 * stride;
            layers.add(i).write(Layer {
                input_norm: l.input_norm.address,
                qkv_weight: l.qkv.address,
                q_norm: l.query_norm.address,
                k_norm: l.key_norm.address,
                k,
                v: (k + stride),
                output_weight: l.output.address,
                post_norm: l.output_norm.address,
                gate_up_weight: l.gate_up.address,
                down_weight: l.down.address,
            });
        }
        let last = cpu.add(self.last).cast::<u32>();
        ptr::write_bytes(last, 0, self.batch);
        let runtime = cpu
            .add(self.runtime)
            .cast::<Option<super::Binding<'a>>>();
        runtime.write(None);
        Ok(Arguments {
            runtime,
            layers: core::slice::from_raw_parts(layers, self.layer_count),
            last: core::slice::from_raw_parts_mut(last, self.batch),
        })
    }
}
/// Views into one owner-retained model argument frame, never owned allocations.
/// Only the idle Native owner mutates final rows between accepted Steps.
pub struct Arguments<'a> {
    pub(crate) runtime: *mut Option<super::Binding<'a>>,
    pub layers: &'a [Layer],
    pub last: &'a mut [u32],
}
impl<'a> Arguments<'a> {
    /// Attach the live arguments to the existing compiler after scratch mapping.
    /// # Safety
    /// Same pin/exclusion contract as NativeRounds::after_mapping; no accepted
    /// reader exists while these records are first attached or later prepared.
    pub unsafe fn rounds(
        self,
        model: &'a Model<'a>,
        registry: Registry<'a>,
        scratch: MappedRange<'a>,
        inputs: &'a NativeInputs<'a>,
        kv_slots: u32,
        compute_units: u32,
    ) -> Result<NativeRounds<'a>> {
        NativeRounds::after_mapping(
            model,
            registry,
            scratch,
            self.layers,
            inputs,
            self.last,
            kv_slots,
            compute_units,
        )
    }
}
