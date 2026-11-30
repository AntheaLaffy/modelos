// SPDX-License-Identifier: MIT
//! Qwen activation recipes over caller-owned, charged storage.
//! These layouts bind tensor/KV operands and live round arguments. They do not
//! allocate, map, upload, post, poll or grant readiness to an Instance.
use super::{InputsLayout, NativeInputs, NativeRounds};
use crate::qwen3::{
    native::{
        model::{Forward, Layer},
        workspace::WorkspaceLayout,
    },
    Model,
};
use core::{
    alloc::Layout,
    cell::UnsafeCell,
    mem::{align_of, size_of},
    ptr,
};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::program::{RelocationSlot, StagingLayout, Timing},
    image::modules::Registry,
    model::{PreparationLayout, PreparationRegion, PreparationSlotLayout},
    Error, Result,
};

fn region(bytes: u64, alignment: u64) -> PreparationRegion {
    PreparationRegion { bytes, alignment }
}

/// Fixed Program geometry for one architecture-declared recording. The caller
/// supplies the exact row-table capacity; physical coallocation, tiers and
/// retained Objects remain properties of the activation owner.
pub(crate) fn preparation_layout(
    staging: StagingLayout,
    row_bytes: u64,
    output_rows: u32,
    extra_bytes: u64,
) -> Result<PreparationLayout> {
    if row_bytes == 0
        || output_rows == 0
        || extra_bytes < Timing::BYTES
        || extra_bytes & (size_of::<u64>() as u64 - 1) != 0
    {
        return Err(Error::Invalid);
    }
    let extra_bytes = extra_bytes.max(super::preparation::StepStorage::new(1, 0, 0)?.bytes as u64);
    let descriptors = u64::try_from(staging.descriptors).map_err(|_| Error::Capacity)?;
    let push_words = u64::try_from(staging.push_words).map_err(|_| Error::Capacity)?;
    let push = push_words.checked_mul(4).ok_or(Error::Capacity)?;
    let relocation_count = staging
        .relocation_slots()
        .map_err(|_| Error::Capacity)?
        .checked_add(1)
        .ok_or(Error::Capacity)?;
    let relocations =
        Layout::array::<RelocationSlot>(relocation_count).map_err(|_| Error::Capacity)?;
    let relocation_bytes = u64::try_from(relocations.size()).map_err(|_| Error::Capacity)?;
    let relocation_alignment = u64::try_from(relocations.align()).map_err(|_| Error::Capacity)?;
    let slot = PreparationSlotLayout {
        rows: region(row_bytes, 16),
        descriptor_source: region(descriptors, 256),
        descriptors: region(descriptors, 256),
        push: region(push, 4),
        readback: region(u64::from(output_rows) * 8, 8),
        signal: region(4, 4),
        relocations: region(relocation_bytes, relocation_alignment),
        extra: region(extra_bytes, 16),
    };
    Ok(PreparationLayout {
        template_descriptors: region(descriptors, 256),
        template_push: region(push, 4),
        template_relocations: region(relocation_bytes, relocation_alignment),
        slots: [Some(slot), Some(slot)],
        worker_copy_max: 0,
    })
}

/// Model state extents requested from the common Image resource owner.
/// Slot zero is the native sentinel; this reserves no Request or Version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateLayout {
    pub kv_tokens: u32,
    pub kv_stride: u64,
    pub kv_bytes: u64,
    pub input_bytes: usize,
    pub metadata_bytes: u64,
    pub page_tokens: u32,
}
impl StateLayout {
    /// One contiguous BF16 state layout, sized from the selected Image.
    pub fn for_model(model: &Model<'_>) -> Result<Self> {
        Self::for_tokens(model, model.facts().sequence)
    }
    /// Contiguous state geometry for the owner's capacity, bounded by the
    /// immutable Image ceiling rather than by one Request's sequence length.
    pub fn for_tokens(model: &Model<'_>, tokens: u32) -> Result<Self> {
        let f = model.facts();
        if f.family != 0 {
            return Err(Error::Invalid);
        }
        let page_tokens = 1;
        let requested = tokens.min(f.kv_slots.saturating_sub(1));
        let kv_tokens = requested / page_tokens * page_tokens;
        if kv_tokens == 0 {
            return Err(Error::Capacity);
        }
        let physical_tokens = u64::from(kv_tokens) + 1;
        let kv_stride = physical_tokens
            .checked_mul(u64::from(f.kv_heads))
            .and_then(|n| n.checked_mul(u64::from(f.head_dim)))
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| n.checked_add(255))
            .map(|n| n & !255)
            .ok_or(Error::Capacity)?;
        let kv_bytes = kv_stride
            .checked_mul(2)
            .and_then(|n| n.checked_mul(u64::from(f.layers)))
            .ok_or(Error::Capacity)?;
        let input_bytes = InputsLayout::new(f.sequence, f.batch as usize)?.bytes;
        // Active index total is bounded by the same physical token pool,
        // rather than a fabricated batch*context reservation.
        let metadata_bytes =
            crate::qwen3::native::metadata::Layout::capacity(f.rows, f.batch, kv_tokens)
                .map_err(|_| Error::Capacity)?;
        Ok(Self {
            kv_tokens,
            kv_stride,
            kv_bytes,
            input_bytes,
            metadata_bytes,
            page_tokens,
        })
    }
}

/// Private CPU argument frame and device staging/scratch requirements.
/// Alignment/offsets describe the model ABI, not a second storage allocator.
#[derive(Clone, Copy)]
pub struct ExecutionLayout {
    pub staging: StagingLayout,
    pub frame: Layout,
    pub workspace_bytes: u64,
    layers: usize,
    last: usize,
    forward: usize,
    runtime: usize,
    layer_count: usize,
    batch: usize,
}
fn append(at: &mut usize, count: usize, bytes: usize, alignment: usize) -> Result<usize> {
    let start = at
        .checked_add(alignment - 1)
        .map(|n| n & !(alignment - 1))
        .ok_or(Error::Capacity)?;
    *at = count
        .checked_mul(bytes)
        .and_then(|n| start.checked_add(n))
        .filter(|n| *n <= isize::MAX as usize)
        .ok_or(Error::Capacity)?;
    Ok(start)
}
impl ExecutionLayout {
    /// Read only the actual Image facts and the original uploaded registry.
    pub fn for_model(model: &Model<'_>, registry: Registry<'_>) -> Result<Self> {
        let f = model.facts();
        let staging = model
            .native_staging_layout(registry)
            .map_err(|_| Error::Invalid)?;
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
        let forward = append(
            &mut at,
            1,
            size_of::<Option<Forward>>(),
            align_of::<Option<Forward>>(),
        )?;
        let runtime = append(
            &mut at,
            1,
            size_of::<Option<super::RuntimeSlot>>(),
            align_of::<Option<super::RuntimeSlot>>(),
        )?;
        let frame = Layout::from_size_align(
            at,
            align_of::<Layer>()
                .max(align_of::<u32>())
                .max(align_of::<Option<Forward>>())
                .max(align_of::<Option<super::RuntimeSlot>>()),
        )
        .map_err(|_| Error::Capacity)?;
        Ok(Self {
            staging,
            frame,
            workspace_bytes,
            layers,
            last,
            forward,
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
        if frame.len() < self.frame.size()
            || (frame.as_ptr() as usize) & (self.frame.align() - 1) != 0
            || self.layer_count != model.facts().layers as usize
            || self.batch != model.facts().batch as usize
            || kv.address() & 255 != 0
            || stride == 0
            || stride & 255 != 0
            || stride
                .checked_mul(2)
                .and_then(|n| n.checked_mul(self.layer_count as u64))
                .is_none_or(|n| n > kv.bytes())
        {
            return Err(Error::Invalid);
        }
        // Validate all tensor lookups before publishing any typed argument view.
        for i in 0..self.layer_count {
            model.layer(i as u32).map_err(|_| Error::Invalid)?;
        }
        let cpu = frame.as_mut_ptr();
        let layers = cpu.add(self.layers).cast::<Layer>();
        for i in 0..self.layer_count {
            let l = model.layer(i as u32).map_err(|_| Error::Invalid)?;
            let k = kv
                .address()
                .checked_add(i as u64 * 2 * stride)
                .ok_or(Error::Capacity)?;
            layers.add(i).write(Layer {
                input_norm: l.input_norm.address,
                qkv_weight: l.qkv.address,
                q_norm: l.query_norm.address,
                k_norm: l.key_norm.address,
                k,
                v: k.checked_add(stride).ok_or(Error::Capacity)?,
                output_weight: l.output.address,
                post_norm: l.output_norm.address,
                gate_up_weight: l.gate_up.address,
                down_weight: l.down.address,
            });
        }
        let last = cpu.add(self.last).cast::<u32>();
        ptr::write_bytes(last, 0, self.batch);
        let forward = cpu.add(self.forward).cast::<Option<Forward<'a>>>();
        forward.write(None);
        let runtime = cpu
            .add(self.runtime)
            .cast::<Option<super::RuntimeSlot<'a>>>();
        runtime.write(None);
        Ok(Arguments {
            runtime,
            layers: core::slice::from_raw_parts(layers, self.layer_count),
            last: core::slice::from_raw_parts_mut(last, self.batch),
            forward: &*forward.cast::<UnsafeCell<Option<Forward<'a>>>>(),
        })
    }
}
/// Views into one owner-retained model argument frame, never owned allocations.
/// Only the idle Native owner mutates Forward/last between accepted Steps.
pub struct Arguments<'a> {
    pub(crate) runtime: *mut Option<super::RuntimeSlot<'a>>,
    pub layers: &'a [Layer],
    pub last: &'a mut [u32],
    pub forward: &'a UnsafeCell<Option<Forward<'a>>>,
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
            self.forward,
            self.last,
            kv_slots,
            compute_units,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_prepare_geometry_has_separate_template_and_two_complete_slots() {
        let staging = StagingLayout {
            descriptors: 12_288,
            push_words: 4_096,
            kernels: 64,
        };
        let layout = preparation_layout(staging, 65_536, 16, Timing::BYTES).unwrap();
        let relocation_bytes = u64::try_from(
            Layout::array::<RelocationSlot>(staging.relocation_slots().unwrap() + 1)
                .unwrap()
                .size(),
        )
        .unwrap();

        assert_eq!(layout.template_descriptors, region(12_288, 256));
        assert_eq!(layout.template_push, region(16_384, 4));
        assert_eq!(layout.template_relocations.bytes, relocation_bytes);
        let first = layout.slots[0].unwrap();
        let second = layout.slots[1].unwrap();
        assert_eq!(first, second);
        assert_eq!(first.rows, region(65_536, 16));
        assert_eq!(first.descriptor_source, region(12_288, 256));
        assert_eq!(first.descriptors, region(12_288, 256));
        assert_eq!(first.push, region(16_384, 4));
        assert_eq!(first.readback, region(128, 8));
        assert_eq!(first.signal, region(4, 4));
        assert_eq!(first.relocations.bytes, relocation_bytes);
        assert_eq!(first.extra, region(Timing::BYTES, 16));
    }

    #[test]
    fn dense_prepare_geometry_refuses_an_empty_state_source() {
        let staging = StagingLayout {
            descriptors: 256,
            push_words: 64,
            kernels: 1,
        };
        assert_eq!(
            preparation_layout(staging, 0, 1, Timing::BYTES),
            Err(Error::Invalid)
        );
    }
}
