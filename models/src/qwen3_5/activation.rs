// SPDX-License-Identifier: MIT
//! Hybrid activation recipes: the state, argument frame and preparation
//! geometry the one native Context binds for a Qwen3.5 Image. The native
//! Qwen compiler/runtime owns execution, reservations and Commit for both.
use super::{
    binding::Layer,
    image::Schema,
    metadata, state, workspace, Model,
};
use crate::qwen3::execution::{InputsLayout, RuntimeSlot};
use core::{
    alloc::Layout,
    mem::{align_of, size_of},
};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::program::StagingLayout,
    image::{modules::Registry, NativeDirectory},
    model::{self as port, graph::ShapeClassId},
    Error, Result,
};
use super::invalid;

/// Whether the directory carries a hybrid schema, checked once at admission.
pub(crate) fn validate(d: &NativeDirectory<'_>) -> Result<bool> {
    // An Image without the optional schema answers the lookup with an error.
    let Ok(Some(bytes)) = d.tensor_inline_named(b"modelos.qwen3_5") else {
        return Ok(false);
    };
    let schema = Schema::parse(bytes, *d).map_err(invalid)?;
    schema.compiled().map_err(invalid)?;
    Ok(true)
}

fn frame_layout(m: &Model<'_>) -> Result<(Layout, usize)> {
    let end = m.facts().layers as usize * size_of::<Layer<'_>>();
    let runtime = (end + align_of::<Option<RuntimeSlot<'_>>>() - 1)
        & !(align_of::<Option<RuntimeSlot<'_>>>() - 1);
    let layout = Layout::from_size_align(
        runtime + size_of::<Option<RuntimeSlot<'_>>>(),
        align_of::<Layer<'_>>().max(align_of::<Option<RuntimeSlot<'_>>>()),
    )
    .map_err(|_| Error::Capacity)?;
    Ok((layout, runtime))
}

/// The layer table and runtime slot in the owner's argument frame.
pub(crate) struct Arguments<'a> {
    pub(crate) layers: &'a [Layer<'a>],
    pub(crate) runtime: *mut Option<RuntimeSlot<'a>>,
    pub(crate) state: MappedRange<'a>,
}

impl<'a> Model<'a> {
    pub(crate) fn state_layout(&self, tokens: u32) -> Result<port::StateLayout> {
        let f = self.facts();
        let tokens = tokens.min(f.kv_slots.saturating_sub(1));
        let s = state::Layout::for_tokens(self.schema(), tokens).map_err(invalid)?;
        let metadata_bytes = metadata::Layout::for_model(self.schema(), tokens)
            .map_err(invalid)?
            .bytes();
        Ok(port::StateLayout {
            kv_tokens: s.kv_tokens(),
            kv_stride: s.kv_plane_bytes(),
            kv_bytes: s.bytes(),
            input_bytes: InputsLayout::new(f.sequence, f.batch as usize)?.bytes,
            metadata_bytes,
            metadata_source_bytes: metadata_bytes,
            page_tokens: 1,
        })
    }
    pub(crate) fn execution_layout(&self, r: Registry<'_>) -> Result<port::ExecutionLayout> {
        Ok(port::ExecutionLayout {
            staging: self
                .staging_layout_for_bank(r.largest_constant_bank().ok_or(modelos_core::gpu::Error::Missing)?)
                .map_err(invalid)?,
            frame: frame_layout(self)?.0,
            workspace_bytes: workspace::Layout::maximum(self.schema())
                .map_err(invalid)?
                .bytes(),
        })
    }
    /// The decode (or MTP) Program's fixed preparation, staged at Code's
    /// largest constant bank.
    pub(crate) fn preparation_layout(
        &self,
        shape: ShapeClassId,
        state: port::StateLayout,
        bank: usize,
    ) -> Result<Option<port::PreparationLayout>> {
        let mtp = self.schema().mtp().map_err(invalid)?.is_some();
        if !super::arch::hybrid_shapes(mtp)
            .iter()
            .any(|class| class.id == shape)
        {
            return Ok(None);
        }
        let batch = self.facts().batch;
        let copies = if mtp {
            2 * state::Layout::for_tokens(self.schema(), 1)
                .map_err(invalid)?
                .layer_counts()[0] as usize
                + 2
        } else {
            0
        };
        let (steps, rows) = if mtp {
            (1 + 4 * batch as usize, 4 * batch as usize)
        } else {
            (1, 0)
        };
        let extra = crate::activation::preparation::StepStorage::new(steps, rows, copies)?.bytes;
        let mut layout = crate::qwen3::execution::activation::preparation_layout(
            if mtp {
                self.mtp_program_staging_layout_for_bank(bank)
            } else {
                self.staging_layout_for_bank(bank)
            }
            .map_err(invalid)?,
            state.metadata_bytes,
            batch * if mtp { 3 } else { 1 },
            extra as u64,
        )?;
        layout.worker_copy_max = copies;
        Ok(Some(layout))
    }
    /// Write the layer table into the owner's argument frame. Returns the
    /// arguments and the token count the owner's KV stride encodes.
    /// # Safety
    /// `frame` is fresh charged storage, pinned through every round reader.
    pub(crate) unsafe fn initialize_arguments(
        &self,
        frame: &'a mut [u8],
        kv: MappedRange<'a>,
        stride: u64,
    ) -> Result<(Arguments<'a>, u32)> {
        let row = state::Layout::for_tokens(self.schema(), 1)
            .map_err(invalid)?
            .kv_row_bytes();
        let tokens = state::Layout::for_tokens(self.schema(), (stride / row - 1) as u32)
            .map_err(invalid)?
            .kv_tokens();
        let (_, runtime) = frame_layout(self)?;
        let count = self.facts().layers as usize;
        let layers = frame.as_mut_ptr().cast::<Layer<'a>>();
        for i in 0..count {
            layers.add(i).write(self.layer(i as u32).map_err(invalid)?);
        }
        let runtime = frame
            .as_mut_ptr()
            .add(runtime)
            .cast::<Option<RuntimeSlot<'a>>>();
        runtime.write(None);
        Ok((
            Arguments {
                layers: core::slice::from_raw_parts(layers, count),
                runtime,
                state: kv,
            },
            tokens,
        ))
    }
}
