// SPDX-License-Identifier: MIT
//! Hybrid activation recipes: the state, argument frame and preparation
//! geometry the one native Context binds for a Qwen3.5 Image. The native
//! Qwen compiler/runtime owns execution, reservations and Commit for both.
use crate::qwen::binding::Model;
use super::{
    binding::Layer,
    image::Schema,
    metadata, state, workspace,
};
use crate::qwen3::execution::{activation::{Arguments, ExecutionLayout}, InputsLayout};
use core::mem::size_of;
use modelos_core::{
    model::{self as port, graph::ShapeClass},
    Result,
};

impl<'a> Model<'a, Schema<'a>> {
    pub(crate) fn state_layout(&self, tokens: u32) -> Result<port::StateLayout> {
        let f = self.schema().facts();
        let tokens = tokens.min(f.kv_slots.saturating_sub(1));
        let s = state::Layout::for_tokens(self.schema(), tokens);
        let metadata_bytes = metadata::Layout::for_model(self.schema(), tokens)?
            .bytes();
        Ok(port::StateLayout {
            kv_tokens: s.kv_tokens(),
            kv_stride: s.kv_plane_bytes(),
            kv_prefix: s.kv_offset,
            kv_bytes: s.bytes(),
            input_bytes: InputsLayout::new(f.sequence, f.batch as usize, 4)?.bytes,
            metadata_bytes,
            metadata_source_bytes: 0,
            page_tokens: 1,
        })
    }
    pub(crate) fn execution_layout(&self) -> Result<port::ExecutionLayout> {
        let layout = ExecutionLayout::<Layer>::new(self.schema().facts().layers as usize,
            workspace::Layout::maximum(self.schema(), &self.architecture())?.bytes())?;
        Ok(port::ExecutionLayout { frame: layout.frame, workspace_bytes: layout.workspace_bytes })
    }
    /// The decode (or MTP) Program's fixed preparation, staged at Code's
    /// largest constant bank.
    pub(crate) fn preparation_layout(
        &self,
        shape: ShapeClass<'_>,
        state: port::StateLayout,
        bank: usize,
    ) -> Result<port::PreparationLayout> {
        let batch = self.schema().facts().batch;
        let geometry = state::Layout::for_tokens(self.schema(), state.kv_tokens);
        let ports = crate::qwen3::execution::mtp::Flight::copy_ports(&geometry, batch as usize);
        let extra = crate::qwen3::execution::mtp::Flight::layout().bytes
            + ports * (size_of::<modelos_core::gpu::program::CopyOperands>() + size_of::<modelos_core::gpu::program::CopySlot>())
            + ((crate::qwen3::execution::mtp::ARGUMENTS + 1) * batch as usize + 7) * size_of::<u64>();
        let mut layout = crate::activation::preparation::preparation_layout(
            modelos_core::gpu::program::StagingLayout {
                push_words: shape.staging_layout(bank).push_words + batch as usize * modelos_core::gpu::program::CopySlot::WORDS,
                ..shape.staging_layout(bank)
            },
            state.metadata_bytes,
            crate::qwen3::execution::mtp::Flight::readback_cells(metadata::Layout::for_model(self.schema(), state.kv_tokens)?.draft_bytes())?,
            extra as u64, 24,
        )?;
        for slot in core::iter::once(&mut layout.slots.0).chain(layout.slots.1.iter_mut()) {
            slot.readback = core::alloc::Layout::from_size_align(slot.readback.size()
                + batch as usize * self.schema().facts().vocab as usize * 4, slot.readback.align()).map_err(|_| modelos_core::Error::Capacity)?;
        }
        Ok(layout)
    }
    /// Write the layer table into the owner's argument frame. Returns the
    /// arguments and the token count the owner's KV stride encodes.
    /// # Safety
    /// `frame` is fresh charged storage, pinned through every round reader.
    pub(crate) unsafe fn initialize_arguments(
        &self,
        frame: &'a mut [u8],
        stride: u64,
    ) -> Result<(Arguments<'a, Layer>, u32)> {
        let row = state::Layout::for_tokens(self.schema(), 1).kv_row_bytes();
        let tokens = (stride / row - 1) as u32;
        let count = self.schema().facts().layers as usize;
        Ok((ExecutionLayout::<Layer>::new(count, 0)?
            .arguments(frame, count, self.layers().map(Ok))?, tokens))
    }
}
