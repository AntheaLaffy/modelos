// SPDX-License-Identifier: MIT
//! Native window records in charged storage, independent of captured ports.
use super::composition::Span;
use super::native_frame::{append, array, range};
use crate::flash::{arch, qsa::PositionRows, Model};
use core::{alloc::Layout, cell::UnsafeCell};
use modelos_core::{
    memory::state::transfer::MappedRange,
    model::graph::{Graph, Places, MAX_BUFFERS},
    Error, Result,
};
#[derive(Clone, Copy)]
pub(crate) struct NativeInputLayout {
    pub capacity: u32,
    pub host: Layout,
    pub device: Layout,
    graph: Span,
    tokens: Span,
    steps: Span,
    positions: Span,
    ple_rows: Span,
    ple: Span,
    planes: [Span; 3],
    heads: [u32; 3],
    block: u32,
    top_k: u32,
}
impl NativeInputLayout {
    pub fn new(model: &Model<'_>, capacity: u32) -> Result<Self> {
        crate::flash::native_hc::down_key(capacity).map_err(|_| Error::Invalid)?;
        let g = model
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        let (block, _, _) = model.index_shape(0)?;
        let heads = [g.heads, g.kv_heads, g.idx_heads];
        let mut planes = [Span::default(); 3];
        let mut positions = Layout::new::<[i32; 0]>();
        for (slot, heads) in planes.iter_mut().zip(heads) {
            let part = array::<i32>(u64::from(capacity) * u64::from(heads))?;
            let (next, offset) = positions.extend(part).map_err(|_| Error::Capacity)?;
            *slot = Span {
                offset: offset as u64,
                bytes: part.size() as u64,
            };
            positions = next;
        }
        let mut host = Layout::from_size_align(0, 256).map_err(|_| Error::Capacity)?;
        let graph = append(&mut host, array::<u8>(arch::GRAPH_BYTES as u64)?)?;
        let tokens = append(&mut host, array::<i32>(u64::from(capacity))?)?;
        let steps = append(&mut host, array::<i32>(u64::from(capacity) * 4)?)?;
        let positions = append(&mut host, positions)?;
        let ple_rows = append(
            &mut host,
            array::<u32>(u64::from(capacity) * crate::flash::ple::HEADS as u64)?,
        )?;
        let ple = append(
            &mut host,
            array::<f32>(
                u64::from(capacity)
                    * crate::flash::ple::HEADS as u64
                    * crate::flash::ple::HEAD_DIM as u64,
            )?,
        )?;
        let mut raw = [0; arch::GRAPH_BYTES];
        let n = arch::decode_prelude(model, capacity, &mut raw)?;
        let graph_data = Graph::parse(&raw[..n])?;
        let mut offsets = [0; MAX_BUFFERS];
        let device = Layout::from_size_align(
            usize::try_from(graph_data.layout(capacity, &mut offsets)?)
                .map_err(|_| Error::Capacity)?,
            256,
        )
        .map_err(|_| Error::Capacity)?;
        Ok(Self {
            capacity,
            host: host.pad_to_align(),
            device: device.pad_to_align(),
            graph,
            tokens,
            steps,
            positions,
            ple_rows,
            ple,
            planes,
            heads,
            block,
            top_k: g.idx_top_k,
        })
    }
}
/// Prepared row IDs and a destination for the existing PLE source Op.
/// This metadata is no source completion or initialized embedding receipt.
pub(crate) struct NativePleInputs<'a> {
    pub ple_rows: &'a [u32],
    pub ple_output: *mut f32,
}
#[derive(Clone, Copy)]
pub(crate) struct NativeInputFrame<'a> {
    layout: NativeInputLayout,
    rows: u32,
    graph: Graph<'a>,
    cpu: &'a [UnsafeCell<u8>],
    host: MappedRange<'a>,
    device: MappedRange<'a>,
}
impl<'a> NativeInputFrame<'a> {
    /// # Safety
    /// The CPU slice/host Mapping are the same exclusive charged RAM; device
    /// is its charged prelude frame, all MMU-fenced. Prior users have drained.
    /// Hold the Objects, mappings and immutable records through every accepted
    /// reader, including cancellation/error. This performs no upload or launch.
    #[cfg(test)]
    pub unsafe fn initialize(
        layout: NativeInputLayout,
        model: &Model<'_>,
        tokens: &[u32],
        position: u32,
        cpu: &'a mut [u8],
        host: MappedRange<'a>,
        device: MappedRange<'a>,
    ) -> Result<Self> {
        let rows = u32::try_from(tokens.len()).map_err(|_| Error::Capacity)?;
        let end = position.checked_add(rows).ok_or(Error::Invalid)?;
        Self::initialize_positioned(layout, model, tokens, position..end, cpu, host, device)
    }
    /// Original stage_batch token/position records, including contiguous
    /// speculative groups from different Requests. Bank ownership and Commit
    /// remain the batch state owner's responsibility.
    /// # Safety
    /// Same exclusive, fenced storage and retention contract as initialize.
    #[cfg(test)]
    pub unsafe fn initialize_rows(
        layout: NativeInputLayout,
        model: &Model<'_>,
        tokens: &[u32],
        positions: &[u32],
        cpu: &'a mut [u8],
        host: MappedRange<'a>,
        device: MappedRange<'a>,
    ) -> Result<Self> {
        Self::initialize_positioned(
            layout,
            model,
            tokens,
            positions.iter().copied(),
            cpu,
            host,
            device,
        )
    }
    pub(super) unsafe fn initialize_positioned(
        layout: NativeInputLayout,
        model: &Model<'_>,
        tokens: &[u32],
        positions: impl ExactSizeIterator<Item = u32> + Clone,
        cpu: &'a mut [u8],
        host: MappedRange<'a>,
        device: MappedRange<'a>,
    ) -> Result<Self> {
        let rows = u32::try_from(tokens.len()).map_err(|_| Error::Capacity)?;
        if rows == 0
            || rows > layout.capacity
            || positions.len() != tokens.len()
            || tokens
                .iter()
                .any(|&t| i32::try_from(t).is_err() || t >= model.image().description().vocab)
            || cpu.len() != layout.host.size()
            || cpu.as_ptr() as usize % layout.host.align() != 0
        {
            return Err(Error::Invalid);
        }
        let host = range(
            host,
            Span {
                offset: 0,
                bytes: layout.host.size() as u64,
            },
        )?;
        let device = range(
            device,
            Span {
                offset: 0,
                bytes: layout.device.size() as u64,
            },
        )?;
        core::ptr::write_bytes(cpu.as_mut_ptr(), 0, cpu.len());
        let words = core::slice::from_raw_parts_mut(
            cpu.as_mut_ptr()
                .add(layout.steps.offset as usize)
                .cast::<i32>(),
            rows as usize * 4,
        );
        PositionRows::write_iter(words, positions, layout.top_k, layout.block)
            .map_err(|_| Error::Invalid)?;
        let ids = core::slice::from_raw_parts_mut(
            cpu.as_mut_ptr()
                .add(layout.tokens.offset as usize)
                .cast::<i32>(),
            rows as usize,
        );
        for (out, &token) in ids.iter_mut().zip(tokens) {
            *out = token as i32;
        }
        for (plane, heads) in layout.planes.iter().zip(layout.heads) {
            if heads == 0 {
                continue;
            }
            let positions = core::slice::from_raw_parts_mut(
                cpu.as_mut_ptr()
                    .add((layout.positions.offset + plane.offset) as usize)
                    .cast::<i32>(),
                plane.bytes as usize / 4,
            );
            for (out, step) in positions
                .chunks_exact_mut(heads as usize)
                .zip(words.chunks_exact(4))
            {
                out.fill(step[0]);
            }
        }
        let output = core::slice::from_raw_parts_mut(
            cpu.as_mut_ptr().add(layout.graph.offset as usize),
            layout.graph.bytes as usize,
        );
        let n = arch::decode_prelude(model, layout.capacity, output)?;
        let graph = Graph::parse(core::slice::from_raw_parts(output.as_ptr(), n))?;
        Ok(Self {
            layout,
            rows,
            graph,
            cpu: core::slice::from_raw_parts(cpu.as_ptr().cast(), cpu.len()),
            host,
            device,
        })
    }
    /// Immutable admitted CPU records; no device publication is implied.
    pub fn tokens(&self) -> &'a [u32] {
        unsafe {
            core::slice::from_raw_parts(
                self.cpu
                    .as_ptr()
                    .cast::<u8>()
                    .add(self.layout.tokens.offset as usize)
                    .cast(),
                self.rows as usize,
            )
        }
    }
    /// First row's position. A batch's independent positions are in positions().
    pub fn position(&self) -> u32 {
        unsafe {
            self.cpu
                .as_ptr()
                .cast::<u8>()
                .add(self.layout.steps.offset as usize)
                .cast::<u32>()
                .read()
        }
    }
    /// One row's immutable CPU metadata; this grants no device readiness.
    pub fn position_at(&self, row: u32) -> Result<u32> {
        let records = unsafe {
            core::slice::from_raw_parts(
                self.cpu
                    .as_ptr()
                    .cast::<u8>()
                    .add(self.layout.steps.offset as usize)
                    .cast::<[i32; 4]>(),
                self.rows as usize,
            )
        };
        let record = records.get(row as usize).ok_or(Error::Invalid)?;
        u32::try_from(record[0]).map_err(|_| Error::Invalid)
    }
    pub fn rows(&self) -> u32 {
        self.rows
    }
    pub fn graph(&self) -> &Graph<'a> {
        &self.graph
    }
    pub fn arena(&self) -> MappedRange<'a> {
        self.device
    }
    pub fn buffer(&self, index: u32) -> Result<MappedRange<'a>> {
        let mut offsets = [0; MAX_BUFFERS];
        self.graph.layout(self.rows, &mut offsets)?;
        let bytes = self.graph.buffer_bytes(index, self.rows)?;
        range(
            self.device,
            Span {
                offset: offsets[index as usize],
                bytes,
            },
        )
    }
    pub fn residual(&self) -> Result<MappedRange<'a>> {
        self.buffer(arch::window_input::RESIDUAL)
    }
    /// # Safety
    /// The prelude's exact step upload/coherent publication has fenced and its
    /// records remain immutable through every returned PositionRows reader.
    pub unsafe fn positions(&self) -> Result<PositionRows<'a>> {
        let words = core::slice::from_raw_parts(
            self.cpu
                .as_ptr()
                .cast::<u8>()
                .add(self.layout.steps.offset as usize)
                .cast::<i32>(),
            self.rows as usize * 4,
        );
        PositionRows::after_upload(words, self.buffer(arch::window_input::STEPS)?)
            .map_err(|_| Error::Invalid)
    }
    /// Prepare the original lookup rows from these tokens and the two
    /// preceding Request tokens, oldest first (-1 when absent).
    ///
    /// # Safety
    /// Exclusive owner after earlier row/source/Program readers drain. Retain
    /// the frame and these immutable row IDs through the existing Filler source
    /// Op's actual completion and every consuming Program's drainage. Only the
    /// row IDs are written; the returned float destination is not ready data.
    pub unsafe fn prepare_ple(
        &self,
        model: &Model<'_>,
        previous: [i32; 2],
    ) -> Result<NativePleInputs<'a>> {
        let history = self.tokens().iter().scan(previous, |previous, &token| {
            let row = *previous;
            *previous = [previous[1], token as i32];
            Some(row)
        });
        self.prepare_ple_with(model, history)
    }
    /// Strata's per-slot predecessors, oldest first, for each active row.
    /// A Request boundary never inherits the preceding Request's tokens.
    /// Each pair includes earlier proposal rows from that same Request.
    /// # Safety
    /// Same exclusive source/Program retention contract as prepare_ple.
    pub unsafe fn prepare_ple_rows(
        &self,
        model: &Model<'_>,
        previous: &[[i32; 2]],
    ) -> Result<NativePleInputs<'a>> {
        self.prepare_ple_with(model, previous.iter().copied())
    }
    unsafe fn prepare_ple_with(
        &self,
        model: &Model<'_>,
        previous: impl Iterator<Item = [i32; 2]> + Clone,
    ) -> Result<NativePleInputs<'a>> {
        use crate::flash::ple;
        let vocab = model.image().description().vocab;
        if previous.clone().count() != self.rows as usize
            || previous
                .clone()
                .flatten()
                .any(|t| t < -1 || t >= 0 && t as u32 >= vocab)
        {
            return Err(Error::Invalid);
        }
        let pointer = self.cpu.as_ptr().cast::<u8>();
        let tokens = core::slice::from_raw_parts(
            pointer
                .add(self.layout.tokens.offset as usize)
                .cast::<u32>(),
            self.rows as usize,
        );
        let rows = core::slice::from_raw_parts_mut(
            pointer
                .add(self.layout.ple_rows.offset as usize)
                .cast_mut()
                .cast::<u32>(),
            self.rows as usize * ple::HEADS,
        );
        for ((&token, out), previous) in tokens
            .iter()
            .zip(rows.chunks_exact_mut(ple::HEADS))
            .zip(previous)
        {
            let out: &mut [u32; ple::HEADS] = out.try_into().map_err(|_| Error::Invalid)?;
            ple::rows(token as i32, previous, out);
        }
        Ok(NativePleInputs {
            ple_rows: rows,
            ple_output: pointer
                .add(self.layout.ple.offset as usize)
                .cast_mut()
                .cast(),
        })
    }
    pub fn places<'p>(&'p self, base: &'p dyn Places) -> NativeInputPlaces<'p, 'a> {
        NativeInputPlaces { frame: self, base }
    }
}
pub(crate) struct NativeInputPlaces<'p, 'a> {
    frame: &'p NativeInputFrame<'a>,
    base: &'p dyn Places,
}
impl Places for NativeInputPlaces<'_, '_> {
    fn weight(&self, l: u32, r: u32) -> Result<(u64, u64)> {
        self.base.weight(l, r)
    }
    fn state(&self, g: u32) -> Result<(u64, u64)> {
        self.base.state(g)
    }
    fn live(&self, layer: u32, role: u32) -> Result<(u64, u64)> {
        use crate::flash::vocabulary as V;
        let f = self.frame;
        let l = &f.layout;
        let r = match role {
            V::NATIVE_WINDOW_TOKENS => range(f.host, l.tokens)?,
            V::NATIVE_WINDOW_STEPS => range(f.host, l.steps)?,
            V::NATIVE_WINDOW_POSITIONS => range(f.host, l.positions)?,
            V::PLE_INPUT => range(f.host, l.ple)?,
            V::QSA_INDEX_STEPS => f.buffer(arch::window_input::STEPS)?,
            V::QSA_QUERY_POSITIONS => range(f.buffer(arch::window_input::POSITIONS)?, l.planes[0])?,
            V::QSA_KEY_POSITIONS => range(f.buffer(arch::window_input::POSITIONS)?, l.planes[1])?,
            V::QSA_INDEX_POSITIONS => range(f.buffer(arch::window_input::POSITIONS)?, l.planes[2])?,
            V::NATIVE_RESIDUAL | V::MTP_RESIDUAL => f.residual()?,
            _ => return self.base.live(layer, role),
        };
        Ok((r.address(), r.bytes()))
    }
}
#[cfg(test)]
#[path = "native_inputs_tests.rs"]
mod tests;
