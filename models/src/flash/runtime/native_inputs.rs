// SPDX-License-Identifier: MIT
//! Native window records in charged storage, independent of captured ports.
use super::native_frame::append;
use crate::flash::{arch, qsa::PositionRows, Model};
use crate::flash::state::allocation::{array, Span};
use core::{alloc::Layout, cell::{Cell, UnsafeCell}};
use modelos_core::{
    memory::state::transfer::MappedRange,
    model::graph::{Graph, MAX_BUFFERS},
    Error, Result,
};
#[derive(Clone, Copy)]
pub(crate) struct NativeInputLayout {
    pub capacity: u32,
    pub host: Layout,
    pub device: Layout,
    parsed: Span,
    facts: Span,
    tokens: Span,
    steps: Span,
    positions: Span,
    ple_rows: Span,
    pub(crate) ple: Span,
    planes: [Span; 3],
    heads: [u32; 3],
    block: u32,
    top_k: u32,
}
impl NativeInputLayout {
    pub fn new(model: &Model<'_>, capacity: u32) -> Result<Self> {
        let g = model.prompt().weights().geometry();
        let block = model.state.as_ref().map_or_else(
            || u32::try_from(model.live().shape[6]).map_err(|_| Error::Capacity),
            |state| Ok(state.shape().index_shape(0).0),
        )?;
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
        let mut host = Layout::from_size_align(0, 4096).map_err(|_| Error::Capacity)?;
        let parsed = append(&mut host, Layout::new::<[NativeInputShape<'_>; 2]>())?;
        let facts = append(&mut host, Layout::new::<[[[u8; 4]; 4]; 2]>())?;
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
            )?.align_to(4096).map_err(|_| Error::Capacity)?.pad_to_align(),
        )?;
        let graph = Graph::parse(model.architecture(5)?)?;
        let values = [capacity, graph.fact(1)?, graph.fact(2)?, graph.fact(3)?].map(u32::to_le_bytes);
        let graph_data = graph.with_facts(&values);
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
            parsed,
            facts,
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
    /// # Safety
    /// Exclusive, aligned, zeroed storage and the Image are retained through every frame reader.
    pub(crate) unsafe fn initialize_graph(&self, model: &Model<'_>, cpu: &mut [u8]) -> Result<()> {
        let parsed = cpu.as_mut_ptr().add(self.parsed.offset as usize).cast::<NativeInputShape<'_>>();
        let facts = cpu.as_mut_ptr().add(self.facts.offset as usize).cast::<[[u8; 4]; 4]>();
        let graph = Graph::parse(model.architecture(5)?)?;
        let window = model.graph.shape_class(arch::SLOTS_CLASS).ok_or(Error::Invalid)?.passes().next().unwrap().rows.min(self.capacity);
        for (index, capacity) in [self.capacity, window].into_iter().enumerate() {
            let mut layout = *self;
            layout.capacity = capacity;
            let mut offset = 0;
            for (plane, heads) in layout.planes.iter_mut().zip(layout.heads) {
                *plane = Span { offset, bytes: u64::from(capacity) * u64::from(heads) * 4 };
                offset += plane.bytes;
            }
            layout.positions.bytes = offset;
            facts.add(index).write([capacity, graph.fact(1)?, graph.fact(2)?, graph.fact(3)?].map(u32::to_le_bytes));
            let graph = graph.with_facts(&*facts.add(index));
            let mut offsets = [0; MAX_BUFFERS];
            graph.layout(capacity, &mut offsets)?;
            parsed.add(index).write(NativeInputShape {
                layout, graph, offsets: UnsafeCell::new(offsets), rows: Cell::new(capacity), ple: Cell::new(None),
            });
        }
        Ok(())
    }
}
/// Prepared row IDs and a destination for the round's PLE reads.
/// This metadata is no source completion or initialized embedding receipt.
pub(crate) struct NativePleInputs<'a> {
    pub ple_rows: &'a [u32],
    pub ple_output: &'a mut [f32],
}
struct NativeInputShape<'a> {
    layout: NativeInputLayout,
    graph: Graph<'a>,
    offsets: UnsafeCell<[u64; MAX_BUFFERS]>,
    rows: Cell<u32>,
    ple: Cell<Option<u64>>,
}
#[derive(Clone, Copy)]
pub(crate) struct NativeInputFrame<'a> {
    shape: &'a NativeInputShape<'a>,
    shapes: &'a [NativeInputShape<'a>; 2],
    rows: u32,
    cpu: &'a [UnsafeCell<u8>],
    host: MappedRange<'a>,
    device: MappedRange<'a>,
}
impl<'a> NativeInputFrame<'a> {
    /// # Safety
    /// Retain this alias's reservation, source Object and fault service through
    /// every reader of either shape, and bind only before those readers start.
    pub(crate) unsafe fn bind_ple_alias(&self, range: MappedRange<'a>) {
        for shape in self.shapes { shape.ple.set(Some(range.address())); }
    }
    /// # Safety
    /// The fixed graph is initialized and all charged mappings and CPU aliases
    /// belong to this layout. Retain them and the Image through every frame reader.
    pub(crate) unsafe fn bind(
        layout: NativeInputLayout,
        cpu: &'a [UnsafeCell<u8>],
        host: MappedRange<'a>,
        device: MappedRange<'a>,
    ) -> Self {
        let shapes = &*cpu.as_ptr().cast::<u8>().add(layout.parsed.offset as usize).cast::<[NativeInputShape<'a>; 2]>();
        Self { shape: &shapes[0], shapes, rows: 0, cpu, host, device }
    }

    /// # Safety
    /// Exclusive owner after all previous input readers have drained. Each
    /// admitted token has one position; retain the records through the Step.
    pub(crate) unsafe fn stage(
        &self,
        tokens: &[u32],
        capacity: u32,
        positions: impl ExactSizeIterator<Item = u32>,
    ) -> Result<Self> {
        let shape = &self.shapes[usize::from(capacity != self.shapes[0].layout.capacity)];
        let layout = &shape.layout;
        let cpu = self.cpu.as_ptr().cast::<u8>().cast_mut();
        let rows = tokens.len() as u32;
        let words = core::slice::from_raw_parts_mut(
            cpu
                .add(layout.steps.offset as usize)
                .cast::<i32>(),
            rows as usize * 4,
        );
        PositionRows::write_iter(words, positions, layout.top_k, layout.block);
        let ids = core::slice::from_raw_parts_mut(
            cpu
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
                cpu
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
        if shape.rows.get() != rows {
            shape.graph.layout(rows, &mut *shape.offsets.get())?;
            shape.rows.set(rows);
        }
        Ok(Self { rows, shape, ..*self })
    }
    /// Immutable admitted CPU records; no device publication is implied.
    pub fn tokens(&self) -> &'a [u32] {
        unsafe {
            core::slice::from_raw_parts(
                self.cpu
                    .as_ptr()
                    .cast::<u8>()
                    .add(self.shape.layout.tokens.offset as usize)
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
                .add(self.shape.layout.steps.offset as usize)
                .cast::<u32>()
                .read()
        }
    }
    /// One row's immutable CPU metadata; this grants no device readiness.
    pub fn position_at(&self, row: u32) -> u32 {
        unsafe {
            self.cpu
                .as_ptr()
                .cast::<u8>()
                .add(self.shape.layout.steps.offset as usize)
                .cast::<[u32; 4]>()
                .add(row as usize)
                .read()[0]
        }
    }
    pub fn rows(&self) -> u32 {
        self.rows
    }
    pub fn graph(&self) -> &Graph<'a> {
        &self.shape.graph
    }
    pub fn arena(&self) -> MappedRange<'a> {
        self.device
    }
    pub fn buffer(&self, index: u32) -> Result<MappedRange<'a>> {
        let bytes = self.shape.graph.buffer_bytes(index, self.rows)?;
        let offset = unsafe { (*self.shape.offsets.get())[index as usize] };
        Ok(self.device.sub(offset, bytes))
    }
    pub fn residual(&self) -> Result<MappedRange<'a>> {
        self.buffer(arch::window_input::RESIDUAL)
    }
    /// # Safety
    /// The prelude's exact step upload/coherent publication has fenced and its
    /// records remain immutable through every returned PositionRows reader.
    pub unsafe fn positions(&self) -> Result<PositionRows<'a>> {
        Ok(self.position_rows(self.buffer(arch::window_input::STEPS)?))
    }
    /// # Safety
    /// These coherent records are immutable through the prompt Program.
    pub unsafe fn coherent_positions(&self) -> PositionRows<'a> {
        self.position_rows(self.host.sub(self.shape.layout.steps.offset, self.shape.layout.steps.bytes))
    }
    unsafe fn position_rows(&self, range: MappedRange<'a>) -> PositionRows<'a> {
        let words = core::slice::from_raw_parts(
            self.cpu
                .as_ptr()
                .cast::<u8>()
                .add(self.shape.layout.steps.offset as usize)
                .cast::<i32>(),
            self.rows as usize * 4,
        );
        PositionRows::after_upload(words, range)
    }
    /// Prepare Strata's per-slot predecessors, oldest first, for each active
    /// row. A Request boundary never inherits the preceding Request's tokens.
    /// Each pair includes earlier proposal rows from that same Request.
    /// # Safety
    /// Exclusive owner after earlier row/source/Program readers drain. Retain
    /// the frame and these immutable row IDs through the existing Filler source
    /// Op's actual completion and every consuming Program's drainage. Only the
    /// row IDs are written; the returned float destination is not ready data.
    /// `previous` supplies exactly one admitted predecessor pair per row.
    pub unsafe fn prepare_ple_with(
        &self,
        previous: impl Iterator<Item = [i32; 2]>,
    ) -> NativePleInputs<'a> {
        use crate::flash::ple;
        let pointer = self.cpu.as_ptr().cast::<u8>();
        let tokens = core::slice::from_raw_parts(
            pointer
                .add(self.shape.layout.tokens.offset as usize)
                .cast::<u32>(),
            self.rows as usize,
        );
        let rows = core::slice::from_raw_parts_mut(
            pointer
                .add(self.shape.layout.ple_rows.offset as usize)
                .cast_mut()
                .cast::<[u32; ple::HEADS]>(),
            self.rows as usize,
        );
        for ((&token, out), previous) in tokens
            .iter()
            .zip(rows.iter_mut())
            .zip(previous)
        {
            ple::rows(token as i32, previous, out);
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        NativePleInputs {
            ple_rows: rows.as_flattened(),
            ple_output: core::slice::from_raw_parts_mut(
                pointer.add(self.shape.layout.ple.offset as usize).cast_mut().cast(),
                self.shape.layout.ple.bytes as usize / 4),
        }
    }
    /// The live range this frame holds for a role, or None for another frame's role.
    pub fn live(&self, role: u32) -> Result<Option<MappedRange<'a>>> {
        use crate::flash::vocabulary as V;
        let (f, l) = (self, &self.shape.layout);
        let r = match role {
            V::NATIVE_WINDOW_TOKENS | V::PROMPT_TOKENS => f.host.sub(l.tokens.offset, l.tokens.bytes),
            V::NATIVE_WINDOW_STEPS => f.host.sub(l.steps.offset, l.steps.bytes),
            V::NATIVE_WINDOW_POSITIONS | V::PROMPT_POSITIONS => f.host.sub(l.positions.offset, l.positions.bytes),
            V::PLE_INPUT => {
                let source = f.host.sub(l.ple.offset, l.ple.bytes);
                f.shape.ple.get().map_or(source, |va| unsafe { source.alias(va) })
            }
            V::QSA_INDEX_STEPS => f.buffer(arch::window_input::STEPS)?,
            V::QSA_QUERY_POSITIONS => f.buffer(arch::window_input::POSITIONS)?.sub(l.planes[0].offset, l.planes[0].bytes),
            V::QSA_KEY_POSITIONS => f.buffer(arch::window_input::POSITIONS)?.sub(l.planes[1].offset, l.planes[1].bytes),
            V::QSA_INDEX_POSITIONS => f.buffer(arch::window_input::POSITIONS)?.sub(l.planes[2].offset, l.planes[2].bytes),
            V::NATIVE_RESIDUAL | V::MTP_RESIDUAL => f.residual()?,
            _ => return Ok(None),
        };
        Ok(Some(r))
    }
}
#[cfg(test)]
#[path = "native_inputs_tests.rs"]
mod tests;
