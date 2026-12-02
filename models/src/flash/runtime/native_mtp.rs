// SPDX-License-Identifier: MIT
//! Charged one-row MTP arguments over the common graph/Program/copy path.
use super::{
    composition::Span,
    native_frame::{append, array},
    NativeWindowFrame,
};
use crate::flash::{
    arch, native_mtp_front,
    vocabulary as V, Model,
};
use core::{alloc::Layout, cell::UnsafeCell};
use modelos_core::{
    gpu::page_tables::Mapping,
    memory::state::transfer::MappedRange,
    model::graph::{Graph, Operand, Places, Writer, MAX_BUFFERS},
    Error, Result, Work,
};

#[derive(Clone, Copy)]
pub struct NativeMtpLayout {
    pub units: u32,
    pub capacity: u32,
    pub outputs: u32,
    pub host: Layout,
    pub device: Layout,
    graph: Span,
    parsed: Span,
    counter: Span,
    work: Span,
    records: Span,
    tail_records: Span,
    bounds: Span,
    row: Span,
    zero: Span,
    proposals: Span,
    probabilities: Span,
    arena: Span,
    fixup: Span,
    ids: Span,
    next_residual: Span,
    next_token: Span,
    heads: u32,
    wide: u32,
    streams: u32,
}
impl NativeMtpLayout {
    pub fn new(model: &Model<'_>, units: u32, capacity: u32, outputs: u32) -> Result<Self> {
        if outputs == 0 || outputs > i32::MAX as u32 {
            return Err(Error::Invalid);
        }
        let g = model
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        let mut raw = [0; arch::GRAPH_BYTES];
        let (n, counter) = NativeMtpFrame::record_graph(model, units, capacity, &mut raw)?;
        let graph_data = Graph::parse(&raw[..n])?;
        let mut offsets = [0; MAX_BUFFERS];
        let empty = Layout::from_size_align(0, 256).map_err(|_| Error::Capacity)?;
        let mut host = empty;
        let graph = append(&mut host, array::<u8>(arch::GRAPH_BYTES as u64)?)?;
        let parsed = append(&mut host, Layout::new::<Graph<'_>>())?;
        let mut work = append(&mut host, array::<Work>((2 * super::MAX_WINDOW) as u64)?)?;
        work.bytes /= (2 * super::MAX_WINDOW) as u64;
        let mut records = append(&mut host, array::<i32>((u64::from(g.heads) + 5) * (2 * super::MAX_WINDOW) as u64)?)?;
        records.bytes /= (2 * super::MAX_WINDOW) as u64;
        let tail_records = append(&mut host, array::<i32>((u64::from(g.heads) + 5) * (2 * super::MAX_WINDOW) as u64)?)?;
        let mut bounds = append(&mut host, array::<[i32; 4]>((2 * super::MAX_WINDOW) as u64)?)?;
        bounds.bytes /= (2 * super::MAX_WINDOW) as u64;
        let row = append(&mut host, Layout::new::<i32>())?;
        let zero = append(&mut host, Layout::new::<u32>())?;
        let proposals = append(&mut host, array::<i32>(u64::from(outputs))?)?;
        let probabilities = append(&mut host, array::<f32>(u64::from(outputs))?)?;
        let mut device = empty;
        let arena = append(
            &mut device,
            array::<u8>(graph_data.layout(1, &mut offsets)?)?,
        )?;
        let counter = Span { offset: arena.offset + offsets[counter as usize], bytes: 4 };
        // Same original stream-k fixup extent as CompositionLayout.
        let mut fixup_bytes = 0;
        for i in 0..model.prompt().mmq_rows() {
            let k = model.prompt().mmq(i).map_err(|_| Error::Invalid)?;
            let n = u64::from(units)
                .checked_mul(u64::from(k.i))
                .and_then(|n| n.checked_mul(u64::from(k.j)))
                .and_then(|n| n.checked_mul(4))
                .ok_or(Error::Capacity)?;
            fixup_bytes = fixup_bytes.max(n);
        }
        let fixup = append(&mut device, array::<u8>(fixup_bytes)?)?;
        let ids = append(&mut device, array::<i32>(u64::from(capacity))?)?;
        let wide = g.n.checked_mul(g.hc).ok_or(Error::Capacity)?;
        let next_residual = append(&mut device, array::<f32>(u64::from(wide))?)?;
        let next_token = append(&mut device, Layout::new::<i32>())?;
        Ok(Self {
            units,
            capacity,
            outputs,
            host: host.pad_to_align(),
            device: device.pad_to_align(),
            graph,
            parsed,
            counter,
            work,
            records,
            tail_records,
            bounds,
            row,
            zero,
            proposals,
            probabilities,
            arena,
            fixup,
            ids,
            next_residual,
            next_token,
            heads: g.heads,
            wide,
            streams: g.hc,
        })
    }

    /// Initialize immutable pass graphs once in the activation's charged RAM.
    ///
    /// # Safety
    /// Exclusive, correctly aligned storage for this exact model/layout, before
    /// any pass graph or data port is borrowed. Retain it through retirement.
    pub(crate) unsafe fn initialize(&self, model: &Model<'_>, cpu: &mut [u8]) -> Result<()> {
        core::ptr::write_bytes(cpu.as_mut_ptr(), 0, cpu.len());
        let parsed = cpu.as_mut_ptr().add(self.parsed.offset as usize).cast::<Graph<'_>>();
        let output = &mut cpu[self.graph.offset as usize..][..self.graph.bytes as usize];
        let (n, _) = NativeMtpFrame::record_graph(model, self.units, self.capacity, output)?;
        let graph = Graph::parse(&output[..n])?;
        parsed.write(graph);
        Ok(())
    }
}

/// Either the target's selected raw residual/token or a fenced prior draft's
/// chain outputs. No captured Rin_/token address is inferred.
/// The token can remain on device. Work.token initializes seed_input only;
/// an explicit input token is authoritative for the GPU input branch.
#[derive(Clone, Copy)]
pub(crate) struct NativeMtpInput<'a> {
    pub residual: MappedRange<'a>,
    pub token: MappedRange<'a>,
}
impl<'a> NativeMtpInput<'a> {
    /// The selected target row's raw HC residual and head ID, with its cell
    /// position. These are views only: the caller orders the target producer
    /// before its MTP consumer on the same Step and retains both frames.
    /// Earlier accepted rows can use the same adapter for front-only catch-up.
    pub fn from_target(window: &NativeWindowFrame<'a>, row: u32) -> Result<(u32, Self)> {
        let rows = window.inputs().rows();
        if row >= rows {
            return Err(Error::Invalid);
        }
        let position = window.inputs().position_at(row)?;
        let residual = window.inputs().residual()?;
        let stride = residual.bytes() / u64::from(rows);
        let residual = residual.sub(u64::from(row) * stride, stride)?;
        let token = window.head_buffer(arch::decode_head_buffer::IDS)?.sub(u64::from(row) * 4, 4)?;
        Ok((position, Self { residual, token }))
    }
}
pub(crate) struct NativeMtpFrame<'a> {
    layout: NativeMtpLayout,
    graph: Graph<'a>,
    cpu: &'a [UnsafeCell<u8>],
    host: MappedRange<'a>,
    device: MappedRange<'a>,
    output: u32,
}
impl<'a> NativeMtpFrame<'a> {
    /// # Safety
    /// CPU and host are the exact exclusive charged coherent RAM; device is
    /// its charged MMU-fenced workspace, for this immutable Model/layout.
    /// row is below 2*MAX_WINDOW and selects disjoint Work/record/bounds storage.
    /// This layout's immutable graphs were initialized at activation. Previous
    /// data readers/writers/Commit have drained; retained graph views may remain.
    /// Keep all storage through accepted uses, including cancellation and
    /// error. This prepares CPU records only: the recorded iota/counter
    /// copy must execute before their device readers. State version staging/rollback stays with Memory.
    pub unsafe fn bind(
        mut layout: NativeMtpLayout,
        work: Work,
        row: u32,
        output: u32,
        cpu: &'a [UnsafeCell<u8>],
        host: MappedRange<'a>,
        device: MappedRange<'a>,
    ) -> Result<Self> {
        for span in [&mut layout.work, &mut layout.records, &mut layout.bounds] {
            span.offset += u64::from(row) * span.bytes;
        }
        let graph = cpu.as_ptr().cast::<u8>().add(layout.parsed.offset as usize).cast::<Graph<'a>>().read();
        Self { layout, graph, cpu, host, device, output }.advance(work)
    }
    /// Stage this input row without touching immutable graphs or earlier outputs.
    /// The publisher reads only proposal cells written by this round.
    ///
    /// # Safety
    /// Prior frame readers drained. Retain the same charged CPU/host/device
    /// aliases through the next Program, including cancellation and recovery.
    pub unsafe fn advance(self, work: Work) -> Result<Self> {
        let layout = self.layout;
        let base = self.cpu.as_ptr().cast::<u8>().cast_mut();
        base.add(layout.work.offset as usize).cast::<Work>().write(work);
        let records = core::slice::from_raw_parts_mut(
            base.add(layout.records.offset as usize).cast::<i32>(), layout.records.bytes as usize / 4,
        );
        V::write_mtp_records(records, &[work.token], work.position, layout.heads)
            .map_err(|_| Error::Invalid)?;
        base.add(layout.bounds.offset as usize).cast::<[i32; 4]>()
            .write([0, 1, 0, layout.streams as i32]);
        Ok(self)
    }

    /// Build one fixed graph. The head writes row zero of its bound output;
    /// each recorded part binds that port to its own logical proposal cell.
    fn record_graph(
        model: &Model<'_>,
        units: u32,
        capacity: u32,
        output: &mut [u8],
    ) -> Result<(usize, u32)> {
        let (n, ports) = native_mtp_front::draft_forward(model, units, capacity, 0, output)?;
        let mut writer = Writer::<0, 49, 40, 4096>::new([]);
        // Original library iota initializes the full dense row, independently
        // of E9's four hidden-stream MMQ indices. This frame uses dense IDs.
        writer.stage(
            "mtp_identity",
            0,
            0,
            0,
            0,
            arch::segment::MTP_SETUP,
            &[
                Operand {
                    kind: Operand::CONSTANT,
                    index: capacity,
                },
                Operand {
                    kind: Operand::LIVE,
                    index: V::NATIVE_MTP_IDS,
                },
            ],
        )?;
        let mut buffers = [Operand::default(); 49];
        writer.append(&Graph::parse(&output[..n])?, &[], &mut buffers)?;
        let n = writer.finish(output)?;
        Ok((n, buffers[ports.top_scratch as usize].index))
    }

    pub fn layout(&self) -> NativeMtpLayout {
        self.layout
    }
    pub fn graph(&self) -> &Graph<'a> {
        &self.graph
    }
    pub fn arena(&self) -> Result<MappedRange<'a>> {
        self.device.sub(self.layout.arena.offset, self.layout.arena.bytes).map_err(Error::from)
    }
    pub fn work(&self) -> &'a [Work] {
        unsafe {
            core::slice::from_raw_parts(
                self.cpu
                    .as_ptr()
                    .cast::<u8>()
                    .add(self.layout.work.offset as usize)
                    .cast(),
                1,
            )
        }
    }
    pub fn counter_copy(&self) -> Result<[modelos_core::gpu::program::CopyOperands; 1]> {
        Ok([modelos_core::gpu::program::CopyOperands {
            source: self.host.sub(self.layout.zero.offset, self.layout.zero.bytes)?.address(),
            destination: self.device.sub(self.layout.counter.offset, self.layout.counter.bytes)?.address(),
            bytes: 4,
        }])
    }
    pub fn chain_input(&self) -> Result<NativeMtpInput<'a>> {
        Ok(NativeMtpInput {
            residual: self.device.sub(self.layout.next_residual.offset, self.layout.next_residual.bytes)?,
            token: self.device.sub(self.layout.next_token.offset, self.layout.next_token.bytes)?,
        })
    }
    /// Stage all possible accepted-prefix positions, before the GPU chooses one.
    /// The same row-major table supplies each draft's step and rotary positions.
    /// # Safety
    /// Previous readers drained; retain these records through the whole Program.
    pub(in crate::flash) unsafe fn tail_records(&self, position: u32) -> Result<MappedRange<'a>> {
        let span = self.layout.tail_records;
        let cells = core::slice::from_raw_parts_mut(
            self.cpu.as_ptr().cast::<u8>().cast_mut().add(span.offset as usize).cast::<i32>(),
            span.bytes as usize / 4,
        );
        for (row, record) in cells.chunks_exact_mut(self.layout.heads as usize + 5).enumerate() {
            V::write_mtp_records(record, &[0], position + row as u32, self.layout.heads)
                .map_err(|_| Error::Invalid)?;
        }
        self.host.sub(span.offset, span.bytes).map_err(Error::from)
    }
    pub(in crate::flash) fn records(&self) -> Result<MappedRange<'a>> {
        self.host.sub(self.layout.records.offset, self.layout.records.bytes).map_err(Error::from)
    }
    /// Use the admitted CPU token for a known-input row; the raw hidden
    /// source is still the actual target/previous-draft residual.
    pub fn seed_input(&self, residual: MappedRange<'a>) -> Result<NativeMtpInput<'a>> {
        Ok(NativeMtpInput {
            residual,
            token: self.host.sub(self.layout.records.offset, 4)?,
        })
    }
    pub fn places<'p, 'image>(
        &'p self,
        model: &Model<'image>,
        operands: &'a [&'a Mapping],
        input: NativeMtpInput<'a>,
    ) -> Result<NativeMtpPlaces<'p, 'a>> {
        let input = NativeMtpInput {
            residual: input.residual.head(u64::from(self.layout.wide) * 4)
                .map_err(|_| Error::Invalid)?,
            token: input.token.head(4).map_err(|_| Error::Invalid)?,
        };
        let mut tensors = [model.draft_tensor(0, operands)?; 10];
        for (i, tensor) in tensors.iter_mut().enumerate().skip(1) {
            *tensor = model.draft_tensor(i as u32, operands)?;
        }
        Ok(NativeMtpPlaces {
            frame: self,
            input,
            tensors,
        })
    }
    /// # Safety
    /// The exact producer Step wrote its logical proposal cells and completed;
    /// no writer or reset overlaps these reads. This accessor
    /// alone proves neither that a slot was produced nor that it was kept.
    pub unsafe fn output(&self, index: u32) -> Result<(u32, f32)> {
        let base = self.cpu.as_ptr().cast::<u8>();
        let token = base
            .add(self.layout.proposals.offset as usize)
            .cast::<u32>()
            .add(index as usize)
            .read_volatile();
        let probability = base
            .add(self.layout.probabilities.offset as usize)
            .cast::<f32>()
            .add(index as usize)
            .read_volatile();
        Ok((token, probability))
    }
}
pub(crate) struct NativeMtpPlaces<'p, 'a> {
    frame: &'p NativeMtpFrame<'a>,
    input: NativeMtpInput<'a>,
    tensors: [MappedRange<'a>; 10],
}
impl Places for NativeMtpPlaces<'_, '_> {
    fn weight(&self, _: u32, role: u32) -> Result<(u64, u64)> {
        let r = self.tensors.get(role as usize).ok_or(Error::Invalid)?;
        Ok((r.address(), r.bytes()))
    }
    fn live(&self, _: u32, role: u32) -> Result<(u64, u64)> {
        let f = self.frame;
        let l = &f.layout;
        let r = match role {
            V::MTP_NEXT_TOKENS => self.input.token,
            V::MTP_RESIDUAL => self.input.residual,
            V::MTP_BOUNDS => f.host.sub(l.bounds.offset, l.bounds.bytes)?,
            V::MTP_MMQ_FIXUP => f.device.sub(l.fixup.offset, l.fixup.bytes)?,
            V::NATIVE_MTP_IDS => f.device.sub(l.ids.offset, l.ids.bytes)?,
            V::NATIVE_MTP_ROW => f.host.sub(l.row.offset, l.row.bytes)?,
            V::NATIVE_WINDOW_STEPS => f.host.sub(l.records.offset + 4, 16)?,
            V::NATIVE_WINDOW_POSITIONS => f.host.sub(l.records.offset + 20, u64::from(l.heads) * 4)?,
            V::NATIVE_MTP_NEXT_RESIDUAL => f.device.sub(l.next_residual.offset, l.next_residual.bytes)?,
            V::NATIVE_MTP_NEXT_TOKEN => f.device.sub(l.next_token.offset, l.next_token.bytes)?,
            V::NATIVE_MTP_OUTPUT => f.host.sub(l.proposals.offset + u64::from(f.output) * 4, 4)?,
            V::NATIVE_MTP_PROBABILITY => f.host.sub(l.probabilities.offset + u64::from(f.output) * 4, 4)?,
            _ => return Err(Error::Invalid),
        };
        Ok((r.address(), r.bytes()))
    }
}

#[cfg(test)]
#[path = "native_mtp_tests.rs"]
mod tests;
