// SPDX-License-Identifier: MIT
//! Charged one-row MTP arguments over the common graph/Program/copy path.
use super::{
    composition::Span,
    native_frame::{append, array, range},
    NativeWindowFrame,
};
use crate::flash::{
    arch,
    program::{self, Program, Registry},
    vocabulary as V, Model,
};
use core::{alloc::Layout, cell::UnsafeCell};
use modelos_core::{
    gpu::{self, execution::Key, page_tables::Mapping, program::Storage},
    image::BankBinding,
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
    graph_info: Span,
    work: Span,
    records: Span,
    bounds: Span,
    row: Span,
    zero: Span,
    proposals: Span,
    probabilities: Span,
    result: Span,
    probability: Span,
    arena: Span,
    fixup: Span,
    ids: Span,
    next_residual: Span,
    next_token: Span,
    heads: u32,
    wide: u32,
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
        let (n, _) = arch::draft_forward(model, units, capacity, 0, &mut raw)?;
        let graph_data = Graph::parse(&raw[..n])?;
        let mut offsets = [0; MAX_BUFFERS];
        let empty = Layout::from_size_align(0, 256).map_err(|_| Error::Capacity)?;
        let mut host = empty;
        let graph = append(&mut host, array::<u8>(arch::GRAPH_BYTES as u64)?)?;
        let graph_info = append(&mut host, Layout::new::<[u32; 2]>())?;
        let work = append(&mut host, Layout::new::<Work>())?;
        let records = append(&mut host, array::<i32>(u64::from(g.heads) + 5)?)?;
        let bounds = append(&mut host, Layout::new::<[i32; 4]>())?;
        let row = append(&mut host, Layout::new::<i32>())?;
        let zero = append(&mut host, Layout::new::<u32>())?;
        let proposals = append(&mut host, array::<i32>(u64::from(outputs))?)?;
        let probabilities = append(&mut host, array::<f32>(u64::from(outputs))?)?;
        let result = append(&mut host, Layout::new::<u32>())?;
        let probability = append(&mut host, Layout::new::<f32>())?;
        let mut device = empty;
        let arena = append(
            &mut device,
            array::<u8>(graph_data.layout(1, &mut offsets)?)?,
        )?;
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
            graph_info,
            work,
            records,
            bounds,
            row,
            zero,
            proposals,
            probabilities,
            result,
            probability,
            arena,
            fixup,
            ids,
            next_residual,
            next_token,
            heads: g.heads,
            wide,
        })
    }

    /// Initialize immutable pass graphs once in the activation's charged RAM.
    ///
    /// # Safety
    /// Exclusive, correctly aligned storage for this exact model/layout, before
    /// any pass graph or data port is borrowed. Retain it through retirement.
    pub(crate) unsafe fn initialize(&self, model: &Model<'_>, cpu: &mut [u8]) -> Result<()> {
        if cpu.len() != self.host.size() || cpu.as_ptr() as usize % self.host.align() != 0 {
            return Err(Error::Invalid);
        }
        core::ptr::write_bytes(cpu.as_mut_ptr(), 0, cpu.len());
        let cpu = core::slice::from_raw_parts(cpu.as_ptr().cast::<UnsafeCell<u8>>(), cpu.len());
        NativeMtpFrame::record_graph(*self, model, cpu)?;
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
        let residual = range(
            residual,
            Span {
                offset: u64::from(row) * stride,
                bytes: stride,
            },
        )?;
        let token = range(
            window.head_buffer(arch::decode_head_buffer::IDS)?,
            Span {
                offset: u64::from(row) * 4,
                bytes: 4,
            },
        )?;
        Ok((position, Self { residual, token }))
    }
}
pub(crate) struct NativeMtpFrame<'a> {
    layout: NativeMtpLayout,
    graph: Graph<'a>,
    top_scratch: u32,
    cpu: &'a [UnsafeCell<u8>],
    host: MappedRange<'a>,
    device: MappedRange<'a>,
}
impl<'a> NativeMtpFrame<'a> {
    /// # Safety
    /// CPU and host are the exact exclusive charged coherent RAM; device is
    /// its charged MMU-fenced workspace, for this immutable Model/layout.
    /// This layout's immutable graphs were initialized at activation. Previous
    /// data readers/writers/Commit have drained; retained graph views may remain.
    /// Keep all storage through accepted uses, including cancellation/error/
    /// quarantine. This prepares CPU records only: the recorded iota/counter
    /// copy must execute before their device readers. State version staging/rollback stays with Memory.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bind(
        layout: NativeMtpLayout,
        model: &Model<'_>,
        work: Work,
        draft: u32,
        cpu: &'a [UnsafeCell<u8>],
        host: MappedRange<'a>,
        device: MappedRange<'a>,
    ) -> Result<Self> {
        if work.count != 1
            || work.position >= layout.capacity
            || draft >= layout.outputs
            || work.token >= model.image().description().vocab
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
        // Only the data tail is mutable between Steps. Never clear or rebuild
        // graph bytes that a retained Program may still name.
        core::ptr::write_bytes(
            cpu.as_ptr()
                .cast::<u8>()
                .cast_mut()
                .add(layout.work.offset as usize),
            0,
            cpu.len() - layout.work.offset as usize,
        );
        let (graph, top_scratch) = Self::arguments(layout, model, work, draft, cpu)?;
        Ok(Self {
            layout,
            graph,
            top_scratch,
            cpu,
            host,
            device,
        })
    }
    /// Advance this same chain without clearing its earlier proposal slots.
    /// For a fresh chain use bind, which clears only mutable CPU data.
    ///
    /// # Safety
    /// The preceding producer Program and all readers of this frame have
    /// drained. Graph bytes remain immutable across advances; Work and row
    /// records are this frame's mutable data ports. CPU/host/device remain
    /// the same charged aliases for this Model. Retain them through
    /// the next Program on the same open Step, including cancellation/recovery.
    pub unsafe fn advance(mut self, model: &Model<'_>, work: Work, draft: u32) -> Result<Self> {
        let (graph, top_scratch) = Self::arguments(self.layout, model, work, draft, self.cpu)?;
        self.graph = graph;
        self.top_scratch = top_scratch;
        Ok(self)
    }
    unsafe fn arguments(
        layout: NativeMtpLayout,
        model: &Model<'_>,
        work: Work,
        draft: u32,
        cpu: &'a [UnsafeCell<u8>],
    ) -> Result<(Graph<'a>, u32)> {
        if work.count != 1
            || work.position >= layout.capacity
            || draft >= layout.outputs
            || work.token >= model.image().description().vocab
        {
            return Err(Error::Invalid);
        }
        let base = cpu.as_ptr().cast::<u8>().cast_mut();
        base.add(layout.work.offset as usize)
            .cast::<Work>()
            .write(work);
        let records = core::slice::from_raw_parts_mut(
            base.add(layout.records.offset as usize).cast::<i32>(),
            layout.records.bytes as usize / 4,
        );
        V::write_mtp_records(records, &[work.token], work.position, layout.heads)
            .map_err(|_| Error::Invalid)?;
        let hc = model
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?
            .hc;
        base.add(layout.bounds.offset as usize)
            .cast::<[i32; 4]>()
            .write([0, 1, 0, hc as i32]);
        let [bytes, top_scratch] = base
            .add(layout.graph_info.offset as usize)
            .cast::<[u32; 2]>()
            .read();
        if bytes == 0 || bytes as usize > arch::GRAPH_BYTES {
            return Err(Error::State);
        }
        let graph = Graph::parse(core::slice::from_raw_parts(
            base.add(layout.graph.offset as usize),
            bytes as usize,
        ))?;
        Ok((graph, top_scratch))
    }

    /// Build one fixed graph. The GPU always writes result port zero;
    /// fenced owner publication chooses the logical proposal slot.
    unsafe fn record_graph(
        layout: NativeMtpLayout,
        model: &Model<'_>,
        cpu: &'a [UnsafeCell<u8>],
    ) -> Result<()> {
        let base = cpu.as_ptr().cast::<u8>().cast_mut();
        let mut raw = [0; arch::GRAPH_BYTES];
        let (n, ports) = arch::draft_forward(model, layout.units, layout.capacity, 0, &mut raw)?;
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
                    index: layout.capacity,
                },
                Operand {
                    kind: Operand::LIVE,
                    index: V::NATIVE_MTP_IDS,
                },
            ],
        )?;
        let mut buffers = [Operand::default(); 49];
        writer.append(&Graph::parse(&raw[..n])?, &[], &mut buffers)?;
        let output = core::slice::from_raw_parts_mut(
            base.add(layout.graph.offset as usize),
            arch::GRAPH_BYTES,
        );
        let n = writer.finish(output)?;
        let graph = Graph::parse(core::slice::from_raw_parts(output.as_ptr(), n))?;
        if graph.layout(1, &mut [0; MAX_BUFFERS])? > layout.arena.bytes {
            return Err(Error::Capacity);
        }
        base.add(layout.graph_info.offset as usize)
            .cast::<[u32; 2]>()
            .write([
                u32::try_from(n).map_err(|_| Error::Capacity)?,
                buffers[ports.top_scratch as usize].index,
            ]);
        Ok(())
    }
    pub fn layout(&self) -> NativeMtpLayout {
        self.layout
    }
    #[cfg(test)]
    pub fn graph(&self) -> &Graph<'a> {
        &self.graph
    }
    pub fn arena(&self) -> Result<MappedRange<'a>> {
        range(self.device, self.layout.arena)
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
    pub fn buffer(&self, index: u32) -> Result<MappedRange<'a>> {
        let mut offsets = [0; MAX_BUFFERS];
        self.graph.layout(1, &mut offsets)?;
        range(
            self.arena()?,
            Span {
                offset: *offsets.get(index as usize).ok_or(Error::Invalid)?,
                bytes: self.graph.buffer_bytes(index, 1)?,
            },
        )
    }
    pub fn counter_copy(&self) -> Result<[(u64, u64, u64); 1]> {
        Ok([(
            range(self.host, self.layout.zero)?.address(),
            self.buffer(self.top_scratch)?.address(),
            4,
        )])
    }
    pub fn chain_input(&self) -> Result<NativeMtpInput<'a>> {
        Ok(NativeMtpInput {
            residual: range(self.device, self.layout.next_residual)?,
            token: range(self.device, self.layout.next_token)?,
        })
    }
    /// Use the admitted CPU token for a known-input row; the raw hidden
    /// source is still the actual target/previous-draft residual.
    pub fn seed_input(&self, residual: MappedRange<'a>) -> Result<NativeMtpInput<'a>> {
        Ok(NativeMtpInput {
            residual,
            token: range(
                self.host,
                Span {
                    offset: self.layout.records.offset,
                    bytes: 4,
                },
            )?,
        })
    }
    pub fn places<'p, 'image>(
        &'p self,
        model: &Model<'image>,
        operands: &[&'a Mapping],
        input: NativeMtpInput<'a>,
    ) -> Result<NativeMtpPlaces<'p, 'a>> {
        let input = NativeMtpInput {
            residual: crate::flash::program::view(input.residual, u64::from(self.layout.wide) * 4)
                .map_err(|_| Error::Invalid)?,
            token: crate::flash::program::view(input.token, 4).map_err(|_| Error::Invalid)?,
        };
        let weights = model.prompt().weights();
        let tensor = |role| -> Result<MappedRange<'a>> {
            let w = weights.draft_tensor(role)?;
            let count = u64::from(w.ne0) * u64::from(w.ne1.max(1));
            let (address, bytes) = match w.kind {
                0 => (w.data, count * 4),
                30 => (w.data, count * 2),
                8 => {
                    let b = (0..weights.blocks())
                        .map(|i| weights.block(i))
                        .find_map(|b| b.ok().filter(|b| b.kind == 8))
                        .ok_or(Error::Invalid)?;
                    (w.native, count / u64::from(b.elements) * u64::from(b.bytes))
                }
                _ => return Err(Error::Invalid),
            };
            program::locate(operands, address, bytes).map_err(|_| Error::Invalid)
        };
        let mut tensors = [tensor(0)?; 10];
        for (i, out) in tensors.iter_mut().enumerate().skip(1) {
            *out = tensor(i as u32)?;
        }
        Ok(NativeMtpPlaces {
            frame: self,
            input,
            tensors,
        })
    }
    /// Record this frame's one-row input; the owner retains the enclosing
    /// Step batch independently. `complete` includes the drafter head, counter
    /// publication and Commit; false records only front catch-up without those readers.
    #[allow(clippy::too_many_arguments)]
    pub fn compile<'image>(
        &self,
        model: &'a Model<'image>,
        input: NativeMtpInput<'a>,
        bank: &'a BankBinding<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &[Work],
        operands: &'a [&'a Mapping],
        complete: bool,
    ) -> gpu::Result<Program<'a, 'image>> {
        let places = self
            .places(model, operands, input)
            .map_err(|_| gpu::Error::Invalid)?;
        let copies = self.counter_copy().map_err(|_| gpu::Error::Invalid)?;
        model.compile_graph(
            &self.graph,
            0..1,
            if complete {
                u32::MAX
            } else {
                (1 << arch::segment::MTP_SETUP) | (1 << arch::segment::MTP)
            },
            1,
            self.arena().map_err(|_| gpu::Error::Invalid)?.address(),
            &places,
            &[],
            &[],
            crate::flash::vocabulary::StateBanks::One(bank),
            None,
            registry,
            storage,
            key,
            batch,
            self.work(),
            operands,
            if complete { &copies } else { &[] },
            V::MtpRows::all(1),
        )
    }
    /// Archive the fixed GPU result port into its logical proposal slot.
    ///
    /// # Safety
    /// This draft's actual GPU Op completed and every writer drained. The
    /// owner excludes a subsequent draft until both values have been copied.
    /// An ordering flag or a pending/cancelled Op is not a completion proof.
    pub unsafe fn collect_output(&self, index: u32) -> Result<()> {
        if index >= self.layout.outputs {
            return Err(Error::Invalid);
        }
        let base = self.cpu.as_ptr().cast::<u8>().cast_mut();
        let token = base
            .add(self.layout.result.offset as usize)
            .cast::<u32>()
            .read_volatile();
        let probability = base
            .add(self.layout.probability.offset as usize)
            .cast::<u32>()
            .read_volatile();
        base.add(self.layout.proposals.offset as usize)
            .cast::<u32>()
            .add(index as usize)
            .write(token);
        base.add(self.layout.probabilities.offset as usize)
            .cast::<u32>()
            .add(index as usize)
            .write(probability);
        Ok(())
    }
    /// # Safety
    /// The exact producer Step completed, its results were archived by
    /// collect_output, and no writer or reset overlaps these reads. This accessor
    /// alone proves neither that a slot was produced nor that it was kept.
    pub unsafe fn output(&self, index: u32) -> Result<(u32, f32)> {
        if index >= self.layout.outputs {
            return Err(Error::Invalid);
        }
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
    fn state(&self, _: u32) -> Result<(u64, u64)> {
        Err(Error::Invalid)
    }
    fn live(&self, _: u32, role: u32) -> Result<(u64, u64)> {
        let f = self.frame;
        let l = &f.layout;
        let r = match role {
            V::MTP_NEXT_TOKENS => self.input.token,
            V::MTP_RESIDUAL => self.input.residual,
            V::MTP_BOUNDS => range(f.host, l.bounds)?,
            V::MTP_MMQ_FIXUP => range(f.device, l.fixup)?,
            V::NATIVE_MTP_IDS => range(f.device, l.ids)?,
            V::NATIVE_MTP_ROW => range(f.host, l.row)?,
            V::NATIVE_WINDOW_STEPS => range(
                f.host,
                Span {
                    offset: l.records.offset + 4,
                    bytes: 16,
                },
            )?,
            V::NATIVE_WINDOW_POSITIONS => range(
                f.host,
                Span {
                    offset: l.records.offset + 20,
                    bytes: u64::from(l.heads) * 4,
                },
            )?,
            V::NATIVE_MTP_NEXT_RESIDUAL => range(f.device, l.next_residual)?,
            V::NATIVE_MTP_NEXT_TOKEN => range(f.device, l.next_token)?,
            V::NATIVE_MTP_OUTPUT => range(f.host, l.result)?,
            V::NATIVE_MTP_PROBABILITY => range(f.host, l.probability)?,
            _ => return Err(Error::Invalid),
        };
        Ok((r.address(), r.bytes()))
    }
}

#[cfg(test)]
#[path = "native_mtp_tests.rs"]
mod tests;
