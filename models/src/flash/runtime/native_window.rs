// SPDX-License-Identifier: MIT
//! One charged window retains the prelude, every layer's Commit inputs and
//! the head. The owner supplies storage and orders the existing Step fences.
use super::{
    composition::Span,
    native_frame::{append, array},
    NativeInputFrame, NativeInputLayout, NativeLayerFrame, NativeLayerLayout,
};
use crate::flash::{arch, native_commit, native_ple, Model};
use core::alloc::Layout;
use modelos_core::{
    memory::state::transfer::MappedRange,
    model::graph::{Graph, Operand, Places, Writer, MAX_BUFFERS},
    Error, Result,
};
#[derive(Clone, Copy)]
pub struct NativeWindowLayout {
    pub capacity: u32,
    pub banks: u32,
    pub layers: u32,
    pub host: Layout,
    pub device: Layout,
    inputs: NativeInputLayout,
    frames: Span,
    parsed: Span,
    input_host: Span,
    input_device: Span,
    head_graph: Span,
    head_device: Span,
    ple_graph: Span,
    ple_device: Span,
    commit_graph: Span,
    commit_host: Span,
    commit_device: Span,
    target_host: Span,
    acceptance: Span,
}
impl NativeWindowLayout {
    pub fn new(model: &Model<'_>, capacity: u32) -> Result<Self> {
        let inputs = NativeInputLayout::new(model, capacity)?;
        let layers = model.experts().layers();
        let mut host = Layout::from_size_align(0, 256).map_err(|_| Error::Capacity)?;
        let mut device = host;
        // These are the actual retained frame descriptors, in the same charged
        // RAM Object as their backing. No depth-sized array lives on the stack.
        let frames = append(&mut host, array::<NativeLayerFrame<'_>>(u64::from(layers))?)?;
        let parsed = append(&mut host, Layout::new::<([Graph<'_>; 3], [[u64; MAX_BUFFERS]; 2])>())?;
        let input_host = append(&mut host, inputs.host)?;
        let input_device = append(&mut device, inputs.device)?;
        for layer in 0..layers {
            let layout = NativeLayerLayout::new(model, layer, capacity)?;
            append(&mut host, layout.host)?;
            append(&mut device, layout.device)?;
        }
        let ple_graph = append(&mut host, array::<u8>(arch::GRAPH_BYTES as u64)?)?;
        let mut raw = [0; arch::GRAPH_BYTES];
        let n = native_ple::decode_ple(model, &mut raw)?;
        let graph = Graph::parse(&raw[..n])?;
        let mut offsets = [0; MAX_BUFFERS];
        let ple_device = append(
            &mut device,
            array::<u8>(graph.layout(capacity, &mut offsets)?)?,
        )?;
        let head_graph = append(&mut host, array::<u8>(arch::GRAPH_BYTES as u64)?)?;
        let n = Self::record_head(model, &mut raw)?;
        let graph = Graph::parse(&raw[..n])?;
        let head_device = append(
            &mut device,
            array::<u8>(graph.layout(capacity, &mut offsets)?)?,
        )?;
        let commit_graph = append(&mut host, array::<u8>(arch::GRAPH_BYTES as u64)?)?;
        let banks = model.live().slots.count;
        let records = u64::from(banks) * (u64::from(capacity) + 2);
        let commit_host = append(&mut host, array::<i32>(records)?)?;
        let commit_device = append(&mut device, array::<i32>(records)?)?;
        let target_host = append(&mut host, array::<i32>(2 * u64::from(capacity))?)?;
        let greedy = modelos_core::model::speculation::Greedy { batch: 1, width: capacity as usize, wide: false };
        let (storage, _) = Layout::new::<Acceptance<'_>>().extend(array::<u64>(
            (1 + greedy.cells() + (capacity as usize * (capacity as usize + 2)).div_ceil(2)) as u64
        )?).map_err(|_| Error::Capacity)?;
        let acceptance = append(&mut host, storage)?;
        Ok(Self {
            capacity,
            banks,
            layers,
            host: host.pad_to_align(),
            device: device.pad_to_align(),
            inputs,
            frames,
            parsed,
            input_host,
            input_device,
            head_graph,
            head_device,
            ple_graph,
            ple_device,
            commit_graph,
            commit_host,
            commit_device,
            target_host,
            acceptance,
        })
    }
    /// Write fixed PLE/head/Commit graphs once in charged activation storage.
    /// Windows borrow these bytes while staging inputs and binding layer variants.
    /// # Safety
    /// Exclusive charged storage, retained through all parsed graph/frame readers.
    pub(crate) unsafe fn initialize_graphs(&self, model: &Model<'_>, cpu: &mut [u8]) -> Result<()> {
        if cpu.len() != self.host.size() || cpu.as_ptr() as usize % self.host.align() != 0 {
            return Err(Error::Invalid);
        }
        cpu.fill(0);
        self.inputs.initialize_graph(
            model,
            &mut cpu[self.input_host.offset as usize..][..self.input_host.bytes as usize],
        )?;
        // Layout, graphs and the zero-row cache key are initialized here;
        // the first shape supplies offsets and MMU-fenced mapped aliases.
        let (prefix, mut layers) = cpu.split_at_mut((self.input_host.offset + self.input_host.bytes) as usize);
        let frames = &mut prefix[self.frames.offset as usize..][..self.frames.bytes as usize];
        for (layer, bytes) in frames.chunks_exact_mut(core::mem::size_of::<NativeLayerFrame<'_>>()).enumerate() {
            let part = NativeLayerLayout::new(model, layer as u32, self.capacity)?;
            let (layer_cpu, tail) = layers.split_at_mut(part.host.size());
            let graphs = part.initialize_graphs(model, layer_cpu)?;
            layers = tail;
            unsafe {
                let frame = bytes.as_mut_ptr().cast::<NativeLayerFrame<'_>>();
                core::ptr::addr_of_mut!((*frame).layout).write(part);
                core::ptr::addr_of_mut!((*frame).graphs).write(graphs);
                core::ptr::addr_of_mut!((*frame).rows).write(0);
            }
        }
        let base = cpu.as_mut_ptr();
        let parsed = base.add(self.parsed.offset as usize).cast::<([Graph<'_>; 3], [[u64; MAX_BUFFERS]; 2])>();
        for (index, span) in [self.ple_graph, self.head_graph, self.commit_graph].into_iter().enumerate() {
            let bytes = core::slice::from_raw_parts_mut(base.add(span.offset as usize), span.bytes as usize);
            let used = match index {
                0 => native_ple::decode_ple(model, bytes)?,
                1 => Self::record_head(model, bytes)?,
                _ => arch::graph_bytes(model, 8 + model.geometry().layers * 5, bytes)?,
            };
            core::ptr::addr_of_mut!((*parsed).0[index]).write(Graph::parse(&bytes[..used])?);
        }
        Ok(())
    }
    fn record_head(model: &Model<'_>, bytes: &mut [u8]) -> Result<usize> {
        let n = arch::decode_head(model, bytes)?;
        let mut writer = Writer::<0, 8, 64, 1024>::new([]);
        let mut buffers = [Operand::default(); 8];
        writer.append(&Graph::parse(&bytes[..n])?, &[], &mut buffers)?;
        writer.stage(
            "mapped_i32", 0, 0, 0, 0, arch::segment::HEAD,
            &[
                buffers[arch::decode_head_buffer::IDS as usize],
                Operand {
                    kind: Operand::LIVE,
                    index: crate::flash::vocabulary::NATIVE_TARGET_IDS,
                },
            ],
        )?;
        writer.finish(bytes)
    }
}

pub(crate) enum NativeCommitInputs<'a> {
    Gdn {
        qkv: MappedRange<'a>,
        convolved: MappedRange<'a>,
        gate: MappedRange<'a>,
        beta: MappedRange<'a>,
        z: MappedRange<'a>,
        value: MappedRange<'a>,
    },
    Qsa {
        index_key: MappedRange<'a>,
        snapshot: MappedRange<'a>,
    },
}

#[derive(Clone, Copy)]
pub(crate) struct NativeWindowFrame<'a> {
    layout: NativeWindowLayout,
    inputs: NativeInputFrame<'a>,
    layers: &'a [NativeLayerFrame<'a>],
    head: (Graph<'a>, &'a [u64; MAX_BUFFERS]),
    head_arena: MappedRange<'a>,
    ple: (Graph<'a>, &'a [u64; MAX_BUFFERS]),
    ple_arena: MappedRange<'a>,
    commit: Graph<'a>,
    commit_cpu: &'a [core::cell::UnsafeCell<i32>],
    commit_host: MappedRange<'a>,
    commit_device: MappedRange<'a>,
    self_commit: bool,
    targets: &'a [core::cell::UnsafeCell<i32>],
    target_host: MappedRange<'a>,
    acceptance: *const Acceptance<'a>,
    acceptance_host: MappedRange<'a>,
}
/// Only frozen input declarations live here; acceptance runs on the GPU.
struct Acceptance<'a> {
    known: Option<bool>,
    seeds: [Option<(MappedRange<'a>, Option<u32>)>; super::MAX_WINDOW],
    selectors: [i32; super::MAX_WINDOW],
    tail: Option<(MappedRange<'a>, [Option<MappedRange<'a>>; super::MAX_WINDOW], super::NativeMtpInput<'a>)>,
}
impl<'a> NativeWindowFrame<'a> {
    /// # Safety
    /// CPU/host are exactly the same exclusive charged RAM and device is the
    /// charged workspace, all MMU-fenced. The layout belongs to this Model.
    /// No prior reader, writer or state Commit is live. Retain both Objects,
    /// mappings and CPU storage through every accepted consumer, including
    /// cancellation and error. Only CPU records are initialized here;
    /// no upload, source publication, state Commit or execution is implied.
    /// initialize_graphs must have initialized this layout before any binding.
    /// `self_commit` is selected only for a single input row.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn initialize(
        layout: NativeWindowLayout,
        model: &Model<'_>,
        tokens: &[u32],
        position: u32,
        self_commit: bool,
        cpu: &'a mut [u8],
        host: MappedRange<'a>,
        device: MappedRange<'a>,
    ) -> Result<Self> {
        let rows = u32::try_from(tokens.len()).map_err(|_| Error::Capacity)?;
        let end = position.checked_add(rows).ok_or(Error::Invalid)?;
        Self::initialize_rows(
            layout,
            model,
            tokens,
            position..end,
            self_commit,
            cpu,
            host,
            device,
        )
    }
    /// Original stage_batch positions, one per active row.
    /// # Safety
    /// Same exclusive, fenced storage and retention contract as initialize.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn initialize_rows(
        layout: NativeWindowLayout,
        model: &Model<'_>,
        tokens: &[u32],
        positions: impl ExactSizeIterator<Item = u32> + Clone,
        self_commit: bool,
        cpu: &'a mut [u8],
        host: MappedRange<'a>,
        device: MappedRange<'a>,
    ) -> Result<Self> {
        let base = cpu.as_mut_ptr();
        let frames = base.add(layout.frames.offset as usize).cast::<NativeLayerFrame<'a>>();
        let inputs = NativeInputFrame::initialize_positioned(
            layout.inputs, tokens, positions,
            core::slice::from_raw_parts_mut(base.add(layout.input_host.offset as usize), layout.input_host.bytes as usize),
            host.sub(layout.input_host.offset, layout.input_host.bytes)?, device.sub(layout.input_device.offset, layout.input_device.bytes)?,
        )?;
        let (graphs, offsets) = &mut *base.add(layout.parsed.offset as usize).cast::<([Graph<'a>; 3], [[u64; MAX_BUFFERS]; 2])>();
        // The retained Program uses these same frames and head/PLE offsets until its shape changes.
        let last = frames.add(layout.layers as usize - 1);
        if (*last).rows != inputs.rows() || (*last).self_commit != self_commit {
            (*last).rows = 0;
            for (graph, offsets) in graphs.iter().zip(offsets.iter_mut()) {
                graph.layout(inputs.rows(), offsets)?;
            }
            let mut device_at = layout.input_device.offset + layout.input_device.bytes;
            let mut consumed = layout.input_host.offset + layout.input_host.bytes;
            for layer in 0..layout.layers {
                let frame = frames.add(layer as usize);
                let part = core::ptr::addr_of!((*frame).layout).read();
                let h = Span { offset: consumed, bytes: part.host.size() as u64 };
                let d = Span { offset: device_at, bytes: part.device.size() as u64 };
                consumed += h.bytes;
                device_at += d.bytes;
                let graphs = core::ptr::addr_of!((*frame).graphs).read();
                let mut offsets = [0; MAX_BUFFERS];
                graphs[usize::from(self_commit)].layout(inputs.rows(), &mut offsets)?;
                frame.write(NativeLayerFrame {
                    layout: part, rows: inputs.rows(), graphs, self_commit, offsets,
                    host: host.sub(h.offset, h.bytes)?, device: device.sub(d.offset, d.bytes)?,
                });
            }
        }
        let words = |span: Span| core::slice::from_raw_parts(
            base.add(span.offset as usize).cast::<core::cell::UnsafeCell<i32>>(), span.bytes as usize / 4,
        );
        let commit_cpu = words(layout.commit_host);
        let targets = words(layout.target_host);
        core::ptr::write_bytes(commit_cpu.as_ptr().cast_mut(), 0, commit_cpu.len());
        core::ptr::write_bytes(targets.as_ptr().cast_mut(), 0xff, targets.len());
        Ok(Self {
            layout,
            inputs,
            layers: core::slice::from_raw_parts(frames, layout.layers as usize),
            head: (graphs[1], &offsets[1]),
            head_arena: device.sub(layout.head_device.offset, layout.head_device.bytes)?,
            ple: (graphs[0], &offsets[0]),
            ple_arena: device.sub(layout.ple_device.offset, layout.ple_device.bytes)?,
            commit: graphs[2],
            commit_cpu,
            commit_host: host.sub(layout.commit_host.offset, layout.commit_host.bytes)?,
            commit_device: device.sub(layout.commit_device.offset, layout.commit_device.bytes)?,
            self_commit,
            targets,
            target_host: host.sub(layout.target_host.offset, layout.target_host.bytes)?,
            acceptance: base.add(layout.acceptance.offset as usize).cast(),
            acceptance_host: host.sub(layout.acceptance.offset, layout.acceptance.bytes)?,
        })
    }
    /// # Safety
    /// Earlier window readers drained; the owner retains this charged frame
    /// and each seed Mapping through the head, acceptance and Commit fence.
    /// None preserves an already-staged banked Commit table.
    pub unsafe fn prepare_acceptance(&self, known: Option<bool>, seeds: [Option<(MappedRange<'a>, Option<u32>)>; super::MAX_WINDOW]) {
        let mut selectors = [0; super::MAX_WINDOW];
        for (row, seed) in seeds.iter().enumerate() {
            if let Some((_, token)) = seed {
                selectors[row] = if let Some(token) = token {
                    let cell = self.layout.capacity as usize + row;
                    self.targets[cell].get().write(*token as i32);
                    cell as i32
                } else { row as i32 };
            }
        }
        self.acceptance.cast_mut().write(Acceptance { known, seeds, selectors, tail: None });
        if let Some(known) = known.filter(|_| !self.self_commit) {
            let rows = self.inputs.rows();
            let greedy = modelos_core::model::speculation::Greedy { batch: 1, width: self.layout.capacity as usize, wide: false };
            let data = self.acceptance.cast_mut().cast::<u8>().add(core::mem::size_of::<Acceptance<'_>>());
            greedy.stage(data.add(8), &[if known { 1 } else { rows }], self.inputs.tokens());
            let table = data.add((1+greedy.cells())*8).cast::<i32>();
            let stride = self.layout.capacity as usize + 2;
            for column in 0..self.layout.capacity as usize {
                let keep = if known { rows } else { (column as u32 + 1).min(rows) };
                table.add(column*stride).write(keep as i32);
                table.add(column*stride+1).write(keep as i32-1);
                for i in 0..self.layout.capacity {
                    table.add(column*stride+2+i as usize).write(if i<keep { (self.inputs.position()+i) as i32 } else { -1 });
                }
            }
        }
    }
    pub(crate) fn accepted_keep(&self) -> Result<u32> {
        let keep = unsafe { self.commit_cpu[0].get().read_volatile() };
        if keep <= 0 || keep as u32 > self.inputs.rows() {
            super::note(b"ROLE_FLASH_OUTPUT keep=", &[(b"", keep as u64), (b" rows=", u64::from(self.inputs.rows())), (b" position=", u64::from(self.inputs.position()))]);
            return Err(Error::Invalid);
        }
        Ok(keep as u32)
    }
    /// # Safety
    /// The owner froze these draft records and their chain destinations before posting.
    pub(in crate::flash) unsafe fn prepare_tail(&self, parts: &[Option<super::NativeMtpFrame<'a>>; super::MAX_WINDOW]) -> Result<()> {
        let Some(first) = parts[0].as_ref() else { return Ok(()) };
        let mut records = [None; super::MAX_WINDOW];
        for (record, frame) in records.iter_mut().zip(parts) {
            *record = frame.as_ref().map(super::NativeMtpFrame::records).transpose()?;
        }
        (*self.acceptance.cast_mut()).tail = Some((first.tail_records(self.inputs.position())?, records, first.chain_input()?));
        Ok(())
    }
    pub(crate) fn record_acceptance(&self, model: &Model<'_>, registry: crate::flash::program::Registry<'_>,
        sequence: &mut modelos_core::gpu::program::Sequence<'_>) -> modelos_core::gpu::Result<()> {
        let declaration = unsafe { &*self.acceptance };
        let indexed = || model.prompt().kernel_role(native_commit::COPY_KEY)
            .map_err(|_| modelos_core::gpu::Error::Invalid)?.ok_or(modelos_core::gpu::Error::Missing);
        if declaration.known.is_some() && !self.self_commit {
            let greedy = modelos_core::model::speculation::Greedy { batch: 1, width: self.layout.capacity as usize, wide: false };
            let data = self.acceptance_host.sub(core::mem::size_of::<Acceptance<'_>>() as u64,
                self.acceptance_host.bytes()-core::mem::size_of::<Acceptance<'_>>() as u64)?;
            let count = data.sub(0,8)?;
            greedy.record(registry,sequence,data.sub(8,(greedy.cells()*8) as u64)?,self.target_host,count,1)?;
            let input = data.address() + ((1+greedy.cells())*8) as u64;
            let parameters = native_commit::CopyIndexed { output: self.commit_host.address(), input,
                elements: u64::from(self.inputs.rows()+2), index: count.address(), stride: u64::from(self.layout.capacity+2) }.parameters();
            model.record_call(registry,sequence,parameters.call_with(indexed()?,[1,1,1],[256,1,1],0))?;
        }
        for (row, seed) in declaration.seeds.iter().enumerate() {
            if let Some((seed, _)) = seed {
                let parameters = native_commit::CopyIndexed {
                    output: seed.address(), input: self.target_host.address(), elements: 1,
                    index: self.acceptance_host.address() + core::mem::offset_of!(Acceptance<'_>, selectors) as u64 + row as u64*4,
                    stride: 1,
                }.parameters();
                model.record_call(registry, sequence, parameters.call_with(indexed()?,[1,1,1],[256,1,1],0))?;
            }
        }
        if let Some((table, records, chain)) = &declaration.tail {
            let index = self.commit_host.address() + 4;
            for (draft, record) in records.iter().enumerate().filter_map(|(i, r)| r.map(|r| (i, r))) {
                let elements = record.bytes() / 4;
                let parameters = native_commit::CopyIndexed { output: record.address(),
                    input: table.address() + draft as u64 * record.bytes(), elements, index, stride: elements }.parameters();
                model.record_call(registry, sequence, parameters.call_with(indexed()?,[1,1,1],[256,1,1],0))?;
            }
            let residual = self.inputs.residual().map_err(|_| modelos_core::gpu::Error::Invalid)?;
            let elements = residual.bytes() / u64::from(self.inputs.rows()) / 4;
            for parameters in [
                native_commit::CopyIndexed { output: chain.residual.address(), input: residual.address(), elements, index, stride: elements },
                native_commit::CopyIndexed { output: chain.token.address(), input: self.target_host.address(), elements: 1, index, stride: 1 },
            ] {
                model.record_call(registry, sequence, parameters.parameters().call_with(indexed()?,[1,1,1],[256,1,1],0))?;
            }
        }
        Ok(())
    }
    pub fn self_commits(&self) -> bool {
        self.self_commit
    }
    pub fn commit(&self) -> &Graph<'a> {
        &self.commit
    }
    /// Source commit_slot_prefixes: independent keep/keep-1/positions at each
    /// selected slot's CB=2+capacity record. The mapped copy still runs in Step.
    /// # Safety
    /// Same drained-producer, exclusive records and retained-bank contract as
    /// this frame. Versions publish only after the actual Commit fence.
    pub unsafe fn prepare_banked_commit<'p, 'plan>(
        &'p self,
        groups: crate::flash::vocabulary::BankGroups<'plan, 'a>,
        keeps: &[u32],
        base: &'p dyn Places,
    ) -> Result<(
        crate::flash::vocabulary::PlanPlaces<'p, 'p, 'p>,
        crate::flash::vocabulary::BankGroups<'plan, 'a>,
    )> {
        let groups = groups.for_commit(self.layout.capacity);
        let positions = self.inputs.positions()?;
        let stride = self.layout.capacity as usize + 2;
        for (group, &keep) in groups.groups().iter().zip(keeps) {
            let record = &self.commit_cpu[group.bank.selected() as usize * stride..][..stride];
            record[0].get().write(keep as i32);
            record[1].get().write(keep as i32 - 1);
            for (row, value) in record[2..].iter().enumerate() {
                value.get().write(if row < keep as usize {
                    positions.words()[(group.first as usize + row) * 4]
                } else {
                    -1
                });
            }
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        Ok((self.places(base, Stage::Commit { banked: true }), groups))
    }
    pub fn layout(&self) -> NativeWindowLayout {
        self.layout
    }
    pub fn inputs(&self) -> &NativeInputFrame<'a> {
        &self.inputs
    }
    pub fn layer(&self, layer: u32) -> Result<&NativeLayerFrame<'a>> {
        self.layers.get(layer as usize).ok_or(Error::Invalid)
    }
    pub fn ple(&self) -> &Graph<'a> {
        &self.ple.0
    }
    pub fn ple_arena(&self) -> MappedRange<'a> {
        self.ple_arena
    }
    pub fn ple_buffer(&self, index: u32) -> Result<MappedRange<'a>> {
        self.ple_arena.sub(*self.ple.1.get(index as usize).ok_or(Error::Invalid)?, self.ple.0.buffer_bytes(index, self.inputs.rows())?).map_err(Error::from)
    }
    /// Per-row post-advance PLE histories. The owner keeps these frozen until
    /// its accepted-prefix Commit drains; this view publishes no Commit.
    pub fn ple_snapshots(&self) -> Result<MappedRange<'a>> {
        self.ple_buffer(native_ple::decode_ple_buffer::SNAPSHOTS)
    }
    pub fn head(&self) -> &Graph<'a> {
        &self.head.0
    }
    pub fn head_arena(&self) -> MappedRange<'a> {
        self.head_arena
    }
    pub fn head_buffer(&self, index: u32) -> Result<MappedRange<'a>> {
        self.head_arena.sub(*self.head.1.get(index as usize).ok_or(Error::Invalid)?, self.head.0.buffer_bytes(index, self.inputs.rows())?).map_err(Error::from)
    }
    /// Bind the captured head and Commit to this window's existing readback,
    /// acceptance and MTP frames, within the same recorded Program.
    pub(super) fn captured_outputs(&self, model: &Model<'_>, registry: crate::flash::program::Registry<'_>,
        operands: &[&modelos_core::gpu::page_tables::Mapping],
        sequence: &mut modelos_core::gpu::program::Sequence<'_>) -> modelos_core::gpu::Result<()> {
        use crate::flash::program::copy_range;
        let port = |va, bytes| modelos_core::image::retained_range(operands, va, bytes)
            .map_err(|_| modelos_core::gpu::Error::Invalid);
        let output = port(model.live().roles.out.va, u64::from(self.inputs.rows()) * 4)?;
        copy_range(output, self.target_host, sequence)?;
        copy_range(output, self.head_buffer(arch::decode_head_buffer::IDS)
            .map_err(|_| modelos_core::gpu::Error::Invalid)?, sequence)?;
        if model.live().draft.window != 0 {
            let residual = self.inputs.residual().map_err(|_| modelos_core::gpu::Error::Invalid)?;
            copy_range(port(model.live().draft.window, residual.bytes())?, residual, sequence)?;
        }
        self.record_acceptance(model, registry, sequence)?;
        if !self.self_commit {
            let commit = self.commit_host.head(u64::from(self.inputs.rows() + 2) * 4)?;
            copy_range(commit, port(model.live().roles.commit.va, commit.bytes())?, sequence)?;
        }
        Ok(())
    }
    /// Shadow inputs retained for the existing state owner. This is no Commit.
    pub fn commit_inputs(&self, layer: u32) -> Result<NativeCommitInputs<'a>> {
        let frame = self.layer(layer)?;
        let ports = frame.layout.ports;
        match (ports.gdn_commit, ports.qsa_commit) {
            (Some([q, c, g, b, z, v]), None) => Ok(NativeCommitInputs::Gdn {
                qkv: frame.buffer(q)?,
                convolved: frame.buffer(c)?,
                gate: frame.buffer(g)?,
                beta: frame.buffer(b)?,
                z: frame.buffer(z)?,
                value: frame.buffer(v)?,
            }),
            (None, Some([k, s])) => Ok(NativeCommitInputs::Qsa {
                index_key: frame.buffer(k)?,
                snapshot: frame.buffer(s)?,
            }),
            _ => Err(Error::Invalid),
        }
    }
    /// The places one Program of the window resolves its Live operands through.
    pub fn places<'p>(&'p self, base: &'p dyn Places, stage: Stage) -> crate::flash::vocabulary::PlanPlaces<'p, 'p, 'p> {
        crate::flash::vocabulary::PlanPlaces::window(base, self, stage)
    }
    /// # Safety
    /// The exact head/readback Program and its system fences completed, with
    /// every writer/reset excluded until this returned CPU borrow ends. Token
    /// bounds are checked here; this accessor is no execution/fence proof.
    pub unsafe fn target_tokens(&self, vocab: u32) -> Result<&'a [u32]> {
        for (row, value) in self.targets[..self.inputs.rows() as usize].iter().enumerate() {
            let token = value.get().read_volatile();
            if token < 0 || token as u32 >= vocab {
                super::note(b"ROLE_FLASH_OUTPUT row=", &[(b"", row as u64), (b" token=", token as u64), (b" position=", u64::from(self.inputs.position()))]);
                return Err(Error::Invalid);
            }
        }
        Ok(core::slice::from_raw_parts(
            self.targets.as_ptr().cast(),
            self.inputs.rows() as usize,
        ))
    }
}
/// Which Program's Live roles a window answers.
#[derive(Clone, Copy)]
pub enum Stage {
    /// Only the input frame's roles.
    Inputs,
    /// Head and MTP consume the final raw residual, independently of the head's
    /// mixed output. Its final layer write must have fenced before their use.
    Head { acceptance: bool },
    /// Every layer: its own frame, the residual, and the previous layer's
    /// combined output and injection. `ids` is the walk's Live routing readback.
    Body { ids: (u64, u64) },
    Commit { banked: bool },
}
impl NativeWindowFrame<'_> {
    pub(crate) fn live(&self, stage: Stage, layer: u32, role: u32) -> Result<Option<(u64, u64)>> {
        use crate::flash::vocabulary as V;
        let window = self;
        let view = match stage {
            Stage::Commit { banked } => match window.commit_live(layer, role, banked)? {
                Some(view) => view,
                None => return Ok(None),
            },
            Stage::Body { ids } if role == V::ROUTE_READBACK => return Ok(Some(ids)),
            Stage::Head { .. } if role == V::NATIVE_TARGET_IDS => {
                let rows = u64::from(window.inputs.rows());
                return Ok(Some((window.target_host.address(), rows * 4)));
            }
            stage => {
                let view = match (stage, role) {
                    (Stage::Body { .. }, V::GDN_KEEP) => Some(window.layer(layer)?.keep()?),
                    (Stage::Body { .. }, V::NATIVE_BLOCK_OUTPUT | V::NATIVE_INJECTION)
                        if layer > 1 =>
                    {
                        let frame = window.layer(layer - 1)?;
                        let ports = frame.layout.ports;
                        Some(frame.buffer(if role == V::NATIVE_BLOCK_OUTPUT {
                            ports.combined
                        } else {
                            ports.injection
                        })?)
                    }
                    (Stage::Body { .. }, V::NATIVE_BLOCK_OUTPUT | V::NATIVE_INJECTION) => {
                        return Err(Error::Invalid)
                    }
                    _ => window.inputs.live(role)?,
                };
                match view {
                    Some(view) => view,
                    None => return Ok(None),
                }
            }
        };
        Ok(Some((view.address(), view.bytes())))
    }

    fn commit_live(&self, layer: u32, role: u32, banked: bool) -> Result<Option<MappedRange<'_>>> {
        use crate::flash::vocabulary as V;
        let window = self;
        let bytes = if banked {
            window.commit_host.bytes()
        } else {
            (u64::from(window.inputs.rows()) + 2) * 4
        };
        let view = match role {
            V::NATIVE_COMMIT_HOST => window.commit_host.sub(0, bytes)?,
            V::NATIVE_COMMIT_RECORDS => window.commit_device.sub(0, bytes)?,
            V::NATIVE_COMMIT_PLE => window.ple_snapshots()?,
            V::NATIVE_COMMIT_QKV
            | V::NATIVE_COMMIT_CONVOLVED
            | V::NATIVE_COMMIT_GATE
            | V::NATIVE_COMMIT_BETA => {
                let NativeCommitInputs::Gdn {
                    qkv,
                    convolved,
                    gate,
                    beta,
                    ..
                } = window.commit_inputs(layer)?
                else {
                    return Err(Error::Invalid);
                };
                match role {
                    V::NATIVE_COMMIT_QKV => qkv,
                    V::NATIVE_COMMIT_CONVOLVED => convolved,
                    V::NATIVE_COMMIT_GATE => gate,
                    _ => beta,
                }
            }
            V::NATIVE_COMMIT_INDEX | V::NATIVE_COMMIT_SNAPSHOT => {
                let NativeCommitInputs::Qsa {
                    index_key,
                    snapshot,
                } = window.commit_inputs(layer)?
                else {
                    return Err(Error::Invalid);
                };
                if role == V::NATIVE_COMMIT_INDEX {
                    index_key
                } else {
                    snapshot
                }
            }
            _ => return Ok(None),
        };
        Ok(Some(view))
    }
}
#[cfg(test)]
#[path = "native_window_tests.rs"]
mod tests;
