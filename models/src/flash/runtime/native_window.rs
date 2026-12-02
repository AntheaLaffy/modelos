// SPDX-License-Identifier: MIT
//! One charged window retains the prelude, every layer's Commit inputs and
//! the head. The owner supplies storage and orders the existing Step fences.
use super::{
    composition::Span,
    native_frame::{append, array, range},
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
    verdict: Span,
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
        let target_host = append(&mut host, array::<i32>(u64::from(capacity))?)?;
        let verdict = append(&mut host, Layout::new::<NativeVerdict<'_>>())?;
        Ok(Self {
            capacity,
            banks,
            layers,
            host: host.pad_to_align(),
            device: device.pad_to_align(),
            inputs,
            frames,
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
            verdict,
        })
    }
    /// Write fixed PLE/head/Commit graphs once in charged activation storage.
    /// Windows borrow these bytes while staging inputs and binding layer variants.
    pub(crate) fn initialize_graphs(&self, model: &Model<'_>, cpu: &mut [u8]) -> Result<()> {
        if cpu.len() != self.host.size() || cpu.as_ptr() as usize % self.host.align() != 0 {
            return Err(Error::Invalid);
        }
        cpu.fill(0);
        self.inputs.initialize_graph(
            model,
            &mut cpu[self.input_host.offset as usize..][..self.input_host.bytes as usize],
        )?;
        // Only the layout field is initialized until the first binding fills
        // the descriptor's graph and mapped aliases after their MMU fence.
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
            }
        }
        native_ple::decode_ple(
            model,
            &mut cpu[self.ple_graph.offset as usize..][..self.ple_graph.bytes as usize],
        )?;
        Self::record_head(
            model,
            &mut cpu[self.head_graph.offset as usize..][..self.head_graph.bytes as usize],
        )?;
        native_commit::decode_commit(
            model,
            &mut cpu[self.commit_graph.offset as usize..][..self.commit_graph.bytes as usize],
        )?;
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
    head: Graph<'a>,
    head_arena: MappedRange<'a>,
    ple: Graph<'a>,
    ple_arena: MappedRange<'a>,
    commit: Graph<'a>,
    commit_cpu: &'a [core::cell::UnsafeCell<i32>],
    commit_host: MappedRange<'a>,
    commit_device: MappedRange<'a>,
    self_commit: bool,
    targets: &'a [core::cell::UnsafeCell<i32>],
    target_host: MappedRange<'a>,
    verdict: *const NativeVerdict<'a>,
    verdict_host: MappedRange<'a>,
}
/// The head and Commit rendezvous, in the window's charged host frame.
/// The worker reads the fenced target IDs and releases only the recorded suffix.
pub(crate) struct NativeVerdict<'a> {
    window: NativeWindowFrame<'a>,
    known: bool,
    vocab: u32,
    head: core::sync::atomic::AtomicU32,
    done: core::sync::atomic::AtomicU32,
}
impl NativeVerdict<'_> {
    pub(crate) unsafe fn run(&self) -> Result<()> {
        let result = (|| {
            let keep = if self.known { self.window.inputs.rows() } else {
                modelos_core::memory::state::Commit::accepted_prefix(
                    &self.window.inputs.tokens()[1..], self.window.target_tokens(self.vocab)?,
                )
            };
            self.window.write_commit(keep);
            Ok(())
        })();
        // A failed Cpu Op has no Step release. The initialized full-row
        // fallback is safe for drainage while its error prevents publication.
        self.done.store(1, core::sync::atomic::Ordering::Release);
        result
    }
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
        if cpu.len() != layout.host.size()
            || cpu.as_ptr() as usize % layout.host.align() != 0
            || tokens.is_empty()
            || tokens.len() > layout.capacity as usize
            || self_commit && tokens.len() != 1
        {
            return Err(Error::Invalid);
        }
        range(
            host,
            Span {
                offset: 0,
                bytes: layout.host.size() as u64,
            },
        )?;
        range(
            device,
            Span {
                offset: 0,
                bytes: layout.device.size() as u64,
            },
        )?;
        let (descriptors, cpu) = cpu.split_at_mut(layout.input_host.offset as usize);
        let frames = descriptors
            .as_mut_ptr()
            .add(layout.frames.offset as usize)
            .cast::<NativeLayerFrame<'a>>();
        let (input, mut cpu) = cpu.split_at_mut(layout.input_host.bytes as usize);
        let inputs = NativeInputFrame::initialize_positioned(
            layout.inputs,
            model,
            tokens,
            positions,
            input,
            range(host, layout.input_host)?,
            range(device, layout.input_device)?,
        )?;
        let mut device_at = layout.input_device.offset + layout.input_device.bytes;
        let mut consumed = layout.input_host.offset + layout.input_host.bytes;
        for layer in 0..layout.layers {
            let part = core::ptr::addr_of!((*frames.add(layer as usize)).layout).read();
            // Both input and layer layouts are padded to their 256-byte
            // alignment; their charged extents are contiguous after inputs.
            let h = Span { offset: consumed, bytes: part.host.size() as u64 };
            let d = Span { offset: device_at, bytes: part.device.size() as u64 };
            let (bytes, tail) = cpu.split_at_mut(h.bytes as usize);
            cpu = tail;
            consumed += h.bytes;
            device_at += d.bytes;
            // The immutable graphs were parsed once at activation. Only the
            // active row geometry and mapped views change between Steps.
            let graphs = core::ptr::addr_of!((*frames.add(layer as usize)).graphs).read();
            let mut offsets = [0; MAX_BUFFERS];
            graphs[usize::from(self_commit)].layout(inputs.rows(), &mut offsets)?;
            bytes.as_mut_ptr().add(part.keep().offset as usize).cast::<u32>().write(1);
            frames.add(layer as usize).write(NativeLayerFrame {
                layout: part, rows: inputs.rows(), graphs, self_commit, offsets,
                host: range(host, h)?, device: range(device, d)?,
            });
        }
        let (_, cpu) = cpu.split_at_mut((layout.ple_graph.offset - consumed) as usize);
        let (ple_bytes, cpu) = cpu.split_at_mut(layout.ple_graph.bytes as usize);
        let ple = Graph::parse(ple_bytes)?;
        let consumed = layout.ple_graph.offset + layout.ple_graph.bytes;
        let (_, cpu) = cpu.split_at_mut((layout.head_graph.offset - consumed) as usize);
        let (bytes, cpu) = cpu.split_at_mut(layout.head_graph.bytes as usize);
        let head = Graph::parse(bytes)?;
        let consumed = layout.head_graph.offset + layout.head_graph.bytes;
        let (_, cpu) = cpu.split_at_mut((layout.commit_graph.offset - consumed) as usize);
        let (bytes, cpu) = cpu.split_at_mut(layout.commit_graph.bytes as usize);
        let commit = Graph::parse(bytes)?;
        let consumed = layout.commit_graph.offset + layout.commit_graph.bytes;
        let (_, cpu) = cpu.split_at_mut((layout.commit_host.offset - consumed) as usize);
        let (records, cpu) = cpu.split_at_mut(layout.commit_host.bytes as usize);
        core::ptr::write_bytes(records.as_mut_ptr(), 0, records.len());
        let commit_cpu = core::slice::from_raw_parts(records.as_ptr().cast(), records.len() / 4);
        let consumed = layout.commit_host.offset + layout.commit_host.bytes;
        let (_, cpu) = cpu.split_at_mut((layout.target_host.offset - consumed) as usize);
        let (targets, cpu) = cpu.split_at_mut(layout.target_host.bytes as usize);
        let verdict = cpu.as_mut_ptr().add((layout.verdict.offset - layout.target_host.offset - layout.target_host.bytes) as usize).cast();
        core::ptr::write_bytes(targets.as_mut_ptr(), 0xff, targets.len());
        let targets = core::slice::from_raw_parts(targets.as_ptr().cast(), targets.len() / 4);
        Ok(Self {
            layout,
            inputs,
            layers: core::slice::from_raw_parts(frames, layout.layers as usize),
            head,
            head_arena: range(device, layout.head_device)?,
            ple,
            ple_arena: range(device, layout.ple_device)?,
            commit,
            commit_cpu,
            commit_host: range(host, layout.commit_host)?,
            commit_device: range(device, layout.commit_device)?,
            self_commit,
            targets,
            target_host: range(host, layout.target_host)?,
            verdict,
            verdict_host: range(host, layout.verdict)?,
        })
    }
    /// # Safety
    /// Earlier window readers drained. Keep this frame through both the worker
    /// and the GPU suffix. On worker failure the valid full-row records remain
    /// safe to consume; the Step fails and retains the pre-body recovery state.
    pub unsafe fn prepare_verdict(&self, known: bool, vocab: u32) {
        self.write_commit(self.inputs.rows());
        self.verdict.cast_mut().write(NativeVerdict {
            window: *self, known, vocab,
            head: core::sync::atomic::AtomicU32::new(0),
            done: core::sync::atomic::AtomicU32::new(0),
        });
    }
    pub(crate) fn verdict_keep(&self) -> u32 {
        unsafe { self.commit_cpu[0].get().read() as u32 }
    }
    /// # Safety
    /// prepare_verdict initialized this rendezvous for the current Step.
    pub(crate) unsafe fn verdict_flags(&self) -> modelos_core::gpu::Result<[modelos_core::gpu::program::CoherentFlag<'a>; 2]> {
        use modelos_core::gpu::program::CoherentFlag;
        Ok([
            CoherentFlag::after_prepare(self.verdict_host.sub(core::mem::offset_of!(NativeVerdict<'_>, head) as u64, 4)?, &(*self.verdict).head, 1)?,
            CoherentFlag::after_prepare(self.verdict_host.sub(core::mem::offset_of!(NativeVerdict<'_>, done) as u64, 4)?, &(*self.verdict).done, 1)?,
        ])
    }
    pub(crate) fn verdict_args(&self) -> u64 { self.verdict as u64 }
    pub fn self_commits(&self) -> bool {
        self.self_commit
    }
    pub fn commit(&self) -> &Graph<'a> {
        &self.commit
    }
    /// Prepare the original keep, keep-1 and accepted-position records only.
    /// The graph's mapped copy still has to run before the Commit consumers.
    /// # Safety
    /// All body/MTP producers and previous record readers have drained. The
    /// owner retains the pre-body Version for abort and keeps every frame/bank
    /// through this suffix, then publishes only after its actual Step fence.
    /// A self-committing solo body skips this suffix entirely.
    pub unsafe fn write_commit(&self, keep: u32) {
        let rows = self.inputs.rows();
        let position = self.inputs.position();
        self.commit_cpu[0].get().write(keep as i32);
        self.commit_cpu[1].get().write(keep as i32 - 1);
        for i in 0..rows {
            self.commit_cpu[2 + i as usize].get().write(if i < keep {
                (position + i) as i32
            } else {
                -1
            });
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    }
    /// Source commit_slot_prefixes: independent keep/keep-1/positions at each
    /// selected slot's CB=2+capacity record. The mapped copy still runs in Step.
    /// # Safety
    /// Same drained-producer, exclusive records and retained-bank contract as
    /// prepare_commit. Versions publish only after the actual Commit fence.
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
        &self.ple
    }
    pub fn ple_arena(&self) -> MappedRange<'a> {
        self.ple_arena
    }
    pub fn ple_buffer(&self, index: u32) -> Result<MappedRange<'a>> {
        let mut offsets = [0; MAX_BUFFERS];
        self.ple.layout(self.inputs.rows(), &mut offsets)?;
        range(
            self.ple_arena,
            Span {
                offset: *offsets.get(index as usize).ok_or(Error::Invalid)?,
                bytes: self.ple.buffer_bytes(index, self.inputs.rows())?,
            },
        )
    }
    /// Per-row post-advance PLE histories. The owner keeps these frozen until
    /// its accepted-prefix Commit drains; this view publishes no Commit.
    pub fn ple_snapshots(&self) -> Result<MappedRange<'a>> {
        self.ple_buffer(native_ple::decode_ple_buffer::SNAPSHOTS)
    }
    pub fn head(&self) -> &Graph<'a> {
        &self.head
    }
    pub fn head_arena(&self) -> MappedRange<'a> {
        self.head_arena
    }
    pub fn head_buffer(&self, index: u32) -> Result<MappedRange<'a>> {
        let mut offsets = [0; MAX_BUFFERS];
        self.head.layout(self.inputs.rows(), &mut offsets)?;
        range(
            self.head_arena,
            Span {
                offset: *offsets.get(index as usize).ok_or(Error::Invalid)?,
                bytes: self.head.buffer_bytes(index, self.inputs.rows())?,
            },
        )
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
        for value in &self.targets[..self.inputs.rows() as usize] {
            let token = value.get().read_volatile();
            if token < 0 || token as u32 >= vocab {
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
    Head { verdict: bool },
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
            V::NATIVE_COMMIT_HOST => range(window.commit_host, Span { offset: 0, bytes })?,
            V::NATIVE_COMMIT_RECORDS => range(window.commit_device, Span { offset: 0, bytes })?,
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
