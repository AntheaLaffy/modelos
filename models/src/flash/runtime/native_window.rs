// SPDX-License-Identifier: MIT
//! One charged window retains the prelude, every layer's Commit inputs and
//! the head. The owner supplies storage and orders the existing Step fences.
use super::{
    composition::Span,
    native_frame::{append, array, range},
    NativeInputFrame, NativeInputLayout, NativeLayerFrame, NativeLayerLayout,
};
use crate::flash::{arch, Model};
use core::alloc::Layout;
use modelos_core::{
    memory::state::transfer::MappedRange,
    model::graph::{Graph, Places, MAX_BUFFERS},
    Error, Result,
};
const HEAD_WORDS: usize = 16;
const HEAD_PLANES: usize = 3;
/// Layer 0's buffers read back after the per-layer FFN outputs (`probe`):
/// R1 found NaN from layer 0's FFN output onward, so these say which of its
/// earlier writes turns first (attention injection, route weights, GDN QKV,
/// GDN gate).
const PROBE_PLANES: usize = 4;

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
    head_host: Span,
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
        let n = arch::decode_ple(model, &mut raw)?;
        let graph = Graph::parse(&raw[..n])?;
        let mut offsets = [0; MAX_BUFFERS];
        let ple_device = append(
            &mut device,
            array::<u8>(graph.layout(capacity, &mut offsets)?)?,
        )?;
        let head_graph = append(&mut host, array::<u8>(arch::GRAPH_BYTES as u64)?)?;
        let mut raw = [0; arch::GRAPH_BYTES];
        let n = arch::decode_head(model, &mut raw)?;
        let graph = Graph::parse(&raw[..n])?;
        let mut offsets = [0; MAX_BUFFERS];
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
        let head_host = append(
            &mut host,
            array::<u32>(
                HEAD_WORDS as u64 * (HEAD_PLANES as u64 + u64::from(layers) + PROBE_PLANES as u64),
            )?,
        )?;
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
            head_host,
        })
    }
}

pub enum NativeCommitInputs<'a> {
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
pub struct NativeWindowFrame<'a> {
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
    head_words: &'a [core::cell::UnsafeCell<u32>],
    head_host: MappedRange<'a>,
}
impl<'a> NativeWindowFrame<'a> {
    /// # Safety
    /// CPU/host are exactly the same exclusive charged RAM and device is the
    /// charged workspace, all MMU-fenced. The layout belongs to this Model.
    /// No prior reader, writer or state Commit is live. Retain both Objects,
    /// mappings and CPU storage through every accepted consumer, including
    /// cancellation/error/quarantine. Only CPU records are initialized here;
    /// no upload, source publication, state Commit or execution is implied.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn initialize(
        layout: NativeWindowLayout,
        model: &Model<'_>,
        tokens: &[u32],
        position: u32,
        self_commit: bool,
        hits: bool,
        cpu: &'a mut [u8],
        host: MappedRange<'a>,
        device: MappedRange<'a>,
    ) -> Result<Self> {
        let rows = u32::try_from(tokens.len()).map_err(|_| Error::Capacity)?;
        let end = position.checked_add(rows).ok_or(Error::Invalid)?;
        Self::initialize_positioned(
            layout,
            model,
            tokens,
            position..end,
            self_commit,
            hits,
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
        positions: &[u32],
        self_commit: bool,
        hits: bool,
        cpu: &'a mut [u8],
        host: MappedRange<'a>,
        device: MappedRange<'a>,
    ) -> Result<Self> {
        Self::initialize_positioned(
            layout,
            model,
            tokens,
            positions.iter().copied(),
            self_commit,
            hits,
            cpu,
            host,
            device,
        )
    }
    #[allow(clippy::too_many_arguments)]
    unsafe fn initialize_positioned(
        layout: NativeWindowLayout,
        model: &Model<'_>,
        tokens: &[u32],
        positions: impl ExactSizeIterator<Item = u32> + Clone,
        self_commit: bool,
        hits: bool,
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
        let mut host_layout = Layout::from_size_align(0, 256).map_err(|_| Error::Capacity)?;
        append(
            &mut host_layout,
            array::<NativeLayerFrame<'_>>(u64::from(layout.layers))?,
        )?;
        append(&mut host_layout, layout.inputs.host)?;
        let mut device_layout = Layout::from_size_align(0, 256).map_err(|_| Error::Capacity)?;
        append(&mut device_layout, layout.inputs.device)?;
        let mut consumed = layout.input_host.offset + layout.input_host.bytes;
        for layer in 0..layout.layers {
            let part = NativeLayerLayout::new(model, layer, layout.capacity)?;
            let h = append(&mut host_layout, part.host)?;
            let d = append(&mut device_layout, part.device)?;
            let (_, tail) = cpu.split_at_mut((h.offset - consumed) as usize);
            let (bytes, tail) = tail.split_at_mut(h.bytes as usize);
            cpu = tail;
            consumed = h.offset + h.bytes;
            frames
                .add(layer as usize)
                .write(NativeLayerFrame::initialize(
                    part,
                    model,
                    inputs.rows(),
                    self_commit,
                    hits,
                    bytes,
                    range(host, h)?,
                    range(device, d)?,
                )?);
        }
        let (_, cpu) = cpu.split_at_mut((layout.ple_graph.offset - consumed) as usize);
        let (ple_bytes, cpu) = cpu.split_at_mut(layout.ple_graph.bytes as usize);
        let n = arch::decode_ple(model, ple_bytes)?;
        let ple = Graph::parse(&ple_bytes[..n])?;
        let consumed = layout.ple_graph.offset + layout.ple_graph.bytes;
        let (_, cpu) = cpu.split_at_mut((layout.head_graph.offset - consumed) as usize);
        let (bytes, cpu) = cpu.split_at_mut(layout.head_graph.bytes as usize);
        // Retain the existing head graph and append only its real mapped
        // readback. Its original eight buffer identities stay unchanged.
        let mut raw = [0; arch::GRAPH_BYTES];
        let n = arch::decode_head(model, &mut raw)?;
        let mut writer = modelos_core::model::graph::Writer::<0, 8, 64, 1024>::new([]);
        let mut buffers = [modelos_core::model::graph::Operand::default(); 8];
        writer.append(&Graph::parse(&raw[..n])?, &[], &mut buffers)?;
        writer.stage(
            "mapped_i32",
            0,
            0,
            0,
            0,
            arch::segment::HEAD,
            &[
                buffers[arch::decode_head_buffer::IDS as usize],
                modelos_core::model::graph::Operand {
                    kind: modelos_core::model::graph::Operand::LIVE,
                    index: crate::flash::vocabulary::NATIVE_TARGET_IDS,
                },
            ],
        )?;
        for plane in 0..HEAD_PLANES as u32 + layout.layers + PROBE_PLANES as u32 {
            writer.stage(
                "mapped_i32",
                0,
                0,
                0,
                0,
                arch::segment::HEAD,
                &[
                    modelos_core::model::graph::Operand {
                        kind: modelos_core::model::graph::Operand::LIVE,
                        index: crate::flash::vocabulary::NATIVE_HEAD_SOURCE + plane,
                    },
                    modelos_core::model::graph::Operand {
                        kind: modelos_core::model::graph::Operand::LIVE,
                        index: crate::flash::vocabulary::NATIVE_HEAD_HOST + plane,
                    },
                ],
            )?;
        }
        let n = writer.finish(bytes)?;
        let head = Graph::parse(&bytes[..n])?;
        let consumed = layout.head_graph.offset + layout.head_graph.bytes;
        let (_, cpu) = cpu.split_at_mut((layout.commit_graph.offset - consumed) as usize);
        let (bytes, cpu) = cpu.split_at_mut(layout.commit_graph.bytes as usize);
        let n = arch::decode_commit(model, bytes)?;
        let commit = Graph::parse(&bytes[..n])?;
        let consumed = layout.commit_graph.offset + layout.commit_graph.bytes;
        let (_, cpu) = cpu.split_at_mut((layout.commit_host.offset - consumed) as usize);
        let (records, cpu) = cpu.split_at_mut(layout.commit_host.bytes as usize);
        core::ptr::write_bytes(records.as_mut_ptr(), 0, records.len());
        let commit_cpu = core::slice::from_raw_parts(records.as_ptr().cast(), records.len() / 4);
        let consumed = layout.commit_host.offset + layout.commit_host.bytes;
        let (_, cpu) = cpu.split_at_mut((layout.target_host.offset - consumed) as usize);
        let (targets, cpu) = cpu.split_at_mut(layout.target_host.bytes as usize);
        core::ptr::write_bytes(targets.as_mut_ptr(), 0xff, targets.len());
        let targets = core::slice::from_raw_parts(targets.as_ptr().cast(), targets.len() / 4);
        let consumed = layout.target_host.offset + layout.target_host.bytes;
        let (_, cpu) = cpu.split_at_mut((layout.head_host.offset - consumed) as usize);
        let (head_words, _) = cpu.split_at_mut(layout.head_host.bytes as usize);
        core::ptr::write_bytes(head_words.as_mut_ptr(), 0xff, head_words.len());
        let head_words =
            core::slice::from_raw_parts(head_words.as_ptr().cast(), head_words.len() / 4);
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
            head_words,
            head_host: range(host, layout.head_host)?,
        })
    }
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
    pub unsafe fn prepare_commit<'p>(
        &'p self,
        keep: u32,
        base: &'p dyn Places,
    ) -> Result<impl Places + 'p> {
        let rows = self.inputs.rows();
        let position = self.inputs.position();
        if self.self_commit
            || keep == 0
            || keep > rows
            || position
                .checked_add(rows - 1)
                .is_none_or(|n| n > i32::MAX as u32)
        {
            return Err(Error::Invalid);
        }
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
        Ok(NativeCommitPlaces {
            window: self,
            base,
            banked: false,
        })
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
        impl Places + 'p,
        crate::flash::vocabulary::BankGroups<'plan, 'a>,
    )> {
        if self.self_commit
            || groups.rows() != self.inputs.rows()
            || keeps.len() != groups.groups().len()
        {
            return Err(Error::Invalid);
        }
        let groups = groups
            .for_commit(self.layout.capacity)
            .map_err(|_| Error::Invalid)?;
        for (group, &keep) in groups.groups().iter().zip(keeps) {
            if group.bank.selected() >= self.layout.banks || keep == 0 || keep > group.rows {
                return Err(Error::Invalid);
            }
        }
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
        Ok((
            NativeCommitPlaces {
                window: self,
                base,
                banked: true,
            },
            groups,
        ))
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
    /// Layer 0's probed buffer `index` (`PROBE_PLANES`), as its address and
    /// bytes: the attention injection, the route weights, then the GDN QKV
    /// and gate (the FFN output where layer 0 commits no GDN state).
    pub(super) fn probe(&self, index: u32) -> Result<(u64, u64)> {
        let frame = self.layer(0)?;
        let ports = frame.layout().ports;
        let buffer = match (index, ports.gdn_commit) {
            (0, _) => ports.injection,
            (1, _) => ports.route_weights,
            (2, Some(gdn)) => gdn[0],
            (3, Some(gdn)) => gdn[2],
            (2 | 3, None) => ports.combined,
            _ => return Err(Error::Invalid),
        };
        let range = frame.buffer(buffer)?;
        Ok((range.address(), range.bytes()))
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
        self.ple_buffer(arch::decode_ple_buffer::SNAPSHOTS)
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
        let ports = frame.layout().ports;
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
    pub fn places<'p>(
        &'p self,
        layer: u32,
        base: &'p dyn Places,
    ) -> Result<NativeWindowPlaces<'p, 'a>> {
        self.layer(layer)?;
        Ok(NativeWindowPlaces {
            window: self,
            layer,
            base,
        })
    }
    /// Head and MTP consume the final raw residual, independently of the head's
    /// mixed output. Its final layer write must have fenced before their use.
    pub fn head_places<'p>(&'p self, base: &'p dyn Places) -> impl Places + 'p {
        NativeHeadPlaces { window: self, base }
    }
    /// Raw FP32 bits from the last row, never reference tokens or a readiness proof.
    /// # Safety
    /// The exact head/readback Program fenced, and all writers remain excluded.
    pub(super) unsafe fn head_words(&self, plane: usize) -> Result<[u32; HEAD_WORDS]> {
        if plane >= HEAD_PLANES + self.layout.layers as usize + PROBE_PLANES {
            return Err(Error::Invalid);
        }
        let start = plane.checked_mul(HEAD_WORDS).ok_or(Error::Invalid)?;
        let words = self
            .head_words
            .get(start..start + HEAD_WORDS)
            .ok_or(Error::Invalid)?;
        let mut out = [0; HEAD_WORDS];
        for (dst, src) in out.iter_mut().zip(words) {
            *dst = src.get().read_volatile();
        }
        Ok(out)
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
    /// The existing shared greedy-prefix mechanism, after target readback.
    /// # Safety
    /// Same fence/borrow contract as target_tokens. The admitted inputs are
    /// one target input followed by the drafts this window actually verified.
    pub unsafe fn greedy_keep(&self, vocab: u32) -> Result<u32> {
        crate::verify::accepted_prefix(&self.inputs.tokens()[1..], self.target_tokens(vocab)?)
            .map_err(|_| Error::Invalid)
    }
}
pub struct NativeWindowPlaces<'p, 'a> {
    window: &'p NativeWindowFrame<'a>,
    layer: u32,
    base: &'p dyn Places,
}
impl Places for NativeWindowPlaces<'_, '_> {
    fn weight(&self, layer: u32, role: u32) -> Result<(u64, u64)> {
        self.base.weight(layer, role)
    }
    fn state(&self, group: u32) -> Result<(u64, u64)> {
        self.base.state(group)
    }
    fn live(&self, layer: u32, role: u32) -> Result<(u64, u64)> {
        if layer != self.layer {
            return Err(Error::Invalid);
        }
        let previous = if layer > 1 {
            let frame = self.window.layer(layer - 1)?;
            let ports = frame.layout().ports;
            Some((
                frame.buffer(ports.combined)?,
                frame.buffer(ports.injection)?,
            ))
        } else {
            None
        };
        let inputs = self.window.inputs.places(self.base);
        self.window
            .layer(layer)?
            .places(&inputs, self.window.inputs.residual()?, previous)
            .live(layer, role)
    }
}
struct NativeHeadPlaces<'p, 'a> {
    window: &'p NativeWindowFrame<'a>,
    base: &'p dyn Places,
}
impl Places for NativeHeadPlaces<'_, '_> {
    fn weight(&self, layer: u32, role: u32) -> Result<(u64, u64)> {
        self.base.weight(layer, role)
    }
    fn state(&self, group: u32) -> Result<(u64, u64)> {
        self.base.state(group)
    }
    fn live(&self, layer: u32, role: u32) -> Result<(u64, u64)> {
        use crate::flash::vocabulary as V;
        let planes = HEAD_PLANES as u32 + self.window.layout.layers + PROBE_PLANES as u32;
        if (V::NATIVE_HEAD_SOURCE..V::NATIVE_HEAD_SOURCE + planes).contains(&role) {
            let plane = role - V::NATIVE_HEAD_SOURCE;
            let first_probe = HEAD_PLANES as u32 + self.window.layout.layers;
            if plane >= first_probe {
                // The last row's words, kept inside the probed buffer: a
                // route-weight row is narrower than the 64 bytes copied.
                let (address, bytes) = self.window.probe(plane - first_probe)?;
                let rows = u64::from(self.window.inputs.rows());
                let width = (HEAD_WORDS * 4) as u64;
                let last = address + bytes / rows * (rows - 1);
                let start = last
                    .min((address + bytes).saturating_sub(width))
                    .max(address);
                return Ok((start, width));
            }
            let source = match plane {
                0 => self.window.inputs.residual()?,
                1 => self.window.head_buffer(arch::decode_head_buffer::MIXED)?,
                2 => self.window.head_buffer(arch::decode_head_buffer::LOGITS)?,
                plane => {
                    let frame = self.window.layer(plane - HEAD_PLANES as u32)?;
                    frame.buffer(frame.layout().ports.combined)?
                }
            };
            let rows = u64::from(self.window.inputs.rows());
            return Ok((
                source.address() + source.bytes() / rows * (rows - 1),
                (HEAD_WORDS * 4) as u64,
            ));
        }
        if (V::NATIVE_HEAD_HOST..V::NATIVE_HEAD_HOST + planes).contains(&role) {
            return Ok((
                self.window.head_host.address()
                    + u64::from(role - V::NATIVE_HEAD_HOST) * (HEAD_WORDS * 4) as u64,
                (HEAD_WORDS * 4) as u64,
            ));
        }
        if role == crate::flash::vocabulary::NATIVE_TARGET_IDS {
            Ok((
                self.window.target_host.address(),
                u64::from(self.window.inputs.rows()) * 4,
            ))
        } else {
            self.window.inputs.places(self.base).live(layer, role)
        }
    }
}
struct NativeCommitPlaces<'p, 'a> {
    window: &'p NativeWindowFrame<'a>,
    base: &'p dyn Places,
    banked: bool,
}
impl Places for NativeCommitPlaces<'_, '_> {
    fn weight(&self, layer: u32, role: u32) -> Result<(u64, u64)> {
        self.base.weight(layer, role)
    }
    fn state(&self, group: u32) -> Result<(u64, u64)> {
        self.base.state(group)
    }
    fn live(&self, layer: u32, role: u32) -> Result<(u64, u64)> {
        use crate::flash::vocabulary as V;
        let window = self.window;
        let bytes = if self.banked {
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
            _ => return self.base.live(layer, role),
        };
        Ok((view.address(), view.bytes()))
    }
}
#[cfg(test)]
#[path = "native_window_tests.rs"]
mod tests;
