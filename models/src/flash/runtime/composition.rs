// SPDX-License-Identifier: MIT
//! Charged views for composed rounds. The activation owns both Objects;
//! this module only lays out and borrows their model buffers.
use super::super::{expert::Hidden, mmq, walk::prompt::GroupRows, Model};
use core::{
    alloc::Layout,
    cell::{Cell, UnsafeCell},
};
use modelos_core::{
    gpu::{page_tables::Mapping, program::StagingLayout},
    memory::state::transfer::{CommandLayout, MappedRange},
    model::graph::{Graph, MAX_BUFFERS},
    Error, Result,
};
#[path = "composition_draft.rs"]
mod draft;
pub use draft::{DraftBatch, DraftRound};

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Span {
    pub offset: u64,
    pub bytes: u64,
}
#[derive(Clone, Copy)]
#[repr(usize)]
pub enum DeviceBuffer {
    GateUpWeights,
    DownWeights,
    QuantizedInput,
    GateUp,
    Hidden,
    QuantizedHidden,
    Fixup,
    StreamRing,
    JoinWorkspace,
    JoinCounts,
    JoinSlots,
    JoinSource,
    JoinBounds,
}
#[derive(Clone, Copy)]
#[repr(usize)]
pub enum HostBuffer {
    RouteIds,
    RouteWeights,
    Slots,
    Bounds,
    Identity,
    Input,
    Routed,
    Positions,
    MtpRecords,
    Ple,
    Source,
    Counts,
    Offsets,
    Order,
    PleRows,
    OperandMappings,
    JoinStrategy,
    JoinTable,
    JoinSeed,
    JoinPolicyVersion,
    StateCounts,
    Tokens,
    /// E-9 graph bytes, one retained Work and four coherent bound integers.
    MtpBatch,
    /// Source Region descriptors for the independently backed expert copy.
    CopyRegions,
    /// Original transfer descriptors, commands and their own release word.
    CopyCommands,
}
#[derive(Clone, Copy)]
pub struct CompositionLayout {
    /// Logical prompt budget; scheduling still uses this value.
    pub rows: u32,
    /// Charged row storage shared by prompt and native window Programs.
    pub capacity: u32,
    pub layers: u32,
    pub experts: u32,
    pub top_k: u32,
    pub units: u32,
    pub arena_bytes: u64,
    pub frame: Layout,
    pub staging: StagingLayout,
    copy: CommandLayout,
    device: [Span; 13],
    host: [Span; 25],
}
fn append(layout: &mut Layout, bytes: u64) -> Result<Span> {
    let part = Layout::from_size_align(usize::try_from(bytes).map_err(|_| Error::Capacity)?, 256)
        .map_err(|_| Error::Capacity)?;
    let (next, at) = layout.extend(part).map_err(|_| Error::Capacity)?;
    *layout = next;
    Ok(Span {
        offset: at as u64,
        bytes,
    })
}
fn bytes(parts: &[u64]) -> Result<u64> {
    parts
        .iter()
        .try_fold(1u64, |a, &b| a.checked_mul(b).ok_or(Error::Capacity))
}
impl CompositionLayout {
    pub fn new(model: &Model<'_>, graph: &Graph<'_>, units: u32, bank: usize) -> Result<Self> {
        if units == 0 {
            return Err(Error::Invalid);
        }
        let g = model
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        let rows = model.execution_rows();
        let entries = rows.checked_mul(g.top_k).ok_or(Error::Capacity)?;
        let mut offsets = [0; MAX_BUFFERS];
        let graph_bytes = graph.layout(rows, &mut offsets)?;
        let mut device_layout = Layout::from_size_align(
            usize::try_from(graph_bytes).map_err(|_| Error::Capacity)?,
            256,
        )
        .map_err(|_| Error::Capacity)?;
        let mut gate_up = 0;
        let mut down = 0;
        let mut blob = 0;
        for layer in 0..g.layers {
            let f = model.experts().format(layer).map_err(|_| Error::Invalid)?;
            gate_up = gate_up.max(bytes(&[u64::from(f.ff), 2, f.gu_row])?);
            down = down.max(bytes(&[u64::from(f.n), f.down_row])?);
            blob = blob.max(f.bytes);
        }
        let mut fixup = 0;
        for i in 0..model.prompt().mmq_rows() {
            let k = model.prompt().mmq(i).map_err(|_| Error::Invalid)?;
            fixup = fixup.max(bytes(&[
                u64::from(units),
                u64::from(k.i),
                u64::from(k.j),
                4,
            ])?);
        }
        // The original gather kernel accepts sixteen Experts. The MMQ
        // stream-k fixup, when needed, has one tile per actual compute unit.
        let join = super::super::decision::rows_layout(g.experts, entries)?;
        let mut device = [Span::default(); 13];
        for (slot, size) in device.iter_mut().zip([
            gate_up
                .checked_mul(16)
                .and_then(|n| n.checked_add(4096))
                .ok_or(Error::Capacity)?,
            down.checked_mul(16)
                .and_then(|n| n.checked_add(4096))
                .ok_or(Error::Capacity)?,
            mmq::q8_bytes(entries, g.n).map_err(|_| Error::Capacity)?,
            bytes(&[u64::from(entries), u64::from(g.ff), 8])?,
            bytes(&[u64::from(entries), u64::from(g.ff), 4])?,
            mmq::q8_bytes(entries, g.ff).map_err(|_| Error::Capacity)?,
            fixup,
            // Original grouped staged walk: two sixteen-Expert intervals.
            // The next copies never overwrite the interval compute still reads.
            bytes(&[blob, super::super::walk::prompt::GROUP as u64, 2])?,
            join.device_bytes,
            u64::from(g.experts) * 4,
            u64::from(entries) * 4,
            u64::from(entries) * 4,
            (u64::from(g.experts) + 1) * 4,
        ]) {
            *slot = append(&mut device_layout, size)?;
        }
        let mut frame = Layout::from_size_align(0, 256).map_err(|_| Error::Capacity)?;
        let mut host = [Span::default(); 25];
        let copy = modelos_core::memory::state::transfer::CommandLayout::for_regions(
            super::super::walk::prompt::GROUP as u32,
            bytes(&[blob, super::super::walk::prompt::GROUP as u64])?,
        )
        .map_err(|_| Error::Capacity)?;
        let state_rows = model.state_access_count()? as u64;
        let row = u64::from(rows);
        let pairs = u64::from(entries);
        for (slot, size) in host.iter_mut().zip([
            pairs * 4,
            pairs * 4,
            pairs * 4,
            super::super::walk::prompt::bounds_words(g.experts as usize)? as u64 * 4,
            pairs * 4,
            bytes(&[row, u64::from(g.n), 4])?,
            bytes(&[pairs, u64::from(g.n), 4])?,
            row * 16,
            bytes(&[row, u64::from(model.live().draft.heads) + 5, 4])?,
            bytes(&[row, u64::from(g.n), 4])?,
            pairs * 4,
            u64::from(g.experts) * 4,
            (u64::from(g.experts) + 1) * 4,
            (u64::from(g.experts) + 3) * 4,
            row * super::super::ple::HEADS as u64 * 4,
            // Retain every publisher's aliases, including admitted module,
            // state/local and command views. RAM-pool aliases may first
            // appear after an earlier prompt chunk has already completed.
            bytes(&[
                (model.image().program_aliases() as usize
                    + model.image().tensors.maps() as usize
                    + model.image().controls().maps() as usize
                    + model.prompt().modules() as usize
                    + modelos_core::model::activation::CODE_STAGING_MAPS
                    + modelos_core::model::activation::RESOURCE_MAPPINGS
                    + modelos_core::model::activation::ACCEPTANCE_MAPS
                    + modelos_core::model::MAX_CACHE_CHUNKS
                    + modelos_core::memory::tier::POOL_CHUNKS) as u64,
                core::mem::size_of::<&Mapping>() as u64,
            ])?,
            u64::from(g.layers) * 4,
            bytes(&[u64::from(g.layers), u64::from(g.experts), 4])?,
            join.host_bytes,
            8,
            bytes(&[
                state_rows,
                u64::from(model.live().slots.count),
                core::mem::size_of::<modelos_core::memory::access::StateCounter>() as u64,
            ])?,
            row * 4,
            super::super::arch::GRAPH_BYTES as u64
                + core::mem::size_of::<modelos_core::Work>() as u64
                + 16,
            bytes(&[
                super::super::walk::prompt::GROUP as u64,
                core::mem::size_of::<modelos_core::memory::Region>() as u64,
            ])?,
            copy.bytes,
        ]) {
            *slot = append(&mut frame, size)?;
        }
        // Bound one segment from the existing builders: two group phases
        // (gather/MMQ/fixup), embedding/scalar row launches, or captured MTP.
        let mut kernels = (g.experts as usize)
            .checked_mul(6)
            .and_then(|n| n.checked_add(4))
            .ok_or(Error::Capacity)?
            .max(rows as usize + 64);
        for i in 0..model.image().graphs.count() {
            let t = model.image().graphs.get(i).map_err(|_| Error::Invalid)?;
            if t.kind() == modelos_core::image::TEMPLATE_DRAFT_PROMPT {
                kernels = kernels.max(
                    (rows.min(super::MTP_ROWS) as usize)
                        .checked_mul(t.qmds().div_ceil(t.rows()) as usize)
                        .ok_or(Error::Capacity)?,
                );
            }
        }
        let copies = (g.experts as usize)
            .checked_mul(3)
            .ok_or(Error::Capacity)?
            .max(
                (rows.min(super::MTP_ROWS) as usize)
                    .checked_mul(4)
                    .ok_or(Error::Capacity)?,
            )
            .max(super::MAX_COPIES);
        let staging = StagingLayout::for_launches(bank, kernels, kernels, copies)
            .map_err(|_| Error::Capacity)?;
        Ok(Self {
            rows: model.prompt().chunk(),
            capacity: rows,
            layers: g.layers,
            experts: g.experts,
            top_k: g.top_k,
            units,
            arena_bytes: device_layout.pad_to_align().size() as u64,
            frame: frame.pad_to_align(),
            staging,
            device,
            host,
            copy,
        })
    }
    pub fn device(&self, id: DeviceBuffer) -> Span {
        self.device[id as usize]
    }
    pub fn host(&self, id: HostBuffer) -> Span {
        self.host[id as usize]
    }
}

/// The coherent frame is initialized once by activation and mapped later.
/// Shared fields are UnsafeCell bytes; the owner orders accesses by Op fences.
#[derive(Clone, Copy)]
pub struct CompositionFrame<'a> {
    pub layout: CompositionLayout,
    cpu: &'a [UnsafeCell<u8>],
    mapped: Option<MappedRange<'a>>,
}
impl<'a> CompositionFrame<'a> {
    /// # Safety
    /// Exclusive charged frame, pinned through every returned view and Step.
    pub unsafe fn initialize(layout: CompositionLayout, cpu: &'a mut [u8]) -> Result<Self> {
        if cpu.len() != layout.frame.size() || cpu.as_ptr() as usize % layout.frame.align() != 0 {
            return Err(Error::Invalid);
        }
        core::ptr::write_bytes(cpu.as_mut_ptr(), 0, cpu.len());
        let counts = layout.host(HostBuffer::StateCounts);
        let count = counts.bytes as usize
            / core::mem::size_of::<modelos_core::memory::access::StateCounter>();
        let rows = cpu
            .as_mut_ptr()
            .add(counts.offset as usize)
            .cast::<modelos_core::memory::access::StateCounter>();
        for i in 0..count {
            rows.add(i)
                .write(modelos_core::memory::access::StateCounter::new());
        }
        let seed = layout.host(HostBuffer::JoinSeed);
        let words = core::slice::from_raw_parts_mut(
            cpu.as_mut_ptr().add(seed.offset as usize).cast::<u32>(),
            seed.bytes as usize / 4,
        );
        super::super::decision::seed_choice(
            layout.experts,
            layout.capacity * layout.top_k,
            layout.capacity,
            words,
        )?;
        super::super::decision::seed_rows(layout.experts, layout.capacity * layout.top_k, words)?;
        let cpu = core::slice::from_raw_parts(cpu.as_ptr().cast::<UnsafeCell<u8>>(), cpu.len());
        Ok(Self {
            layout,
            cpu,
            mapped: None,
        })
    }
    /// # Safety
    /// This MMU-fenced range aliases exactly this frame's exclusive RAM bytes.
    pub unsafe fn bind_mapping(&mut self, range: MappedRange<'a>) -> Result<()> {
        if range.bytes() != self.layout.frame.size() as u64 || self.mapped.is_some() {
            return Err(Error::Invalid);
        }
        self.mapped = Some(range);
        Ok(())
    }
    /// Read-only per-view inputs in the original charged frame. Empty rows
    /// have no attribution; callers order their reads at the policy hook.
    pub fn state_counts(&self) -> modelos_core::memory::access::StateCounters<'a> {
        let span = self.layout.host(HostBuffer::StateCounts);
        let rows = unsafe {
            core::slice::from_raw_parts(
                self.cpu
                    .as_ptr()
                    .add(span.offset as usize)
                    .cast::<modelos_core::memory::access::StateCounter>(),
                span.bytes as usize
                    / core::mem::size_of::<modelos_core::memory::access::StateCounter>(),
            )
        };
        modelos_core::memory::access::StateCounters::new(rows)
    }
    pub fn finish(self, graph: Graph<'a>, arena: MappedRange<'a>) -> Result<Composition<'a>> {
        if arena.bytes() < self.layout.arena_bytes {
            return Err(Error::Capacity);
        }
        Ok(Composition {
            graph,
            arena,
            frame: self,
            mapped: self.mapped.ok_or(Error::State)?,
            join_memo: Cell::new(None),
        })
    }
}
/// The existing group builders' operands, borrowed from the activation.
/// Weight gathers reuse their group scratch; down reads group-local Q8 rows
/// and writes this group's interval in the shared coherent output.
#[derive(Clone, Copy)]
pub struct GroupBuffers<'a> {
    pub gate_up: mmq::Product<'a>,
    pub hidden: Hidden<'a>,
    pub down: mmq::Product<'a>,
}

fn subrange<'a>(range: MappedRange<'a>, offset: u64, bytes: u64) -> Result<MappedRange<'a>> {
    if offset > range.bytes() || bytes > range.bytes() - offset {
        return Err(Error::Capacity);
    }
    super::super::program::sub(range, offset, bytes).map_err(|_| Error::Invalid)
}

/// Initialized coherent metadata for prompt cells whose next tokens are
/// known. The PLE table reader still has to fill `ple_output` from `ple_rows`
/// before PRELUDE; preparing these records starts no I/O.
#[derive(Clone, Copy)]
pub struct PromptInputs<'a> {
    pub tokens: &'a [u32],
    pub positions: super::super::qsa::PositionRows<'a>,
    pub ple_rows: &'a [u32],
    pub ple_output: *mut f32,
}

/// Borrowed buffers for one model; runtime stages retain the activation's
/// actual mappings, not nominal addresses or another allocation.
pub struct Composition<'a> {
    pub graph: Graph<'a>,
    pub arena: MappedRange<'a>,
    frame: CompositionFrame<'a>,
    mapped: MappedRange<'a>,
    /// The last `join_declaration` result and its `(layer, rows)` key. The
    /// declaration depends only on the graph and those two, both fixed for a
    /// round, while the owner asks for it once a stage (route, every group,
    /// tail) on the same layer; recomposing the JOIN segment each time is
    /// repeated work, not new information.
    join_memo: Cell<Option<(u32, u32, modelos_core::model::join::Declaration)>>,
}
impl<'a> Composition<'a> {
    pub fn layout(&self) -> CompositionLayout {
        self.frame.layout
    }
    pub fn state_counts(&self) -> modelos_core::memory::access::StateCounters<'a> {
        self.frame.state_counts()
    }
    /// Bind the captured routing-key port and the Image-declared Join to this
    /// same activation-owned coherent frame, before publishing its CPU worker.
    /// # Safety
    /// All mappings and their CPU aliases are initialized/MMU-fenced and held
    /// until the Walk and all accepted source/CPU/GPU readers retire.
    /// `keys_cpu` is the exact coherent CPU alias of Live.roles.ids.
    pub(crate) unsafe fn window_join(
        &self,
        model: &Model<'_>,
        mappings: &[&Mapping],
        keys_cpu: *const i32,
    ) -> Result<super::super::walk::WindowJoin> {
        use modelos_core::model::{graph::Places, join};
        struct Window<'p, 'a> {
            composition: &'p Composition<'a>,
            keys: MappedRange<'a>,
        }
        impl Places for Window<'_, '_> {
            fn weight(&self, l: u32, r: u32) -> Result<(u64, u64)> {
                self.composition.weight(l, r)
            }
            fn state(&self, g: u32) -> Result<(u64, u64)> {
                self.composition.state(g)
            }
            fn live(&self, l: u32, r: u32) -> Result<(u64, u64)> {
                if r == super::super::vocabulary::WINDOW_KEYS {
                    Ok((self.keys.address(), self.keys.bytes()))
                } else {
                    self.composition.live(l, r)
                }
            }
        }
        let live = model.live();
        let bytes = u64::from(live.plan.cap) * 4;
        let keys = super::super::program::locate(mappings, live.roles.ids.va, bytes)
            .map_err(|_| Error::Invalid)?;
        let places = Window {
            composition: self,
            keys,
        };
        let rows = live
            .plan
            .cap
            .checked_div(live.top_k)
            .ok_or(Error::Invalid)?;
        let mut declaration = None;
        join::resolve(
            &self.graph,
            &places,
            0..1,
            super::super::arch::segment::WINDOW_JOIN,
            rows,
            |d| {
                if d.group != super::super::arch::EXPERT_GROUP || declaration.is_some() {
                    return Err(Error::Invalid);
                }
                declaration = Some(d);
                Ok(())
            },
        )?;
        super::super::walk::WindowJoin::after_mapping(
            declaration.ok_or(Error::Invalid)?,
            live.residency.layers,
            [
                keys,
                self.host(HostBuffer::JoinStrategy)?,
                self.host(HostBuffer::JoinTable)?,
            ],
            keys_cpu,
            self.host_pointer(HostBuffer::JoinStrategy).cast(),
            self.host_pointer(HostBuffer::JoinTable).cast(),
            self.host_pointer(HostBuffer::JoinPolicyVersion).cast(),
        )
    }
    /// One Image-declared layer's strategy and split in the charged frame.
    pub fn join_ranges(&self, layer: u32) -> Result<(MappedRange<'a>, MappedRange<'a>)> {
        if layer >= self.frame.layout.layers {
            return Err(Error::Invalid);
        }
        let entries = u64::from(self.frame.layout.experts);
        Ok((
            subrange(
                self.host(HostBuffer::JoinStrategy)?,
                u64::from(layer) * 4,
                4,
            )?,
            subrange(
                self.host(HostBuffer::JoinTable)?,
                u64::from(layer) * entries * 4,
                entries * 4,
            )?,
        ))
    }
    /// Borrow the generic OS policy-bank port over this charged frame.
    pub fn join_bank(&self) -> Result<modelos_core::model::join::Bank<'a>> {
        let layout = self.frame.layout;
        unsafe {
            modelos_core::model::join::Bank::from_coherent(
                layout.layers,
                layout.experts,
                core::slice::from_raw_parts(
                    self.host_pointer(HostBuffer::JoinStrategy)
                        .cast::<UnsafeCell<u32>>(),
                    layout.layers as usize,
                ),
                core::slice::from_raw_parts(
                    self.host_pointer(HostBuffer::JoinTable)
                        .cast::<UnsafeCell<u32>>(),
                    layout.layers as usize * layout.experts as usize,
                ),
                &*self
                    .host_pointer(HostBuffer::JoinPolicyVersion)
                    .cast::<UnsafeCell<u64>>(),
            )
        }
    }
    /// Publish all layer dictionaries between Steps, without reading route keys.
    /// # Safety
    /// The generic Bank's exclusive publication contract applies to this frame.
    pub unsafe fn publish_join_policy(
        &self,
        version: u64,
        write: impl FnMut(u32, &mut [u32]) -> Result<modelos_core::model::join::Strategy>,
    ) -> Result<()> {
        self.join_bank()?.publish(version, write)
    }
    /// # Safety
    /// Exclusive owner between Steps, after every policy/table/source reader drained.
    pub unsafe fn clear_join_policy(&self) {
        self.join_bank().unwrap().clear();
    }
    unsafe fn join_version(&self) -> u64 {
        self.join_bank().unwrap().version()
    }
    fn join_declaration(
        &self,
        layer: u32,
        rows: u32,
    ) -> Result<modelos_core::model::join::Declaration> {
        if let Some((memo_layer, memo_rows, declaration)) = self.join_memo.get() {
            if (memo_layer, memo_rows) == (layer, rows) {
                return Ok(declaration);
            }
        }
        use modelos_core::model::join;
        let mut declaration = None;
        join::resolve(
            &self.graph,
            self,
            layer..layer.checked_add(1).ok_or(Error::Capacity)?,
            super::super::arch::segment::JOIN,
            rows,
            |join| {
                if join.group != super::super::arch::EXPERT_GROUP || declaration.is_some() {
                    return Err(Error::Invalid);
                }
                declaration = Some(join);
                Ok(())
            },
        )?;
        let declaration = declaration.ok_or(Error::Invalid)?;
        let (strategy, table) = self.join_ranges(layer)?;
        for (declared, bound) in [
            (declaration.keys, self.host(HostBuffer::RouteIds)?),
            (declaration.strategy, strategy),
            (declaration.table, table),
        ] {
            if (declared.value, declared.bytes) != (bound.address(), bound.bytes()) {
                return Err(Error::Invalid);
            }
        }
        self.join_memo.set(Some((layer, rows, declaration)));
        Ok(declaration)
    }
    /// Import a native frame's fenced keys into the existing charged Join
    /// metadata. No membership, policy or placement is computed here.
    /// # Safety
    /// The producer fenced and all previous policy/row readers drained. Keep
    /// the source and this metadata pinned through their accepted consumers.
    pub(crate) unsafe fn import_routes(&self, rows: u32, keys: &[i32]) -> Result<()> {
        let count = rows
            .checked_mul(self.frame.layout.top_k)
            .ok_or(Error::Capacity)? as usize;
        if rows == 0 || rows > self.frame.layout.capacity || keys.len() != count {
            return Err(Error::Invalid);
        }
        let out = core::slice::from_raw_parts_mut(
            self.host_pointer(HostBuffer::RouteIds).cast::<i32>(),
            count,
        );
        out.copy_from_slice(keys);
        Ok(())
    }
    /// Publish a policy writer's output at the graph's declared Join point.
    /// # Safety
    /// The route producer fenced. This owner holds the actual coherent frame
    /// and excludes all policy/row/source readers and writers until publication;
    /// its derived tables and sources stay owned through their accepted readers.
    pub unsafe fn publish_join(
        &self,
        layer: u32,
        rows: u32,
        version: u64,
        write: impl FnOnce(&[i32], &mut [u32]) -> Result<modelos_core::model::join::Strategy>,
    ) -> Result<super::super::vocabulary::JoinPolicy<'a>> {
        let declaration = self.join_declaration(layer, rows)?;
        if self.join_version() != 0 {
            return self.join_policy(layer, rows, version);
        }
        let keys = core::slice::from_raw_parts(
            self.host_pointer(HostBuffer::RouteIds).cast::<i32>(),
            rows as usize * declaration.top_k as usize,
        );
        let split = core::slice::from_raw_parts_mut(
            self.host_pointer(HostBuffer::JoinTable)
                .cast::<u32>()
                .add(layer as usize * declaration.entries as usize),
            declaration.entries as usize,
        );
        let strategy = write(keys, split)?;
        self.host_pointer(HostBuffer::JoinStrategy)
            .cast::<u32>()
            .add(layer as usize)
            .write_volatile(strategy as u32);
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        self.join_policy(layer, rows, version)
    }
    /// Borrow the actual CPU aliases of the declared policy ports for recording.
    /// # Safety
    /// Policy publication and route completion fenced, and no writer can change
    /// these views during recording. Existing derived GPU/CPU rows remain pinned.
    pub unsafe fn join_policy(
        &self,
        layer: u32,
        rows: u32,
        version: u64,
    ) -> Result<super::super::vocabulary::JoinPolicy<'a>> {
        use modelos_core::model::join::{Strategy, Table};
        let declaration = self.join_declaration(layer, rows)?;
        let strategy: Strategy = self
            .host_pointer(HostBuffer::JoinStrategy)
            .cast::<u32>()
            .add(layer as usize)
            .read_volatile()
            .try_into()?;
        let split = core::slice::from_raw_parts(
            self.host_pointer(HostBuffer::JoinTable)
                .cast::<u32>()
                .add(layer as usize * declaration.entries as usize),
            declaration.entries as usize,
        );
        super::super::vocabulary::JoinPolicy::after_policy(
            Table::from_policy(
                strategy,
                if self.join_version() == 0 {
                    version
                } else {
                    self.join_version()
                },
                split,
            ),
            self.join_ranges(layer)?.0,
            self.join_ranges(layer)?.1,
        )
        .map_err(|_| Error::Invalid)
    }
    pub fn device(&self, id: DeviceBuffer) -> Result<MappedRange<'a>> {
        let span = self.frame.layout.device(id);
        super::super::program::sub(self.arena, span.offset, span.bytes).map_err(|_| Error::Invalid)
    }
    pub fn host(&self, id: HostBuffer) -> Result<MappedRange<'a>> {
        let span = self.frame.layout.host(id);
        super::super::program::sub(self.mapped, span.offset, span.bytes).map_err(|_| Error::Invalid)
    }
    /// One original grouped interval; its reader's fence precedes its next fill.
    pub(super) fn stream_ring(&self, interval: usize) -> Result<MappedRange<'a>> {
        if interval > 1 {
            return Err(Error::Invalid);
        }
        let ring = self.device(DeviceBuffer::StreamRing)?;
        let bytes = ring.bytes() / 2;
        subrange(ring, interval as u64 * bytes, bytes)
    }
    /// Record an independently backed transfer through the original OS copy
    /// planner. The same Device retains its commands beside the primary bank.
    /// # Safety
    /// Serialized owner after the sources' successful initialization fences.
    /// Operands include this frame and every source/destination in this Space,
    /// retained through the enclosing Step, including cancellation/recovery.
    /// The destination's preceding readers have fenced; it is disjoint from
    /// live compute inputs. Consumers depend on this copy's completion, and
    /// their own fences must complete before the same interval is written again.
    /// No other writer touches the command/region bank or the destination until
    /// its accepted copy ticket is collected and clear_copy succeeds.
    pub unsafe fn prepare_copy(
        &self,
        device: &mut modelos_core::gpu::execution::GpuDevice<'a, '_>,
        sources: &[MappedRange<'a>],
        destination: MappedRange<'a>,
        operands: &'a [&'a Mapping],
        key: modelos_core::gpu::execution::Key,
        value: u32,
    ) -> Result<modelos_core::resources::Op<'static>> {
        use modelos_core::{
            gpu::{dma::DmaCopy, execution::Submission},
            memory::{
                state::transfer::{CopyPlan, Direction},
                Region,
            },
        };
        // Check the retained bank BEFORE writing even an unposted replacement.
        // Its original borrower is returned only through clear_copy.
        if device.copy_prepared().is_some() {
            return Err(Error::State);
        }
        let regions = self.host(HostBuffer::CopyRegions)?;
        let capacity = regions.bytes() as usize / core::mem::size_of::<Region>();
        if sources.len() > capacity {
            return Err(Error::Capacity);
        }
        let regions = core::slice::from_raw_parts_mut(
            self.host_pointer(HostBuffer::CopyRegions).cast::<Region>(),
            sources.len(),
        );
        let mut offset = 0u64;
        for (out, source) in regions.iter_mut().zip(sources) {
            *out = Region {
                address: source.address(),
                bytes: source.bytes(),
                offset,
                ..Region::default()
            };
            offset = offset.checked_add(source.bytes()).ok_or(Error::Capacity)?;
        }
        let plan = CopyPlan::new(regions, operands, destination, Direction::Save)
            .map_err(|_| Error::Invalid)?;
        let layout = self.frame.layout.copy;
        let frame = self.host(HostBuffer::CopyCommands)?;
        let pointer = self.host_pointer(HostBuffer::CopyCommands);
        let copies = core::slice::from_raw_parts_mut(
            pointer.cast::<DmaCopy>(),
            layout.copy_capacity as usize,
        );
        let commands = core::slice::from_raw_parts_mut(
            pointer.add(layout.commands as usize).cast::<u32>(),
            layout.command_capacity as usize,
        );
        let release = subrange(frame, layout.release, 4)?;
        let words = plan
            .encode(copies, commands, release, value)
            .map_err(|_| Error::Invalid)?;
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        let submission = Submission::copy(
            key,
            frame.address() + layout.commands,
            words as u32,
            &*pointer
                .add(layout.release as usize)
                .cast::<UnsafeCell<u32>>(),
            value,
            operands,
        )?;
        device.prepare_copy(submission)?;
        Ok(modelos_core::resources::Op::Gpu {
            program: key.program,
            segment: key.segment,
            bindings: key.bindings,
        })
    }
    pub fn buffer(&self, index: u32, rows: u32) -> Result<MappedRange<'a>> {
        if rows == 0 || rows > self.frame.layout.capacity {
            return Err(Error::Invalid);
        }
        let mut offsets = [0; MAX_BUFFERS];
        self.graph.layout(rows, &mut offsets)?;
        let offset = *offsets.get(index as usize).ok_or(Error::Invalid)?;
        subrange(self.arena, offset, self.graph.buffer_bytes(index, rows)?)
    }
    /// Copy the actual retained mapping references into this charged frame.
    /// The returned snapshot is independent of its temporary input arrays and
    /// of later pool-map publications. Pointer-identical entries appear once.
    /// # Safety
    /// Exclusive owner after all users of the preceding snapshot drained.
    /// Each mapping is fenced in the same Space and its owner retains it and
    /// its backing through this snapshot's Step, including recovery/cancel.
    pub unsafe fn retain_mappings<'maps>(
        &self,
        base: &[&'maps Mapping],
        pool: &[&'maps Mapping],
    ) -> Result<&'maps [&'maps Mapping]>
    where
        'a: 'maps,
    {
        let span = self.host(HostBuffer::OperandMappings)?;
        let capacity = span.bytes() as usize / core::mem::size_of::<&Mapping>();
        let pointer = self
            .host_pointer(HostBuffer::OperandMappings)
            .cast::<&'maps Mapping>();
        let mut count = 0;
        for &mapping in base.iter().chain(pool) {
            let prefix = core::slice::from_raw_parts(pointer, count);
            if prefix.iter().any(|&old| core::ptr::eq(old, mapping)) {
                continue;
            }
            if count == capacity {
                return Err(Error::Capacity);
            }
            pointer.add(count).write(mapping);
            count += 1;
        }
        Ok(core::slice::from_raw_parts(pointer, count))
    }
    /// Stage QSA positions, MTP next-token records and original PLE row ids
    /// in this activation's charged coherent frame. The sequence includes
    /// history before `position` and one known token after the selected cells.
    ///
    /// # Safety
    /// Exclusive owner after all prior readers drain. Keep this frame pinned
    /// and these metadata buffers unchanged through the next Step's drainage,
    /// including failure/cancel. The returned PLE output is a destination,
    /// not initialized embedding data or a disk-completion receipt.
    pub unsafe fn prompt_inputs(
        &self,
        model: &Model<'_>,
        sequence: &[u32],
        position: u32,
        rows: u32,
    ) -> Result<PromptInputs<'a>> {
        use super::super::{ple, qsa::PositionRows, vocabulary::write_mtp_records};
        let end = position.checked_add(rows).ok_or(Error::Capacity)? as usize;
        if rows == 0 || rows > self.frame.layout.capacity || end >= sequence.len() {
            return Err(Error::Invalid);
        }
        let vocab = model.image().description().vocab;
        if sequence[position.saturating_sub(2) as usize..=end]
            .iter()
            .any(|&t| t >= vocab || t > i32::MAX as u32)
        {
            return Err(Error::Invalid);
        }
        let g = model
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        let block = u32::try_from(model.live().shape[6]).map_err(|_| Error::Invalid)?;
        let heads = model.live().draft.heads;
        let records = if model.image().graphs.count() != 0 || model.composed_draft_declared()? {
            (rows as usize)
                .checked_mul(heads as usize + 5)
                .ok_or(Error::Capacity)?
        } else {
            0
        };
        let hashes = (rows as usize)
            .checked_mul(ple::HEADS)
            .ok_or(Error::Capacity)?;
        for (id, bytes) in [
            (HostBuffer::Tokens, rows as u64 * 4),
            (HostBuffer::Positions, rows as u64 * 16),
            (HostBuffer::MtpRecords, records as u64 * 4),
            (HostBuffer::PleRows, hashes as u64 * 4),
            (
                HostBuffer::Ple,
                rows as u64 * ple::HEADS as u64 * ple::HEAD_DIM as u64 * 4,
            ),
        ] {
            if bytes > self.host(id)?.bytes() {
                return Err(Error::Capacity);
            }
        }
        let tokens = core::slice::from_raw_parts_mut(
            self.host_pointer(HostBuffer::Tokens).cast::<u32>(),
            rows as usize,
        );
        tokens.copy_from_slice(&sequence[position as usize..end]);
        let positions = core::slice::from_raw_parts_mut(
            self.host_pointer(HostBuffer::Positions).cast::<i32>(),
            rows as usize * 4,
        );
        PositionRows::write(positions, position, rows, g.idx_top_k, block)
            .map_err(|_| Error::Invalid)?;
        if records != 0 {
            let mtp = core::slice::from_raw_parts_mut(
                self.host_pointer(HostBuffer::MtpRecords).cast::<i32>(),
                records,
            );
            write_mtp_records(mtp, &sequence[position as usize + 1..=end], position, heads)
                .map_err(|_| Error::Invalid)?;
        }
        let ple_rows = core::slice::from_raw_parts_mut(
            self.host_pointer(HostBuffer::PleRows).cast::<u32>(),
            hashes,
        );
        for (t, out) in ple_rows.chunks_exact_mut(ple::HEADS).enumerate() {
            let at = position as usize + t;
            let prev =
                |distance: usize| at.checked_sub(distance).map_or(-1, |p| sequence[p] as i32);
            let mut selected = [0; ple::HEADS];
            ple::rows(sequence[at] as i32, [prev(2), prev(1)], &mut selected);
            out.copy_from_slice(&selected);
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        Ok(PromptInputs {
            tokens,
            positions: PositionRows::after_upload(positions, self.host(HostBuffer::Positions)?)
                .map_err(|_| Error::Invalid)?,
            ple_rows,
            ple_output: self.host_pointer(HostBuffer::Ple).cast::<f32>(),
        })
    }
    /// Quantize each input token once and scatter its top-k rows through
    /// Strata's inverse slot map. Run once before this layer's GPU groups.
    pub fn expert_input(&self, layer: u32, rows: u32) -> Result<mmq::Quantize<'a>> {
        Ok(mmq::Quantize {
            layer,
            phase: mmq::Phase::GateUp,
            active_rows: rows,
            input: self.buffer(super::super::arch::buffer::MIXED, rows)?,
            slots: Some(self.host(HostBuffer::Slots)?),
            output: self.device(DeviceBuffer::QuantizedInput)?,
        })
    }
    /// Lower one already-planned group's row intervals into the original
    /// MMQ and hidden builders. This chooses no membership or placement.
    pub fn expert_group(
        &self,
        model: &Model<'_>,
        layer: u32,
        rows: u32,
        group: GroupRows,
    ) -> Result<GroupBuffers<'a>> {
        use mmq::{Phase, Product, ProductBuffers};
        let g = model
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        let total = rows.checked_mul(g.top_k).ok_or(Error::Capacity)?;
        if rows == 0
            || rows > self.frame.layout.capacity
            || group.experts == 0
            || group.experts > super::super::walk::prompt::GROUP
            || group.rows == 0
            || group.max_rows == 0
            || group.max_rows > rows
            || group.row.checked_add(group.rows).is_none_or(|n| n > total)
        {
            return Err(Error::Invalid);
        }
        let bounds = self.host(HostBuffer::Bounds)?;
        let ids = self.host(HostBuffer::Identity)?;
        let mut products = [None, None];
        for (i, phase) in [Phase::GateUp, Phase::Down].into_iter().enumerate() {
            let chosen = model
                .select_mmq(
                    layer,
                    phase,
                    group.experts as u32,
                    group.max_rows,
                    self.frame.layout.units,
                )
                .map_err(|_| Error::Invalid)?;
            let fixup = if chosen.fixup {
                Some(subrange(
                    self.device(DeviceBuffer::Fixup)?,
                    0,
                    chosen.fixup_bytes,
                )?)
            } else {
                None
            };
            let (weights, quantized, bound, output, total_rows) = if phase == Phase::GateUp {
                (
                    self.device(DeviceBuffer::GateUpWeights)?,
                    self.device(DeviceBuffer::QuantizedInput)?,
                    group.gate_up_bounds,
                    self.device(DeviceBuffer::GateUp)?,
                    total,
                )
            } else {
                (
                    self.device(DeviceBuffer::DownWeights)?,
                    subrange(
                        self.device(DeviceBuffer::QuantizedHidden)?,
                        0,
                        mmq::q8_bytes(group.rows, g.ff).map_err(|_| Error::Capacity)?,
                    )?,
                    group.down_bounds,
                    subrange(
                        self.host(HostBuffer::Routed)?,
                        bytes(&[u64::from(group.row), u64::from(g.n), 4])?,
                        bytes(&[u64::from(group.rows), u64::from(g.n), 4])?,
                    )?,
                    group.rows,
                )
            };
            products[i] = Some(Product {
                layer,
                phase,
                experts: group.experts as u32,
                total_rows,
                max_rows: group.max_rows,
                units: self.frame.layout.units,
                buffers: ProductBuffers {
                    weights,
                    quantized,
                    bounds: subrange(bounds, bound as u64 * 4, (group.experts as u64 + 1) * 4)?,
                    identity: subrange(ids, 0, u64::from(total_rows) * 4)?,
                    output,
                    fixup,
                },
            });
        }
        let gate_up = products[0].ok_or(Error::State)?;
        let down = products[1].ok_or(Error::State)?;
        Ok(GroupBuffers {
            gate_up,
            down,
            hidden: Hidden {
                layer,
                active_rows: group.rows,
                gate_up: subrange(
                    gate_up.buffers.output,
                    bytes(&[u64::from(group.row), u64::from(g.ff), 8])?,
                    bytes(&[u64::from(group.rows), u64::from(g.ff), 8])?,
                )?,
                hidden: subrange(
                    self.device(DeviceBuffer::Hidden)?,
                    bytes(&[u64::from(group.row), u64::from(g.ff), 4])?,
                    bytes(&[u64::from(group.rows), u64::from(g.ff), 4])?,
                )?,
                quantized: down.buffers.quantized,
            },
        })
    }
    /// # Safety
    /// CPU accesses only this buffer's initialized bytes, with no GPU/worker
    /// writer until its own Op completion, and no access during retirement.
    pub unsafe fn host_pointer(&self, id: HostBuffer) -> *mut u8 {
        self.frame
            .cpu
            .as_ptr()
            .add(self.frame.layout.host(id).offset as usize)
            .cast::<u8>()
            .cast_mut()
    }
    /// View the original prompt grouping tables in their charged coherent
    /// storage. Only active rows are exposed; GPU bounds include both the
    /// absolute and group-relative intervals.
    ///
    /// # Safety
    /// The route readback has fenced. No GPU/CPU Op accesses these tables
    /// until their borrows end and the owner publishes the next Program.
    pub unsafe fn routing(
        &mut self,
        rows: u32,
        top_k: u32,
        experts: u32,
    ) -> Result<(&[i32], super::super::walk::prompt::Tables<'_>)> {
        use super::super::walk::prompt::{bounds_words, Tables};
        if rows == 0 || rows > self.frame.layout.capacity || top_k == 0 || experts == 0 {
            return Err(Error::Invalid);
        }
        let pairs = (rows as usize)
            .checked_mul(top_k as usize)
            .ok_or(Error::Capacity)?;
        let experts = experts as usize;
        let pointer = |id, words: usize| -> Result<*mut i32> {
            if words.checked_mul(4).ok_or(Error::Capacity)? as u64
                > self.frame.layout.host(id).bytes
            {
                return Err(Error::Capacity);
            }
            Ok(self.host_pointer(id).cast::<i32>())
        };
        Ok((
            core::slice::from_raw_parts(pointer(HostBuffer::RouteIds, pairs)?, pairs),
            Tables {
                counts: core::slice::from_raw_parts_mut(
                    pointer(HostBuffer::Counts, experts)?.cast::<u32>(),
                    experts,
                ),
                offsets: core::slice::from_raw_parts_mut(
                    pointer(HostBuffer::Offsets, experts + 1)?.cast::<u32>(),
                    experts + 1,
                ),
                order: core::slice::from_raw_parts_mut(
                    pointer(HostBuffer::Order, experts)?.cast::<u32>(),
                    experts,
                ),
                slots: core::slice::from_raw_parts_mut(pointer(HostBuffer::Slots, pairs)?, pairs),
                source: core::slice::from_raw_parts_mut(pointer(HostBuffer::Source, pairs)?, pairs),
                bounds: core::slice::from_raw_parts_mut(
                    pointer(HostBuffer::Bounds, bounds_words(experts)?)?,
                    bounds_words(experts)?,
                ),
                identity: core::slice::from_raw_parts_mut(
                    pointer(HostBuffer::Identity, pairs)?,
                    pairs,
                ),
            },
        ))
    }
    /// Read only after JOIN_ROWS' final CE acquires and GPU completion fenced.
    /// # Safety
    /// The owner excludes every table writer/reader until these derived views
    /// are ready, then retains them through all accepted Expert consumers.
    pub(crate) unsafe fn device_routing<'t>(
        &'t mut self,
        rows: u32,
    ) -> Result<(super::super::walk::prompt::Summary, &'t [u32])> {
        let experts = self.frame.layout.experts;
        let top_k = self.frame.layout.top_k;
        let pointer = self.host_pointer(HostBuffer::Order).cast::<u32>();
        let footer = core::array::from_fn(|i| pointer.add(experts as usize + i).read_volatile());
        let (_, mut tables) = self.routing(rows, top_k, experts)?;
        let summary =
            tables.from_device(rows.checked_mul(top_k).ok_or(Error::Capacity)?, footer)?;
        Ok((summary, &*tables.order))
    }
    pub fn mappings(&self) -> [&'a Mapping; 2] {
        [self.arena.mapping(), self.mapped.mapping()]
    }
}

impl modelos_core::model::graph::Places for Composition<'_> {
    fn weight(&self, _: u32, _: u32) -> Result<(u64, u64)> {
        Err(Error::Invalid)
    }
    fn state(&self, _: u32) -> Result<(u64, u64)> {
        Err(Error::Invalid)
    }
    fn live(&self, layer: u32, role: u32) -> Result<(u64, u64)> {
        use super::super::vocabulary;
        if matches!(role, vocabulary::JOIN_STRATEGY | vocabulary::JOIN_TABLE) {
            let (strategy, table) = self.join_ranges(layer)?;
            let range = if role == vocabulary::JOIN_STRATEGY {
                strategy
            } else {
                table
            };
            return Ok((range.address(), range.bytes()));
        }
        let device = match role {
            vocabulary::JOIN_WORKSPACE => Some(DeviceBuffer::JoinWorkspace),
            vocabulary::JOIN_DEVICE_COUNTS => Some(DeviceBuffer::JoinCounts),
            vocabulary::JOIN_DEVICE_SLOTS => Some(DeviceBuffer::JoinSlots),
            vocabulary::JOIN_DEVICE_SOURCE => Some(DeviceBuffer::JoinSource),
            vocabulary::JOIN_DEVICE_BOUNDS => Some(DeviceBuffer::JoinBounds),
            _ => None,
        };
        if let Some(id) = device {
            let range = self.device(id)?;
            return Ok((range.address(), range.bytes()));
        }
        let id = match role {
            vocabulary::JOIN_SEED => HostBuffer::JoinSeed,
            vocabulary::JOIN_COUNTS => HostBuffer::Counts,
            vocabulary::JOIN_SLOTS => HostBuffer::Slots,
            vocabulary::JOIN_SOURCE => HostBuffer::Source,
            vocabulary::JOIN_BOUNDS => HostBuffer::Bounds,
            vocabulary::JOIN_ORDER => HostBuffer::Order,
            vocabulary::PLE_INPUT => HostBuffer::Ple,
            vocabulary::MTP_RECORDS => HostBuffer::MtpRecords,
            vocabulary::ROUTE_READBACK => HostBuffer::RouteIds,
            vocabulary::EXPERT_INPUT => HostBuffer::Input,
            vocabulary::JOIN_STRATEGY => HostBuffer::JoinStrategy,
            vocabulary::JOIN_TABLE => HostBuffer::JoinTable,
            _ => return Err(Error::Invalid),
        };
        let range = self.host(id)?;
        Ok((range.address(), range.bytes()))
    }
}
