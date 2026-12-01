// SPDX-License-Identifier: MIT
//! Native views in the activation's existing argument/workspace Objects.
//! Layout and borrowing only; the Step owner orders initialization and recovery.
use super::{
    composition::Span,
    history::{History, HistoryLayout},
    native_frame::{append, array, range},
    Composition, CompositionFrame, CompositionLayout, NativeMtpFrame, NativeMtpLayout,
    NativeWindowFrame, NativeWindowLayout, MAX_PROMPT, MAX_REQUESTS, MAX_WINDOW,
};
use crate::flash::Model;
use core::{
    alloc::Layout,
    cell::{Cell, UnsafeCell},
    mem::size_of,
};
use modelos_core::{
    gpu,
    image::BankBinding,
    memory::{
        state::{
            abi::FrameLayout,
            transfer::{frame_layout, CopyPlan, Direction, MappedRange},
        },
        Region, SchemaWorkspace, Version,
    },
    model::graph::Graph,
    Error, Result, Work,
};

#[derive(Clone, Copy)]
pub struct NativeExecutionLayout {
    pub composition: CompositionLayout,
    pub window: NativeWindowLayout,
    pub mtp: Option<NativeMtpLayout>,
    pub recovery: FrameLayout,
    history: HistoryLayout,
    pub ports: Option<crate::flash::live::WindowPortsLayout>,
    pub frame: Layout,
    pub workspace: Layout,
    pub banks: u32,
    /// Token cells per native Request; captured frames keep inline storage.
    pub sequence_capacity: u32,
    window_host: Span,
    window_device: Span,
    mtp_host: Span,
    mtp_device: Span,
    mtp_commands: [[Span; 3]; 2],
    recovery_host: Span,
    versions: Span,
    history_host: Span,
    ports_host: Span,
    sequences: Span,
}
impl NativeExecutionLayout {
    pub fn new(model: &Model<'_>, composition: CompositionLayout) -> Result<Self> {
        let window = NativeWindowLayout::new(model, MAX_WINDOW as u32)?;
        let context =
            u32::try_from(model.image().description().context).map_err(|_| Error::Capacity)?;
        let mtp = if model.composed_draft_declared()? {
            Some(NativeMtpLayout::new(
                model,
                composition.units,
                context,
                MAX_WINDOW as u32,
            )?)
        } else {
            None
        };
        let (count, payload_bytes) = model.running_space()?;
        let recovery = frame_layout(SchemaWorkspace {
            bytes: u64::from(count) * size_of::<Region>() as u64,
            region_capacity: count,
            payload_bytes,
            ..SchemaWorkspace::default()
        })
        .map_err(|_| Error::Capacity)?;
        let banks = model.live().slots.count;
        if banks == 0 || banks as usize > MAX_REQUESTS {
            return Err(Error::Capacity);
        }
        let mut frame = composition.frame;
        let mut workspace = Layout::from_size_align(
            usize::try_from(composition.arena_bytes).map_err(|_| Error::Capacity)?,
            256,
        )
        .map_err(|_| Error::Capacity)?;
        let window_host = append(&mut frame, window.host)?;
        let window_device = append(&mut workspace, window.device)?;
        let (mtp_host, mtp_device) = if let Some(mtp) = mtp {
            (
                append(&mut frame, mtp.host)?,
                append(&mut workspace, mtp.device)?,
            )
        } else {
            (Span::default(), Span::default())
        };
        // Front and full MTP Programs outlive individual Steps. Their
        // coherent command storage is separate from mutable MTP row data and
        // the shared staging used by body, save and Commit passes.
        let mut mtp_commands = [[Span::default(); 3]; 2];
        if mtp.is_some() {
            for commands in &mut mtp_commands {
                commands[0] = append(
                    &mut frame,
                    Layout::from_size_align(composition.staging.descriptors, 256)
                        .map_err(|_| Error::Capacity)?,
                )?;
                commands[1] = append(
                    &mut frame,
                    array::<u32>(composition.staging.push_words as u64)?,
                )?;
                commands[2] = append(&mut frame, Layout::new::<u32>())?;
            }
        }
        let versions = append(&mut frame, array::<Version>(u64::from(banks))?)?;
        let recovery_host = append(
            &mut frame,
            Layout::from_size_align(
                usize::try_from(
                    recovery
                        .bytes
                        .checked_mul(u64::from(banks))
                        .ok_or(Error::Capacity)?,
                )
                .map_err(|_| Error::Capacity)?,
                4096,
            )
            .map_err(|_| Error::Capacity)?,
        )?;
        let history = HistoryLayout::new(model, banks)?;
        let history_host = append(&mut frame, history.storage)?;
        let ports = if model.image().graphs.count() == 0 {
            Some(
                model
                    .live()
                    .window_ports_layout(model.prompt().weights().geometry()?)?,
            )
        } else {
            None
        };
        let ports_host = if let Some(ports) = ports {
            append(&mut frame, ports.storage)?
        } else {
            Span::default()
        };
        let sequence_capacity = if ports.is_some() { context } else { 0 };
        let sequences = append(
            &mut frame,
            array::<u32>(u64::from(sequence_capacity) * u64::from(banks))?,
        )?;
        Ok(Self {
            composition,
            window,
            mtp,
            recovery,
            history,
            ports,
            frame: frame.pad_to_align(),
            workspace: workspace.pad_to_align(),
            banks,
            sequence_capacity,
            window_host,
            window_device,
            mtp_host,
            mtp_device,
            mtp_commands,
            recovery_host,
            versions,
            history_host,
            ports_host,
            sequences,
        })
    }
}

impl Model<'_> {
    /// The bank's running-state regions at `position`, at the bank's own
    /// addresses: the regions a recovery copy and a Store Snapshot move.
    pub(crate) fn bank_regions<'b, 'r>(
        &self,
        position: u64,
        bank: &'b BankBinding<'b>,
        regions: &'r mut [Region],
    ) -> gpu::Result<&'r mut [Region]> {
        let raw = self.state().map_err(|_| gpu::Error::Invalid)?;
        let (count, _) = crate::flash::state::running_regions(raw, position, regions)
            .map_err(|_| gpu::Error::Invalid)?;
        let regions = regions
            .get_mut(..count as usize)
            .ok_or(gpu::Error::Bounds)?;
        for region in regions.iter_mut() {
            region.address = self
                .bank_operand(bank, region.address, region.bytes)?
                .address();
            if region.mirror != 0 {
                region.mirror = self
                    .bank_operand(bank, region.mirror, region.bytes)?
                    .address();
            }
        }
        Ok(regions)
    }
}

#[derive(Clone, Copy)]
pub struct NativeExecutionArguments<'a> {
    layout: NativeExecutionLayout,
    composition: CompositionFrame<'a>,
    cpu: &'a [UnsafeCell<u8>],
    host: Option<MappedRange<'a>>,
    history: History<'a>,
}
impl<'a> NativeExecutionArguments<'a> {
    /// # Safety
    /// Exact exclusive charged argument allocation; retain through all users.
    /// This initializes metadata only, not native state or recovery payload.
    pub unsafe fn initialize(
        layout: NativeExecutionLayout,
        model: &Model<'_>,
        cpu: &'a mut [u8],
    ) -> Result<Self> {
        if cpu.len() != layout.frame.size() || cpu.as_ptr() as usize % layout.frame.align() != 0 {
            return Err(Error::Invalid);
        }
        layout.window.initialize_graphs(
            model,
            &mut cpu[layout.window_host.offset as usize..][..layout.window_host.bytes as usize],
        )?;
        if let Some(mtp) = layout.mtp {
            mtp.initialize(
                model,
                &mut cpu[layout.mtp_host.offset as usize
                    ..(layout.mtp_host.offset + layout.mtp_host.bytes) as usize],
            )?;
        }
        let (prefix, native) = cpu.split_at_mut(layout.window_host.offset as usize);
        let composition = CompositionFrame::initialize(
            layout.composition,
            &mut prefix[..layout.composition.frame.size()],
        )?;
        for bank in 0..layout.banks {
            native
                .as_mut_ptr()
                .add((layout.versions.offset - layout.window_host.offset) as usize)
                .cast::<Version>()
                .add(bank as usize)
                .write(Version::default());
        }
        native
            .as_mut_ptr()
            .add((layout.sequences.offset - layout.window_host.offset) as usize)
            .write_bytes(0, layout.sequences.bytes as usize);
        let cpu: &[UnsafeCell<u8>] = core::slice::from_raw_parts(native.as_ptr().cast(), native.len());
        let at = (layout.history_host.offset - layout.window_host.offset) as usize;
        Ok(Self {
            layout,
            composition,
            cpu,
            host: None,
            history: History::initialize(
                layout.history,
                &cpu[at..at + layout.history_host.bytes as usize],
            ),
        })
    }
    /// Bind the actual argument Mapping after its MMU fence; not a state fence.
    /// # Safety
    /// The retained Mapping aliases exactly the original charged CPU allocation.
    pub unsafe fn bind_mapping(&mut self, host: MappedRange<'a>) -> Result<()> {
        if self.host.is_some() || host.bytes() != self.layout.frame.size() as u64 {
            return Err(Error::Invalid);
        }
        self.composition.bind_mapping(range(
            host,
            Span {
                offset: 0,
                bytes: self.layout.composition.frame.size() as u64,
            },
        )?)?;
        self.host = Some(host);
        Ok(())
    }
    pub fn finish(
        self,
        graph: Graph<'a>,
        workspace: MappedRange<'a>,
    ) -> Result<(Composition<'a>, NativeExecutionFrame<'a>)> {
        let host = self.host.ok_or(Error::State)?;
        if workspace.bytes() < self.layout.workspace.size() as u64 || host.overlaps(workspace) {
            return Err(Error::Invalid);
        }
        let composition = self.composition.finish(
            graph,
            range(
                workspace,
                Span {
                    offset: 0,
                    bytes: self.layout.composition.arena_bytes,
                },
            )?,
        )?;
        Ok((
            composition,
            NativeExecutionFrame {
                layout: self.layout,
                cpu: self.cpu,
                host,
                workspace,
                history: self.history,
                saved: Cell::new([None; MAX_REQUESTS]),
                published: Cell::new([false; MAX_REQUESTS]),
            },
        ))
    }
}

/// Exclusive between-Step storage; no Program, state validity or fence proof.
pub struct NativeExecutionFrame<'a> {
    layout: NativeExecutionLayout,
    cpu: &'a [UnsafeCell<u8>],
    host: MappedRange<'a>,
    workspace: MappedRange<'a>,
    history: History<'a>,
    saved: Cell<[Option<SavedBank>; MAX_REQUESTS]>,
    published: Cell<[bool; MAX_REQUESTS]>,
}
#[derive(Clone, Copy)]
pub(super) struct SavedBank {
    pub bank: u32,
    pub version: Version,
}
impl<'a> NativeExecutionFrame<'a> {
    pub(super) fn sequence_capacity(&self) -> usize {
        if self.layout.sequence_capacity == 0 {
            MAX_PROMPT
        } else {
            self.layout.sequence_capacity as usize
        }
    }
    /// One request table entry's context-sized sequence, distinct from every
    /// other entry, all device ports and the retained checkpoint keys.
    /// # Safety
    /// That request entry is vacant, with no retained sequence borrow. Only
    /// its admitted Request may borrow this slice until release/detach, while
    /// the charged argument Object remains pinned for all runtime users.
    pub(super) unsafe fn request_sequence(&self, index: usize) -> Result<Option<&'a mut [u32]>> {
        let capacity = self.layout.sequence_capacity as usize;
        if capacity == 0 {
            return Ok(None);
        }
        if index >= self.layout.banks as usize {
            return Err(Error::Capacity);
        }
        let at = (self.layout.sequences.offset - self.layout.window_host.offset) as usize
            + index * capacity * size_of::<u32>();
        let bytes = self
            .cpu
            .get(at..at + capacity * size_of::<u32>())
            .ok_or(Error::Invalid)?;
        Ok(Some(core::slice::from_raw_parts_mut(
            bytes.as_ptr().cast::<u32>().cast_mut(),
            capacity,
        )))
    }
    /// Bind fresh coherent ports only after the argument Mapping and Expert
    /// transfers fenced. Cache chunks keep their existing per-Expert leases.
    /// # Safety
    /// Exclusive activation, before readers of this frame or Model's ports.
    /// This unmodified frame/layout was charged for this exact Model.
    /// All actual arguments/workspace/cache mappings stay through retirement.
    pub(crate) unsafe fn bind_window_ports(
        &self,
        model: &Model<'_>,
        composition: &Composition<'a>,
        cache: modelos_core::model::Cache,
        filled: u32,
        entries: &[u32],
    ) -> Result<()> {
        let Some(layout) = self.layout.ports else {
            return Ok(());
        };
        if model.has_native_live() || filled as usize > entries.len() {
            return Err(Error::State);
        }
        let ports = layout.initialize_with(
            self.cpu(self.layout.ports_host),
            range(self.host, self.layout.ports_host)?,
            |_, _| Ok(-1),
        )?;
        let residency = ports.residency();
        let table = core::slice::from_raw_parts_mut(
            ports
                .host(crate::flash::Role {
                    va: residency.va,
                    bytes: residency.bytes,
                })?
                .cast::<i32>(),
            residency.bytes as usize / 4,
        );
        for (slot, &entry) in entries.iter().take(filled as usize).enumerate() {
            *table.get_mut(entry as usize).ok_or(Error::Invalid)? = slot as i32;
        }
        let original = model.live();
        let plan = ports.plan(
            cache,
            composition.stream_ring(0)?,
            original.plan.pcie_mode,
            original.plan.pcie_num,
        )?;
        model.bind_native_live(ports.bind_live(original, plan)?)
    }
    /// Keep completed adaptive assignments in the context's EXISTING cache
    /// index before this argument Object retires. Fast park retains cache
    /// chunks; cold reconstruction also reads their parts through that index.
    /// # Safety
    /// All table writers/Steps drained; entries is the exclusive same context's
    /// slot index. No Frame port reader changes residency during this copy.
    pub(crate) unsafe fn retain_cache_entries(
        &self,
        model: &Model<'_>,
        entries: &mut [u32],
    ) -> Result<()> {
        let role = model.live().residency;
        let Some(pointer) = self.port_host(crate::flash::Role {
            va: role.va,
            bytes: role.bytes,
        })?
        else {
            return Ok(());
        };
        let table = core::slice::from_raw_parts(pointer.cast::<i32>(), role.bytes as usize / 4);
        for (entry, &slot) in table.iter().enumerate() {
            if let Some(cell) = entries.get_mut(slot as usize) {
                *cell = entry as u32;
            }
        }
        Ok(())
    }
    /// The exact retained coherent alias for a bound native port. Captured
    /// ports use their Image-backed view instead. No global RAM lookup occurs.
    pub(crate) fn port_host(&self, role: crate::flash::Role) -> Result<Option<*mut u8>> {
        if self.layout.ports.is_none() {
            return Ok(None);
        }
        let span = self.layout.ports_host;
        let mapped = range(self.host, span)?;
        let offset = role
            .va
            .checked_sub(mapped.address())
            .ok_or(Error::Invalid)?;
        if offset > span.bytes || role.bytes > span.bytes - offset {
            return Err(Error::Invalid);
        }
        let at = usize::try_from(span.offset - self.layout.window_host.offset + offset)
            .map_err(|_| Error::Capacity)?;
        let end = at
            .checked_add(usize::try_from(role.bytes).map_err(|_| Error::Capacity)?)
            .ok_or(Error::Capacity)?;
        let bytes = self.cpu.get(at..end).ok_or(Error::Invalid)?;
        Ok(Some(bytes.as_ptr().cast::<u8>().cast_mut()))
    }
    pub fn layout(&self) -> NativeExecutionLayout {
        self.layout
    }
    pub(crate) fn history(&self) -> History<'a> {
        self.history
    }
    pub(super) fn saved(&self) -> Option<SavedBank> {
        self.saved.get().into_iter().flatten().next()
    }
    pub(super) fn saved_for(&self, bank: u32) -> Option<SavedBank> {
        self.saved.get().get(bank as usize).copied().flatten()
    }
    pub(super) fn remember(&self, bank: u32, version: Version) -> Result<()> {
        if bank >= self.layout.banks {
            return Err(Error::Invalid);
        }
        let mut saved = self.saved.get();
        saved[bank as usize] = Some(SavedBank { bank, version });
        self.saved.set(saved);
        Ok(())
    }
    pub(super) fn release_saved(&self, bank: u32) {
        let mut saved = self.saved.get();
        if let Some(saved) = saved.get_mut(bank as usize) {
            *saved = None;
        }
        self.saved.set(saved);
    }
    /// Publish only this bank's restored Version, preserving other pending
    /// banks and retaining its record if Memory refuses the metadata copy.
    /// # Safety
    /// The exact saved bank's physical restore Program has completed and
    /// drained. No other writer changes its saved record or Version here.
    pub(super) unsafe fn restore_version_after_fence(&self, bank: u32) -> Result<()> {
        let saved = self.saved_for(bank).ok_or(Error::State)?;
        if modelos_core::memory::state::copy_version(self.version_record(bank)?, &saved.version)
            != 0
        {
            return Err(Error::Invalid);
        }
        self.release_saved(bank);
        Ok(())
    }
    pub(super) fn published(&self, bank: u32) {
        let mut banks = self.published.get();
        banks[bank as usize] = true;
        self.published.set(banks);
    }
    pub(super) fn resetting(&self, bank: u32) {
        let mut banks = self.published.get();
        banks[bank as usize] = false;
        self.published.set(banks);
    }
    pub(super) fn untracked(&self) -> Result<()> {
        if self.saved().is_some() {
            return Err(Error::State);
        }
        self.published.set([false; MAX_REQUESTS]);
        Ok(())
    }
    /// Only a completed native publication can expose this bank's lineage.
    /// A retained recovery frame masks its bank until actual restoration.
    pub(crate) fn version(&self, bank: u32) -> Option<Version> {
        if bank >= self.layout.banks
            || !self.published.get()[bank as usize]
            || self.saved_for(bank).is_some()
        {
            return None;
        }
        let version = unsafe { self.version_record(bank).ok()?.read() };
        version.checkpoint().ok()
    }
    unsafe fn cpu(&self, span: Span) -> &'a mut [u8] {
        core::slice::from_raw_parts_mut(
            self.cpu
                .as_ptr()
                .cast::<u8>()
                .add((span.offset - self.layout.window_host.offset) as usize)
                .cast_mut(),
            span.bytes as usize,
        )
    }
    /// # Safety
    /// Prior window consumers drained; retain these actual Objects/mappings
    /// through body, Commit, MTP and cancellation. No state is initialized here.
    pub(crate) unsafe fn window(
        &self,
        model: &Model<'_>,
        tokens: &[u32],
        position: u32,
        self_commit: bool,
    ) -> Result<NativeWindowFrame<'a>> {
        NativeWindowFrame::initialize(
            self.layout.window,
            model,
            tokens,
            position,
            self_commit,
            self.cpu(self.layout.window_host),
            range(self.host, self.layout.window_host)?,
            range(self.workspace, self.layout.window_device)?,
        )
    }
    /// Original per-row positions for a batch of retained Request banks.
    /// # Safety
    /// Same drained-user and retained-Object contract as window. Row/bank
    /// selection and eventual Version publication remain with the Step owner.
    pub(crate) unsafe fn window_rows(
        &self,
        model: &Model<'_>,
        tokens: &[u32],
        positions: &[u32],
        self_commit: bool,
    ) -> Result<NativeWindowFrame<'a>> {
        NativeWindowFrame::initialize_rows(
            self.layout.window,
            model,
            tokens,
            positions.iter().copied(),
            self_commit,
            self.cpu(self.layout.window_host),
            range(self.host, self.layout.window_host)?,
            range(self.workspace, self.layout.window_device)?,
        )
    }
    /// # Safety
    /// All prior MTP readers drained, including borrowed Work/graph views.
    pub(crate) unsafe fn mtp(
        &self,
        model: &Model<'_>,
        work: Work,
    ) -> Result<Option<NativeMtpFrame<'a>>> {
        self.layout
            .mtp
            .map(|layout| {
                NativeMtpFrame::bind(
                    layout,
                    model,
                    work,
                    0,
                    core::slice::from_raw_parts(
                        self.cpu.as_ptr().add(
                            (self.layout.mtp_host.offset - self.layout.window_host.offset) as usize,
                        ),
                        self.layout.mtp_host.bytes as usize,
                    ),
                    range(self.host, self.layout.mtp_host)?,
                    range(self.workspace, self.layout.mtp_device)?,
                )
            })
            .transpose()
    }
    /// Borrow one pass's independent, already charged coherent commands.
    ///
    /// # Safety
    /// Activation owner only, before this pass has a retained Program or
    /// Storage loan. Do not borrow the same regions again until that owner
    /// retires. All command mappings remain live through binding retirement.
    pub(super) unsafe fn mtp_storage(
        &self,
        pass: usize,
        template: &modelos_core::gpu::program::Storage<'_>,
    ) -> Result<modelos_core::gpu::program::Storage<'a>> {
        let commands = *self.layout.mtp_commands.get(pass).ok_or(Error::Invalid)?;
        if self.layout.mtp.is_none() || commands.iter().any(|span| span.bytes == 0) {
            return Err(Error::Invalid);
        }
        let descriptors = self.cpu(commands[0]);
        let push = self.cpu(commands[1]);
        let signal = self.cpu(commands[2]);
        descriptors.fill(0);
        push.fill(0);
        signal.fill(0);
        Ok(modelos_core::gpu::program::Storage {
            descriptors: range(self.host, commands[0])?,
            descriptor_source: None,
            descriptor_bytes: descriptors,
            push: range(self.host, commands[1])?,
            push_words: core::slice::from_raw_parts_mut(push.as_mut_ptr().cast(), push.len() / 4),
            signal: range(self.host, commands[2])?,
            signal_cpu: &*signal.as_ptr().cast::<UnsafeCell<u32>>(),
            value: template.value,
            windows: modelos_core::gpu::entry::DriverWindows {
                shared: template.windows.shared,
                local: template.windows.local,
            },
            local: template.local,
            timing: None,
            initialize_context: template.initialize_context,
        })
    }
    /// Original invalid-by-default Version cells in charged owner storage.
    /// # Safety
    /// The caller excludes all metadata users and invokes Memory's canonical
    /// initialize/commit only after the matching actual state/Step fence.
    pub unsafe fn version_record(&self, bank: u32) -> Result<*mut Version> {
        if bank >= self.layout.banks {
            return Err(Error::Invalid);
        }
        Ok(self
            .cpu(self.layout.versions)
            .as_mut_ptr()
            .cast::<Version>()
            .add(bank as usize))
    }
    /// Each bank retains a distinct running-state snapshot until its exact
    /// restore or whole-Step publication. This is storage, not a save receipt.
    pub(crate) fn recovery_range_for(&self, bank: u32) -> Result<MappedRange<'a>> {
        range(self.host, self.recovery_span(bank)?)
    }
    fn recovery_span(&self, bank: u32) -> Result<Span> {
        if bank >= self.layout.banks {
            return Err(Error::Invalid);
        }
        Ok(Span {
            offset: self.layout.recovery_host.offset + u64::from(bank) * self.layout.recovery.bytes,
            bytes: self.layout.recovery.bytes,
        })
    }
    /// # Safety
    /// Previous recovery metadata readers drained. Retain the exact bank and
    /// frame through the common copy Op, and publish only at its actual fence.
    /// This plan alone does not save or restore a Version or snapshot payload.
    pub(crate) unsafe fn recovery_plan<'p>(
        &'p self,
        model: &Model<'_>,
        bank: &'p BankBinding<'p>,
        position: u64,
        direction: Direction,
    ) -> gpu::Result<CopyPlan<'p>> {
        let layout = self.layout.recovery;
        let span = self
            .recovery_span(bank.selected())
            .map_err(|_| gpu::Error::Bounds)?;
        let frame = range(self.host, span).map_err(|_| gpu::Error::Bounds)?;
        let cpu = self.cpu(Span {
            offset: span.offset + layout.space.regions,
            bytes: u64::from(layout.space.region_capacity) * size_of::<Region>() as u64,
        });
        let regions = core::slice::from_raw_parts_mut(
            cpu.as_mut_ptr().cast::<Region>(),
            layout.space.region_capacity as usize,
        );
        let payload = range(
            frame,
            Span {
                offset: layout.payload,
                bytes: layout.space.payload_bytes,
            },
        )
        .map_err(|_| gpu::Error::Bounds)?;
        CopyPlan::new(model.bank_regions(position, bank, regions)?, payload, direction)
    }
    /// Translate Memory's descriptors to the existing Program copy
    /// prefix. Metadata is borrowed only while recording; no fence is implied.
    /// # Safety
    /// As for recovery_plan; all prior descriptor and payload consumers drained.
    pub(super) unsafe fn recovery_copies(
        &self,
        model: &Model<'_>,
        bank: &BankBinding<'_>,
        position: u64,
        direction: Direction,
        out: &mut [(u64, u64, u64)],
    ) -> Result<usize> {
        let plan = self
            .recovery_plan(model, bank, position, direction)
            .map_err(|_| Error::Invalid)?;
        self.transfer_copies(&plan, out)
    }
    /// Reuse Memory's descriptor staging after all earlier consumers drained.
    pub(super) unsafe fn transfer_copies(
        &self,
        plan: &CopyPlan<'_>,
        out: &mut [(u64, u64, u64)],
    ) -> Result<usize> {
        if out.len() < plan.copy_count() {
            return Err(Error::Capacity);
        }
        let layout = self.layout.recovery;
        let cpu = self.cpu(Span {
            offset: self.layout.recovery_host.offset + layout.copies,
            bytes: u64::from(layout.copy_capacity) * size_of::<gpu::dma::DmaCopy>() as u64,
        });
        let copies = core::slice::from_raw_parts_mut(
            cpu.as_mut_ptr().cast::<gpu::dma::DmaCopy>(),
            layout.copy_capacity as usize,
        );
        let release = range(
            self.recovery_range_for(0)?,
            Span {
                offset: layout.release,
                bytes: 4,
            },
        )?;
        let n = plan
            .descriptors(copies, release, 1)
            .map_err(|_| Error::Invalid)?;
        for (out, copy) in out.iter_mut().zip(&copies[..n]) {
            *out = (copy.source, copy.destination, u64::from(copy.bytes));
        }
        Ok(n)
    }
}

#[cfg(test)]
#[path = "native_execution_tests.rs"]
mod tests;
