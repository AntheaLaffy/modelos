// SPDX-License-Identifier: MIT
//! Native views in the activation's existing argument/workspace Objects.
//! Layout and borrowing only; the Step owner orders initialization and recovery.
use super::{
    composition::Span,
    history::{History, HistoryLayout},
    native_frame::{append, array, range},
    Composition, CompositionFrame, CompositionLayout, NativeMtpFrame, NativeMtpLayout,
    NativeWindowFrame, NativeWindowLayout, MAX_REQUESTS, MAX_WINDOW,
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
    /// Token cells per Request in the charged argument frame.
    pub sequence_capacity: u32,
    window_host: Span,
    window_device: Span,
    mtp_host: Span,
    mtp_device: Span,
    commands: [Span; 3],
    templates: [[Span; 2]; 4],
    programs: Span,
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
        let drafts = model.live().draft.max_drafts;
        if drafts >= window.capacity.min(model.live().max_tokens)
            || drafts > mtp.map_or(0, |mtp| mtp.outputs)
        {
            return Err(Error::Invalid);
        }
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
        // One writable binding slot; each controller pass retains an immutable template.
        let commands = [
            append(&mut frame, Layout::from_size_align(composition.staging.descriptors, 256)
                .map_err(|_| Error::Capacity)?)?,
            append(&mut frame, array::<u32>(composition.staging.push_words as u64)?)?,
            append(&mut frame, array::<u32>(1)?)?,
        ];
        let mut templates = [[Span::default(); 2]; 4];
        let native_kernels = ((MAX_WINDOW + 64) * model.experts().layers() as usize)
            .min(composition.staging.kernels);
        for (pass, target) in templates.iter_mut().enumerate() {
            if pass == 0 && mtp.is_none() { continue; }
            let kernels = if pass == 3 { composition.staging.kernels } else { native_kernels };
            let bytes = composition.staging.descriptors / composition.staging.kernels * kernels;
            target[0] = append(&mut frame, array::<u8>(bytes as u64)?)?;
            target[1] = append(&mut frame, array::<u32>(composition.staging.push_words as u64)?)?;
        }
        let programs = append(&mut frame, Layout::new::<[Option<(super::prompt::ProgramShape,
            modelos_core::model::program::InstalledProgram<'_>)>; 4]>())?;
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
        let sequence_capacity = context;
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
            commands,
            templates,
            programs,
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
        for span in layout.commands {
            native.as_mut_ptr().add((span.offset - layout.window_host.offset) as usize)
                .write_bytes(0, span.bytes as usize);
        }
        let programs = native.as_mut_ptr().add((layout.programs.offset - layout.window_host.offset) as usize)
            .cast::<Option<(super::prompt::ProgramShape, modelos_core::model::program::InstalledProgram<'a>)>>();
        for pass in 0..4 { programs.add(pass).write(None); }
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
        let commands = self.layout.commands;
        let slots = modelos_core::model::program::BindingSlots::new(
            modelos_core::model::program::SlotStorage {
                rows: range(host, self.layout.window_host)?, descriptor_source: None,
                descriptors: range(host, commands[0])?, push: range(host, commands[1])?,
                readback: composition.host(super::HostBuffer::Tokens)?,
                signal: range(host, commands[2])?, extra: None,
            }, None,
        );
        Ok((
            composition,
            NativeExecutionFrame {
                layout: self.layout,
                cpu: self.cpu,
                host,
                workspace,
                history: self.history,
                slots,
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
    slots: modelos_core::model::program::BindingSlots<'a>,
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
        self.layout.sequence_capacity as usize
    }
    /// One request table entry's context-sized sequence, distinct from every
    /// other entry, all device ports and the retained checkpoint keys.
    /// # Safety
    /// `index` is below the layout's bank count and has no retained sequence borrow. Only
    /// its admitted Request may borrow this slice until release/detach, while
    /// the charged argument Object remains pinned for all runtime users.
    pub(super) unsafe fn request_sequence(&self, index: usize) -> &'a mut [u32] {
        let capacity = self.layout.sequence_capacity as usize;
        core::slice::from_raw_parts_mut(
            self.cpu(self.layout.sequences).as_mut_ptr().cast::<u32>().add(index * capacity),
            capacity,
        )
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
        if !model.native_live.get().is_null() || filled as usize > entries.len() {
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
        model.bind_native_live(ports.bind_live(original, plan)?);
        Ok(())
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
        modelos_core::memory::state::copy_version(self.version_record(bank)?, &saved.version);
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
    /// Original per-row positions for a batch of retained Request banks.
    /// # Safety
    /// Prior window consumers drained; retain these actual Objects/mappings
    /// through body, Commit, MTP and cancellation. No state is initialized here.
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
    /// Previous Step readers drained; row selects distinct metadata within
    /// this Step. Keep the shared graph and all row views through drainage.
    pub(crate) unsafe fn mtp(&self, work: Work, row: u32, output: u32) -> Result<Option<NativeMtpFrame<'a>>> {
        self.layout
            .mtp
            .map(|layout| {
                NativeMtpFrame::bind(
                    layout,
                    work,
                    row,
                    output,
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
    pub(super) fn program_slots(&self) -> &modelos_core::model::program::BindingSlots<'a> {
        &self.slots
    }
    /// # Safety
    /// The owner excludes replacement until every bound reader drains.
    pub(super) unsafe fn cached_program(
        &self, pass: usize, shape: super::prompt::ProgramShape,
    ) -> Option<&modelos_core::model::program::InstalledProgram<'a>> {
        (&*self.cpu(self.layout.programs).as_ptr()
            .cast::<Option<(super::prompt::ProgramShape, modelos_core::model::program::InstalledProgram<'a>)>>()
            .add(pass)).as_ref()
            .filter(|(recorded, _)| *recorded == shape).map(|(_, program)| program)
    }
    /// # Safety
    /// The preceding Program and its slot lease have drained. The supplied
    /// recording and lease use this pass's original fixed command addresses.
    pub(super) unsafe fn install_program(
        &self, pass: usize, shape: super::prompt::ProgramShape, mask: u32,
        recorded: &gpu::program::RecordedProgram<'_>,
        slot: &modelos_core::model::program::SlotLease<'_, 'a>,
    ) -> Result<&modelos_core::model::program::InstalledProgram<'a>> {
        let template = self.layout.templates[pass];
        let programs = &mut *self.cpu(self.layout.programs).as_mut_ptr()
            .cast::<Option<(super::prompt::ProgramShape, modelos_core::model::program::InstalledProgram<'a>)>>()
            .add(pass);
        *programs = None;
        let bytes = self.cpu(template[1]);
        let storage = gpu::program::TemplateStorage {
            descriptors: self.cpu(template[0]),
            push_words: core::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast(), bytes.len() / 4),
            relocations: &mut [],
        };
        let key = modelos_core::model::graph::TemplateKey {
            image: self.host.mapping_at(self.host.address()).unwrap().object(),
            shape: crate::flash::arch::EXECUTION_CLASS, pass: None, mask,
        };
        let program = modelos_core::model::program::install(key, recorded, &[], storage, slot)
            .map_err(|_| Error::Capacity)?;
        Ok(&programs.insert((shape, program)).1)
    }
    /// Borrow the charged writable commands while holding their slot lease.
    /// # Safety
    /// The preceding GPU reader fenced and its prepared submission cleared.
    /// No other Storage borrows these aliases; all mappings stay retained.
    pub(super) unsafe fn program_storage(
        &self,
        template: &modelos_core::gpu::program::Storage<'_>,
    ) -> Result<modelos_core::gpu::program::Storage<'a>> {
        let commands = self.layout.commands;
        let descriptors = self.cpu(commands[0]);
        let push = self.cpu(commands[1]);
        let signal = self.cpu(commands[2]);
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
