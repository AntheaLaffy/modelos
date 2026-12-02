// SPDX-License-Identifier: MIT
//! Native views in the activation's existing argument/workspace Objects.
//! Layout and borrowing only; the Step owner orders initialization and publication.
use super::{
    composition::Span,
    history::{History, HistoryLayout},
    native_frame::{append, array},
    reset::{reset_spans, ZERO_BYTES},
    Composition, CompositionFrame, CompositionLayout, NativeMtpFrame, NativeMtpLayout,
    NativeWindowFrame, NativeWindowLayout, MAX_REQUESTS, MAX_WINDOW,
};
use crate::{activation::preparation::{retention_error, Preparation}, flash::Model};
use core::{
    alloc::Layout,
    cell::UnsafeCell,
    mem::size_of,
};
use modelos_core::{
    gpu,
    image::BankBinding,
    memory::{
        state::transfer::MappedRange,
        Region, Version,
    },
    model::graph::Graph,
    Error, Result, Work,
};

#[derive(Clone, Copy)]
pub struct NativeExecutionLayout {
    pub composition: CompositionLayout,
    pub window: NativeWindowLayout,
    pub mtp: Option<NativeMtpLayout>,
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
    timing: Span,
    templates: [Span; 3],
    relocations: Span,
    workers: [Span; 2],
    preparation: Span,
    versions: Span,
    history_host: Span,
    ports_host: Span,
    sequences: Span,
    pub(super) reset: Span,
}
impl NativeExecutionLayout {
    pub fn new(model: &Model<'_>, composition: CompositionLayout) -> Result<Self> {
        let capacity = if model.image().graphs.captured() {
            model.live().max_tokens.min(MAX_WINDOW as u32)
        } else { MAX_WINDOW as u32 };
        let window = NativeWindowLayout::new(model, capacity)?;
        let context =
            u32::try_from(model.image().description().context).map_err(|_| Error::Capacity)?;
        let mtp = if model.composed_draft_declared()? {
            Some(NativeMtpLayout::new(
                model,
                &composition,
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
        let banks = model.live().slots.count;
        if banks == 0 || banks as usize > MAX_REQUESTS {
            return Err(Error::Capacity);
        }
        let mut frame = composition.frame.align_to(4096).map_err(|_| Error::Capacity)?;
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
        // One writable slot and the common preparation's shared template arena.
        let commands = [
            append(&mut frame, Layout::from_size_align(composition.staging.descriptors, 256)
                .map_err(|_| Error::Capacity)?)?,
            append(&mut frame, array::<u32>(composition.staging.push_words as u64)?)?,
            append(&mut frame, array::<u32>(1)?)?,
        ];
        let timing = append(&mut frame, Layout::from_size_align(gpu::program::Timing::BYTES as usize, 16)
            .map_err(|_| Error::Capacity)?)?;
        let native_kernels = ((MAX_WINDOW + 64) * model.experts().layers() as usize)
            .min(composition.staging.kernels);
        let native_bytes = composition.staging.descriptors / composition.staging.kernels * native_kernels;
        let sites = composition.staging.relocation_slots().map_err(|_| Error::Capacity)?
            + 3 * super::super::walk::MAX_LAYERS;
        let relocations = append(&mut frame, array::<gpu::program::RelocationSlot>(sites as u64)?)?;
        let worker_count = 3 * super::super::walk::MAX_LAYERS + 1 + (0..model.image().graphs.count())
            .try_fold(0, |count, i| Ok::<_, Error>(count.max(model.image().graphs.get(i)?.waits() as usize)))?;
        let workers = [append(&mut frame, array::<gpu::program::CoherentFlag<'_>>(worker_count as u64)?)?,
            append(&mut frame, array::<&gpu::program::CoherentFlag<'_>>(worker_count as u64)?)?];
        let templates = [
            append(&mut frame, array::<u8>((composition.staging.descriptors
                + native_bytes * (2 + usize::from(mtp.is_some()))) as u64)?)?,
            append(&mut frame, array::<u32>((composition.staging.push_words
                * (3 + usize::from(mtp.is_some()))) as u64)?)?,
            append(&mut frame, array::<gpu::program::RelocationSlot>((sites
                * (3 + usize::from(mtp.is_some()))) as u64)?)?,
        ];
        let preparation = append(&mut frame,
            Layout::new::<Preparation<'_, (usize, super::prompt::ProgramShape)>>())?;
        let versions = append(&mut frame, array::<Version>(u64::from(banks))?)?;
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
        let mut reset_bytes = 0;
        if model.image().graphs.count() != 0 {
            reset_bytes = ZERO_BYTES;
            reset_spans(model, 0, |_, _, data| {
                reset_bytes += data.map_or(0, |data| data.len() as u64);
                Ok(())
            })?;
        }
        let reset = append(&mut frame, array::<u8>(reset_bytes)?)?;
        Ok(Self {
            composition,
            window,
            mtp,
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
            timing,
            templates,
            relocations,
            workers,
            preparation,
            versions,
            history_host,
            ports_host,
            sequences,
            reset,
        })
    }
}

impl Model<'_> {
    /// The bank's running-state regions at `position`, at the bank's own
    /// addresses: the regions a Store Snapshot moves.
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
    /// This initializes metadata only, not native state.
    pub unsafe fn initialize(
        layout: NativeExecutionLayout,
        model: &Model<'_>,
        cpu: &'a mut [u8],
    ) -> Result<Self> {
        if layout.reset.bytes != 0 {
            let reset = &mut cpu[layout.reset.offset as usize..][..layout.reset.bytes as usize];
            reset[..ZERO_BYTES as usize].fill(0);
            let mut at = ZERO_BYTES as usize;
            reset_spans(model, 0, |_, _, data| {
                if let Some(data) = data {
                    reset[at..at + data.len()].copy_from_slice(data);
                    at += data.len();
                }
                Ok(())
            })?;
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
        for span in layout.commands.into_iter().chain([layout.timing]) {
            native.as_mut_ptr().add((span.offset - layout.window_host.offset) as usize)
                .write_bytes(0, span.bytes as usize);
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
        self.composition.bind_mapping(host.sub(0, self.layout.composition.frame.size() as u64)?);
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
            workspace.sub(0, self.layout.composition.arena_bytes)?,
        )?;
        let commands = self.layout.commands;
        let cpu = |span: Span| unsafe {
            core::slice::from_raw_parts_mut(self.cpu.as_ptr().cast::<u8>()
                .add((span.offset - self.layout.window_host.offset) as usize).cast_mut(), span.bytes as usize)
        };
        let push = cpu(commands[1]);
        let template_push = cpu(self.layout.templates[1]);
        let readback = composition.host(super::HostBuffer::Tokens)?;
        let preparation = Preparation::new(host.mapping_at(host.address()).unwrap().object(),
            modelos_core::model::PreparationHandoff {
                template: gpu::program::TemplateStorage {
                    descriptors: cpu(self.layout.templates[0]),
                    push_words: unsafe { core::slice::from_raw_parts_mut(template_push.as_mut_ptr().cast(), template_push.len()/4) },
                    relocations: gpu::program::RelocationSlot::initialize(unsafe {
                        core::slice::from_raw_parts_mut(cpu(self.layout.templates[2]).as_mut_ptr().cast(),
                            self.layout.templates[2].bytes as usize / size_of::<gpu::program::RelocationSlot>()) }),
                },
                slots: [Some(modelos_core::model::PreparationSlot {
                    storage: modelos_core::model::program::SlotStorage {
                        rows: host.sub(self.layout.window_host.offset, self.layout.window_host.bytes)?, descriptor_source: None,
                        descriptors: host.sub(commands[0].offset, commands[0].bytes)?, push: host.sub(commands[1].offset, commands[1].bytes)?,
                        readback, signal: host.sub(commands[2].offset, commands[2].bytes)?,
                        extra: Some(host.sub(self.layout.timing.offset, self.layout.timing.bytes)?),
                    },
                    rows: unsafe { core::slice::from_raw_parts_mut(cpu(self.layout.window_host).as_mut_ptr().cast(), self.layout.window_host.bytes as usize) },
                    descriptor_source: cpu(commands[0]),
                    push: unsafe { core::slice::from_raw_parts_mut(push.as_mut_ptr().cast(), push.len()/4) },
                    readback: unsafe { core::slice::from_raw_parts_mut(composition.host_pointer(super::HostBuffer::Tokens).cast(), readback.bytes() as usize/8) },
                    signal: unsafe { core::slice::from_raw_parts_mut(cpu(commands[2]).as_mut_ptr().cast(), 1) },
                    relocations: gpu::program::RelocationSlot::initialize(unsafe {
                        core::slice::from_raw_parts_mut(cpu(self.layout.relocations).as_mut_ptr().cast(),
                            self.layout.relocations.bytes as usize / size_of::<gpu::program::RelocationSlot>()) }),
                    extra: unsafe { core::slice::from_raw_parts_mut(cpu(self.layout.timing).as_mut_ptr().cast(), 4) },
                }), None],
            })?;
        unsafe { cpu(self.layout.preparation).as_mut_ptr()
            .cast::<Preparation<'a, (usize, super::prompt::ProgramShape)>>().write(preparation) };
        Ok((
            composition,
            NativeExecutionFrame {
                layout: self.layout,
                cpu: self.cpu,
                host,
                workspace,
                history: self.history,
            },
        ))
    }
}

/// Model rows and the common preparation in one charged owner frame.
pub struct NativeExecutionFrame<'a> {
    layout: NativeExecutionLayout,
    cpu: &'a [UnsafeCell<u8>],
    pub(super) host: MappedRange<'a>,
    workspace: MappedRange<'a>,
    history: History<'a>,
}
impl Drop for NativeExecutionFrame<'_> {
    fn drop(&mut self) {
        // The activation retires this frame after every Program/AP reader.
        unsafe { core::ptr::drop_in_place(self.cpu(self.layout.preparation).as_mut_ptr()
            .cast::<Preparation<'_, (usize, super::prompt::ProgramShape)>>()) };
    }
}
impl<'a> NativeExecutionFrame<'a> {
    /// # Safety
    /// The preceding Step and all its worker flag readers have drained. The
    /// charged frame remains pinned through recording, binding and retirement.
    /// Flags before `start` were initialized in this activation and retain their Mappings.
    pub(super) unsafe fn program_workers(
        &self, start: usize, flags: impl IntoIterator<Item = gpu::Result<gpu::program::CoherentFlag<'a>>>,
    ) -> Result<&'a [&'a gpu::program::CoherentFlag<'a>]> {
        let flags_ptr = self.cpu(self.layout.workers[0]).as_mut_ptr().cast::<gpu::program::CoherentFlag<'a>>();
        let refs = self.cpu(self.layout.workers[1]).as_mut_ptr().cast::<&gpu::program::CoherentFlag<'a>>();
        let mut count = start;
        for flag in flags {
            flags_ptr.add(count).write(flag.map_err(retention_error)?);
            refs.add(count).write(&*flags_ptr.add(count));
            count += 1;
        }
        Ok(core::slice::from_raw_parts(refs, count))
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
        if let Some(layout) = self.layout.ports {
            if !model.native_live.get().is_null() || filled as usize > entries.len() {
                return Err(Error::State);
            }
            let ports = layout.initialize_with(
                self.cpu(self.layout.ports_host),
                self.host.sub(self.layout.ports_host.offset, self.layout.ports_host.bytes)?,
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
        }
        let roles = model.live().roles;
        self.program_workers(0, (0..model.experts().layers()).flat_map(|layer|
            [roles.seq.va, roles.flag_a.va, roles.flag.va].map(move |va|
                modelos_core::image::retained_range(composition.operand_mappings(), va, 4)
                    .map(|range| gpu::program::CoherentFlag::after_prepare(range, layer + 1)))))?;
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
        let mapped = self.host.sub(span.offset, span.bytes)?;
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
    /// Empty initialization is ready for Commit but has no published prefix.
    pub(crate) fn version(&self, bank: u32) -> Option<Version> {
        if bank >= self.layout.banks {
            return None;
        }
        let version = unsafe { self.version_record(bank).read() }.checkpoint().ok()?;
        (version.position != 0).then_some(version)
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
            self.host.sub(self.layout.window_host.offset, self.layout.window_host.bytes)?,
            self.workspace.sub(self.layout.window_device.offset, self.layout.window_device.bytes)?,
        )
    }
    /// # Safety
    /// Previous Step readers drained; row selects distinct metadata within
    /// this Step. Keep the shared graph and all row views through drainage.
    pub(crate) unsafe fn mtp(&self, work: Work, row: u32, output: u32) -> Result<Option<NativeMtpFrame<'a>>> {
        self.layout
            .mtp
            .map(|layout| {
                Ok(NativeMtpFrame::bind(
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
                    self.host.sub(self.layout.mtp_host.offset, self.layout.mtp_host.bytes)?,
                    self.workspace.sub(self.layout.mtp_device.offset, self.layout.mtp_device.bytes)?,
                ))
            })
            .transpose()
    }
    /// The common preparation owner lives at its stable charged address.
    pub(super) fn preparation(&self) -> &'a Preparation<'a, (usize, super::prompt::ProgramShape)> {
        unsafe { &*self.cpu(self.layout.preparation).as_ptr().cast() }
    }
    /// Original invalid-by-default Version cells in charged owner storage.
    /// # Safety
    /// The caller excludes all metadata users and invokes Memory's canonical
    /// initialize/commit only after the matching actual state/Step fence.
    pub unsafe fn version_record(&self, bank: u32) -> *mut Version {
        self.cpu(self.layout.versions)
            .as_mut_ptr()
            .cast::<Version>()
            .add(bank as usize)
    }
}

#[cfg(test)]
#[path = "native_execution_tests.rs"]
mod tests;
