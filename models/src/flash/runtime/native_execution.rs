// SPDX-License-Identifier: MIT
//! Native views in the activation's existing argument/workspace Objects.
//! Layout and borrowing only; the Step owner orders initialization and publication.
use super::{
    native_frame::append,
    NativeInputFrame, Composition, CompositionFrame, CompositionLayout, NativeMtpFrame, NativeMtpLayout,
    NativeWindowFrame, NativeWindowLayout, MAX_WINDOW,
};
use crate::{activation::preparation::{retention_error, Preparation}, flash::Model};
use crate::flash::state::allocation::{array, Span};
use core::{
    alloc::Layout,
    cell::UnsafeCell,
};
use modelos_core::{
    gpu,
    image::{BankBinding, Initialization},
    memory::{
        state::transfer::MappedRange,
        Region, Version,
    },
    model::graph::Graph,
    Error, Result, Work,
};

pub struct NativeExecutionLayout<'a> {
    pub composition: CompositionLayout,
    pub window: NativeWindowLayout<'a>,
    pub mtp: Option<NativeMtpLayout>,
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
    workers: [Span; 2],
    versions: Span,
    ports_host: Span,
    sequences: Span,
    pub(super) reset: Span,
    reset_descriptors: Span,
    state_record: Span,
}
impl<'a> NativeExecutionLayout<'a> {
    pub(crate) fn preparation_layout(
        staging: gpu::program::StagingLayout,
    ) -> Result<modelos_core::model::PreparationLayout> {
        use modelos_core::gpu::program::{RelocationSlot, Timing};
        // State pointers use five sites per launch. Fixed Groups, score-row
        // tables and Commit add at most three extra sites per row and layer.
        let sites = staging.relocation_slots()
            + (3 + 3 * MAX_WINDOW) * super::super::walk::MAX_LAYERS + 5 * staging.kernels;
        let mut layout = crate::activation::preparation::preparation_layout(staging, 0, 0, Timing::BYTES)?;
        layout.template_relocations = array::<RelocationSlot>(sites as u64)?;
        let slot = layout.slots[0].as_mut().unwrap();
        slot.relocations = array::<RelocationSlot>(sites as u64)?;
        slot.extra = Layout::from_size_align(Timing::BYTES as usize, 16).map_err(|_| Error::Capacity)?;
        layout.slots[1] = None;
        Ok(layout)
    }
    pub fn new(model: &Model<'a>, composition: CompositionLayout) -> Result<Self> {
        let capacity = model.graph.shape_class(crate::flash::arch::SLOTS_CLASS).ok_or(Error::Invalid)?.passes().next().unwrap().rows;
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
        let banks = model.live().slots.count;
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
        let worker_count = 3 * super::super::walk::MAX_LAYERS + 1 + (0..model.image().graphs.count())
            .try_fold(0, |count, i| Ok::<_, Error>(count + model.image().graphs.get(i)?.waits() as usize))?;
        let workers = [append(&mut frame, array::<gpu::program::CoherentFlag<'_>>(worker_count as u64)?)?,
            append(&mut frame, array::<&gpu::program::CoherentFlag<'_>>(worker_count as u64)?)?];
        let versions = append(&mut frame, array::<Version>(u64::from(banks))?)?;
        let ports = if model.state.is_none() {
            let live = model.live();
            Some(crate::flash::live::WindowPortsLayout::new(
                model.prompt().weights().geometry(),
                live.max_tokens,
                live.plan.staging_cap,
                (live.slots.flags & 1 != 0).then_some(live.slots.count),
            )?)
        } else {
            None
        };
        let ports_host = if let Some(ports) = ports {
            append(&mut frame, ports.storage)?
        } else {
            append(&mut frame, Layout::new::<crate::flash::Live>())?
        };
        let sequence_capacity = context;
        let sequences = append(
            &mut frame,
            array::<u32>(u64::from(sequence_capacity) * u64::from(banks))?,
        )?;
        let reset_bytes = model.initialization.iter().filter(|c| matches!(c.source, Initialization::Payload(_)))
            .map(|c| c.bytes).sum::<u64>() + if model.state.is_some() { 2 << 20 } else { 0 };
        let reset = append(&mut frame, array::<u8>(reset_bytes)?)?;
        let reset_descriptors = append(&mut frame, array::<gpu::program::CopyOperands>(model.initialization.len() as u64)?)?;
        let state_record = append(&mut frame, array::<crate::flash::state::allocation::StateFrame<'a>>(u64::from(model.state.is_some()))?)?;
        Ok(Self {
            composition,
            window,
            mtp,
            ports,
            frame: frame.pad_to_align(),
            workspace: workspace.pad_to_align(),
            banks,
            sequence_capacity,
            window_host,
            window_device,
            mtp_host,
            mtp_device,
            workers,
            versions,
            ports_host,
            sequences,
            reset,
            reset_descriptors,
            state_record,
        })
    }
}

impl Model<'_> {
    /// The bank's complete committed root at `position`, at the bank's own
    /// addresses: the regions a Store Snapshot moves.
    pub(crate) fn bank_regions<'b, 'r>(
        &self,
        position: u64,
        bank: &'b BankBinding<'b>,
        regions: &'r mut [Region],
    ) -> gpu::Result<&'r mut [Region]> {
        let raw = self.state().map_err(|_| gpu::Error::Invalid)?;
        let (count, _) = raw.checkpoint_regions(position, regions)
            .map_err(|_| gpu::Error::Invalid)?;
        let regions = regions
            .get_mut(..count as usize)
            .ok_or(gpu::Error::Bounds)?;
        bank.project(regions).map_err(|_| gpu::Error::Invalid)?;
        Ok(regions)
    }
}

#[derive(Clone, Copy)]
pub struct NativeExecutionArguments<'a> {
    layout: &'a NativeExecutionLayout<'a>,
    composition: CompositionFrame<'a>,
    cpu: &'a [UnsafeCell<u8>],
    host: Option<MappedRange<'a>>,
}
impl<'a> NativeExecutionArguments<'a> {
    /// # Safety
    /// Exact exclusive charged argument allocation; retain through all users.
    /// This initializes metadata only, not native state.
    pub unsafe fn initialize(
        layout: &'a NativeExecutionLayout<'a>,
        model: &Model<'_>,
        cpu: &'a mut [u8],
    ) -> Result<Self> {
        let mut at = layout.reset.offset as usize;
        if layout.reset.bytes != 0 {
            cpu[at..at + (2 << 20)].fill(0);
            at += 2 << 20;
        }
        for copy in &model.initialization {
            let Initialization::Payload(source) = copy.source else { continue };
            let data = model.image().data(source, copy.bytes)?;
            cpu[at..at + data.len()].copy_from_slice(data);
            at += data.len();
        }
        layout.window.initialize(
            &mut cpu[layout.window_host.offset as usize..][..layout.window_host.bytes as usize],
        );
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
            model,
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
        Ok(Self {
            layout,
            composition,
            cpu,
            host: None,
        })
    }
    /// Bind the actual argument Mapping after its MMU fence; not a state fence.
    /// # Safety
    /// Exclusive activation before state readers. The Mapping aliases this
    /// charged CPU allocation; retain its state record
    /// until Model releases it after every reader drains.
    pub unsafe fn bind_mapping(&mut self, model: &Model<'a>, host: MappedRange<'a>) -> Result<()> {
        if let Some(state) = model.state.as_ref() {
            let mut state = **state;
            let cpu = self.cpu.as_ptr().cast::<u8>().cast_mut();
            let at = |span: Span| cpu.add((span.offset - self.layout.window_host.offset) as usize);
            let copies = at(self.layout.reset_descriptors).cast::<gpu::program::CopyOperands>();
            let mut source = host.address() + self.layout.reset.offset + (2 << 20);
            for (index, copy) in model.initialization.iter().enumerate() {
                copies.add(index).write(gpu::program::CopyOperands {
                    source: if copy.source == Initialization::Zero { host.address() + self.layout.reset.offset } else { source },
                    destination: copy.offset, bytes: copy.bytes as u32,
                });
                if copy.source != Initialization::Zero { source += copy.bytes; }
            }
            state.resets = core::slice::from_raw_parts(copies, model.initialization.len());
            state.record = at(self.layout.state_record).cast();
            state.record.cast_mut().cast::<crate::flash::state::allocation::StateFrame<'a>>().write(state);
            model.bind_native_state(state);
        }
        self.host = Some(host);
        Ok(())
    }
    pub(crate) fn finish(
        self,
        graph: Graph<'a>,
        workspace: MappedRange<'a>,
        preparation: &'a Preparation<'a>,
    ) -> Result<(Composition<'a>, NativeExecutionFrame<'a>)> {
        let host = self.host.ok_or(Error::State)?;
        let composition = unsafe { self.composition.finish(
            graph,
            host.sub(0, self.layout.composition.frame.size() as u64),
            workspace.sub(0, self.layout.composition.arena_bytes),
        ) };
        let inputs = composition.inputs;
        unsafe { self.layout.window.bind_mapping(self.cpu.as_ptr().cast_mut().cast(),
            host.sub(self.layout.window_host.offset, self.layout.window_host.bytes),
            workspace.sub(self.layout.window_device.offset, self.layout.window_device.bytes)); }
        Ok((
            composition,
            NativeExecutionFrame {
                layout: self.layout,
                inputs,
                cpu: self.cpu,
                host,
                workspace,
                preparation,
                flags: core::cell::Cell::new([core::ptr::null_mut(); 4]),
                readbacks: core::cell::Cell::new([core::ptr::null_mut(); 3]),
                captured: UnsafeCell::new([None; MAX_WINDOW]),
            },
        ))
    }
}

/// Model rows and a borrow of C7's retained Program preparation.
pub struct NativeExecutionFrame<'a> {
    inputs: NativeInputFrame<'a>,
    layout: &'a NativeExecutionLayout<'a>,
    cpu: &'a [UnsafeCell<u8>],
    pub(super) host: MappedRange<'a>,
    workspace: MappedRange<'a>,
    preparation: &'a Preparation<'a>,
    /// Actual coherent CPU aliases, bound once with the retained Live ports.
    pub(crate) flags: core::cell::Cell<[*mut core::sync::atomic::AtomicU32; 4]>,
    /// PLE output, device error and residency in their retained CPU backing.
    pub(crate) readbacks: core::cell::Cell<[*mut u8; 3]>,
    /// Row-selected Image templates and their immutable flags in this frame.
    pub(super) captured: UnsafeCell<[Option<(u32, modelos_core::image::GraphTemplate<'a>, (usize, usize))>; MAX_WINDOW]>,
}
impl<'a> NativeExecutionFrame<'a> {
    /// # Safety
    /// The preceding Step and all its worker flag readers have drained. The
    /// charged frame remains pinned through recording, binding and retirement.
    /// Flags before `start` and in `retained` were bound once by activation.
    /// Only the dynamic prelude flag is replaced during Step preparation.
    pub(super) unsafe fn program_workers(
        &self, start: usize, flags: impl IntoIterator<Item = gpu::Result<gpu::program::CoherentFlag<'a>>>,
        retained: core::ops::Range<usize>,
    ) -> Result<&'a [&'a gpu::program::CoherentFlag<'a>]> {
        let flags_ptr = self.cpu(self.layout.workers[0]).as_mut_ptr().cast::<gpu::program::CoherentFlag<'a>>();
        let refs = self.cpu(self.layout.workers[1]).as_mut_ptr().cast::<&gpu::program::CoherentFlag<'a>>();
        let mut count = start;
        for flag in flags {
            flags_ptr.add(count).write(flag.map_err(retention_error)?);
            refs.add(count).write(&*flags_ptr.add(count));
            count += 1;
        }
        for index in retained {
            refs.add(count).write(&*flags_ptr.add(index));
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
        model: &Model<'a>,
        composition: &Composition<'a>,
        mappings: &[&gpu::page_tables::Mapping],
        cache: modelos_core::model::Cache,
        filled: u32,
        entries: &[u32],
    ) -> Result<()> {
        let live = if let Some(layout) = self.layout.ports {
            let ports = layout.initialize_with(
                self.cpu(self.layout.ports_host),
                self.host.sub(self.layout.ports_host.offset, self.layout.ports_host.bytes),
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
                composition.stream_ring(0),
                original.plan.pcie_mode,
                original.plan.pcie_num,
            )?;
            ports.bind_live(original, plan)
        } else {
            let record = self.cpu(self.layout.ports_host).as_mut_ptr().cast::<crate::flash::Live>();
            record.write(*model.live());
            &*record
        };
        model.bind_native_live(live);
        let roles = model.live().roles;
        let residency = model.live().residency;
        let mut hosts = [core::ptr::null_mut(); 7];
        for (host, role) in hosts.iter_mut().zip([roles.seq, roles.flag, roles.flag_a, roles.flag_b,
            roles.ple, roles.plan_err, crate::flash::Role { va: residency.va, bytes: residency.bytes }]) {
            *host = self.port_host(role.va).map_or_else(|| model.bind_host(mappings, role), Ok)?;
        }
        self.flags.set(core::array::from_fn(|i| hosts[i].cast()));
        self.readbacks.set([hosts[4], hosts[5], hosts[6]]);
        self.program_workers(0, (0..model.experts().layers()).flat_map(|layer|
            [roles.seq.va, roles.flag_a.va, roles.flag.va].map(move |va|
                modelos_core::image::retained_range(composition.operand_mappings(), va, 4)
                    .map(|range| gpu::program::CoherentFlag::after_prepare(range, layer + 1))))
            .chain(core::iter::once(Ok(composition.prelude_copies(|_| Ok(0))?.0))), 0..0)?;
        let graphs = model.image().graphs;
        let mut captured = [None; MAX_WINDOW];
        let mut at = 3 * model.experts().layers() as usize + 1;
        if graphs.captured() && model.live().max_tokens <= MAX_WINDOW as u32 {
            for index in 0..graphs.count() {
                let template = graphs.get(index)?;
                if template.kind() != modelos_core::image::TEMPLATE_WINDOW { continue; }
                let Some(entry) = template.rows().checked_sub(1).and_then(|row| captured.get_mut(row as usize)) else { continue };
                if entry.is_some() { continue; }
                let count = template.waits() as usize;
                self.program_workers(at, (0..template.waits()).map(|i| {
                    let wait = template.wait(i).map_err(|_| gpu::Error::Invalid)?;
                    Ok(gpu::program::CoherentFlag::after_prepare(
                        modelos_core::image::retained_range(composition.operand_mappings(), wait.flag, 4)?, wait.value))
                }), 0..0)?;
                *entry = Some((index, template, (at, count)));
                at += count;
            }
        }
        *self.captured.get() = captured;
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
    ) {
        let role = model.live().residency;
        let Some(pointer) = self.port_host(role.va)
        else {
            return;
        };
        let table = core::slice::from_raw_parts(pointer.cast::<i32>(), role.bytes as usize / 4);
        for (entry, &slot) in table.iter().enumerate() {
            if let Some(cell) = entries.get_mut(slot as usize) {
                *cell = entry as u32;
            }
        }
    }
    /// The exact retained coherent alias for a bound native port. Captured
    /// ports use their Image-backed view instead. No global RAM lookup occurs.
    pub(crate) fn port_host(&self, address: u64) -> Option<*mut u8> {
        self.layout.ports.map(|_| unsafe {
            self.cpu.as_ptr().cast::<u8>().add(
                (address - self.host.address() - self.layout.window_host.offset) as usize,
            ).cast_mut()
        })
    }
    pub fn layout(&self) -> &'a NativeExecutionLayout<'a> {
        self.layout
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
        tokens: &[u32],
        positions: &[u32],
        self_commit: bool,
    ) -> Result<NativeWindowFrame<'a>> {
        NativeWindowFrame::initialize_rows(
            &self.layout.window,
            self.inputs.stage(tokens, self.layout.window.capacity, positions.iter().copied())?,
            self_commit,
            self.cpu(self.layout.window_host),
            self.host.sub(self.layout.window_host.offset, self.layout.window_host.bytes),
            self.workspace.sub(self.layout.window_device.offset, self.layout.window_device.bytes),
        )
    }
    /// # Safety
    /// Previous Step readers drained; row selects distinct metadata within
    /// this Step. Keep the shared graph and all row views through drainage.
    pub(crate) unsafe fn mtp(&self, work: Work, row: u32, output: u32) -> Option<NativeMtpFrame<'a>> {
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
                    self.host.sub(self.layout.mtp_host.offset, self.layout.mtp_host.bytes),
                    self.workspace.sub(self.layout.mtp_device.offset, self.layout.mtp_device.bytes),
                )
            })
    }
    /// The common preparation owner lives at its stable charged address.
    pub(super) fn preparation(&self) -> &'a Preparation<'a> {
        self.preparation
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
