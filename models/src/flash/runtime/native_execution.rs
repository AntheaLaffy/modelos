// SPDX-License-Identifier: MIT
//! Native views in the activation's existing argument/workspace Objects.
//! Layout and borrowing only; the Step owner orders initialization and recovery.
use super::{
    checkpoints::{ConversationFrame, ConversationLayout},
    composition::Span,
    native_frame::{append, array, range},
    Composition, CompositionFrame, CompositionLayout, NativeMtpFrame, NativeMtpLayout,
    NativeWindowFrame, NativeWindowLayout, MAX_REQUESTS, MAX_WINDOW,
};
use crate::flash::{state, Model};
use core::{
    alloc::Layout,
    cell::{Cell, UnsafeCell},
    mem::size_of,
};
use modelos_core::{
    gpu::{self, page_tables::Mapping},
    image::{BankBinding, Part},
    memory::{
        state::transfer::{frame_layout, CopyPlan, Direction, FrameLayout, MappedRange},
        Region, SchemaWorkspace, Version,
    },
    model::graph::Graph,
    Error, Result, Work,
};

#[derive(Clone, Copy)]
pub struct NativeExecutionLayout {
    pub composition: CompositionLayout,
    pub window: NativeWindowLayout,
    pub mtp: NativeMtpLayout,
    pub recovery: FrameLayout,
    pub conversation: ConversationLayout,
    pub frame: Layout,
    pub workspace: Layout,
    pub banks: u32,
    window_host: Span,
    window_device: Span,
    mtp_host: Span,
    mtp_device: Span,
    recovery_host: Span,
    versions: Span,
    conversation_host: Span,
}
impl NativeExecutionLayout {
    pub fn new(model: &Model<'_>, composition: CompositionLayout) -> Result<Self> {
        let window = NativeWindowLayout::new(model, MAX_WINDOW as u32)?;
        let context =
            u32::try_from(model.image().description().context).map_err(|_| Error::Capacity)?;
        let mtp = NativeMtpLayout::new(model, composition.units, context, MAX_WINDOW as u32)?;
        let raw = model.image().part(Part::State)?.ok_or(Error::Invalid)?;
        let (count, payload_bytes) = state::running_regions(raw, 0, &mut [])?;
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
        let mtp_host = append(&mut frame, mtp.host)?;
        let mtp_device = append(&mut workspace, mtp.device)?;
        let versions = append(&mut frame, array::<Version>(u64::from(banks))?)?;
        let recovery_host = append(
            &mut frame,
            Layout::from_size_align(
                usize::try_from(recovery.bytes).map_err(|_| Error::Capacity)?,
                4096,
            )
            .map_err(|_| Error::Capacity)?,
        )?;
        let conversation = model.conversation_layout()?;
        let conversation_host = append(&mut frame, conversation.storage)?;
        Ok(Self {
            composition,
            window,
            mtp,
            recovery,
            conversation,
            frame: frame.pad_to_align(),
            workspace: workspace.pad_to_align(),
            banks,
            window_host,
            window_device,
            mtp_host,
            mtp_device,
            recovery_host,
            versions,
            conversation_host,
        })
    }
}

#[derive(Clone, Copy)]
pub struct NativeExecutionArguments<'a> {
    layout: NativeExecutionLayout,
    composition: CompositionFrame<'a>,
    cpu: &'a [UnsafeCell<u8>],
    host: Option<MappedRange<'a>>,
    conversation: Option<ConversationFrame<'a>>,
}
impl<'a> NativeExecutionArguments<'a> {
    /// # Safety
    /// Exact exclusive charged argument allocation; retain through all users.
    /// This initializes metadata only, not native state or recovery payload.
    pub unsafe fn initialize(layout: NativeExecutionLayout, cpu: &'a mut [u8]) -> Result<Self> {
        if cpu.len() != layout.frame.size() || cpu.as_ptr() as usize % layout.frame.align() != 0 {
            return Err(Error::Invalid);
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
        Ok(Self {
            layout,
            composition,
            cpu: core::slice::from_raw_parts(native.as_ptr().cast(), native.len()),
            host: None,
            conversation: None,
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
        let span = self.layout.conversation_host;
        self.conversation = Some(
            self.layout.conversation.initialize(
                core::slice::from_raw_parts_mut(
                    self.cpu
                        .as_ptr()
                        .cast::<u8>()
                        .add((span.offset - self.layout.window_host.offset) as usize)
                        .cast_mut(),
                    span.bytes as usize,
                ),
                range(host, span)?,
            )?,
        );
        self.host = Some(host);
        Ok(())
    }
    pub fn finish(
        self,
        graph: Graph<'a>,
        workspace: MappedRange<'a>,
    ) -> Result<(Composition<'a>, NativeExecutionFrame<'a>)> {
        let host = self.host.ok_or(Error::State)?;
        if workspace.bytes() < self.layout.workspace.size() as u64
            || modelos_core::gpu::program::overlap(host, workspace)
        {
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
                conversation: self.conversation.ok_or(Error::State)?,
                saved: Cell::new(None),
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
    conversation: ConversationFrame<'a>,
    saved: Cell<Option<SavedBank>>,
    published: Cell<[bool; MAX_REQUESTS]>,
}
#[derive(Clone, Copy)]
pub(super) struct SavedBank {
    pub bank: u32,
    pub version: Version,
}
impl<'a> NativeExecutionFrame<'a> {
    pub fn layout(&self) -> NativeExecutionLayout {
        self.layout
    }
    /// Charged RAM metadata/payload views, not completed checkpoint receipts.
    /// Save/restore and retention are ordered by this activation's same Step.
    pub fn conversation(&self) -> ConversationFrame<'a> {
        self.conversation
    }
    pub(super) fn saved(&self) -> Option<SavedBank> {
        self.saved.get()
    }
    pub(super) fn remember(&self, bank: u32, version: Version) {
        self.saved.set(Some(SavedBank { bank, version }));
    }
    pub(super) fn release_saved(&self) {
        self.saved.set(None);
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
        if self.saved.get().is_some() {
            return Err(Error::State);
        }
        self.published.set([false; MAX_REQUESTS]);
        Ok(())
    }
    /// Only a completed native publication can expose this bank's lineage.
    /// A retained recovery frame masks its bank until actual restoration.
    pub fn version(&self, bank: u32) -> Option<Version> {
        if bank >= self.layout.banks
            || !self.published.get()[bank as usize]
            || self.saved.get().is_some_and(|s| s.bank == bank)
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
    pub unsafe fn window(
        &self,
        model: &Model<'_>,
        tokens: &[u32],
        position: u32,
        self_commit: bool,
        hits: bool,
    ) -> Result<NativeWindowFrame<'a>> {
        NativeWindowFrame::initialize(
            self.layout.window,
            model,
            tokens,
            position,
            self_commit,
            hits,
            self.cpu(self.layout.window_host),
            range(self.host, self.layout.window_host)?,
            range(self.workspace, self.layout.window_device)?,
        )
    }
    /// # Safety
    /// All prior MTP readers drained, including borrowed Work/graph views.
    pub unsafe fn mtp(&self, model: &Model<'_>, work: Work) -> Result<NativeMtpFrame<'a>> {
        NativeMtpFrame::initialize(
            self.layout.mtp,
            model,
            work,
            0,
            self.cpu(self.layout.mtp_host),
            range(self.host, self.layout.mtp_host)?,
            range(self.workspace, self.layout.mtp_device)?,
        )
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
    pub fn recovery_range(&self) -> Result<MappedRange<'a>> {
        range(self.host, self.layout.recovery_host)
    }
    /// # Safety
    /// Previous recovery metadata readers drained. Retain the exact bank and
    /// frame through the common copy Op, and publish only at its actual fence.
    /// This plan alone does not save or restore a Version or snapshot payload.
    pub unsafe fn recovery_plan<'p>(
        &'p self,
        model: &Model<'_>,
        bank: &'p BankBinding<'p>,
        position: u64,
        mappings: &'p [&'p Mapping],
        direction: Direction,
    ) -> gpu::Result<CopyPlan<'p>> {
        let layout = self.layout.recovery;
        let frame = self.recovery_range().map_err(|_| gpu::Error::Bounds)?;
        let cpu = self.cpu(Span {
            offset: self.layout.recovery_host.offset + layout.space.regions,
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
        model.conversation_copy(position, bank, regions, mappings, payload, direction)
    }
    /// Translate Memory's checked descriptors to the existing Program copy
    /// prefix. Metadata is borrowed only while recording; no fence is implied.
    /// # Safety
    /// As for recovery_plan; all prior descriptor and payload consumers drained.
    pub(super) unsafe fn recovery_copies(
        &self,
        model: &Model<'_>,
        bank: &BankBinding<'_>,
        position: u64,
        mappings: &[&Mapping],
        direction: Direction,
        out: &mut [(u64, u64, u64)],
    ) -> Result<usize> {
        let plan = self
            .recovery_plan(model, bank, position, mappings, direction)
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
            self.recovery_range()?,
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
