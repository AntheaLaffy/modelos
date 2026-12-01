// SPDX-License-Identifier: MIT
//! Concrete retained bootstrap resources over the SAME completed system
//! activation, actual PCI/UC mappings, RTC and original GSP/Executor. This is
//! one Device/Step driven by existing owner passes, not a second owner loop.
use super::{Claim, Configuration, Failure};
use crate::{
    disk::BlockQueue,
    engine::{Device, Node, Op, Status, Step},
    gpu::{
        bootstrap::{
            execution::{Booted, Executor},
            ports::{Bar, Mapped},
        },
        execution::Key,
        gsp::Mmio,
    },
    platform::{clock::Rtc, system::Initialized},
    memory::{CoherentRam, MemoryRegion},
    Error, Result,
};
use core::{
    cell::RefCell,
    mem::{size_of, MaybeUninit},
    ptr,
};
struct Resources<'a> {
    claim: MaybeUninit<Claim>,
    clock: MaybeUninit<Rtc>,
    pci: MaybeUninit<Configuration<'a>>,
    bars: [MaybeUninit<Bar<'a>>; 6],
    mmio: MaybeUninit<RefCell<Mmio<'a>>>,
}
/// The actual original bootstrap activation. Partial construction, failed
/// post/poll and cancellation never release Claim, RAM, GSP or scratch owners.
#[must_use = "Retain every original bootstrap owner through actual drain/reset"]
pub struct Restore<'a, S: BlockQueue> {
    initialized: Initialized<'a, S>,
    metadata: Option<MemoryRegion<CoherentRam>>,
    claim_failure: Option<Failure>,
    channels_taken: bool,
    executor: Option<Executor<'a, Mapped<'a>>>,
    step: Option<Step<'a, 1>>,
    booted: Option<Booted<'a, Mapped<'a>>>,
    failed: Option<Error>,
}
impl<'a, S: BlockQueue> Restore<'a, S> {
    /// Construct only from completed original payload Steps/CRC/CPU aliases.
    /// Failure returns all original ownership, including partially claimed BARs.
    /// # Safety
    /// Serialized BSP owner; same actual Memory/direct-map/exclusivity as
    /// System::open/Initialize, actual prior GPU/firmware DMA drained, and no
    /// competing PCI/GPU/CMOS writer. Every original resource is held through
    /// all accepted readers, failures and actual reset. This constructor does
    /// NOT infer prior quiescence or IOMMU identity from PCI metadata.
    pub unsafe fn new(
        initialized: Initialized<'a, S>,
    ) -> core::result::Result<Self, (Error, Self)> {
        let mut owner = Self {
            initialized,
            metadata: None,
            claim_failure: None,
            channels_taken: false,
            executor: None,
            step: None,
            booted: None,
            failed: None,
        };
        match owner.prepare() {
            Ok(()) => Ok(owner),
            Err(e) => {
                owner.failed = Some(e);
                Err((e, owner))
            }
        }
    }
    unsafe fn prepare(&mut self) -> Result<()> {
        let program = self.initialized.program().map_err(|_| Error::Invalid)?;
        let (tx, rx) = program.scratch();
        let tx_at = (size_of::<Resources>() + 7) & !7;
        let rx_at = tx_at.checked_add(tx).ok_or(Error::Capacity)?;
        let copy_at = rx_at.checked_add(rx).ok_or(Error::Capacity)?;
        let bytes = copy_at.checked_add(4096).ok_or(Error::Capacity)?;
        if bytes > isize::MAX as usize {
            return Err(Error::Capacity);
        }
        self.metadata =
            Some(MemoryRegion::allocate(4, bytes as u64, 4096).map_err(|_| Error::Capacity)?);
        let base = self.metadata.as_ref().unwrap().pointer();
        ptr::write_bytes(base, 0, bytes);
        let resources = base.cast::<Resources<'a>>();
        resources.write(Resources {
            claim: MaybeUninit::uninit(),
            clock: MaybeUninit::uninit(),
            pci: MaybeUninit::uninit(),
            bars: [const { MaybeUninit::uninit() }; 6],
            mmio: MaybeUninit::uninit(),
        });
        // The actual original pin keeps this exact metadata frame immovable
        // through 'a; it has no automatic Drop/unpin/free path. Fields below
        // are disjoint and are each initialized once before creating aliases.
        let claim = match Claim::for_program(&program) {
            Ok(c) => c,
            Err(f) => {
                self.claim_failure = Some(f);
                return Err(Error::Engine);
            }
        };
        (*resources).claim.write(claim);
        let claim: &'a Claim = &*(*resources).claim.as_ptr();
        (*resources)
            .clock
            .write(Rtc::discover().map_err(|_| Error::Engine)?);
        (*resources)
            .pci
            .write(claim.configuration().map_err(|_| Error::Engine)?);
        let mut count = 0;
        for i in 0..6 {
            match claim.bar(i) {
                Ok(bar) => {
                    (*resources).bars[count].write(bar);
                    count += 1;
                }
                Err(crate::gpu::Error::Missing) => {}
                Err(_) => return Err(Error::Engine),
            }
        }
        if count == 0 {
            return Err(Error::Invalid);
        }
        let bars: &'a [Bar<'a>] =
            core::slice::from_raw_parts((*resources).bars.as_ptr().cast::<Bar<'a>>(), count);
        if bars[0].physical().address != claim.facts().bar0() {
            return Err(Error::Invalid);
        }
        (*resources)
            .mmio
            .write(RefCell::new(bars[0].mmio().map_err(|_| Error::Invalid)?));
        let mmio: &'a RefCell<Mmio<'a>> = &*(*resources).mmio.as_ptr();
        let clock: &'a mut Rtc = &mut *(*resources).clock.as_mut_ptr();
        let pci: &'a mut Configuration<'a> = &mut *(*resources).pci.as_mut_ptr();
        let hardware = Mapped::after_resources(
            mmio,
            bars,
            self.initialized.ram(),
            claim.facts().vram_bytes(),
            clock,
            pci,
        )
        .map_err(|_| Error::Invalid)?;
        let tx: &'a mut [u8] = core::slice::from_raw_parts_mut(base.add(tx_at), tx);
        let rx: &'a mut [u8] = core::slice::from_raw_parts_mut(base.add(rx_at), rx);
        let copy: &'a mut [u8] = core::slice::from_raw_parts_mut(base.add(copy_at), 4096);
        let id = self.initialized.next_step_id();
        let key = Key {
            program: id,
            segment: 0,
            bindings: id,
        };
        let executor =
            Executor::new(program, key, hardware, tx, rx, copy).map_err(|_| Error::Invalid)?;
        self.executor = Some(executor);
        self.step = Some(Step::new(
            id,
            &[Node {
                device: 0,
                op: Op::Gpu {
                    program: key.program,
                    segment: key.segment,
                    bindings: key.bindings,
                },
                after: &[],
            }],
            &[],
        )?);
        Ok(())
    }
    /// Advance the SAME original Executor at most once per existing owner pass.
    /// Completion still requires its exact whole nonempty activation Step.
    pub fn poll(&mut self) -> Result<bool> {
        self.poll_with_preemption(true)
    }
    /// Initial schedule policy only; a published schedule is never replaced.
    pub fn poll_with_preemption(&mut self, preemption: bool) -> Result<bool> {
        if let Some(e) = self.failed {
            return Err(e);
        }
        let result = self.advance(preemption);
        if let Err(e) = result {
            if let Some(step) = self.step.as_mut() {
                if !step.is_drained() {
                    step.quarantine();
                }
            }
            self.failed = Some(e);
        }
        result
    }
    fn advance(&mut self, preemption: bool) -> Result<bool> {
        if let Some(booted) = self.booted.as_mut() {
            return booted
                .post_initial_schedule(preemption)
                .map_err(|_| Error::Engine);
        }
        let step = self.step.as_mut().ok_or(Error::State)?;
        let executor = self.executor.as_mut().ok_or(Error::State)?;
        if let Some(completion) = executor.poll()? {
            step.complete(0, completion)?;
        }
        if step.status() == Status::Complete {
            let executor = self.executor.take().unwrap();
            match executor.finish(step, 0, 0) {
                Ok(booted) => {
                    self.booted = Some(booted);
                    return Ok(false);
                }
                Err(executor) => {
                    self.executor = Some(executor);
                    return Err(Error::State);
                }
            }
        }
        step.post_ready(&mut [executor])?;
        Ok(false)
    }
    /// The retained live Executor's first mechanism refusal, before the
    /// shared Device error conversion. No register poll or resource release.
    pub fn execution_refusal(&self) -> Option<crate::gpu::bootstrap::execution::Refusal> {
        self.executor
            .as_ref()
            .and_then(|executor| executor.refusal())
    }
    /// Original retained PCI/mapping refusal, for a serial failure diagnostic.
    /// Inspecting it neither releases resources nor completes activation.
    pub fn claim_failure(&self) -> Option<&Failure> {
        self.claim_failure.as_ref()
    }
    /// Only actual PCI absence before any claim distinguishes a no-GPU boot.
    /// A bad identity, failed map or missing clock cannot be called absent.
    pub fn gpu_absent(&self) -> bool {
        self.claim_failure
            .as_ref()
            .is_some_and(|f| f.claim.is_none() && f.error == crate::gpu::Error::Missing)
    }
    /// One live post-bootstrap MMU owner over the SAME original registers and
    /// RAM arenas. Pending/failed boot and a repeated handoff refuse access.
    pub fn take_mmu(
        &mut self,
    ) -> crate::gpu::Result<
        crate::gpu::page_tables::mmu::Mmu<
            'a,
            crate::gpu::bootstrap::ports::ArenaRam<'a>,
            crate::gpu::bootstrap::ports::Shared<'a>,
        >,
    > {
        if !self.ready() {
            return Err(crate::gpu::Error::Busy);
        }
        self.booted
            .as_mut()
            .ok_or(crate::gpu::Error::Missing)?
            .take_mmu()
    }
    /// Hand the exact original context set to ONE native channel owner.
    /// A second handoff refuses before allocating or inspecting a FIFO. Even
    /// partial failure retains that claim and every original resource.
    /// # Safety
    /// The one serialized activation owner, with all original Restore resources
    /// retained through every inherited channel/accepted work or actual reset.
    pub unsafe fn take_channels(
        &mut self,
    ) -> core::result::Result<
        super::channels::Channels<'a>,
        (crate::gpu::Error, Option<super::channels::Channels<'a>>),
    > {
        if self.channels_taken {
            return Err((crate::gpu::Error::Busy, None));
        }
        if !self.ready() {
            return Err((crate::gpu::Error::Missing, None));
        }
        self.channels_taken = true;
        super::channels::Channels::new(self)
    }
    pub(super) fn context_count(&self) -> crate::gpu::Result<usize> {
        Ok(self
            .booted
            .as_ref()
            .ok_or(crate::gpu::Error::Missing)?
            .contexts()
            .len())
    }
    pub(super) fn context(
        &self,
        index: usize,
    ) -> crate::gpu::Result<crate::gpu::bootstrap::Context> {
        self.booted
            .as_ref()
            .ok_or(crate::gpu::Error::Missing)?
            .contexts()
            .get(index)
    }
    pub(super) unsafe fn inherit_channel(
        &self,
        index: usize,
        pending: crate::gpu::bootstrap::PendingStorage<'a>,
    ) -> crate::gpu::Result<crate::gpu::channel::Channel<'a>> {
        if !self.channels_taken || self.booted.is_none() {
            return Err(crate::gpu::Error::Missing);
        }
        let context = self.context(index)?;
        let resources = self
            .metadata
            .as_ref()
            .ok_or(crate::gpu::Error::Missing)?
            .pointer()
            .cast::<Resources<'a>>();
        // The SAME pinned Resources frame was fully initialized before Booted.
        let claim: &'a Claim = &*(*resources).claim.as_ptr();
        let doorbell = claim.doorbell(context.doorbell())?;
        context
            .inherit(self.initialized.ram(), doorbell, pending)
            .map_err(|(error, _, _)| error)
    }
    /// Exact completed bootstrap, for the SAME GSP/channel/model resource owner.
    /// Neither its presence nor domain metadata means model weights/KV ready.
    pub fn booted(&self) -> Option<&Booted<'a, Mapped<'a>>> {
        self.booted.as_ref()
    }
    /// Firmware queue ownership stays here until the initial schedule replies
    /// are collected. A failed schedule cannot hand pending RPCs to the MMU.
    pub fn ready(&self) -> bool {
        self.failed.is_none() && self.booted.as_ref().is_some_and(|b| b.schedule_ready())
    }
    /// ModelOS's own schedule replaces the initial one on the SAME GSP queue
    /// once that one is ready (`Booted::replace_schedule`).
    pub fn replace_schedule(&mut self, lists: &crate::gpu::runlist::Runlists) -> Result<bool> {
        if !self.ready() {
            return Err(Error::State);
        }
        self.booted
            .as_mut()
            .ok_or(Error::State)?
            .replace_schedule(lists)
            .map_err(|_| Error::Engine)
    }
}
