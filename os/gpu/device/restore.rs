// SPDX-License-Identifier: MIT
//! Concrete retained bootstrap resources over the SAME completed system
//! activation, actual PCI/UC mappings, RTC and original GSP/Executor. This is
//! one Device/Step driven by existing owner passes, not a second owner loop.
use super::{Claim, Failure};
use crate::{
    disk::BlockQueue,
    engine::{Device, Node, Op, Status, Step},
    gpu::{
        bootstrap::{
            execution::{Booted, Executor},
            ports::Mapped,
        },
        execution::Key,
    },
    platform::{clock::Rtc, system::Initialized},
    Error, Result,
};
use alloc::{boxed::Box, vec, vec::Vec};
use core::cell::RefCell;
/// The actual original bootstrap activation. Partial construction, failed
/// post/poll and cancellation never release Claim, RAM, GSP or scratch owners.
#[must_use = "Retain every original bootstrap owner through actual drain/reset"]
pub struct Restore<'a, S: BlockQueue> {
    pub(super) initialized: Initialized<'a, S>,
    pub(super) claim: Option<&'a Claim>,
    claim_failure: Option<Failure>,
    executor: Option<Executor<'a, Mapped<'a>>>,
    step: Option<Step<'a, 1>>,
    booted: Option<Booted<'a, Mapped<'a>>>,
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
            claim: None,
            claim_failure: None,
            executor: None,
            step: None,
            booted: None,
        };
        match owner.prepare() {
            Ok(()) => Ok(owner),
            Err(e) => Err((e, owner)),
        }
    }
    unsafe fn prepare(&mut self) -> Result<()> {
        let program = self.initialized.program().map_err(|_| Error::Invalid)?;
        let (tx, rx) = program.scratch();
        let claim = match Claim::for_program(&program) {
            Ok(c) => c,
            Err(f) => {
                self.claim_failure = Some(f);
                return Err(Error::Engine);
            }
        };
        // Bootstrap resources are permanent driver state. The normal heap is
        // charged to ObjectMemory; leaking keeps these aliases fixed through reset.
        let claim = Box::leak(Box::new(claim));
        self.claim = Some(claim);
        let clock = Box::leak(Box::new(Rtc::discover().map_err(|_| Error::Engine)?));
        let pci = Box::leak(Box::new(claim.configuration().map_err(|_| Error::Engine)?));
        let mut bars = Vec::new();
        for i in 0..6 {
            match claim.bar(i) {
                Ok(bar) => bars.push(bar),
                Err(crate::gpu::Error::Missing) => {}
                Err(_) => return Err(Error::Engine),
            }
        }
        let bars = Box::leak(bars.into_boxed_slice());
        let mmio = Box::leak(Box::new(RefCell::new(
            bars[0].mmio().map_err(|_| Error::Invalid)?,
        )));
        let hardware = Mapped::after_resources(
            mmio,
            bars,
            self.initialized.ram(),
            claim.facts().vram_bytes(),
            clock,
            pci,
        )
        .map_err(|_| Error::Invalid)?;
        let tx = Box::leak(vec![0; tx].into_boxed_slice());
        let rx = Box::leak(vec![0; rx].into_boxed_slice());
        let copy = Box::leak(vec![0; 4096].into_boxed_slice());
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
        if let Some(booted) = self.booted.as_mut() {
            return booted
                .post_initial_schedule(preemption)
                .map_err(|_| Error::Engine);
        }
        let step = self.step.as_mut().ok_or(Error::State)?;
        let executor = self.executor.as_mut().ok_or(Error::State)?;
        if let Some(completion) = executor.poll()? {
            let result = completion.result;
            step.complete(0, completion)?;
            result?;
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
        super::channels::Channels::new(self)
    }
    /// Exact completed bootstrap, for the SAME GSP/channel/model resource owner.
    /// Neither its presence nor domain metadata means model weights/KV ready.
    pub fn booted(&self) -> Option<&Booted<'a, Mapped<'a>>> {
        self.booted.as_ref()
    }
    /// Firmware queue ownership stays here until the initial schedule replies
    /// are collected. A failed schedule cannot hand pending RPCs to the MMU.
    pub fn ready(&self) -> bool {
        self.booted.as_ref().is_some_and(|b| b.schedule_ready())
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
