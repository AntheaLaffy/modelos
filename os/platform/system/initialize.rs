// SPDX-License-Identifier: MIT
//! Original boot payload activation driven once per EXISTING owner pass. One
//! retained disk Device posts original Moves through real Steps; logical CRC
//! advances only after the exact whole Step fence. No second owner loop.
use super::{objects, Parts};
use crate::memory::{CoherentRam, MemoryRegion};
use crate::{
    disk::BlockQueue,
    engine::{Device, Status, Step},
    gpu::bootstrap::{execution::Program, Ram},
    image::boot_memory::{Load, Verification},
    memory::Object,
    Error, Result,
};
use core::{
    cell::UnsafeCell,
    mem::{align_of, size_of},
    ptr,
};
/// One owner of original disk, pinned Load/frame metadata and current Step.
/// Unknown accepted I/O retains all resources; dropping never frees or resets.
#[must_use = "Keep activation owners through actual DMA drainage or reset"]
pub struct Initialize<'a, S: BlockQueue> {
    parts: Parts<'a, S>,
    metadata: Option<MemoryRegion<CoherentRam>>,
    loads: *mut Load<'a>,
    ram: *mut Ram<'a>,
    count: usize,
    arenas: usize,
    first_step: u64,
    current: usize,
    step: Option<Step<'a, 1>>,
    verification: Option<Verification<'a>>,
    done: bool,
    failed: Option<Error>,
}
impl<'a, S: BlockQueue> Initialize<'a, S> {
    /// Charge exact metadata and prepare original immutable initialization
    /// Moves; this accepts no I/O and publishes no initialized payload.
    /// On refusal every original Parts/partial metadata owner is returned.
    /// # Safety
    /// The SAME actual platform Memory/direct map and serialized owner as
    /// System::open. Original source, targets and metadata stay exclusively
    /// owned through actual DMA/CRC/bootstrap users; no aliasing writers or
    /// CPU use before a payload fence. first_step and its derived IDs are
    /// this owner's unique non-reused activation Step IDs.
    pub unsafe fn new(
        parts: Parts<'a, S>,
        first_step: u64,
    ) -> core::result::Result<Self, (Error, Self)> {
        let mut owner = Self {
            parts,
            metadata: None,
            loads: ptr::null_mut(),
            ram: ptr::null_mut(),
            count: 0,
            arenas: 0,
            first_step,
            current: 0,
            step: None,
            verification: None,
            done: false,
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
        let scope = self.parts.scope;
        self.count = scope.payload_count().map_err(|_| Error::Invalid)?;
        self.arenas = scope.catalogue().arena_count() as usize;
        scope.catalogue().bootstrap().map_err(|_| Error::Invalid)?;
        if self.first_step == 0
            || self.count == 0
            || self.first_step.checked_add(self.count as u64).is_none()
        {
            return Err(Error::Invalid);
        }
        let loads = self
            .count
            .checked_mul(size_of::<Load>())
            .ok_or(Error::Capacity)?;
        let ram_at = loads
            .checked_add(align_of::<Ram>() - 1)
            .ok_or(Error::Capacity)?
            & !(align_of::<Ram>() - 1);
        let bytes = self
            .arenas
            .checked_mul(size_of::<Ram>())
            .and_then(|n| n.checked_add(ram_at))
            .ok_or(Error::Capacity)?;
        if bytes == 0 || bytes > isize::MAX as usize {
            return Err(Error::Capacity);
        }
        self.metadata = Some(
            MemoryRegion::allocate(
                4,
                bytes as u64,
                align_of::<Load>().max(align_of::<Ram>()) as u64,
            )
            .map_err(|_| Error::Capacity)?,
        );
        let base = self.metadata.as_ref().unwrap().pointer();
        self.loads = base.cast::<Load>();
        self.ram = base.add(ram_at).cast::<Ram>();
        for i in 0..self.count {
            let load = objects::with_memory(|m| {
                scope.payload(m, self.parts.source, i, self.first_step + i as u64)
            })
            .map_err(|_| Error::Invalid)?;
            self.loads.add(i).write(load);
        }
        Ok(())
    }
    // Prepared metadata remains pinned through both progress and sealing.
    fn load(&self, i: usize) -> &'a Load<'a> {
        unsafe { &*self.loads.add(i) }
    }
    /// One bounded activation pass, called from the existing owner loop. No
    /// internal wait, retry, source copy, disk reset or placement publication.
    pub fn poll(&mut self) -> Result<bool> {
        if let Some(e) = self.failed {
            return Err(e);
        }
        if self.done {
            return Ok(true);
        }
        let result = self.advance();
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
    fn advance(&mut self) -> Result<bool> {
        if let Some(checking) = self.verification.as_mut() {
            if checking.advance().map_err(|_| Error::Engine)? {
                self.verification.take().unwrap().finish().map_err(|_| Error::State)?;
                self.current += 1;
                self.step = None;
            }
            return Ok(false);
        }
        if self.current == self.count {
            // Only arenas become bootstrap MMIO/RAM ports. Immutable Program
            // and tokenizer payloads never enter a writable GPU RAM view.
            let scope = self.parts.scope;
            for i in 0..self.arenas {
                let object = unsafe { objects::with_memory(|m| scope.object(m, i)) }
                    .map_err(|_| Error::Stale)?;
                let cpu = unsafe { Self::cells(object) }?;
                let ram = unsafe {
                    objects::with_memory(|m| Ram::after_mapping(m, scope.lease(i).unwrap(), cpu))
                }
                .map_err(|_| Error::Invalid)?;
                unsafe {
                    self.ram.add(i).write(ram);
                }
            }
            self.done = true;
            return Ok(true);
        }
        if self.step.is_none() {
            let load = self.load(self.current);
            self.step = Some(Step::new(
                self.first_step + self.current as u64,
                &[load.node(0)],
                &[],
            )?);
        }
        let step = self.step.as_mut().unwrap();
        if let Some(completion) = self.parts.disk.poll()? {
            step.complete(0, completion)?;
        }
        if step.status() == Status::Complete {
            let load = self.load(self.current);
            let step = self.step.as_ref().unwrap();
            let fenced = load.fenced(step, 0, 0)?;
            let index = self.arenas + self.current;
            let scope = self.parts.scope;
            let checking = unsafe {
                objects::with_memory(|m| {
                    let object = scope.object(m, index)?;
                    let cells = Self::cells(object).map_err(|_| crate::memory::Error::Invalid)?;
                    let cpu = core::slice::from_raw_parts(cells.as_ptr().cast::<u8>(), cells.len());
                    fenced.checking(m, cpu)
                })
            }
            .map_err(|_| Error::Invalid)?;
            self.verification = Some(checking);
        } else if matches!(step.status(), Status::Ready | Status::Running) {
            step.post_ready(&mut [&mut self.parts.disk])?;
        } else {
            return Err(Error::State);
        }
        Ok(false)
    }
    unsafe fn cells(object: Object) -> Result<&'a [UnsafeCell<u8>]> {
        if object.location.tier != crate::memory::Tier::Ram
            || object.bytes == 0
            || object.bytes > isize::MAX as u64
            || object.location.address >= 64 << 40
            || object.bytes > (64 << 40) - object.location.address
        {
            return Err(Error::Invalid);
        }
        Ok(core::slice::from_raw_parts(
            (super::super::entry::zero_page::DIRECT + object.location.address)
                as *const UnsafeCell<u8>,
            object.bytes as usize,
        ))
    }

}

/// Sealed original disk activation. No further payload writer/poll is exposed.
/// The same queue, metadata frame and Scope pins remain retained here.
#[must_use = "Retain the original completed disk activation through bootstrap users"]
pub struct Initialized<'a, S: BlockQueue> {
    owner: Initialize<'a, S>,
}
impl<'a, S: BlockQueue> Initialize<'a, S> {
    /// Seal only after all actual Steps, logical CRCs and arena views succeeded.
    /// Refusal returns the same pending/failed activation for retention.
    pub fn finish(self) -> core::result::Result<Initialized<'a, S>, Self> {
        if !self.done || self.failed.is_some() {
            return Err(self);
        }
        Ok(Initialized { owner: self })
    }
}
impl<'a, S: BlockQueue> Initialized<'a, S> {
    /// Original initialized Program, retained by the same external Scope.
    pub fn program(&self) -> crate::gpu::Result<Program<'a>> {
        let expected = self
            .owner
            .parts
            .scope
            .catalogue()
            .bootstrap()
            .map_err(|_| crate::gpu::Error::Invalid)?;
        Program::parse(self.payload(expected)?)
    }
    /// Default selected Image's exact tokenizer bytes, after every original
    /// disk Step and CRC. Sector padding is excluded; the same Scope retains
    /// its Object generation and immutable pin through the text component.
    pub fn tokenizer(&self) -> crate::gpu::Result<&'a [u8]> {
        let expected = self
            .owner
            .parts
            .scope
            .catalogue()
            .tokenizer()
            .map_err(|_| crate::gpu::Error::Invalid)?;
        self.payload(expected)
    }
    fn payload(&self, expected: crate::image::BootSegment) -> crate::gpu::Result<&'a [u8]> {
        let i = (0..self.owner.count)
            .find(|i| {
                self.owner.load(*i).segment() == expected
            })
            .ok_or(crate::gpu::Error::Missing)?;
        let object = unsafe {
            objects::with_memory(|m| self.owner.parts.scope.object(m, self.owner.arenas + i))
        }
        .map_err(|_| crate::gpu::Error::Invalid)?;
        let cells =
            unsafe { Initialize::<S>::cells(object) }.map_err(|_| crate::gpu::Error::Invalid)?;
        if expected.bytes > cells.len() as u64 {
            return Err(crate::gpu::Error::Bounds);
        }
        // No writer remains: Initialize is sealed and the original target
        // Scope pin prevents movement/retirement through 'a. The metadata
        // frame also stays pinned with no automatic Drop release.
        let bytes = unsafe {
            core::slice::from_raw_parts(cells.as_ptr().cast::<u8>(), expected.bytes as usize)
        };
        Ok(bytes)
    }
    /// Same arena aliases. Immutable payloads never become writable RAM ports.
    pub fn ram(&self) -> &'a [Ram<'a>] {
        unsafe { core::slice::from_raw_parts(self.owner.ram, self.owner.arenas) }
    }
    /// The next owner-assigned, non-reused activation Step ID.
    pub fn next_step_id(&self) -> u64 {
        self.owner.first_step + self.owner.count as u64
    }
}
