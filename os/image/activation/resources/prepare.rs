// SPDX-License-Identifier: MIT
//! Actual backing and Mapping owner for fixed program preparation storage.
//! The model supplies only geometry; this owner retains every accepted
//! Object/VA/MMU capability through completion, refusal, or real retirement.
use super::plan::{PrepareRequirements, RegionRequirement, PREPARE_BACKINGS};
use crate::{
    gpu::{device::space::Space, program::RelocationSlot},
    image::activation::retirement::{Allocation, Retirement},
    memory::{Kind, Object, Tier},
    model::{PreparationAlias, PreparationHandoff, PreparationSlot, PreparationTemplate},
    platform::objects::{self, RamBuffer},
    Error, Result,
};
use core::{mem, ptr};

#[must_use = "Retain every preparation Object and Mapping through its last user"]
pub(super) struct PrepareBackings {
    requirements: PrepareRequirements,
    ram: [Option<RamBuffer>; PREPARE_BACKINGS],
    allocations: [Allocation; PREPARE_BACKINGS],
    mapped: usize,
    relocations_initialized: bool,
}

impl PrepareBackings {
    fn empty(requirements: PrepareRequirements) -> Self {
        Self {
            requirements,
            ram: [const { None }; PREPARE_BACKINGS],
            allocations: core::array::from_fn(|_| Allocation::new()),
            mapped: 0,
            relocations_initialized: false,
        }
    }

    /// Allocate every requested cold-start backing in the canonical object
    /// table and reserve its VA before returning a realized exact grant.
    /// A refusal returns this same partial owner for fenced retirement.
    ///
    /// # Safety
    /// The serialized Image owner and its live Space. No Mapping user exists.
    pub(super) unsafe fn allocate(
        requirements: PrepareRequirements,
        space: &mut Space<'_>,
    ) -> core::result::Result<(Self, [Option<Object>; PREPARE_BACKINGS]), (Error, Self)> {
        let mut this = Self::empty(requirements);
        let mut objects = [None::<Object>; PREPARE_BACKINGS];
        for index in 0..PREPARE_BACKINGS {
            let Some(backing) = requirements.backings[index] else {
                continue;
            };
            if backing.held.is_some() || backing.tier == Tier::Disk {
                return Err((Error::State, this));
            }
            let alignment = backing.ask.alignment.max(4096);
            let id = match backing.tier {
                Tier::Ram => {
                    let bytes = match usize::try_from(backing.ask.bytes) {
                        Ok(bytes) => bytes,
                        Err(_) => return Err((Error::Capacity, this)),
                    };
                    let buffer = match RamBuffer::allocate(
                        Kind::Program as u32,
                        backing.ask.bytes,
                        alignment,
                    ) {
                        Ok(buffer) => buffer,
                        Err(_) => return Err((Error::Capacity, this)),
                    };
                    // This newly allocated backing has no prior reader. Give
                    // every later typed alias initialized storage exactly
                    // once, before any MMU mapping can expose it to a device.
                    ptr::write_bytes(buffer.pointer(), 0, bytes);
                    let id = buffer.object();
                    this.ram[index] = Some(buffer);
                    this.allocations[index].id = Some(id);
                    id
                }
                Tier::Vram => {
                    let id = match space.allocate(
                        Kind::Program,
                        Tier::Vram,
                        backing.ask.bytes,
                        alignment,
                    ) {
                        Ok(id) => id,
                        Err(_) => return Err((Error::Capacity, this)),
                    };
                    if this.allocations[index].adopt(id).is_err() {
                        return Err((Error::State, this));
                    }
                    id
                }
                Tier::Disk => unreachable!(),
            };
            objects[index] = match objects::with_memory(|memory| memory.get(id)) {
                Ok(object) => Some(object),
                Err(_) => return Err((Error::State, this)),
            };
            this.allocations[index].reservation = match space.reserve_object(id, alignment) {
                Ok(reservation) => Some(reservation),
                Err(_) => return Err((Error::Capacity, this)),
            };
        }
        let realized = match requirements.realize(objects) {
            Ok(realized) => realized,
            Err(error) => return Err((error, this)),
        };
        this.requirements = realized;
        Ok((this, objects))
    }

    /// Progress at most the owners' existing MMU map Steps. Readiness still
    /// comes only after every map and the Resources initialization fence.
    pub(super) unsafe fn poll(&mut self, space: &mut Space<'_>) -> Result<bool> {
        while self.mapped < PREPARE_BACKINGS {
            if self.requirements.backings[self.mapped].is_none() {
                self.mapped += 1;
                continue;
            }
            match self.allocations[self.mapped].map_step(space) {
                Ok(true) => self.mapped += 1,
                Ok(false) => return Ok(false),
                Err(_) => return Err(Error::Engine),
            }
        }
        if !self.relocations_initialized {
            let regions = [
                self.requirements.template_relocations,
                self.requirements.slots[0]
                    .map_or(RegionRequirement::default(), |slot| slot.relocations),
                self.requirements.slots[1]
                    .map_or(RegionRequirement::default(), |slot| slot.relocations),
            ];
            for region in regions {
                self.initialize_relocations(region)?;
            }
            self.relocations_initialized = true;
        }
        Ok(true)
    }

    unsafe fn initialize_relocations(&mut self, region: RegionRequirement) -> Result<()> {
        if region.bytes == 0 {
            return Ok(());
        }
        let buffer = self
            .ram
            .get(region.backing as usize)
            .and_then(Option::as_ref)
            .ok_or(Error::State)?;
        let offset = usize::try_from(region.offset).map_err(|_| Error::Capacity)?;
        let bytes = usize::try_from(region.bytes).map_err(|_| Error::Capacity)?;
        let count = bytes
            .checked_div(core::mem::size_of::<RelocationSlot>())
            .ok_or(Error::Invalid)?;
        let pointer = buffer.pointer().add(offset);
        if pointer as usize & (core::mem::align_of::<RelocationSlot>() - 1) != 0
            || count.checked_mul(core::mem::size_of::<RelocationSlot>()) != Some(bytes)
        {
            return Err(Error::Invalid);
        }
        let storage = core::slice::from_raw_parts_mut(pointer.cast(), count);
        RelocationSlot::initialize(storage);
        Ok(())
    }

    /// Borrow the exact fenced regions represented by this realized grant.
    /// The serialized activation owner keeps this backing and every other CPU
    /// writer excluded through the returned model Binding's full lifetime.
    pub(super) unsafe fn handoff(&mut self) -> Result<PreparationHandoff<'static>> {
        if self.mapped != PREPARE_BACKINGS || !self.relocations_initialized {
            return Err(Error::State);
        }
        let ram = core::array::from_fn(|index| {
            self.ram[index]
                .as_ref()
                .map_or(ptr::null_mut(), RamBuffer::pointer)
        });
        let mappings = core::array::from_fn(|index| {
            self.allocations[index]
                .mapped
                .as_ref()
                .map_or(ptr::null(), |mapped| mapped.mapping() as *const _)
        });
        let requirements = self.requirements;
        let template = PreparationTemplate::new(
            alias(requirements.template_descriptors, &ram, &mappings)?,
            alias(requirements.template_push, &ram, &mappings)?,
            alias(requirements.template_relocations, &ram, &mappings)?,
        );
        let mut slots = [None, None];
        for (out, declared) in slots.iter_mut().zip(requirements.slots) {
            let Some(declared) = declared else {
                continue;
            };
            *out = Some(PreparationSlot::new(
                alias(declared.rows, &ram, &mappings)?,
                alias(declared.descriptor_source, &ram, &mappings)?,
                mapped_range(declared.descriptors, &mappings)?,
                alias(declared.push, &ram, &mappings)?,
                alias(declared.readback, &ram, &mappings)?,
                alias(declared.signal, &ram, &mappings)?,
                alias(declared.relocations, &ram, &mappings)?,
                alias(declared.extra, &ram, &mappings)?,
            ));
        }
        PreparationHandoff::new(requirements.layout(), template, slots)
    }

    /// One retained Mapping per charged backing, independent of how many
    /// logical preparation regions borrow it. These are the exact mappings a
    /// retained Program submission must keep alongside its other resources.
    pub(super) fn mapping_count(&self) -> usize {
        self.requirements.backings.iter().flatten().count()
    }

    /// Borrow every actual fenced backing Mapping once, in backing order.
    /// Empty backing slots remain empty so the caller can preserve the grant's
    /// canonical indices without duplicating coallocated logical regions.
    pub(super) unsafe fn mappings(
        &self,
    ) -> Result<[Option<&'static crate::gpu::page_tables::Mapping>; PREPARE_BACKINGS]> {
        if self.mapped != PREPARE_BACKINGS || !self.relocations_initialized {
            return Err(Error::State);
        }
        let mut mappings = [None; PREPARE_BACKINGS];
        for (index, backing) in self.requirements.backings.iter().enumerate() {
            if backing.is_none() {
                continue;
            }
            let mapping = self.allocations[index]
                .mapped
                .as_ref()
                .ok_or(Error::State)?
                .mapping() as *const crate::gpu::page_tables::Mapping;
            mappings[index] = Some(&*mapping);
        }
        Ok(mappings)
    }

    /// Retire actual mappings before RAM pins or direct VRAM grants. Every
    /// refusal leaves the original owner in this same slot for retry.
    pub(super) unsafe fn retire(
        &mut self,
        space: &mut Space<'_>,
        next: &mut u64,
        last: &mut Option<Retirement>,
    ) -> Result<bool> {
        for allocation in self.allocations.iter_mut().rev() {
            if !allocation.retire(space, next, last)? {
                return Ok(false);
            }
        }
        for buffer in &mut self.ram {
            super::super::retirement::buffer(buffer)?;
        }
        self.mapped = 0;
        self.relocations_initialized = false;
        Ok(true)
    }
}

unsafe fn mapped_range<'a>(
    region: RegionRequirement,
    mappings: &[*const crate::gpu::page_tables::Mapping; PREPARE_BACKINGS],
) -> Result<Option<crate::memory::state::transfer::MappedRange<'a>>> {
    if region.bytes == 0 {
        return Ok(None);
    }
    let mapping = *mappings
        .get(region.backing as usize)
        .ok_or(Error::Invalid)?;
    if mapping.is_null() {
        return Err(Error::State);
    }
    crate::memory::state::transfer::MappedRange::new(&*mapping, region.offset, region.bytes)
        .map(Some)
        .map_err(|_| Error::Invalid)
}

unsafe fn alias<'a, T>(
    region: RegionRequirement,
    ram: &[*mut u8; PREPARE_BACKINGS],
    mappings: &[*const crate::gpu::page_tables::Mapping; PREPARE_BACKINGS],
) -> Result<PreparationAlias<'a, T>> {
    if region.bytes == 0 {
        return PreparationAlias::from_parts(
            None,
            core::slice::from_raw_parts_mut(ptr::NonNull::<T>::dangling().as_ptr(), 0),
        );
    }
    if mem::size_of::<T>() == 0 || region.bytes % mem::size_of::<T>() as u64 != 0 {
        return Err(Error::Invalid);
    }
    let base = *ram.get(region.backing as usize).ok_or(Error::Invalid)?;
    if base.is_null() {
        return Err(Error::State);
    }
    let offset = usize::try_from(region.offset).map_err(|_| Error::Capacity)?;
    let bytes = usize::try_from(region.bytes).map_err(|_| Error::Capacity)?;
    let pointer = base.add(offset).cast::<T>();
    if pointer as usize & (mem::align_of::<T>() - 1) != 0 {
        return Err(Error::Invalid);
    }
    PreparationAlias::from_parts(
        mapped_range(region, mappings)?,
        core::slice::from_raw_parts_mut(pointer, bytes / mem::size_of::<T>()),
    )
}
