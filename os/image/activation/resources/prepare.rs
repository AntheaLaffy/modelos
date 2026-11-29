// SPDX-License-Identifier: MIT
//! Actual backing and Mapping owner for fixed program preparation storage.
//! The model supplies only geometry; this owner retains every accepted
//! Object/VA/MMU capability through completion, refusal, or real retirement.
use super::plan::{PrepareRequirements, RegionRequirement, PREPARE_BACKINGS};
use crate::{
    gpu::{device::space::Space, program::RelocationSlot},
    image::activation::retirement::{Allocation, Retirement},
    memory::{Kind, Object, Tier},
    platform::objects::{self, RamBuffer},
    Error, Result,
};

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
                    let buffer = match RamBuffer::allocate(
                        Kind::Program as u32,
                        backing.ask.bytes,
                        alignment,
                    ) {
                        Ok(buffer) => buffer,
                        Err(_) => return Err((Error::Capacity, this)),
                    };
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
