// SPDX-License-Identifier: MIT
//! Actual backing and Mapping owner for fixed program preparation storage.
//! The model supplies only geometry; this owner retains every accepted
//! Object/VA/MMU capability through completion, refusal, or real retirement.
use super::plan::{PrepareRequirements, RegionRequirement, PREPARE_BACKINGS};
use crate::{
    gpu::{
        device::{slots::SlotStep, space::Space},
        program::{RelocationSlot, TemplateStorage},
    },
    image::activation::retirement::Allocation,
    memory::{CoherentRam, Kind, MemoryRegion, Object, Tier},
    model::{program::SlotStorage, PreparationHandoff, PreparationSlot},
    platform::objects,
    resources::SlotBatch,
    Error, Result,
};
use core::{mem, ptr};

#[must_use = "Retain every preparation Object and Mapping through its last user"]
pub(super) struct PrepareBackings {
    requirements: PrepareRequirements,
    ram: [Option<MemoryRegion<CoherentRam>>; PREPARE_BACKINGS],
    allocations: [Allocation; PREPARE_BACKINGS],
    map: SlotStep,
    relocations_initialized: bool,
}

impl PrepareBackings {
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
        let mut this = Self {
            requirements,
            ram: [const { None }; PREPARE_BACKINGS],
            allocations: core::array::from_fn(|_| Allocation::new()),
            map: SlotStep::default(),
            relocations_initialized: false,
        };
        let mut objects = [None::<Object>; PREPARE_BACKINGS];
        let mut allocate = || -> Result<()> {
            for (index, backing) in requirements.backings.into_iter().enumerate() {
                let Some(backing) = backing else { continue };
                let alignment = backing.ask.alignment;
                let id = match backing.tier {
                    Tier::Ram => {
                        let bytes = usize::try_from(backing.ask.bytes).map_err(|_| Error::Capacity)?;
                        let buffer = MemoryRegion::allocate(
                            Kind::Program as u32,
                            backing.ask.bytes,
                            alignment,
                        )
                        .map_err(|_| Error::Capacity)?;
                        ptr::write_bytes(buffer.pointer(), 0, bytes);
                        let id = buffer.object();
                        this.ram[index] = Some(buffer);
                        this.allocations[index].id = Some(id);
                        id
                    }
                    Tier::Vram => {
                        let id = space
                            .allocate(Kind::Program, Tier::Vram, backing.ask.bytes, alignment)
                            .map_err(|_| Error::Capacity)?;
                        this.allocations[index].adopt(id);
                        id
                    }
                    Tier::Disk => return Err(Error::State),
                };
                objects[index] = Some(
                    objects::with_memory(|memory| memory.get(id)).map_err(|_| Error::State)?,
                );
                this.allocations[index].reservation = Some(
                    space.reserve_object(id, alignment).map_err(|_| Error::Capacity)?,
                );
            }
            Ok(())
        };
        if let Err(error) = allocate() {
            return Err((error, this));
        }
        Ok((this, objects))
    }

    /// Progress at most the owners' existing MMU map Steps. Readiness still
    /// comes only after every map and the Resources initialization fence.
    pub(super) unsafe fn poll(&mut self, space: &mut Space<'_>) -> Result<bool> {
        let batch = SlotBatch::new(self.allocations.as_mut_ptr(), 0, PREPARE_BACKINGS);
        if !self.map.map(batch, space)? {
            return Ok(false);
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
        let backing = self.ram[region.backing as usize].as_mut().ok_or(Error::State)?;
        let mut region = backing.slice_mut(region.offset, region.bytes);
        let storage = core::slice::from_raw_parts_mut(
            region.cpu_mut().cast(),
            region.bytes() as usize / mem::size_of::<RelocationSlot>(),
        );
        RelocationSlot::initialize(storage);
        Ok(())
    }

    /// Borrow the exact fenced regions represented by this realized grant.
    /// The serialized activation owner keeps this backing and every other CPU
    /// writer excluded through the returned model Binding's full lifetime.
    pub(super) unsafe fn handoff(&mut self) -> Result<PreparationHandoff<'static>> {
        let mappings = core::array::from_fn(|index| {
            self.allocations[index]
                .mapped
                .as_ref()
                .map_or(ptr::null(), |mapped| mapped.mapping() as *const _)
        });
        let requirements = self.requirements;
        let range = |region: RegionRequirement| {
            crate::memory::state::transfer::MappedRange::new(
                &*mappings[region.backing as usize], region.offset, region.bytes,
            )
        };
        let mut slots = [None, None];
        for (out, declared) in slots.iter_mut().zip(requirements.slots) {
            let Some(declared) = declared else {
                continue;
            };
            *out = Some(PreparationSlot {
                storage: SlotStorage {
                    rows: range(declared.rows),
                    descriptor_source: mapped_range(declared.descriptor_source, &mappings)?,
                    descriptors: range(declared.descriptors),
                    push: range(declared.push),
                    readback: range(declared.readback),
                    signal: range(declared.signal),
                    extra: mapped_range(declared.extra, &mappings)?,
                },
                rows: alias(declared.rows, &mut self.ram)?,
                descriptor_source: alias(declared.descriptor_source, &mut self.ram)?,
                push: alias(declared.push, &mut self.ram)?,
                readback: alias(declared.readback, &mut self.ram)?,
                signal: alias(declared.signal, &mut self.ram)?,
                relocations: alias(declared.relocations, &mut self.ram)?,
                extra: alias(declared.extra, &mut self.ram)?,
            });
        }
        Ok(PreparationHandoff {
            template: TemplateStorage {
                descriptors: alias(requirements.template_descriptors, &mut self.ram)?,
                push_words: alias(requirements.template_push, &mut self.ram)?,
                relocations: alias(requirements.template_relocations, &mut self.ram)?,
            },
            slots,
        })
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
    ) -> Result<bool> {
        let batch = SlotBatch::new(self.allocations.as_mut_ptr(), 0, PREPARE_BACKINGS);
        if !self.map.unmap(batch, space)? {
            return Ok(false);
        }
        for slot in &mut self.ram {
            MemoryRegion::retire_slot(slot).map_err(|_| Error::Engine)?;
        }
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
    Ok(Some(crate::memory::state::transfer::MappedRange::new(
        &*mapping,
        region.offset,
        region.bytes,
    )))
}

unsafe fn alias<T>(
    region: RegionRequirement,
    ram: &mut [Option<MemoryRegion<CoherentRam>>; PREPARE_BACKINGS],
) -> Result<&'static mut [T]> {
    if region.bytes == 0 {
        return Ok(core::slice::from_raw_parts_mut(ptr::NonNull::<T>::dangling().as_ptr(), 0));
    }
    let backing = ram[region.backing as usize].as_mut().ok_or(Error::State)?;
    let mut region = backing.slice_mut(region.offset, region.bytes);
    Ok(core::slice::from_raw_parts_mut(region.cpu_mut().cast(), region.bytes() as usize / mem::size_of::<T>()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::Ask;

    fn region(backing: u8, offset: u64, bytes: u64) -> RegionRequirement {
        RegionRequirement { backing, offset, bytes }
    }

    fn requirements(backings: [Option<super::super::plan::BackingRequirement>; PREPARE_BACKINGS]) -> PrepareRequirements {
        PrepareRequirements {
            template_descriptors: RegionRequirement::default(),
            template_push: RegionRequirement::default(),
            template_relocations: RegionRequirement::default(),
            slots: [None, None],
            backings,
        }
    }

    fn owner(requirements: PrepareRequirements) -> PrepareBackings {
        PrepareBackings {
            requirements,
            ram: [const { None }; PREPARE_BACKINGS],
            allocations: core::array::from_fn(|_| Allocation::new()),
            map: SlotStep::default(),
            relocations_initialized: false,
        }
    }

    fn backing(tier: Tier) -> Option<super::super::plan::BackingRequirement> {
        Some(super::super::plan::BackingRequirement {
            tier,
            ask: Ask::from((4096, 4096)),
            held: None,
        })
    }

    #[test]
    fn one_mapping_is_charged_per_backing() {
        assert_eq!(owner(requirements([None, None])).mapping_count(), 0);
        assert_eq!(owner(requirements([backing(Tier::Ram), None])).mapping_count(), 1);
        let both = owner(requirements([backing(Tier::Ram), backing(Tier::Vram)]));
        assert_eq!(both.mapping_count(), 2);
    }

    #[test]
    fn mappings_refuse_a_backing_that_is_not_mapped_yet() {
        let empty = owner(requirements([None, None]));
        assert!(unsafe { empty.mappings() }.unwrap().iter().all(Option::is_none));
        let unmapped = owner(requirements([backing(Tier::Ram), None]));
        assert!(matches!(unsafe { unmapped.mappings() }, Err(Error::State)));
    }

    #[test]
    fn absent_regions_need_no_mapping() {
        let mappings = [ptr::null(); PREPARE_BACKINGS];
        assert!(unsafe { mapped_range(region(0, 0, 0), &mappings) }.unwrap().is_none());
        assert!(matches!(
            unsafe { mapped_range(region(PREPARE_BACKINGS as u8, 0, 64), &mappings) },
            Err(Error::Invalid)
        ));
    }

    #[test]
    fn alias_borrows_packed_typed_regions_and_keeps_empty_regions() {
        let mut ram = [const { None }; PREPARE_BACKINGS];
        assert!(unsafe { alias::<u32>(region(0, 0, 0), &mut ram) }.unwrap().is_empty());
        let requirements = PrepareRequirements::from_layout(crate::model::PreparationLayout {
            template_descriptors: core::alloc::Layout::array::<u8>(3).unwrap(),
            template_push: core::alloc::Layout::array::<u32>(3).unwrap(),
            template_relocations: core::alloc::Layout::array::<RelocationSlot>(0).unwrap(),
            slots: [None, None],
            worker_copy_max: 0,
        }).unwrap();
        let (_pool, mut owner) = with_ram(4096);
        owner.requirements = requirements;
        let base = owner.ram[0].as_ref().unwrap().pointer();
        unsafe { ptr::write_bytes(base, 0xAA, 4096) };
        let handoff = unsafe { owner.handoff() }.unwrap();
        assert_eq!(handoff.template.descriptors.len(), 3);
        assert_eq!(handoff.template.push_words.len(), 3);
        assert!(handoff.template.relocations.is_empty());
        assert_eq!(handoff.template.descriptors.as_ptr(), base.cast_const());
        assert_eq!(handoff.template.push_words.as_ptr() as usize, base as usize + 4);
        handoff.template.descriptors.fill(0x11);
        handoff.template.push_words.fill(0x22334455);
        let bytes = unsafe { core::slice::from_raw_parts(base, 4096) };
        assert_eq!(&bytes[..4], &[0x11, 0x11, 0x11, 0xAA]);
        assert_eq!(&bytes[4..8], &0x22334455u32.to_ne_bytes());
        assert!(bytes[16..].iter().all(|&byte| byte == 0xAA));
    }

    #[test]
    fn an_owner_without_regions_hands_off_empty_slots() {
        let mut empty = owner(requirements([None, None]));
        assert!(unsafe { empty.handoff() }.is_ok());
    }

    fn with_ram(bytes: u64) -> (objects::HostPool, PrepareBackings) {
        let pool = objects::HostPool::new(1 << 20);
        let mut owner = owner(requirements([backing(Tier::Ram), None]));
        let buffer = unsafe { MemoryRegion::allocate(Kind::Program as u32, bytes, 4096) }.unwrap();
        owner.ram[0] = Some(buffer);
        (pool, owner)
    }

    #[test]
    fn relocation_tables_are_initialized_in_place_and_nowhere_else() {
        let slot = mem::size_of::<RelocationSlot>() as u64;
        let (_pool, mut owner) = with_ram(4096);
        let base = owner.ram[0].as_ref().unwrap().pointer();
        unsafe { ptr::write_bytes(base, 0xFF, 4096) };
        unsafe { owner.initialize_relocations(region(0, 0, 0)) }.unwrap();
        assert_eq!(unsafe { *base }, 0xFF);
        unsafe { owner.initialize_relocations(region(0, 64, 4 * slot)) }.unwrap();
        let bytes = unsafe { core::slice::from_raw_parts(base, 4096) };
        assert!(bytes[..64].iter().all(|&b| b == 0xFF));
        assert!(bytes[64 + 4 * slot as usize..].iter().all(|&b| b == 0xFF));
        let initialized = &bytes[64..64 + 4 * slot as usize];
        assert!(initialized.windows(2).any(|pair| pair[0] != 0xFF || pair[1] != 0xFF));
    }

    #[test]
    fn relocation_tables_refuse_a_missing_backing() {
        let (_pool, mut owner) = with_ram(4096);
        assert!(matches!(
            unsafe { owner.initialize_relocations(region(1, 0, 64)) },
            Err(Error::State)
        ));
    }
}
