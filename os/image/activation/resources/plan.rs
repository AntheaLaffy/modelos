// SPDX-License-Identifier: MIT
//! Resource-planning values shared by activation admission and the serving
//! planner.  These values grant no Object, mapping, lease or fence by
//! themselves: the existing activation owners remain the only mechanism
//! that can reserve and release them.
use crate::{
    gpu::program::RelocationSlot,
    memory::{
        self,
        state::layout::{StateBacking, StateRequirements},
        Ask, Tier,
    },
    model::{
        experts::ExpertRequirements as ModelExpertRequirements, PreparationLayout,
    },
    Error, Result,
};

const RAM_ROLES: usize = 6;
const DEVICE_ROLES: usize = 3;
const PREPARE_SLOTS: usize = 2;
pub(super) const PREPARE_BACKINGS: usize = 2;

/// One physical backing charged once even when several disjoint logical
/// regions share it.  C8 supplies this from its actual shape layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BackingRequirement {
    pub tier: Tier,
    pub ask: Ask,
}

/// One logical region inside a charged backing.  The offset makes
/// coallocation explicit and lets admission reject overlapping aliases
/// without counting their Object twice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RegionRequirement {
    pub backing: u8,
    pub offset: u64,
    pub bytes: u64,
}

fn pack_region(
    region: core::alloc::Layout,
    backing: u8,
    next: &mut u64,
    backing_alignment: &mut u64,
) -> Result<RegionRequirement> {
    let bytes = region.size() as u64;
    if bytes == 0 {
        return Ok(RegionRequirement::default());
    }
    let alignment = region.align() as u64;
    let offset = next
        .checked_add(alignment - 1)
        .map(|value| value & !(alignment - 1))
        .ok_or(Error::Capacity)?;
    *next = offset.checked_add(bytes).ok_or(Error::Capacity)?;
    *backing_alignment = (*backing_alignment).max(alignment);
    Ok(RegionRequirement {
        backing,
        offset,
        bytes,
    })
}

fn packed_backing(tier: Tier, bytes: u64, alignment: u64) -> Result<Option<BackingRequirement>> {
    if bytes == 0 {
        return Ok(None);
    }
    let bytes = bytes
        .checked_add(4095)
        .map(|value| value & !4095)
        .ok_or(Error::Capacity)?;
    Ok(Some(BackingRequirement {
        tier,
        ask: Ask::from((bytes, alignment.max(4096))),
    }))
}

/// C3's writable regions for one known preparation slot.  `extra` covers the
/// optional retained dependency/timing/worker region; zero bytes means absent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SlotRequirements {
    pub rows: RegionRequirement,
    pub descriptor_source: RegionRequirement,
    pub descriptors: RegionRequirement,
    pub push: RegionRequirement,
    pub readback: RegionRequirement,
    pub signal: RegionRequirement,
    /// Reusable recording table, distinct from the template's retained table.
    pub relocations: RegionRequirement,
    pub extra: RegionRequirement,
}

/// Immutable template sources and one or two charged writable slots.  Region
/// facts describe the C3 contract; `backings` alone describes physical room.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PrepareRequirements {
    pub template_descriptors: RegionRequirement,
    pub template_push: RegionRequirement,
    /// Retained sites of the sealed template, never reused as recording scratch.
    pub template_relocations: RegionRequirement,
    pub slots: [Option<SlotRequirements>; PREPARE_SLOTS],
    pub backings: [Option<BackingRequirement>; PREPARE_BACKINGS],
}

impl PrepareRequirements {
    /// Coallocate architecture-declared preparation geometry into one RAM
    /// backing and one device backing. Immutable sources, CPU-writable slot
    /// regions and relocation tables stay in RAM; device descriptor targets
    /// alone use VRAM. Every logical region remains separately borrowable.
    pub(super) fn from_layout(layout: PreparationLayout) -> Result<Self> {
        const RAM: u8 = 0;
        const VRAM: u8 = 1;
        let (mut ram_bytes, mut ram_alignment) = (0, 0);
        let (mut vram_bytes, mut vram_alignment) = (0, 0);
        let mut ram = |region| pack_region(region, RAM, &mut ram_bytes, &mut ram_alignment);
        let template_descriptors = ram(layout.template_descriptors)?;
        let template_push = ram(layout.template_push)?;
        let template_relocations = ram(layout.template_relocations)?;
        let mut slots = [None; PREPARE_SLOTS];
        for (output, declared) in slots.iter_mut().zip(layout.slots) {
            let Some(declared) = declared else { continue };
            *output = Some(SlotRequirements {
                rows: ram(declared.rows)?,
                descriptor_source: ram(declared.descriptor_source)?,
                descriptors: pack_region(
                    declared.descriptors,
                    VRAM,
                    &mut vram_bytes,
                    &mut vram_alignment,
                )?,
                push: ram(declared.push)?,
                readback: ram(declared.readback)?,
                signal: ram(declared.signal)?,
                relocations: ram(declared.relocations)?,
                extra: ram(declared.extra)?,
            });
        }
        let backings = [
            packed_backing(Tier::Ram, ram_bytes, ram_alignment)?,
            packed_backing(Tier::Vram, vram_bytes, vram_alignment)?,
        ];
        Ok(Self {
            template_descriptors,
            template_push,
            template_relocations,
            slots,
            backings,
        })
    }
}

/// Exact ordered geometry consumed by the existing Resources stage.  RAM
/// roles are checked first, then state backing and device roles, just as
/// construction allocates them. StateRequirements owns the KV demand in either
/// tier; the device roles contain its local storage and metadata only.
/// A zero-byte role remains absent and consumes no Object record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Requirements {
    pub(super) ram: [Ask; RAM_ROLES],
    device: [Ask; DEVICE_ROLES],
    pub(super) state: Option<StateRequirements>,
    prepare: Option<PrepareRequirements>,
    expert: Option<ModelExpertRequirements<'static>>,
}

impl Requirements {
    pub const fn new(
        ram: [Ask; RAM_ROLES],
        device: [Ask; DEVICE_ROLES],
    ) -> Self {
        Self {
            ram,
            device,
            state: None,
            prepare: None,
            expert: None,
        }
    }

    pub(super) fn with_prepare(mut self, prepare: PrepareRequirements) -> Self {
        self.prepare = Some(prepare);
        self
    }

    pub(super) const fn prepare(&self) -> Option<PrepareRequirements> {
        self.prepare
    }

    pub(super) fn with_experts(mut self, expert: ModelExpertRequirements<'static>) -> Self {
        self.expert = Some(expert);
        self
    }

    pub(crate) fn room_asks(self) -> impl Iterator<Item = (Tier, Ask)> + Clone {
        self.ram
            .into_iter()
            .map(|ask| (Tier::Ram, ask))
            .chain(self.state.into_iter().filter_map(|state| match state.backing {
                StateBacking::Requested(tier) =>
                    Some((tier, Ask::kv(state.backing_bytes, state.alignment))),
                _ => None,
            }))
            .chain(self.device.into_iter().map(|ask| (Tier::Vram, ask)))
            .chain(
                self.prepare
                    .into_iter()
                    .flat_map(|prepare| prepare.backings.into_iter().flatten())
                    .map(|backing| (backing.tier, backing.ask)),
            )
            .chain(
                self.expert
                    .into_iter()
                    .flat_map(|expert| expert.backings.iter())
                    .filter(|backing| backing.object.is_none())
                    .map(|backing| (backing.tier, Ask::from((backing.bytes, backing.alignment)))),
            )
    }
}

/// One admission decision over ordered demand and physical fit. Peer
/// reclamation keeps the asker's accepted and system owners held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourcePlan {
    Ready,
    NeedsRoom(Tier),
    Retain(Tier),
}

impl ResourcePlan {
    pub(crate) fn reclaim(self, run: impl FnOnce(Tier) -> bool) -> bool {
        match self {
            Self::NeedsRoom(tier) => run(tier),
            _ => false,
        }
    }
}

/// Inspect the same ordered asks at first admission and suspended retry.
/// Held backing stays charged in ObjectMemory and asks for no new allocation.
pub fn resource_plan<const O: usize, const R: usize>(
    memory: &memory::ObjectMemory<O, R>,
    records: usize,
    instance: Option<u64>,
    asks: impl Iterator<Item = (Tier, Ask)> + Clone,
) -> Result<ResourcePlan> {
    let Some(tier) = memory
        .room_query(None, records, asks.clone().map(Ok))
        .map_err(|_| Error::Capacity)?
    else {
        return Ok(ResourcePlan::Ready);
    };
    let retain = match instance {
        Some(instance) => memory
            .room_query(Some(instance), records, asks.map(Ok))
            .map_err(|_| Error::Capacity)?.is_some(),
        None => false,
    };
    Ok(if retain { ResourcePlan::Retain(tier) } else { ResourcePlan::NeedsRoom(tier) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{state::layout::StateBacking, Kind, Range};
    use crate::model::experts::Backing as ExpertBacking;
    use alloc::boxed::Box;

    const MIB: u64 = 1 << 20;
    const EMPTY: Ask = Ask {
        bytes: 0,
        alignment: 1,
        pieces: false,
    };

    fn requirements(ram: Ask) -> Requirements {
        let mut asks = [EMPTY; RAM_ROLES];
        asks[0] = ram;
        Requirements::new(
            asks,
            [EMPTY; DEVICE_ROLES],
        )
    }
    #[test]
    fn requested_kv_uses_its_selected_tier_and_held_extents_are_charged_once() {
        use crate::memory::state::{kv::KvBacking, layout::StateRequirements};
        for tier in [Tier::Ram, Tier::Vram] {
            let mut memory = memory::ObjectMemory::<32, 64>::new(98);
            for backing_tier in [Tier::Ram, Tier::Vram] {
                memory.add_range(backing_tier, Range { address: 2 * MIB, bytes: 16 * MIB }).unwrap();
            }
            let mut asks = requirements(EMPTY);
            asks.state = Some(StateRequirements {
                tokens: 10, page_tokens: 1, va_bytes: 20 * MIB,
                backing_bytes: 20 * MIB, alignment: 2 * MIB,
                backing: StateBacking::Requested(tier),
            });
            assert_eq!(resource_plan(&memory, 0, None, asks.room_asks()).unwrap(), ResourcePlan::NeedsRoom(tier));
            memory.add_range(tier, Range { address: 32 * MIB, bytes: 12 * MIB }).unwrap();
            assert_eq!(resource_plan(&memory, 0, None, asks.room_asks()).unwrap(), ResourcePlan::Ready);
            let backing = KvBacking::reserve(&mut memory, tier, 20 * MIB, 2 * MIB, 10, 1).unwrap();
            let mut held = [None; crate::memory::state::kv::KV_EXTENTS];
            for (slot, extent) in held.iter_mut().zip(backing.extents()) { *slot = Some(*extent); }
            asks.state.as_mut().unwrap().backing = StateBacking::Held(held);
            // ObjectMemory charges held extents once; the retry requests no second backing.
            assert_eq!(memory.owned(0, tier).1, 20 * MIB);
            assert_eq!(resource_plan(&memory, 0, None, asks.room_asks()).unwrap(), ResourcePlan::Ready);
            backing.retire(&mut memory).ok().unwrap();
        }
    }

    #[test]
    fn expert_backings_charge_held_objects_once() {
        let mut memory = memory::ObjectMemory::<16, 32>::new(98);
        for tier in [Tier::Ram, Tier::Vram] {
            memory
                .add_range(
                    tier,
                    Range {
                        address: 2 * MIB,
                        bytes: 16 * MIB,
                    },
                )
                .unwrap();
        }
        let held = memory
            .allocate(Kind::Expert, Tier::Ram, 16 * MIB, 2 * MIB)
            .unwrap();
        let backings: &'static [ExpertBacking] = Box::leak(Box::new([
            ExpertBacking {
                tier: Tier::Ram,
                bytes: 12 * MIB,
                alignment: 2 * MIB,
                object: Some(held),
            },
            // A repeated physical backing is still one budget charge.
            ExpertBacking {
                tier: Tier::Ram,
                bytes: 12 * MIB,
                alignment: 2 * MIB,
                object: Some(held),
            },
            ExpertBacking {
                tier: Tier::Vram,
                bytes: 8 * MIB,
                alignment: 2 * MIB,
                object: None,
            },
        ]));
        let expert = ModelExpertRequirements {
            staging: 4,
            slots: 8,
            backings,
        };
        let asks = requirements(EMPTY)
            .with_experts(expert);

        assert_eq!(memory.owned(0, Tier::Ram).1, 16 * MIB);
        assert_eq!(asks.room_asks().filter(|(_, ask)| ask.bytes != 0).collect::<alloc::vec::Vec<_>>(),
            [(Tier::Vram, Ask::from((8 * MIB, 2 * MIB)))]);
        assert_eq!(resource_plan(&memory, 0, None, asks.room_asks()).unwrap(), ResourcePlan::Ready);
        memory.free(held).unwrap();
    }

    #[test]
    fn aligned_hole_is_a_room_fact_even_when_total_ram_is_enough() {
        for tier in [Tier::Ram, Tier::Vram, Tier::Disk] {
            let mut memory = memory::ObjectMemory::<16, 16>::new(41);
            for pool in [Tier::Ram, Tier::Vram, Tier::Disk] {
                memory.add_range(pool, Range { address: 2 * MIB, bytes: 32 * MIB }).unwrap();
            }
            memory.act_for(2);
            let a = memory.allocate(Kind::Tensor, tier, 8 * MIB, 2 * MIB).unwrap();
            let _middle = memory.allocate(Kind::Tensor, tier, 8 * MIB, 2 * MIB).unwrap();
            let c = memory.allocate(Kind::Tensor, tier, 8 * MIB, 2 * MIB).unwrap();
            let _tail = memory.allocate(Kind::Tensor, tier, 8 * MIB, 2 * MIB).unwrap();
            memory.free(a).unwrap();
            memory.free(c).unwrap();
            assert_eq!(memory.stats(tier).free_bytes, 16 * MIB);
            assert_eq!(memory.stats(tier).largest_free, 8 * MIB);
            let before = (memory.stats(tier), memory.occupancy());
            let large = [(tier, Ask::from((12 * MIB, 2 * MIB)))];
            assert_eq!(resource_plan(&memory, 0, None, large.into_iter()).unwrap(),
                ResourcePlan::NeedsRoom(tier));
            assert_eq!(resource_plan(&memory, 0, Some(1), large.into_iter()).unwrap(),
                ResourcePlan::NeedsRoom(tier));
            assert_eq!(resource_plan(&memory, 0, Some(2), large.into_iter()).unwrap(),
                ResourcePlan::Retain(tier));

            let small = Ask::from((8 * MIB, 2 * MIB));
            assert_eq!(resource_plan(&memory, 0, None, [(tier, small)].into_iter()).unwrap(),
                ResourcePlan::Ready);
            // The first ask consumes the only record left after metadata;
            // later tiers must see that same shared record count.
            let records = memory.occupancy().1;
            assert_eq!(resource_plan(&memory, records - 1, None,
                [(Tier::Ram, small), (tier, small)].into_iter()).unwrap(),
                ResourcePlan::NeedsRoom(tier));
            assert_eq!(resource_plan(&memory, records + 1, None,
                large.into_iter()).unwrap(), ResourcePlan::NeedsRoom(Tier::Ram));
            assert_eq!((memory.stats(tier), memory.occupancy()), before);
        }
    }

}
