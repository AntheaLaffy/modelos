// SPDX-License-Identifier: MIT
//! Resource-planning values shared by activation admission and the serving
//! planner.  These values grant no Object, mapping, lease or fence by
//! themselves: the existing activation owners remain the only mechanism
//! that can reserve and release them.
#[cfg(test)]
use crate::gpu::program::StagingLayout;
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
pub(super) const PREPARE_BACKINGS: usize = 16;

/// One physical backing charged once even when several disjoint logical
/// regions share it.  C8 supplies this from its actual shape layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BackingRequirement {
    pub tier: Tier,
    pub ask: Ask,
    /// Existing charged backing retained by the activation owner.  `None`
    /// asks the allocator for a new Object; `Some` keeps the exact Object/version
    /// in the grant and only charges its actual bytes to the policy budget.
    pub held: Option<memory::Object>,
}

impl BackingRequirement {
    fn room_ask(self) -> Option<(Tier, Ask)> {
        self.held.is_none().then_some((self.tier, self.ask))
    }

    fn budget_bytes(self) -> u64 {
        self.held.map_or(self.ask.bytes, |object| object.bytes)
    }

    fn realize(mut self, object: memory::Object) -> Result<Self> {
        if object.location.tier != self.tier
            || object.bytes < self.ask.bytes
            || self.ask.alignment == 0
            || !self.ask.alignment.is_power_of_two()
            || object.location.address & (self.ask.alignment - 1) != 0
        {
            return Err(Error::Invalid);
        }
        if self.held.is_some_and(|held| held != object) {
            return Err(Error::Stale);
        }
        self.held = Some(object);
        Ok(self)
    }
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
        held: None,
    }))
}

/// One caller-charged relocation table using the encoder's actual ABI and
/// capacity rule. Template retention and slot recording call this separately;
/// sharing a returned region is rejected by PrepareRequirements overlap checks.
#[cfg(test)]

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
    pub(super) worker_copy_max: usize,
    pub backings: [Option<BackingRequirement>; PREPARE_BACKINGS],
}

impl PrepareRequirements {
    /// Coallocate architecture-declared preparation geometry into one RAM
    /// backing and one device backing. Immutable sources, CPU-writable slot
    /// regions and relocation tables stay in RAM; device descriptor targets
    /// alone use VRAM. Every logical region remains separately borrowable.
    pub(super) fn from_layout(layout: PreparationLayout) -> Result<Self> {
        if layout.slots[0].is_none() || layout.template_push.size() % 4 != 0 {
            return Err(Error::Invalid);
        }
        for relocations in core::iter::once(layout.template_relocations)
            .chain(layout.slots.iter().flatten().map(|slot| slot.relocations))
        {
            if relocations.size() != 0
                && (relocations.align() < core::mem::align_of::<RelocationSlot>()
                    || relocations.size() % core::mem::size_of::<RelocationSlot>() != 0)
            {
                return Err(Error::Invalid);
            }
        }
        layout.validate_worker_copy()?;
        const RAM: u8 = 0;
        const VRAM: u8 = 1;
        let (mut ram_bytes, mut ram_alignment) = (0, 0);
        let (mut vram_bytes, mut vram_alignment) = (0, 0);
        let template_descriptors = pack_region(
            layout.template_descriptors,
            RAM,
            &mut ram_bytes,
            &mut ram_alignment,
        )?;
        let template_push = pack_region(
            layout.template_push,
            RAM,
            &mut ram_bytes,
            &mut ram_alignment,
        )?;
        let template_relocations = pack_region(
            layout.template_relocations,
            RAM,
            &mut ram_bytes,
            &mut ram_alignment,
        )?;
        let mut slots = [None; PREPARE_SLOTS];
        for (output, declared) in slots.iter_mut().zip(layout.slots) {
            let Some(declared) = declared else { continue };
            *output = Some(SlotRequirements {
                rows: pack_region(declared.rows, RAM, &mut ram_bytes, &mut ram_alignment)?,
                descriptor_source: pack_region(
                    declared.descriptor_source,
                    RAM,
                    &mut ram_bytes,
                    &mut ram_alignment,
                )?,
                descriptors: pack_region(
                    declared.descriptors,
                    VRAM,
                    &mut vram_bytes,
                    &mut vram_alignment,
                )?,
                push: pack_region(declared.push, RAM, &mut ram_bytes, &mut ram_alignment)?,
                readback: pack_region(declared.readback, RAM, &mut ram_bytes, &mut ram_alignment)?,
                signal: pack_region(declared.signal, RAM, &mut ram_bytes, &mut ram_alignment)?,
                relocations: pack_region(
                    declared.relocations,
                    RAM,
                    &mut ram_bytes,
                    &mut ram_alignment,
                )?,
                extra: pack_region(declared.extra, RAM, &mut ram_bytes, &mut ram_alignment)?,
            });
        }
        let mut backings = [None; PREPARE_BACKINGS];
        backings[RAM as usize] = packed_backing(Tier::Ram, ram_bytes, ram_alignment)?;
        backings[VRAM as usize] = packed_backing(Tier::Vram, vram_bytes, vram_alignment)?;
        Ok(Self {
            template_descriptors,
            template_push,
            template_relocations,
            slots,
            worker_copy_max: layout.worker_copy_max,
            backings,
        })
    }

    /// Replace every requested backing with the exact Object/version that the
    /// C7 owner actually retained. Existing held entries must name that same
    /// Object; empty backing slots accept no uncharged Object.
    pub(crate) fn realize(
        mut self,
        objects: [Option<memory::Object>; PREPARE_BACKINGS],
    ) -> Result<Self> {
        for (backing, object) in self.backings.iter_mut().zip(objects) {
            match (*backing, object) {
                (Some(requirement), Some(object)) => {
                    *backing = Some(requirement.realize(object)?);
                }
                (None, None) => {}
                (Some(_), None) | (None, Some(_)) => return Err(Error::Invalid),
            }
        }
        Ok(self)
    }
}

/// C6's retained expert declaration together with the exact bytes C7 charges
/// after validating every already-held Object/version. The declaration's
/// slices remain owned by the activation/model context for the grant's life.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExpertCharge {
    requirements: ModelExpertRequirements<'static>,
    bytes: [u64; memory::TIERS],
}

/// Exact ordered geometry consumed by the existing Resources stage.  RAM
/// roles are checked first, then device roles, just as construction allocates
/// them.  A zero-byte role remains absent and consumes no Object record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Requirements {
    ram: [Ask; RAM_ROLES],
    device: [Ask; DEVICE_ROLES],
    state: Option<StateRequirements>,
    prepare: Option<PrepareRequirements>,
    expert: Option<ExpertCharge>,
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

    /// Include the actual state layout in this owner's allocation demand.
    pub(super) fn with_state(mut self, state: StateRequirements) -> Self {
        self.state = Some(state);
        self
    }

    pub(super) fn with_prepare(mut self, prepare: PrepareRequirements) -> Self {
        self.prepare = Some(prepare);
        self
    }

    pub(super) const fn prepare(&self) -> Option<PrepareRequirements> {
        self.prepare
    }

    /// Attach C6's expert geometry. Requested backings stay allocation-free
    /// values; held Objects are charged at their actual physical size.
    pub(super) fn with_experts_in<const O: usize, const R: usize>(
        mut self,
        expert: ModelExpertRequirements<'static>,
        memory: &memory::ObjectMemory<O, R>,
    ) -> Result<Self> {
        let mut bytes = [0u64; memory::TIERS];
        for (index, backing) in expert.backings.iter().enumerate() {
            let charged = match backing.object {
                Some(id) => {
                    let object = memory.get(id).map_err(|_| Error::Stale)?;
                    if expert.backings[..index]
                        .iter()
                        .any(|prior| prior.object == Some(id))
                    {
                        0
                    } else {
                        object.bytes
                    }
                }
                None => backing.bytes,
            };
            let total = &mut bytes[backing.tier as usize];
            *total = total.checked_add(charged).ok_or(Error::Capacity)?;
        }
        self.expert = Some(ExpertCharge {
            requirements: expert,
            bytes,
        });
        Ok(self)
    }

    pub(super) const fn experts(&self) -> Option<ModelExpertRequirements<'static>> {
        match self.expert {
            Some(expert) => Some(expert.requirements),
            None => None,
        }
    }

    fn bytes(&self, tier: Tier) -> Result<u64> {
        let asks = match tier {
            Tier::Ram => &self.ram[..],
            Tier::Vram => &self.device[..],
            Tier::Disk => &[],
        };
        let base = asks.iter().try_fold(0u64, |sum, ask| {
            sum.checked_add(ask.bytes).ok_or(Error::Capacity)
        })?;
        // A reserved wake/growth asks for no second KV allocation, but its
        // actual Objects still consume the same policy budget. Count each
        // held extent in its real tier; `backing_bytes` remains the complete
        // logical layout and may be larger than an incremental reservation.
        let base = match self.state.map(|state| state.backing) {
            Some(StateBacking::Held(extents)) => extents
                .iter()
                .flatten()
                .filter(|object| object.location.tier == tier)
                .try_fold(base, |sum, object| {
                    sum.checked_add(object.bytes).ok_or(Error::Capacity)
                })?,
            Some(StateBacking::Requested(_)) | None => base,
        };
        let base = self
            .prepare
            .iter()
            .flat_map(|prepare| prepare.backings.iter().flatten())
            .filter(|backing| backing.tier == tier)
            .try_fold(base, |sum, backing| {
                sum.checked_add(backing.budget_bytes())
                    .ok_or(Error::Capacity)
            })?;
        base.checked_add(self.expert.map_or(0, |expert| expert.bytes[tier as usize]))
            .ok_or(Error::Capacity)
    }

    fn ram_room_asks(&self) -> impl Iterator<Item = memory::Result<(Tier, Ask)>> + Clone + '_ {
        self.ram
            .iter()
            .copied()
            .map(|ask| Ok((Tier::Ram, ask)))
            .chain(
                self.prepare
                    .iter()
                    .flat_map(|prepare| prepare.backings.iter().flatten())
                    .filter_map(|backing| backing.room_ask())
                    .filter(|(tier, _)| *tier == Tier::Ram)
                    .map(Ok),
            )
            .chain(
                self.expert
                    .iter()
                    .flat_map(|expert| expert.requirements.backings.iter())
                    .filter(|backing| backing.tier == Tier::Ram && backing.object.is_none())
                    .map(|backing| Ok((Tier::Ram, Ask::from((backing.bytes, backing.alignment))))),
            )
    }

    fn device_room_asks(&self) -> impl Iterator<Item = memory::Result<(Tier, Ask)>> + Clone + '_ {
        self.device
            .iter()
            .copied()
            .map(|ask| Ok((Tier::Vram, ask)))
            .chain(
                self.prepare
                    .iter()
                    .flat_map(|prepare| prepare.backings.iter().flatten())
                    .filter_map(|backing| backing.room_ask())
                    .filter(|(tier, _)| *tier == Tier::Vram)
                    .map(Ok),
            )
            .chain(
                self.expert
                    .iter()
                    .flat_map(|expert| expert.requirements.backings.iter())
                    .filter(|backing| backing.tier == Tier::Vram && backing.object.is_none())
                    .map(|backing| Ok((Tier::Vram, Ask::from((backing.bytes, backing.alignment))))),
            )
    }
}

/// Replaceable policy values. The tier totals include preparation buffers and
/// object backing together; the table never changes the physical fitting
/// allocation result. An owner that imposes no finite policy limit writes
/// `u64::MAX` explicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BudgetTable {
    pub ram_bytes: u64,
    pub vram_bytes: u64,
}

impl BudgetTable {
    fn allows(&self, asks: &Requirements) -> Result<bool> {
        let ram = asks.bytes(Tier::Ram)?;
        let vram = asks.bytes(Tier::Vram)?;
        Ok(ram <= self.ram_bytes && vram <= self.vram_bytes)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PlanState {
    Ready,
    NeedsRoom(Tier),
    DeferredByBudget,
}

/// One decision over immutable demand, physical fit and a replaceable policy
/// table. The serialized owner consumes it before allocating the actual backing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourcePlan {
    requirements: Requirements,
    state: PlanState,
}

impl ResourcePlan {
    pub(super) const fn state(&self) -> PlanState {
        self.state
    }

    /// Consume the admission decision in the same serialized owner turn.
    /// Actual allocations still return their own refusal and retain partial
    /// owners for drainage; a plan is never an allocation or a fence.
    pub fn begin_activation(self) -> Result<ActivationProgress> {
        match self.state {
            PlanState::Ready => Ok(ActivationProgress {
                requirements: self.requirements,
                stage: ActivationStage::Reserved,
            }),
            PlanState::NeedsRoom(_) | PlanState::DeferredByBudget => Err(Error::Capacity),
        }
    }
}

/// Inspect the actual ordered asks and current memory once at admission.
pub fn resource_plan<const O: usize, const R: usize>(
    asks: &Requirements,
    memory: &memory::ObjectMemory<O, R>,
    table: &BudgetTable,
) -> Result<ResourcePlan> {
    let state = if !table.allows(asks)? {
        PlanState::DeferredByBudget
    } else if memory
        .needs_room_for_tiered_asks(0, asks.ram_room_asks())
        .map_err(|_| Error::Capacity)?
    {
        PlanState::NeedsRoom(Tier::Ram)
    } else if memory
        .needs_room_for_tiered_asks(0, asks.ram_room_asks().chain(asks.device_room_asks()))
        .map_err(|_| Error::Capacity)?
    {
        PlanState::NeedsRoom(Tier::Vram)
    } else {
        PlanState::Ready
    };
    Ok(ResourcePlan { requirements: *asks, state })
}

/// Progress of the real Resources owner for one sealed plan.  `Reserved`
/// means only that admission was rechecked; only that owner may change it to
/// `Ready` after retaining every Object/Map/Move proof, or to `Released` once
/// those owners have actually retired.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActivationStage {
    Reserved,
    Ready,
    Released,
}

#[derive(Debug, PartialEq, Eq)]
pub struct ActivationProgress {
    requirements: Requirements,
    stage: ActivationStage,
}

impl ActivationProgress {
    pub(super) const fn prepare_requirements(&self) -> Option<PrepareRequirements> {
        self.requirements.prepare()
    }

    /// Replace requested preparation backings with the exact Objects retained
    /// by this activation owner. The progress is still Reserved and cannot be
    /// published until those Objects are mapped and initialization fences.
    pub(crate) fn realize_prepare(
        &mut self,
        objects: [Option<memory::Object>; PREPARE_BACKINGS],
        table: &BudgetTable,
    ) -> Result<()> {
        if self.stage != ActivationStage::Reserved {
            return Err(Error::State);
        }
        let mut exact = self.requirements;
        let prepare = exact.prepare.ok_or(Error::State)?;
        exact.prepare = Some(prepare.realize(objects)?);
        if !table.allows(&exact)? {
            return Err(Error::Capacity);
        }
        self.requirements = exact;
        Ok(())
    }

    /// Replace the cold expert demand with actual retained pool Objects.
    /// Before first publication, the owner acquires its exact
    /// charged geometry, just as fixed preparation realizes its own pins.
    pub(super) fn realize_experts<const O: usize, const R: usize>(
        &mut self,
        expert: ModelExpertRequirements<'static>,
        memory: &memory::ObjectMemory<O, R>,
        table: &BudgetTable,
    ) -> Result<()> {
        if self.stage != ActivationStage::Reserved {
            return Err(Error::State);
        }
        let floor = self.requirements.experts().ok_or(Error::State)?;
        if expert.slots < floor.slots
            || expert.staging != floor.staging
            || expert
                .backings
                .iter()
                .any(|backing| backing.object.is_none())
        {
            return Err(Error::Invalid);
        }
        let exact = self.requirements.with_experts_in(expert, memory)?;
        if !table.allows(&exact)? {
            return Err(Error::Capacity);
        }
        self.requirements = exact;
        Ok(())
    }

    pub(crate) fn mark_ready(&mut self) -> Result<()> {
        if self.stage != ActivationStage::Reserved {
            return Err(Error::State);
        }
        self.stage = ActivationStage::Ready;
        Ok(())
    }

    pub(crate) fn release(&mut self) {
        self.stage = ActivationStage::Released;
    }

    pub(super) const fn is_ready(&self) -> bool {
        matches!(self.stage, ActivationStage::Ready)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{state::layout::StateBacking, Kind, Range};
    use crate::model::experts::Backing as ExpertBacking;
    use crate::model::PreparationSlotLayout;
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
    fn admission_realizes_prepare_requests_to_exact_object_versions() {
        let mut memory = memory::ObjectMemory::<8, 8>::new(53);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 2 * MIB,
                    bytes: 32 * 1024,
                },
            )
            .unwrap();
        let region = |backing, offset, bytes| RegionRequirement { backing, offset, bytes };
        let slot = SlotRequirements {
            rows: region(0, 8192, 1024),
            ..SlotRequirements::default()
        };
        let mut backings = [None; PREPARE_BACKINGS];
        backings[0] = Some(BackingRequirement {
            tier: Tier::Ram,
            ask: Ask::from((12 * 1024, 4096)),
            held: None,
        });
        let prepare = PrepareRequirements {
            template_descriptors: region(0, 0, 4096),
            template_push: region(0, 4096, 512),
            template_relocations: RegionRequirement::default(),
            slots: [Some(slot), None],
            worker_copy_max: 0,
            backings,
        };
        let requested = requirements(EMPTY).with_prepare(prepare);
        let table = BudgetTable {
            ram_bytes: 16 * 1024,
            vram_bytes: u64::MAX,
        };

        let mut owner_progress = resource_plan(&requested, &memory, &table)
            .unwrap()
            .begin_activation()
            .unwrap();
        let tight = BudgetTable {
            ram_bytes: 12 * 1024,
            vram_bytes: u64::MAX,
        };
        let mut tight_progress = resource_plan(&requested, &memory, &tight)
            .unwrap()
            .begin_activation()
            .unwrap();
        let object_id = memory
            .allocate(Kind::Program, Tier::Ram, 16 * 1024, 4096)
            .unwrap();
        let object = memory.get(object_id).unwrap();
        let mut objects = [None; PREPARE_BACKINGS];
        objects[0] = Some(object);
        assert!(matches!(
            tight_progress.realize_prepare(objects, &tight),
            Err(Error::Capacity)
        ));
        owner_progress.realize_prepare(objects, &table).unwrap();
        assert_eq!(
            owner_progress.requirements.prepare().unwrap().backings[0]
                .unwrap()
                .held,
            Some(object)
        );
        owner_progress.mark_ready().unwrap();
        assert!(owner_progress.is_ready());

        let mut stale = object;
        stale.version += 1;
        let mut stale_objects = [None; PREPARE_BACKINGS];
        stale_objects[0] = Some(stale);
        let held_prepare = prepare.realize(objects).unwrap();
        assert_eq!(held_prepare.realize(stale_objects), Err(Error::Stale));
        memory.free(object_id).unwrap();
    }
}
