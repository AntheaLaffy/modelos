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
        PreparationRegion,
    },
    Error, Result,
};

const RAM_ROLES: usize = 7;
const DEVICE_ROLES: usize = 3;
const PREPARE_SLOTS: usize = 2;
pub(super) const PREPARE_BACKINGS: usize = 16;
const SLOT_REGIONS: usize = 8;

/// One physical backing charged once even when several disjoint logical
/// regions share it.  C8 supplies this from its actual shape layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BackingRequirement {
    pub tier: Tier,
    pub ask: Ask,
    /// Existing charged backing retained by the activation owner.  `None`
    /// asks RoomFacts for a new Object; `Some` keeps the exact Object/version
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
    pub alignment: u64,
}

fn pack_region(
    region: PreparationRegion,
    backing: u8,
    next: &mut u64,
    backing_alignment: &mut u64,
) -> Result<RegionRequirement> {
    if region.bytes == 0 {
        return if region.alignment == 0 {
            Ok(RegionRequirement::default())
        } else {
            Err(Error::Invalid)
        };
    }
    if region.alignment == 0 || !region.alignment.is_power_of_two() {
        return Err(Error::Invalid);
    }
    let offset = next
        .checked_add(region.alignment - 1)
        .map(|value| value & !(region.alignment - 1))
        .ok_or(Error::Capacity)?;
    *next = offset.checked_add(region.bytes).ok_or(Error::Capacity)?;
    *backing_alignment = (*backing_alignment).max(region.alignment);
    Ok(RegionRequirement {
        backing,
        offset,
        bytes: region.bytes,
        alignment: region.alignment,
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
fn relocation_region(
    backing: u8,
    offset: u64,
    staging: StagingLayout,
) -> Result<RegionRequirement> {
    let slots = staging.relocation_slots().map_err(|_| Error::Capacity)?;
    let layout =
        core::alloc::Layout::array::<RelocationSlot>(slots).map_err(|_| Error::Capacity)?;
    Ok(RegionRequirement {
        backing,
        offset,
        bytes: u64::try_from(layout.size()).map_err(|_| Error::Capacity)?,
        alignment: u64::try_from(layout.align()).map_err(|_| Error::Capacity)?,
    })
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

impl SlotRequirements {
    const fn regions(self) -> [RegionRequirement; SLOT_REGIONS] {
        [
            self.rows,
            self.descriptor_source,
            self.descriptors,
            self.push,
            self.readback,
            self.signal,
            self.relocations,
            self.extra,
        ]
    }
}

/// Immutable template sources and one or two charged writable slots.  Region
/// facts describe the C3 contract; `backings` alone describes physical room.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PrepareRequirements {
    pub template_descriptor_bytes: u64,
    pub template_push_words: u64,
    pub template_descriptors: RegionRequirement,
    pub template_push: RegionRequirement,
    /// Retained sites of the sealed template, never reused as recording scratch.
    pub template_relocations: RegionRequirement,
    pub slots: [Option<SlotRequirements>; PREPARE_SLOTS],
    worker_copy_max: usize,
    pub backings: [Option<BackingRequirement>; PREPARE_BACKINGS],
}

impl PrepareRequirements {
    /// Recover the architecture geometry represented by these charged
    /// regions. Realization changes only backing identity, never this layout.
    pub(super) fn layout(&self) -> PreparationLayout {
        let region = |value: RegionRequirement| PreparationRegion {
            bytes: value.bytes,
            alignment: value.alignment,
        };
        let slot = |value: SlotRequirements| crate::model::PreparationSlotLayout {
            rows: region(value.rows),
            descriptor_source: region(value.descriptor_source),
            descriptors: region(value.descriptors),
            push: region(value.push),
            readback: region(value.readback),
            signal: region(value.signal),
            relocations: region(value.relocations),
            extra: region(value.extra),
        };
        PreparationLayout {
            template_descriptors: region(self.template_descriptors),
            template_push: region(self.template_push),
            template_relocations: region(self.template_relocations),
            slots: self.slots.map(|value| value.map(slot)),
            worker_copy_max: self.worker_copy_max,
        }
    }

    /// Coallocate architecture-declared preparation geometry into one RAM
    /// backing and one device backing. Immutable sources, CPU-writable slot
    /// regions and relocation tables stay in RAM; device descriptor targets
    /// alone use VRAM. Every logical region remains separately borrowable.
    pub(super) fn from_layout(layout: PreparationLayout) -> Result<Self> {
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
        if layout.template_push.bytes & 3 != 0 {
            return Err(Error::Invalid);
        }
        let mut backings = [None; PREPARE_BACKINGS];
        backings[RAM as usize] = packed_backing(Tier::Ram, ram_bytes, ram_alignment)?;
        backings[VRAM as usize] = packed_backing(Tier::Vram, vram_bytes, vram_alignment)?;
        Self::new(
            layout.template_descriptors.bytes,
            layout.template_push.bytes / 4,
            template_descriptors,
            template_push,
            template_relocations,
            slots,
            layout.worker_copy_max,
            backings,
        )
    }

    fn new(
        template_descriptor_bytes: u64,
        template_push_words: u64,
        template_descriptors: RegionRequirement,
        template_push: RegionRequirement,
        template_relocations: RegionRequirement,
        slots: [Option<SlotRequirements>; PREPARE_SLOTS],
        worker_copy_max: usize,
        backings: [Option<BackingRequirement>; PREPARE_BACKINGS],
    ) -> Result<Self> {
        let value = Self {
            template_descriptor_bytes,
            template_push_words,
            template_descriptors,
            template_push,
            template_relocations,
            slots,
            worker_copy_max,
            backings,
        };
        value.validate()?;
        Ok(value)
    }

    fn regions(&self) -> [RegionRequirement; 3 + PREPARE_SLOTS * SLOT_REGIONS] {
        let mut regions = [RegionRequirement::default(); 3 + PREPARE_SLOTS * SLOT_REGIONS];
        regions[0] = self.template_descriptors;
        regions[1] = self.template_push;
        regions[2] = self.template_relocations;
        for (slot, requirements) in self.slots.iter().enumerate() {
            if let Some(requirements) = requirements {
                let start = 3 + slot * SLOT_REGIONS;
                regions[start..start + SLOT_REGIONS].copy_from_slice(&requirements.regions());
            }
        }
        regions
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
        self.validate()?;
        Ok(self)
    }

    fn validate(&self) -> Result<()> {
        if self.slots[0].is_none() {
            return Err(Error::Invalid);
        }
        let push_bytes = self
            .template_push_words
            .checked_mul(4)
            .ok_or(Error::Capacity)?;
        if self.template_descriptors.bytes != self.template_descriptor_bytes
            || self.template_push.bytes != push_bytes
        {
            return Err(Error::Invalid);
        }
        for backing in self.backings.iter().flatten() {
            if let Some(object) = backing.held {
                if backing.ask.alignment == 0
                    || !backing.ask.alignment.is_power_of_two()
                    || object.location.tier != backing.tier
                    || object.bytes < backing.ask.bytes
                    || object.location.address & (backing.ask.alignment - 1) != 0
                {
                    return Err(Error::Invalid);
                }
            }
        }
        let regions = self.regions();
        for (index, region) in regions.iter().copied().enumerate() {
            if region.bytes == 0 {
                continue;
            }
            let backing = self
                .backings
                .get(region.backing as usize)
                .and_then(|backing| *backing)
                .ok_or(Error::Invalid)?;
            let end = region
                .offset
                .checked_add(region.bytes)
                .ok_or(Error::Capacity)?;
            if region.alignment == 0
                || !region.alignment.is_power_of_two()
                || region.offset & (region.alignment - 1) != 0
                || end > backing.ask.bytes
                || backing.ask.alignment < region.alignment
            {
                return Err(Error::Invalid);
            }
            if regions[..index].iter().copied().any(|other| {
                other.bytes != 0
                    && other.backing == region.backing
                    && region.offset < other.offset.saturating_add(other.bytes)
                    && other.offset < end
            }) {
                return Err(Error::Invalid);
            }
        }
        let relocations = [
            self.template_relocations,
            self.slots[0].map_or(RegionRequirement::default(), |slot| slot.relocations),
            self.slots[1].map_or(RegionRequirement::default(), |slot| slot.relocations),
        ];
        for region in relocations {
            if region.bytes == 0 {
                continue;
            }
            let backing = self.backings[region.backing as usize].ok_or(Error::Invalid)?;
            if backing.tier != Tier::Ram
                || region.alignment < core::mem::align_of::<RelocationSlot>() as u64
                || region.bytes % core::mem::size_of::<RelocationSlot>() as u64 != 0
            {
                return Err(Error::Invalid);
            }
        }
        Ok(())
    }
}

/// Version of the complete resource demand.  It is assigned by the owner
/// when state, expert or preparation demand changes; it is deliberately not
/// derived from addresses or a digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequirementIdentity(u64);

impl RequirementIdentity {
    pub const fn new(value: u64) -> Option<Self> {
        if value == 0 { None } else { Some(Self(value)) }
    }

    pub const fn get(self) -> u64 {
        self.0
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

/// Expert pool and staging capacity admitted with this resource generation.
/// C6 still owns current free slots, assignment, victims, I/O and release.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertCapacity {
    pub generation: u64,
    pub pool_slots: u32,
    pub staging_slots: u32,
}

/// Exact ordered geometry consumed by the existing Resources stage.  RAM
/// roles are checked first, then device roles, just as construction allocates
/// them.  A zero-byte role remains absent and consumes no Object record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Requirements {
    identity: RequirementIdentity,
    ram: [Ask; RAM_ROLES],
    device: [Ask; DEVICE_ROLES],
    state: Option<StateRequirements>,
    prepare: Option<PrepareRequirements>,
    expert: Option<ExpertCharge>,
}

impl Requirements {
    pub const fn new(
        identity: RequirementIdentity,
        ram: [Ask; RAM_ROLES],
        device: [Ask; DEVICE_ROLES],
    ) -> Self {
        Self {
            identity,
            ram,
            device,
            state: None,
            prepare: None,
            expert: None,
        }
    }

    /// Attach C5's state demand without acquiring its backing or lease.  One
    /// requirements generation names the whole C7 plan and the C5 layout it
    /// contains, so a later seal cannot mix generations.
    pub(super) fn with_state(mut self, state: StateRequirements) -> Result<Self> {
        if state.generation != self.identity.get() {
            return Err(Error::Stale);
        }
        self.state = Some(state);
        Ok(self)
    }

    pub const fn identity(&self) -> RequirementIdentity {
        self.identity
    }

    #[cfg(test)]
    const fn state(&self) -> Option<StateRequirements> {
        self.state
    }

    pub(super) fn with_prepare(mut self, prepare: PrepareRequirements) -> Self {
        self.prepare = Some(prepare);
        self
    }

    pub(super) const fn prepare(&self) -> Option<PrepareRequirements> {
        self.prepare
    }

    /// Attach C6's retained expert geometry after checking its generation and
    /// every held Object against the canonical table. Requested backings stay
    /// allocation-free values; held backings are charged at their actual size.
    pub(super) fn with_experts_in<const O: usize, const R: usize>(
        mut self,
        expert: ModelExpertRequirements<'static>,
        memory: &memory::ObjectMemory<O, R>,
    ) -> Result<Self> {
        if expert.generation != self.identity.get() {
            return Err(Error::Stale);
        }
        expert.check()?;
        let mut bytes = [0u64; memory::TIERS];
        for (index, backing) in expert.backings.iter().enumerate() {
            let charged = match backing.object {
                Some(id) => {
                    let object = memory.get(id).map_err(|_| Error::Stale)?;
                    if object.version != backing.version {
                        return Err(Error::Stale);
                    }
                    if object.location.tier != backing.tier
                        || object.bytes < backing.bytes
                        || object.location.address & (backing.alignment - 1) != 0
                    {
                        return Err(Error::Invalid);
                    }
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

/// Read-only physical facts for one exact Requirements version.  `inspect`
/// uses ObjectMemory's original ordered first-fit/split simulation, so total
/// free bytes do not hide a missing aligned contiguous hole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoomFacts {
    requirements: RequirementIdentity,
    short: Option<Tier>,
}

impl RoomFacts {
    pub(crate) fn inspect<const O: usize, const R: usize>(
        asks: &Requirements,
        memory: &memory::ObjectMemory<O, R>,
    ) -> Result<Self> {
        let ram_short = memory
            .needs_room_for_tiered_asks(0, asks.ram_room_asks())
            .map_err(|_| Error::Capacity)?;
        let device_short = if ram_short {
            false
        } else {
            memory
                .needs_room_for_tiered_asks(0, asks.ram_room_asks().chain(asks.device_room_asks()))
                .map_err(|_| Error::Capacity)?
        };
        Ok(Self {
            requirements: asks.identity,
            short: if ram_short {
                Some(Tier::Ram)
            } else if device_short {
                Some(Tier::Vram)
            } else {
                None
            },
        })
    }

    #[cfg(test)]
    const fn short_tier(&self) -> Option<Tier> {
        self.short
    }

}

/// Replaceable policy values. The tier totals include preparation buffers and
/// object backing together; the table never changes the physical fitting
/// result in RoomFacts. An owner that imposes no finite policy limit writes
/// `u64::MAX` explicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BudgetTable {
    pub generation: u64,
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
pub struct ResourcePlanIdentity {
    pub requirements: RequirementIdentity,
    pub budget_generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PlanState {
    Ready,
    NeedsRoom(Tier),
    DeferredByBudget,
}

/// One decision over immutable demand, physical fit and a replaceable policy
/// table.  It is still only a value: activation creates the actual grant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourcePlan {
    identity: ResourcePlanIdentity,
    requirements: Requirements,
    state: PlanState,
}

impl ResourcePlan {
    #[cfg(test)]
    const fn identity(&self) -> ResourcePlanIdentity {
        self.identity
    }

    pub(super) const fn state(&self) -> PlanState {
        self.state
    }

    /// Recheck the exact ordered geometry and budget generation, then start
    /// this activation owner's progress. The owner still allocates and retains
    /// the actual Objects and publishes readiness only after their fences.
    pub fn begin_activation<const O: usize, const R: usize>(
        &self,
        memory: &memory::ObjectMemory<O, R>,
        table: &BudgetTable,
        activation_generation: u64,
    ) -> Result<ActivationProgress> {
        if table.generation != self.identity.budget_generation {
            return Err(Error::Stale);
        }
        let facts = RoomFacts::inspect(&self.requirements, memory)?;
        let current = resource_plan(&self.requirements, &facts, table)?;
        if current.identity != self.identity {
            return Err(Error::Stale);
        }
        match current.state {
            PlanState::Ready => {
                if activation_generation == 0 {
                    return Err(Error::Invalid);
                }
                Ok(ActivationProgress {
                    activation_generation,
                    plan: current.identity,
                    requirements: current.requirements,
                    stage: ActivationStage::Reserved,
                })
            }
            PlanState::NeedsRoom(_) | PlanState::DeferredByBudget => Err(Error::Capacity),
        }
    }
}

pub fn resource_plan(
    asks: &Requirements,
    facts: &RoomFacts,
    table: &BudgetTable,
) -> Result<ResourcePlan> {
    if table.generation == 0 {
        return Err(Error::Invalid);
    }
    if facts.requirements != asks.identity {
        return Err(Error::Stale);
    }
    let state = if !table.allows(asks)? {
        PlanState::DeferredByBudget
    } else if let Some(tier) = facts.short {
        PlanState::NeedsRoom(tier)
    } else {
        PlanState::Ready
    };
    Ok(ResourcePlan {
        identity: ResourcePlanIdentity {
            requirements: asks.identity,
            budget_generation: table.generation,
        },
        requirements: *asks,
        state,
    })
}

/// Dependencies that still prevent a Request from entering C4's ready
/// snapshot.  More than one may be present; no allocation is required.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dependencies(u32);

impl Dependencies {
    pub const NONE: Self = Self(0);
    pub const ACTIVATION: Self = Self(1 << 0);
    pub const RESOURCES: Self = Self(1 << 1);

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// Identity of an actual activation-owned reservation.  Creating this value
/// never substitutes for the owner retaining the Objects and release proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceGrant {
    pub identity: u64,
    pub plan: ResourcePlanIdentity,
    /// Exact demand sealed by the real Resources owner.
    pub requirements: Requirements,
}

impl ResourceGrant {
    /// Static capacity sealed by this activation grant. Current free slots
    /// remain C6 state and are never inferred from this value.
    pub const fn expert_capacity(&self) -> Option<ExpertCapacity> {
        match self.requirements.experts() {
            Some(expert) => Some(ExpertCapacity {
                generation: expert.generation,
                pool_slots: expert.slots,
                staging_slots: expert.staging,
            }),
            None => None,
        }
    }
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
    activation_generation: u64,
    plan: ResourcePlanIdentity,
    requirements: Requirements,
    stage: ActivationStage,
}

impl ActivationProgress {
    #[cfg(test)]
    const fn stage(&self) -> ActivationStage {
        self.stage
    }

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
        if table.generation != self.plan.budget_generation {
            return Err(Error::Stale);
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
    /// Before first publication, the same generation acquires its exact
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
        if table.generation != self.plan.budget_generation {
            return Err(Error::Stale);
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

    pub const fn ready_facts(&self, instance: u64, instance_generation: u64) -> ReadyFacts {
        let ready = matches!(self.stage, ActivationStage::Ready);
        ReadyFacts {
            instance,
            instance_generation,
            activation_generation: self.activation_generation,
            grant: if ready {
                Some(ResourceGrant {
                    identity: self.activation_generation,
                    plan: self.plan,
                    requirements: self.requirements,
                })
            } else {
                None
            },
            unmet: if ready {
                Dependencies::NONE
            } else {
                Dependencies::ACTIVATION.union(Dependencies::RESOURCES)
            },
        }
    }
}

/// Borrow-free readiness view consumed by C4.  The registry's logical
/// Instance ID is never reused; `instance_generation` records that identity
/// epoch separately from the activation generation that may change on wake.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadyFacts {
    pub instance: u64,
    pub instance_generation: u64,
    pub activation_generation: u64,
    pub grant: Option<ResourceGrant>,
    pub unmet: Dependencies,
}

impl ReadyFacts {
    /// Exact C7 coverage check for C8's template and charged slot geometry.
    pub fn covers_requirements(&self, requirements: &Requirements) -> bool {
        self.instance != 0
            && self.instance_generation != 0
            && self.activation_generation != 0
            && self.unmet.is_empty()
            && matches!(
                self.grant,
                Some(grant) if grant.identity != 0
                    && grant.identity == self.activation_generation
                    && grant.plan.requirements == requirements.identity
                    && grant.requirements == *requirements
            )
    }

    /// Expert capacity from the exact ready grant. This is deliberately not
    /// named `free`: C6 alone tracks leases and current availability.
    pub const fn expert_capacity(&self) -> Option<ExpertCapacity> {
        if !self.unmet.is_empty() {
            return None;
        }
        match self.grant {
            Some(grant) => grant.expert_capacity(),
            None => None,
        }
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

    fn requirements(identity: u64, ram: Ask) -> Requirements {
        let mut asks = [EMPTY; RAM_ROLES];
        asks[0] = ram;
        Requirements::new(
            RequirementIdentity::new(identity).unwrap(),
            asks,
            [EMPTY; DEVICE_ROLES],
        )
    }

    #[test]
    fn expert_backings_share_the_resource_grant_and_charge_held_objects_once() {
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
        let object = memory.get(held).unwrap();
        let backings: &'static [ExpertBacking] = Box::leak(Box::new([
            ExpertBacking {
                tier: Tier::Ram,
                bytes: 12 * MIB,
                alignment: 2 * MIB,
                object: Some(held),
                version: object.version,
            },
            // A repeated physical backing names the same extent and is still
            // one budget charge: a pool never describes one Object at two
            // sizes (`ExpertRequirements::check`).
            ExpertBacking {
                tier: Tier::Ram,
                bytes: 12 * MIB,
                alignment: 2 * MIB,
                object: Some(held),
                version: object.version,
            },
            ExpertBacking {
                tier: Tier::Vram,
                bytes: 8 * MIB,
                alignment: 2 * MIB,
                object: None,
                version: 0,
            },
        ]));
        let expert = ModelExpertRequirements {
            generation: 9,
            staging: 4,
            slots: 8,
            backings,
            regions: &[],
        };
        let asks = requirements(9, EMPTY)
            .with_experts_in(expert, &memory)
            .unwrap();
        assert_eq!(asks.experts(), Some(expert));
        let facts = RoomFacts::inspect(&asks, &memory).unwrap();
        assert_eq!(facts.short_tier(), None, "held RAM asks no second room");
        let budget = BudgetTable {
            generation: 7,
            ram_bytes: 16 * MIB,
            vram_bytes: 8 * MIB,
        };
        let plan = resource_plan(&asks, &facts, &budget).unwrap();
        assert_eq!(plan.state(), PlanState::Ready);
        let mut progress = plan.begin_activation(&memory, &budget, 11).unwrap();
        progress.mark_ready().unwrap();
        assert_eq!(
            progress.ready_facts(3, 3).expert_capacity(),
            Some(ExpertCapacity {
                generation: 9,
                pool_slots: 8,
                staging_slots: 4,
            })
        );
        assert_eq!(
            resource_plan(
                &asks,
                &facts,
                &BudgetTable {
                    ram_bytes: 16 * MIB - 1,
                    ..budget
                },
            )
            .unwrap()
            .state(),
            PlanState::DeferredByBudget
        );

        let stale: &'static [ExpertBacking] = Box::leak(Box::new([ExpertBacking {
            version: object.version + 1,
            ..backings[0]
        }]));
        assert_eq!(
            requirements(9, EMPTY).with_experts_in(
                ModelExpertRequirements {
                    backings: stale,
                    ..expert
                },
                &memory,
            ),
            Err(Error::Stale)
        );
    }

    #[test]
    fn adopted_experts_publish_only_after_exact_objects_and_budget_are_checked() {
        use crate::memory::tier::{Sizing, POOL_CHUNKS};
        use crate::model::experts::{PoolGeometry, POOL_BACKINGS};
        let mut memory = memory::ObjectMemory::<8, 8>::new(97);
        memory.add_range(Tier::Ram, Range { address: 2 * MIB, bytes: 8 * MIB }).unwrap();
        let floor = Box::leak(Box::new(PoolGeometry::new(17, 2, &Sizing {
            stride: 4096, layers: 2, experts: 8, minimum_slots: 2,
        }, 0).unwrap()));
        let cold = floor.requirements();
        let declared = ModelExpertRequirements { generation: 31, ..cold };
        let asks = requirements(31, EMPTY).with_experts_in(declared, &memory).unwrap();
        let budget = BudgetTable { generation: 23, ram_bytes: u64::MAX, vram_bytes: 0 };
        let plan = resource_plan(&asks, &RoomFacts::inspect(&asks, &memory).unwrap(), &budget).unwrap();
        let mut progress = plan.begin_activation(&memory, &budget, 31).unwrap();
        assert!(progress.ready_facts(3, 3).grant.is_none());
        let chunk = memory.allocate(Kind::Expert, Tier::Ram, 4 * 4096, 2 * MIB).unwrap();
        let tables = memory.allocate(Kind::Program, Tier::Ram, cold.backings[1].bytes, 4096).unwrap();
        let mut held = [None; POOL_BACKINGS];
        held[0] = Some(memory.get(chunk).unwrap());
        held[POOL_CHUNKS] = Some(memory.get(tables).unwrap());
        let actual = Box::leak(Box::new(super::super::experts::HeldExperts::read(
            cold, RequirementIdentity::new(31).unwrap(), |index| Ok(held[index]),
        ).unwrap()));
        let exact = actual.requirements();
        assert_eq!(progress.realize_experts(exact, &memory, &BudgetTable {
            generation: budget.generation + 1, ..budget
        }), Err(Error::Stale));
        assert_eq!(progress.realize_experts(exact, &memory, &BudgetTable {
            ram_bytes: exact.bytes(Tier::Ram) - 1, ..budget
        }), Err(Error::Capacity));
        assert!(progress.ready_facts(3, 3).grant.is_none());
        progress.realize_experts(exact, &memory, &budget).unwrap();
        assert!(progress.ready_facts(3, 3).grant.is_none(), "realization is not a completion fence");
        progress.mark_ready().unwrap();
        let ready = progress.ready_facts(3, 3);
        assert_eq!(ready.expert_capacity().unwrap().pool_slots, 4);
        assert!(!ready.covers_requirements(&asks), "the unnamed floor is not the adopted grant");
        assert_eq!(ready.grant.unwrap().requirements.experts(), Some(exact));
        assert_eq!(progress.realize_experts(exact, &memory, &budget), Err(Error::State));

        // A wake may retain the same pool and Model floor, but it is a new
        // activation. Its owner epoch must reject the old realized snapshot.
        let next_asks = requirements(32, EMPTY).with_experts_in(
            ModelExpertRequirements { generation: 32, ..cold }, &memory,
        ).unwrap();
        let next_plan = resource_plan(
            &next_asks, &RoomFacts::inspect(&next_asks, &memory).unwrap(), &budget,
        ).unwrap();
        let mut next = next_plan.begin_activation(&memory, &budget, 32).unwrap();
        assert_eq!(next.realize_experts(exact, &memory, &budget), Err(Error::Stale));
        assert!(next.ready_facts(3, 3).grant.is_none());
        let next_actual = Box::leak(Box::new(super::super::experts::HeldExperts::read(
            cold, RequirementIdentity::new(32).unwrap(), |index| Ok(held[index]),
        ).unwrap()));
        next.realize_experts(next_actual.requirements(), &memory, &budget).unwrap();
        next.mark_ready().unwrap();
        assert_eq!(ready.expert_capacity().unwrap().generation, 31);
        assert_eq!(next.ready_facts(3, 3).expert_capacity().unwrap().generation, 32);
        assert!(!ready.covers_requirements(&next_asks));
        assert_eq!(cold.generation, 17);
    }

    #[test]
    fn expert_backings_need_contiguous_room_while_kv_can_take_pieces() {
        let mut memory = memory::ObjectMemory::<6, 8>::new(51);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 2 * MIB,
                    bytes: 32 * MIB,
                },
            )
            .unwrap();
        memory
            .add_range(
                Tier::Vram,
                Range {
                    address: 2 * MIB,
                    bytes: 16 * MIB,
                },
            )
            .unwrap();
        let ram = [
            memory
                .allocate(Kind::Expert, Tier::Ram, 8 * MIB, 2 * MIB)
                .unwrap(),
            memory
                .allocate(Kind::Expert, Tier::Ram, 8 * MIB, 2 * MIB)
                .unwrap(),
            memory
                .allocate(Kind::Expert, Tier::Ram, 8 * MIB, 2 * MIB)
                .unwrap(),
            memory
                .allocate(Kind::Expert, Tier::Ram, 8 * MIB, 2 * MIB)
                .unwrap(),
        ];
        memory.free(ram[0]).unwrap();
        memory.free(ram[2]).unwrap();
        let vram = [
            memory
                .allocate(Kind::Expert, Tier::Vram, 4 * MIB, 2 * MIB)
                .unwrap(),
            memory
                .allocate(Kind::Expert, Tier::Vram, 4 * MIB, 2 * MIB)
                .unwrap(),
        ];
        let backings: &'static [ExpertBacking] = Box::leak(Box::new([
            ExpertBacking {
                tier: Tier::Ram,
                bytes: 12 * MIB,
                alignment: 2 * MIB,
                object: None,
                version: 0,
            },
            ExpertBacking {
                tier: Tier::Vram,
                bytes: 4 * MIB,
                alignment: 2 * MIB,
                object: None,
                version: 0,
            },
        ]));
        let expert = ModelExpertRequirements {
            generation: 31,
            staging: 1,
            slots: 1,
            backings,
            regions: &[],
        };
        let asks = requirements(31, EMPTY)
            .with_experts_in(expert, &memory)
            .unwrap();
        // Two 8 MiB holes cannot hold the pool's single 12 MiB Object.
        assert_eq!(
            RoomFacts::inspect(&asks, &memory).unwrap().short_tier(),
            Some(Tier::Ram)
        );
        let kv_asks = requirements(31, Ask::kv(12 * MIB, 2 * MIB))
            .with_experts_in(
                ModelExpertRequirements {
                    backings: &backings[1..],
                    ..expert
                },
                &memory,
            )
            .unwrap();
        // KV may consume both holes and their Object records. That leaves
        // no record for the requested VRAM Object until an owner retires.
        assert_eq!(
            RoomFacts::inspect(&kv_asks, &memory).unwrap().short_tier(),
            Some(Tier::Vram)
        );
        memory.free(vram[0]).unwrap();
        assert_eq!(
            RoomFacts::inspect(&kv_asks, &memory).unwrap().short_tier(),
            None
        );
        assert_eq!(
            RoomFacts::inspect(&asks, &memory).unwrap().short_tier(),
            Some(Tier::Ram)
        );
        memory.free(ram[1]).unwrap();
        assert_eq!(
            RoomFacts::inspect(&asks, &memory).unwrap().short_tier(),
            None,
            "the joined RAM hole now holds the physical expert backing"
        );
        memory.free(vram[1]).unwrap();
        memory.free(ram[3]).unwrap();
    }

    #[test]
    fn architecture_prepare_geometry_uses_two_charged_coallocations() {
        let region = |bytes, alignment| PreparationRegion { bytes, alignment };
        let relocations = core::alloc::Layout::array::<RelocationSlot>(4).unwrap();
        let relocations = region(relocations.size() as u64, relocations.align() as u64);
        let slot = PreparationSlotLayout {
            rows: region(1024, 16),
            descriptor_source: region(4096, 256),
            descriptors: region(4096, 256),
            push: region(512, 4),
            readback: region(8, 8),
            signal: region(4, 4),
            relocations,
            extra: region(160, 16),
        };
        let declared = PreparationLayout {
            template_descriptors: region(4096, 256),
            template_push: region(512, 4),
            template_relocations: relocations,
            slots: [Some(slot), Some(slot)],
            worker_copy_max: 3,
        };
        let prepare = PrepareRequirements::from_layout(declared).unwrap();
        assert_eq!(prepare.layout(), declared);
        let ram = prepare.backings[0].unwrap();
        let vram = prepare.backings[1].unwrap();
        assert_eq!(ram.tier, Tier::Ram);
        assert_eq!(ram.ask.bytes & 4095, 0);
        assert_eq!(vram.tier, Tier::Vram);
        assert_eq!(vram.ask, Ask::from((8192, 4096)));
        assert!(prepare.backings[2..].iter().all(Option::is_none));
        assert_eq!(prepare.template_descriptors.backing, 0);
        assert_eq!(prepare.template_push.backing, 0);
        assert_eq!(prepare.template_relocations.backing, 0);
        let first = prepare.slots[0].unwrap();
        let second = prepare.slots[1].unwrap();
        assert_eq!(first.descriptors.backing, 1);
        assert_eq!(first.descriptors.offset, 0);
        assert_eq!(second.descriptors.backing, 1);
        assert_eq!(second.descriptors.offset, 4096);
        assert_eq!(first.descriptor_source.backing, 0);
        assert_eq!(second.relocations.backing, 0);
        assert_ne!(first.relocations.offset, second.relocations.offset);

        let mut invalid = declared;
        invalid.slots[1].as_mut().unwrap().extra.bytes -= 1;
        assert_eq!(PrepareRequirements::from_layout(invalid), Err(Error::Capacity));
        let mut invalid = declared;
        invalid.template_push.bytes = 3;
        assert_eq!(PrepareRequirements::from_layout(invalid), Err(Error::Invalid));
        let mut invalid = declared;
        invalid.template_relocations = region(1, 1);
        assert_eq!(PrepareRequirements::from_layout(invalid), Err(Error::Invalid));
    }

    #[test]
    fn aligned_hole_is_a_room_fact_even_when_total_ram_is_enough() {
        let mut memory = memory::ObjectMemory::<16, 16>::new(41);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 2 * MIB,
                    bytes: 32 * MIB,
                },
            )
            .unwrap();
        let a = memory
            .allocate(Kind::Tensor, Tier::Ram, 8 * MIB, 2 * MIB)
            .unwrap();
        let _middle = memory
            .allocate(Kind::Tensor, Tier::Ram, 8 * MIB, 2 * MIB)
            .unwrap();
        let c = memory
            .allocate(Kind::Tensor, Tier::Ram, 8 * MIB, 2 * MIB)
            .unwrap();
        let _tail = memory
            .allocate(Kind::Tensor, Tier::Ram, 8 * MIB, 2 * MIB)
            .unwrap();
        memory.free(a).unwrap();
        memory.free(c).unwrap();
        assert_eq!(memory.stats(Tier::Ram).free_bytes, 16 * MIB);
        assert_eq!(memory.stats(Tier::Ram).largest_free, 8 * MIB);

        let asks = requirements(7, Ask::from((12 * MIB, 2 * MIB)));
        let facts = RoomFacts::inspect(&asks, &memory).unwrap();
        assert_eq!(facts.short_tier(), Some(Tier::Ram));
        assert_eq!(
            resource_plan(
                &asks,
                &facts,
                &BudgetTable {
                    generation: 1,
                    ram_bytes: u64::MAX,
                    vram_bytes: u64::MAX,
                },
            )
                .unwrap()
                .state(),
            PlanState::NeedsRoom(Tier::Ram)
        );

        let smaller = requirements(8, Ask::from((8 * MIB, 2 * MIB)));
        let facts = RoomFacts::inspect(&smaller, &memory).unwrap();
        assert_eq!(
            resource_plan(
                &smaller,
                &facts,
                &BudgetTable {
                    generation: 1,
                    ram_bytes: u64::MAX,
                    vram_bytes: u64::MAX,
                },
            )
                .unwrap()
                .state(),
            PlanState::Ready
        );
    }

    #[test]
    fn policy_and_physical_fit_are_separate_and_stale_facts_are_rejected() {
        let mut memory = memory::ObjectMemory::<8, 8>::new(43);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 2 * MIB,
                    bytes: 16 * MIB,
                },
            )
            .unwrap();
        let asks = requirements(11, Ask::from((8 * MIB, 2 * MIB)));
        let facts = RoomFacts::inspect(&asks, &memory).unwrap();
        assert_eq!(facts.short_tier(), None);
        let budget = BudgetTable {
            generation: 9,
            ram_bytes: 4 * MIB,
            vram_bytes: u64::MAX,
        };
        let plan = resource_plan(&asks, &facts, &budget).unwrap();
        assert_eq!(plan.state(), PlanState::DeferredByBudget);
        assert_eq!(plan.identity().budget_generation, 9);
        assert_eq!(
            resource_plan(
                &asks,
                &facts,
                &BudgetTable {
                    generation: 10,
                    ram_bytes: 0,
                    vram_bytes: u64::MAX,
                },
            )
            .unwrap()
            .state(),
            PlanState::DeferredByBudget
        );
        assert_eq!(
            resource_plan(
                &asks,
                &facts,
                &BudgetTable {
                    generation: 11,
                    ram_bytes: u64::MAX,
                    vram_bytes: u64::MAX,
                },
            )
            .unwrap()
            .state(),
            PlanState::Ready
        );

        let changed = requirements(12, Ask::from((8 * MIB, 2 * MIB)));
        assert_eq!(resource_plan(&changed, &facts, &budget), Err(Error::Stale));
    }

    #[test]
    fn c5_state_requirements_share_the_resource_plan_generation() {
        let asks = requirements(13, Ask::from((8 * MIB, 2 * MIB)));
        let state = StateRequirements {
            generation: 13,
            tokens: 8192,
            page_tokens: 16,
            va_bytes: 16 * MIB,
            backing_bytes: 8 * MIB,
            alignment: 2 * MIB,
            backing: StateBacking::Requested(Tier::Vram),
        };
        let asks = asks.with_state(state).unwrap();
        assert_eq!(asks.state(), Some(state));
        assert_eq!(
            requirements(14, Ask::from((8 * MIB, 2 * MIB))).with_state(state),
            Err(Error::Stale)
        );
    }

    #[test]
    fn held_state_objects_keep_their_actual_tier_budget_without_a_second_room_ask() {
        let mut memory = memory::ObjectMemory::<8, 8>::new(45);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 2 * MIB,
                    bytes: 4 * MIB,
                },
            )
            .unwrap();
        let held_id = memory
            .allocate(Kind::KvBlock, Tier::Ram, 2 * MIB, 2 * MIB)
            .unwrap();
        let held = memory.get(held_id).unwrap();
        let mut extents = [None; crate::memory::state::kv::KV_EXTENTS];
        extents[0] = Some(held);
        let asks = requirements(15, EMPTY)
            .with_state(StateRequirements {
                generation: 15,
                tokens: 8192,
                page_tokens: 16,
                va_bytes: 8 * MIB,
                backing_bytes: 8 * MIB,
                alignment: 2 * MIB,
                backing: StateBacking::Held(extents),
            })
            .unwrap();
        let facts = RoomFacts::inspect(&asks, &memory).unwrap();
        assert_eq!(facts.short_tier(), None);
        assert_eq!(
            resource_plan(
                &asks,
                &facts,
                &BudgetTable {
                    generation: 3,
                    ram_bytes: 2 * MIB,
                    vram_bytes: u64::MAX,
                },
            )
            .unwrap()
            .state(),
            PlanState::Ready
        );
        assert_eq!(
            resource_plan(
                &asks,
                &facts,
                &BudgetTable {
                    generation: 4,
                    ram_bytes: 2 * MIB - 1,
                    vram_bytes: u64::MAX,
                },
            )
            .unwrap()
            .state(),
            PlanState::DeferredByBudget
        );
        memory.free(held_id).unwrap();
    }

    #[test]
    fn ready_facts_require_the_same_granted_plan_and_no_waiting_dependency() {
        let requirement = RequirementIdentity::new(17).unwrap();
        let plan = ResourcePlanIdentity {
            requirements: requirement,
            budget_generation: 3,
        };
        let mut facts = ReadyFacts {
            instance: 4,
            instance_generation: 4,
            activation_generation: 29,
            grant: Some(ResourceGrant {
                identity: 29,
                plan,
                requirements: requirements(17, EMPTY),
            }),
            unmet: Dependencies::NONE,
        };
        let exact = requirements(17, EMPTY);
        assert!(facts.covers_requirements(&exact));
        assert!(!facts.covers_requirements(&requirements(18, EMPTY)));
        facts.unmet = Dependencies::RESOURCES;
        assert!(!facts.covers_requirements(&exact));
    }

    #[test]
    fn activation_rechecks_the_same_geometry_before_the_owner_publishes_a_grant() {
        let mut memory = memory::ObjectMemory::<8, 8>::new(47);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 2 * MIB,
                    bytes: 16 * MIB,
                },
            )
            .unwrap();
        let asks = requirements(21, Ask::from((8 * MIB, 2 * MIB)));
        let table = BudgetTable {
            generation: 5,
            ram_bytes: u64::MAX,
            vram_bytes: u64::MAX,
        };
        let facts = RoomFacts::inspect(&asks, &memory).unwrap();
        let plan = resource_plan(&asks, &facts, &table).unwrap();
        let mut progress = plan.begin_activation(&memory, &table, 33).unwrap();
        assert_eq!(progress.plan, plan.identity());
        assert!(matches!(plan.begin_activation(&memory, &table, 0), Err(Error::Invalid)));
        assert_eq!(progress.stage(), ActivationStage::Reserved);
        assert!(!progress.ready_facts(9, 9).covers_requirements(&asks));
        progress.mark_ready().unwrap();
        assert!(progress.ready_facts(9, 9).covers_requirements(&asks));
        progress.release();
        assert!(!progress.ready_facts(9, 9).covers_requirements(&asks));

        let changed = BudgetTable {
            generation: 6,
            ..table
        };
        assert!(matches!(plan.begin_activation(&memory, &changed, 33), Err(Error::Stale)));
        let held = memory
            .allocate(Kind::Tensor, Tier::Ram, 12 * MIB, 2 * MIB)
            .unwrap();
        assert!(matches!(plan.begin_activation(&memory, &table, 33), Err(Error::Capacity)));
        memory.free(held).unwrap();
    }

    #[test]
    fn prepare_regions_share_charged_backings_and_exact_grants_cover_their_geometry() {
        let region = |backing, offset, bytes, alignment| RegionRequirement {
            backing,
            offset,
            bytes,
            alignment,
        };
        let staging = StagingLayout {
            descriptors: 4096,
            push_words: 128,
            kernels: 4,
        };
        let template_relocations = relocation_region(0, 4608, staging).unwrap();
        let slot_relocations = relocation_region(1, 10240, staging).unwrap();
        let slot = SlotRequirements {
            rows: region(1, 0, 1024, 4),
            descriptor_source: region(1, 1024, 4096, 256),
            descriptors: region(1, 5120, 4096, 256),
            push: region(1, 9216, 512, 4),
            readback: region(1, 9728, 64, 4),
            signal: region(1, 9792, 4, 4),
            relocations: slot_relocations,
            extra: region(1, 9796, 256, 4),
        };
        let mut backings = [None; PREPARE_BACKINGS];
        backings[0] = Some(BackingRequirement {
            tier: Tier::Ram,
            ask: Ask::from((8192, 4096)),
            held: None,
        });
        backings[1] = Some(BackingRequirement {
            tier: Tier::Ram,
            ask: Ask::from((12 * 1024, 4096)),
            held: None,
        });
        let prepare = PrepareRequirements::new(
            4096,
            128,
            region(0, 0, 4096, 1),
            region(0, 4096, 512, 4),
            template_relocations,
            [Some(slot), None],
            0,
            backings,
        )
        .unwrap();
        let relocation_layout =
            core::alloc::Layout::array::<RelocationSlot>(staging.relocation_slots().unwrap())
                .unwrap();
        assert_eq!(template_relocations.bytes, relocation_layout.size() as u64);
        assert_eq!(
            template_relocations.alignment,
            relocation_layout.align() as u64
        );
        assert_ne!(template_relocations, slot_relocations);
        let asks = requirements(25, EMPTY).with_prepare(prepare);
        assert_eq!(asks.bytes(Tier::Ram), Ok(20 * 1024));

        let mut memory = memory::ObjectMemory::<8, 8>::new(49);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 2 * MIB,
                    bytes: 24 * 1024,
                },
            )
            .unwrap();
        let facts = RoomFacts::inspect(&asks, &memory).unwrap();
        let table = BudgetTable {
            generation: 7,
            ram_bytes: 20 * 1024,
            vram_bytes: u64::MAX,
        };
        let plan = resource_plan(&asks, &facts, &table).unwrap();
        let mut progress = plan.begin_activation(&memory, &table, 41).unwrap();
        progress.mark_ready().unwrap();
        let ready = progress.ready_facts(11, 11);
        assert!(ready.covers_requirements(&asks));

        let changed = requirements(25, EMPTY);
        assert!(!ready.covers_requirements(&changed));
        assert_eq!(
            resource_plan(
                &asks,
                &facts,
                &BudgetTable {
                    ram_bytes: 20 * 1024 - 1,
                    ..table
                }
            )
            .unwrap()
            .state(),
            PlanState::DeferredByBudget
        );
    }

    #[test]
    fn held_prepare_backing_skips_room_but_charges_its_complete_object() {
        let mut memory = memory::ObjectMemory::<8, 8>::new(51);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 2 * MIB,
                    bytes: 16 * 1024,
                },
            )
            .unwrap();
        let held_id = memory
            .allocate(Kind::Program, Tier::Ram, 16 * 1024, 4096)
            .unwrap();
        let held = memory.get(held_id).unwrap();
        assert_eq!(memory.stats(Tier::Ram).free_bytes, 0);

        let region = |backing, offset, bytes, alignment| RegionRequirement {
            backing,
            offset,
            bytes,
            alignment,
        };
        let slot = SlotRequirements {
            rows: region(0, 8192, 1024, 4),
            ..SlotRequirements::default()
        };
        let mut backings = [None; PREPARE_BACKINGS];
        backings[0] = Some(BackingRequirement {
            tier: Tier::Ram,
            ask: Ask::from((12 * 1024, 4096)),
            held: Some(held),
        });
        let prepare = PrepareRequirements::new(
            4096,
            128,
            region(0, 0, 4096, 1),
            region(0, 4096, 512, 4),
            RegionRequirement::default(),
            [Some(slot), None],
            0,
            backings,
        )
        .unwrap();
        let asks = requirements(27, EMPTY).with_prepare(prepare);
        assert_eq!(asks.bytes(Tier::Ram), Ok(16 * 1024));
        let facts = RoomFacts::inspect(&asks, &memory).unwrap();
        assert_eq!(facts.short_tier(), None);
        assert_eq!(
            resource_plan(
                &asks,
                &facts,
                &BudgetTable {
                    generation: 8,
                    ram_bytes: 16 * 1024,
                    vram_bytes: u64::MAX,
                },
            )
            .unwrap()
            .state(),
            PlanState::Ready
        );
        assert_eq!(
            resource_plan(
                &asks,
                &facts,
                &BudgetTable {
                    generation: 9,
                    ram_bytes: 16 * 1024 - 1,
                    vram_bytes: u64::MAX,
                },
            )
            .unwrap()
            .state(),
            PlanState::DeferredByBudget
        );

        let mut wrong_tier = backings;
        wrong_tier[0].as_mut().unwrap().tier = Tier::Vram;
        assert_eq!(
            PrepareRequirements::new(
                4096,
                128,
                region(0, 0, 4096, 1),
                region(0, 4096, 512, 4),
                RegionRequirement::default(),
                [Some(slot), None],
                0,
                wrong_tier,
            ),
            Err(Error::Invalid)
        );
        memory.free(held_id).unwrap();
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
        let region = |backing, offset, bytes, alignment| RegionRequirement {
            backing,
            offset,
            bytes,
            alignment,
        };
        let slot = SlotRequirements {
            rows: region(0, 8192, 1024, 4),
            ..SlotRequirements::default()
        };
        let mut backings = [None; PREPARE_BACKINGS];
        backings[0] = Some(BackingRequirement {
            tier: Tier::Ram,
            ask: Ask::from((12 * 1024, 4096)),
            held: None,
        });
        let prepare = PrepareRequirements::new(
            4096,
            128,
            region(0, 0, 4096, 1),
            region(0, 4096, 512, 4),
            RegionRequirement::default(),
            [Some(slot), None],
            0,
            backings,
        )
        .unwrap();
        let requested = requirements(29, EMPTY).with_prepare(prepare);
        let table = BudgetTable {
            generation: 10,
            ram_bytes: 16 * 1024,
            vram_bytes: u64::MAX,
        };
        let facts = RoomFacts::inspect(&requested, &memory).unwrap();
        let mut owner_progress = resource_plan(&requested, &facts, &table)
            .unwrap()
            .begin_activation(&memory, &table, 42)
            .unwrap();
        let tight = BudgetTable {
            generation: 11,
            ram_bytes: 12 * 1024,
            vram_bytes: u64::MAX,
        };
        let mut tight_progress = resource_plan(&requested, &facts, &tight)
            .unwrap()
            .begin_activation(&memory, &tight, 41)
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
        let exact = owner_progress.requirements;
        owner_progress.mark_ready().unwrap();
        let ready = owner_progress.ready_facts(13, 13);
        assert!(ready.covers_requirements(&exact));
        assert!(!ready.covers_requirements(&requested));

        let mut stale = object;
        stale.version += 1;
        let mut stale_objects = [None; PREPARE_BACKINGS];
        stale_objects[0] = Some(stale);
        let held_prepare = prepare.realize(objects).unwrap();
        assert_eq!(held_prepare.realize(stale_objects), Err(Error::Stale));
        memory.free(object_id).unwrap();
    }
}
