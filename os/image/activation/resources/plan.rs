// SPDX-License-Identifier: MIT
//! Resource-planning values shared by activation admission and the serving
//! planner.  These values grant no Object, mapping, lease or fence by
//! themselves: the existing activation owners remain the only mechanism
//! that can reserve and release them.
use crate::{
    gpu::program::{RelocationSlot, StagingLayout},
    memory::{
        self,
        state::layout::{StateBacking, StateRequirements},
        Ask, Stats, Tier,
    },
    model::{
        experts::ExpertRequirements as ModelExpertRequirements, PreparationLayout,
        PreparationRegion,
    },
    Error, Result,
};

pub const RAM_ROLES: usize = 7;
pub const DEVICE_ROLES: usize = 3;
pub const PREPARE_SLOTS: usize = 2;
pub const PREPARE_BACKINGS: usize = 16;
pub const SLOT_REGIONS: usize = 8;

/// One physical backing charged once even when several disjoint logical
/// regions share it.  C8 supplies this from its actual shape layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackingRequirement {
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
pub struct RegionRequirement {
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
pub fn relocation_region(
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
pub struct SlotRequirements {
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
pub struct PrepareRequirements {
    pub template_descriptor_bytes: u64,
    pub template_push_words: u64,
    pub template_descriptors: RegionRequirement,
    pub template_push: RegionRequirement,
    /// Retained sites of the sealed template, never reused as recording scratch.
    pub template_relocations: RegionRequirement,
    pub slots: [Option<SlotRequirements>; PREPARE_SLOTS],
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
        }
    }

    /// Coallocate architecture-declared preparation geometry into one RAM
    /// backing and one device backing. Immutable sources, CPU-writable slot
    /// regions and relocation tables stay in RAM; device descriptor targets
    /// alone use VRAM. Every logical region remains separately borrowable.
    pub fn from_layout(layout: PreparationLayout) -> Result<Self> {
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
                readback: pack_region(
                    declared.readback,
                    RAM,
                    &mut ram_bytes,
                    &mut ram_alignment,
                )?,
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
            backings,
        )
    }

    pub fn new(
        template_descriptor_bytes: u64,
        template_push_words: u64,
        template_descriptors: RegionRequirement,
        template_push: RegionRequirement,
        template_relocations: RegionRequirement,
        slots: [Option<SlotRequirements>; PREPARE_SLOTS],
        backings: [Option<BackingRequirement>; PREPARE_BACKINGS],
    ) -> Result<Self> {
        let value = Self {
            template_descriptor_bytes,
            template_push_words,
            template_descriptors,
            template_push,
            template_relocations,
            slots,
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

    /// Compatibility identity for the old activation path.  It has one
    /// immutable demand for the duration of its admission attempt.
    pub(super) const fn legacy() -> Self {
        Self(1)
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
    pub fn with_state(mut self, state: StateRequirements) -> Result<Self> {
        if state.generation != self.identity.get() {
            return Err(Error::Stale);
        }
        self.state = Some(state);
        Ok(self)
    }

    pub const fn identity(&self) -> RequirementIdentity {
        self.identity
    }

    pub const fn ram(&self) -> &[Ask; RAM_ROLES] {
        &self.ram
    }

    pub const fn device(&self) -> &[Ask; DEVICE_ROLES] {
        &self.device
    }

    pub const fn state(&self) -> Option<StateRequirements> {
        self.state
    }

    pub fn with_prepare(mut self, prepare: PrepareRequirements) -> Self {
        self.prepare = Some(prepare);
        self
    }

    pub const fn prepare(&self) -> Option<PrepareRequirements> {
        self.prepare
    }

    /// Attach C6's retained expert geometry after checking its generation and
    /// every held Object against the canonical table. Requested backings stay
    /// allocation-free values; held backings are charged at their actual size.
    pub fn with_experts_in<const O: usize, const R: usize>(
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

    pub const fn experts(&self) -> Option<ModelExpertRequirements<'static>> {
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

    fn ram_records(&self) -> usize {
        self.ram.iter().filter(|ask| ask.bytes != 0).count()
            + self
                .prepare
                .iter()
                .flat_map(|prepare| prepare.backings.iter().flatten())
                .filter(|backing| {
                    backing.tier == Tier::Ram
                        && backing.held.is_none()
                        && backing.ask.bytes != 0
                })
                .count()
            + self
                .expert
                .iter()
                .flat_map(|expert| expert.requirements.backings.iter())
                .filter(|backing| backing.tier == Tier::Ram && backing.object.is_none())
                .count()
    }
}

/// Read-only physical facts for one exact Requirements version.  `inspect`
/// uses ObjectMemory's original ordered first-fit/split simulation, so total
/// free bytes do not hide a missing aligned contiguous hole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoomFacts {
    requirements: RequirementIdentity,
    ram: Stats,
    vram: Stats,
    object_records: usize,
    short: Option<Tier>,
}

impl RoomFacts {
    pub(crate) fn inspect<const O: usize, const R: usize>(
        asks: &Requirements,
        memory: &memory::ObjectMemory<O, R>,
    ) -> Result<Self> {
        let ram_short = memory
            .needs_room_for_tiered_asks(
                0,
                asks.ram
                    .iter()
                    .copied()
                    .map(|ask| Ok((Tier::Ram, ask)))
                    .chain(
                        asks.prepare
                            .iter()
                            .flat_map(|prepare| prepare.backings.iter().flatten())
                            .filter_map(|backing| backing.room_ask())
                            .filter(|(tier, _)| *tier == Tier::Ram)
                            .map(Ok),
                    )
                    .chain(
                        asks.expert
                            .iter()
                            .flat_map(|expert| expert.requirements.backings.iter())
                            .filter(|backing| {
                                backing.tier == Tier::Ram && backing.object.is_none()
                            })
                            .map(|backing| {
                                Ok((
                                    Tier::Ram,
                                    Ask::kv(backing.bytes, backing.alignment),
                                ))
                            }),
                    ),
            )
            .map_err(|_| Error::Capacity)?;
        let device_short = if ram_short {
            false
        } else {
            memory
                .needs_room_for_tiered_asks(
                    asks.ram_records(),
                    asks.device
                        .iter()
                        .copied()
                        .map(|ask| Ok((Tier::Vram, ask)))
                        .chain(
                            asks.prepare
                                .iter()
                                .flat_map(|prepare| prepare.backings.iter().flatten())
                                .filter_map(|backing| backing.room_ask())
                                .filter(|(tier, _)| *tier == Tier::Vram)
                                .map(Ok),
                        )
                        .chain(
                            asks.expert
                                .iter()
                                .flat_map(|expert| expert.requirements.backings.iter())
                                .filter(|backing| {
                                    backing.tier == Tier::Vram && backing.object.is_none()
                                })
                                .map(|backing| {
                                    Ok((
                                        Tier::Vram,
                                        Ask::kv(backing.bytes, backing.alignment),
                                    ))
                                }),
                        ),
                )
                .map_err(|_| Error::Capacity)?
        };
        Ok(Self {
            requirements: asks.identity,
            ram: memory.stats(Tier::Ram),
            vram: memory.stats(Tier::Vram),
            object_records: memory.occupancy().1,
            short: if ram_short {
                Some(Tier::Ram)
            } else if device_short {
                Some(Tier::Vram)
            } else {
                None
            },
        })
    }

    pub const fn short_tier(&self) -> Option<Tier> {
        self.short
    }

    pub const fn ram(&self) -> Stats {
        self.ram
    }

    pub const fn vram(&self) -> Stats {
        self.vram
    }

    pub const fn object_records(&self) -> usize {
        self.object_records
    }
}

/// Replaceable policy values.  `None` preserves the existing uncapped
/// behavior; `Some(0)` is a real policy refusal rather than another spelling
/// of uncapped.  The tier totals include preparation buffers and object
/// backing together; the table never changes the physical fitting result in
/// RoomFacts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BudgetTable {
    pub generation: u64,
    pub ram_bytes: Option<u64>,
    pub vram_bytes: Option<u64>,
}

impl BudgetTable {
    fn allows(&self, asks: &Requirements) -> Result<bool> {
        let ram = asks.bytes(Tier::Ram)?;
        let vram = asks.bytes(Tier::Vram)?;
        Ok(self.ram_bytes.is_none_or(|limit| ram <= limit)
            && self.vram_bytes.is_none_or(|limit| vram <= limit))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourcePlanIdentity {
    pub requirements: RequirementIdentity,
    pub budget_generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanState {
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
    room: RoomFacts,
    state: PlanState,
}

impl ResourcePlan {
    pub const fn identity(&self) -> ResourcePlanIdentity {
        self.identity
    }

    pub const fn requirements(&self) -> &Requirements {
        &self.requirements
    }

    pub const fn room(&self) -> RoomFacts {
        self.room
    }

    pub const fn state(&self) -> PlanState {
        self.state
    }

    /// Seal this plan after rechecking its exact ordered geometry against the
    /// same budget generation. This reserves no Object by itself: the real
    /// Resources owner consumes the seal when it starts one activation.
    pub(crate) fn reserve<const O: usize, const R: usize>(
        &self,
        memory: &memory::ObjectMemory<O, R>,
        table: &BudgetTable,
    ) -> Result<AdmissionReservation> {
        if table.generation != self.identity.budget_generation {
            return Err(Error::Stale);
        }
        let facts = RoomFacts::inspect(&self.requirements, memory)?;
        let current = resource_plan(&self.requirements, &facts, table)?;
        if current.identity != self.identity {
            return Err(Error::Stale);
        }
        match current.state {
            PlanState::Ready => Ok(AdmissionReservation {
                plan: current.identity,
                requirements: current.requirements,
            }),
            PlanState::NeedsRoom(_) | PlanState::DeferredByBudget => Err(Error::Capacity),
        }
    }
}

/// A rechecked, allocation-free admission seal. It owns no Object, Mapping,
/// lease or fence. Only the activation owner consumes it, once, beside the
/// original activation generation.
#[must_use]
pub struct AdmissionReservation {
    plan: ResourcePlanIdentity,
    requirements: Requirements,
}

impl AdmissionReservation {
    pub const fn plan(&self) -> ResourcePlanIdentity {
        self.plan
    }

    pub const fn requirements(&self) -> &Requirements {
        &self.requirements
    }

    /// Bind requested preparation geometry to the actual retained Objects
    /// before this seal becomes activation progress. The plan generation is
    /// unchanged; its exact Requirements now carry every Object/version.
    pub(crate) fn realize_prepare(
        mut self,
        objects: [Option<memory::Object>; PREPARE_BACKINGS],
        table: &BudgetTable,
    ) -> Result<Self> {
        if table.generation != self.plan.budget_generation {
            return Err(Error::Stale);
        }
        let prepare = self.requirements.prepare.ok_or(Error::State)?;
        self.requirements.prepare = Some(prepare.realize(objects)?);
        if !table.allows(&self.requirements)? {
            return Err(Error::Capacity);
        }
        Ok(self)
    }

    pub(crate) fn activate(self, activation_generation: u64) -> Result<ActivationProgress> {
        if activation_generation == 0 {
            return Err(Error::Invalid);
        }
        Ok(ActivationProgress {
            activation_generation,
            plan: self.plan,
            requirements: self.requirements,
            stage: ActivationStage::Reserved,
        })
    }
}

pub fn resource_plan(
    asks: &Requirements,
    facts: &RoomFacts,
    table: &BudgetTable,
) -> Result<ResourcePlan> {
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
        room: *facts,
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
    pub const STATE: Self = Self(1 << 2);
    pub const EXPERTS: Self = Self(1 << 3);
    pub const IO: Self = Self(1 << 4);
    pub const MOVE: Self = Self(1 << 5);

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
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
    /// Exact demand sealed by the real Resources owner. Compatibility grants
    /// from the old binding path leave this absent and support identity checks
    /// only; new C8 preparations require the exact check below.
    pub requirements: Option<Requirements>,
}

impl ResourceGrant {
    /// Static capacity sealed by this activation grant. Current free slots
    /// remain C6 state and are never inferred from this value.
    pub const fn expert_capacity(&self) -> Option<ExpertCapacity> {
        let requirements = match self.requirements {
            Some(requirements) => requirements,
            None => return None,
        };
        match requirements.experts() {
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
pub enum ActivationStage {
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
    pub const fn activation_generation(&self) -> u64 {
        self.activation_generation
    }

    pub const fn plan(&self) -> ResourcePlanIdentity {
        self.plan
    }

    pub const fn stage(&self) -> ActivationStage {
        self.stage
    }

    pub(crate) const fn prepare_requirements(&self) -> Option<PrepareRequirements> {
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
                    requirements: Some(self.requirements),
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
    pub const fn covers(&self, requirements: RequirementIdentity) -> bool {
        self.instance != 0
            && self.instance_generation != 0
            && self.activation_generation != 0
            && self.unmet.is_empty()
            && matches!(
                self.grant,
                Some(grant) if grant.identity != 0
                    && grant.identity == self.activation_generation
                    && grant.plan.requirements.get() == requirements.get()
            )
    }

    /// Exact C7 coverage check for C8's template and charged slot geometry.
    /// Compatibility grants deliberately fail this check until their real
    /// Resources owner is carried through the shared binding interface.
    pub fn covers_requirements(&self, requirements: &Requirements) -> bool {
        self.covers(requirements.identity)
            && matches!(self.grant, Some(grant) if matches!(grant.requirements, Some(held) if held == *requirements))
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
    use alloc::boxed::Box;
    use crate::memory::{Kind, Range, state::layout::StateBacking};
    use crate::model::experts::Backing as ExpertBacking;
    use crate::model::PreparationSlotLayout;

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
            // A repeated physical backing is still one budget charge.
            ExpertBacking {
                tier: Tier::Ram,
                bytes: 8 * MIB,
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
            ram_bytes: Some(16 * MIB),
            vram_bytes: Some(8 * MIB),
        };
        let plan = resource_plan(&asks, &facts, &budget).unwrap();
        assert_eq!(plan.state(), PlanState::Ready);
        let mut progress = plan
            .reserve(&memory, &budget)
            .unwrap()
            .activate(11)
            .unwrap();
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
                    ram_bytes: Some(16 * MIB - 1),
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
    fn architecture_prepare_geometry_uses_two_charged_coallocations() {
        let region = |bytes, alignment| PreparationRegion { bytes, alignment };
        let slot = PreparationSlotLayout {
            rows: region(1024, 16),
            descriptor_source: region(4096, 256),
            descriptors: region(4096, 256),
            push: region(512, 4),
            readback: region(8, 8),
            signal: region(4, 4),
            relocations: region(256, 16),
            extra: region(16, 16),
        };
        let declared = PreparationLayout {
            template_descriptors: region(4096, 256),
            template_push: region(512, 4),
            template_relocations: region(256, 16),
            slots: [Some(slot), Some(slot)],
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
            resource_plan(&asks, &facts, &BudgetTable::default())
                .unwrap()
                .state(),
            PlanState::NeedsRoom(Tier::Ram)
        );

        let smaller = requirements(8, Ask::from((8 * MIB, 2 * MIB)));
        let facts = RoomFacts::inspect(&smaller, &memory).unwrap();
        assert_eq!(
            resource_plan(&smaller, &facts, &BudgetTable::default())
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
            ram_bytes: Some(4 * MIB),
            vram_bytes: None,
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
                    ram_bytes: Some(0),
                    vram_bytes: None,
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
                    ram_bytes: None,
                    vram_bytes: None,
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
                    ram_bytes: Some(2 * MIB),
                    vram_bytes: None,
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
                    ram_bytes: Some(2 * MIB - 1),
                    vram_bytes: None,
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
                requirements: None,
            }),
            unmet: Dependencies::NONE,
        };
        assert!(facts.covers(requirement));
        assert!(!facts.covers(RequirementIdentity::new(18).unwrap()));
        facts.unmet = Dependencies::MOVE.union(Dependencies::IO);
        assert!(facts.unmet.contains(Dependencies::MOVE));
        assert!(!facts.covers(requirement));
    }

    #[test]
    fn reserve_rechecks_the_same_geometry_before_the_owner_publishes_a_grant() {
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
            ..BudgetTable::default()
        };
        let facts = RoomFacts::inspect(&asks, &memory).unwrap();
        let plan = resource_plan(&asks, &facts, &table).unwrap();
        let reservation = plan.reserve(&memory, &table).unwrap();
        assert_eq!(reservation.plan(), plan.identity());
        let mut progress = reservation.activate(33).unwrap();
        assert_eq!(progress.stage(), ActivationStage::Reserved);
        assert!(!progress.ready_facts(9, 9).covers(asks.identity()));
        progress.mark_ready().unwrap();
        assert!(progress.ready_facts(9, 9).covers(asks.identity()));
        progress.release();
        assert!(!progress.ready_facts(9, 9).covers(asks.identity()));

        let changed = BudgetTable {
            generation: 6,
            ..table
        };
        assert!(matches!(plan.reserve(&memory, &changed), Err(Error::Stale)));
        let held = memory
            .allocate(Kind::Tensor, Tier::Ram, 12 * MIB, 2 * MIB)
            .unwrap();
        assert!(matches!(plan.reserve(&memory, &table), Err(Error::Capacity)));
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
            ram_bytes: Some(20 * 1024),
            vram_bytes: None,
        };
        let plan = resource_plan(&asks, &facts, &table).unwrap();
        let mut progress = plan.reserve(&memory, &table).unwrap().activate(41).unwrap();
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
                    ram_bytes: Some(20 * 1024 - 1),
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
                    ram_bytes: Some(16 * 1024),
                    vram_bytes: None,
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
                    ram_bytes: Some(16 * 1024 - 1),
                    vram_bytes: None,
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
            backings,
        )
        .unwrap();
        let requested = requirements(29, EMPTY).with_prepare(prepare);
        let table = BudgetTable {
            generation: 10,
            ram_bytes: Some(16 * 1024),
            vram_bytes: None,
        };
        let facts = RoomFacts::inspect(&requested, &memory).unwrap();
        let reservation = resource_plan(&requested, &facts, &table)
            .unwrap()
            .reserve(&memory, &table)
            .unwrap();
        let progress_reservation = resource_plan(&requested, &facts, &table)
            .unwrap()
            .reserve(&memory, &table)
            .unwrap();
        let tight = BudgetTable {
            generation: 11,
            ram_bytes: Some(12 * 1024),
            vram_bytes: None,
        };
        let tight_reservation = resource_plan(&requested, &facts, &tight)
            .unwrap()
            .reserve(&memory, &tight)
            .unwrap();
        let object_id = memory
            .allocate(Kind::Program, Tier::Ram, 16 * 1024, 4096)
            .unwrap();
        let object = memory.get(object_id).unwrap();
        let mut objects = [None; PREPARE_BACKINGS];
        objects[0] = Some(object);
        assert!(matches!(
            tight_reservation.realize_prepare(objects, &tight),
            Err(Error::Capacity)
        ));
        let realized = reservation.realize_prepare(objects, &table).unwrap();
        let mut owner_progress = progress_reservation.activate(42).unwrap();
        owner_progress.realize_prepare(objects, &table).unwrap();
        assert_eq!(
            realized.requirements().prepare().unwrap().backings[0]
                .unwrap()
                .held,
            Some(object)
        );
        let exact = *realized.requirements();
        let mut progress = realized.activate(43).unwrap();
        progress.mark_ready().unwrap();
        let ready = progress.ready_facts(13, 13);
        assert!(ready.covers_requirements(&exact));
        assert!(!ready.covers_requirements(&requested));
        owner_progress.mark_ready().unwrap();
        assert!(owner_progress
            .ready_facts(13, 13)
            .covers_requirements(&exact));

        let mut stale = object;
        stale.version += 1;
        let mut stale_objects = [None; PREPARE_BACKINGS];
        stale_objects[0] = Some(stale);
        let held_prepare = prepare.realize(objects).unwrap();
        assert_eq!(held_prepare.realize(stale_objects), Err(Error::Stale));
        memory.free(object_id).unwrap();
    }
}
