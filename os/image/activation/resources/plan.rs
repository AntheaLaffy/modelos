// SPDX-License-Identifier: MIT
//! Resource-planning values shared by activation admission and the serving
//! planner.  These values grant no Object, mapping, lease or fence by
//! themselves: the existing activation owners remain the only mechanism
//! that can reserve and release them.
use crate::{
    memory::{self, state::layout::StateRequirements, Ask, Stats, Tier},
    Error, Result,
};

pub const RAM_ROLES: usize = 7;
pub const DEVICE_ROLES: usize = 3;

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

/// Exact ordered geometry consumed by the existing Resources stage.  RAM
/// roles are checked first, then device roles, just as construction allocates
/// them.  A zero-byte role remains absent and consumes no Object record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Requirements {
    identity: RequirementIdentity,
    ram: [Ask; RAM_ROLES],
    device: [Ask; DEVICE_ROLES],
    state: Option<StateRequirements>,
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

    fn bytes(&self, tier: Tier) -> Result<u64> {
        let asks = match tier {
            Tier::Ram => &self.ram[..],
            Tier::Vram => &self.device[..],
            Tier::Disk => &[],
        };
        asks.iter().try_fold(0u64, |sum, ask| {
            sum.checked_add(ask.bytes).ok_or(Error::Capacity)
        })
    }

    fn ram_records(&self) -> usize {
        self.ram.iter().filter(|ask| ask.bytes != 0).count()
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
                asks.ram.iter().copied().map(|ask| Ok((Tier::Ram, ask))),
            )
            .map_err(|_| Error::Capacity)?;
        let device_short = if ram_short {
            false
        } else {
            memory
                .needs_room_for_tiered_asks(
                    asks.ram_records(),
                    asks.device.iter().copied().map(|ask| Ok((Tier::Vram, ask))),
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

/// Replaceable policy values.  Zero is the existing uncapped behavior.  The
/// tier totals include preparation buffers and object backing together; the
/// table never changes the physical fitting result in RoomFacts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BudgetTable {
    pub generation: u64,
    pub ram_bytes: u64,
    pub vram_bytes: u64,
}

impl BudgetTable {
    fn allows(&self, asks: &Requirements) -> Result<bool> {
        let ram = asks.bytes(Tier::Ram)?;
        let vram = asks.bytes(Tier::Vram)?;
        Ok((self.ram_bytes == 0 || ram <= self.ram_bytes)
            && (self.vram_bytes == 0 || vram <= self.vram_bytes))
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
        self.unmet.is_empty()
            && matches!(
                self.grant,
                Some(grant) if grant.identity != 0
                    && grant.plan.requirements.get() == requirements.get()
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{state::layout::StateBacking, Kind, Range};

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
        let a = memory.allocate(Kind::Tensor, Tier::Ram, 8 * MIB, 2 * MIB).unwrap();
        let _middle = memory.allocate(Kind::Tensor, Tier::Ram, 8 * MIB, 2 * MIB).unwrap();
        let c = memory.allocate(Kind::Tensor, Tier::Ram, 8 * MIB, 2 * MIB).unwrap();
        let _tail = memory.allocate(Kind::Tensor, Tier::Ram, 8 * MIB, 2 * MIB).unwrap();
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
            ram_bytes: 4 * MIB,
            vram_bytes: 0,
        };
        let plan = resource_plan(&asks, &facts, &budget).unwrap();
        assert_eq!(plan.state(), PlanState::DeferredByBudget);
        assert_eq!(plan.identity().budget_generation, 9);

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
            grant: Some(ResourceGrant { identity: 31, plan }),
            unmet: Dependencies::NONE,
        };
        assert!(facts.covers(requirement));
        assert!(!facts.covers(RequirementIdentity::new(18).unwrap()));
        facts.unmet = Dependencies::MOVE.union(Dependencies::IO);
        assert!(facts.unmet.contains(Dependencies::MOVE));
        assert!(!facts.covers(requirement));
    }
}
