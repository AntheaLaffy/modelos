// SPDX-License-Identifier: MIT
//! Expert placement, source leases and the requirement C7 charges.
//!
//! An Expert's bytes come from one of three sources: a resident VRAM slot, a
//! RAM pool slot the GPU can map (Probe), or a CPU worker that reads it and
//! computes (Strata F1/F4). Whichever it is, it is a memory object with a
//! lease, a producer signal and a consumer release. These are the values
//! those three carry across the recorded Program.
//!
//! The split is `join::Table` (a policy output), the plan is what
//! `join::resolve` hands its reader, and the pool is `memory::tier::RamTier`.
use super::{Table, Target};
use crate::memory::tier::MAX_POOL;
use crate::memory::ObjectId;
use crate::resources::{Producer, Release, Rows, Tier};
use crate::{Error, Result};

/// The most distinct Experts one layer's routing can name: the pool's own
/// slot bound, since a Probe target without a slot has no source.
pub const MAX_EXPERTS: usize = MAX_POOL;

/// One layer's placement decision, as the recorder consumes it: which keys go
/// where, the table that says so, and the two shares Strata sets per window.
///
/// `order` and `bounds` are the routed membership the original grouped ABI
/// reads (`counts`/`order`/`bounds`); a device that produced them itself
/// (`from_device`) publishes the same arrays, so this type does not care who
/// filled them.
#[derive(Clone, Copy)]
pub struct ExpertPlan<'a> {
    pub layer: u32,
    pub rows: u32,
    pub top_k: u32,
    /// Distinct Experts this layer's rows route to, in `order`/`bounds`.
    pub routed: u32,
    pub targets: &'a Table<'a>,
    pub order: &'a [u32],
    /// `routed + 1` bounds: `bounds[i]..bounds[i+1]` is Expert `order[i]`'s
    /// row interval.
    pub bounds: &'a [u32],
    /// Strata's PCIe share of the misses, out of 256 (`pcie_num`).
    pub share: u32,
    /// Staging slots the share may occupy (`staging_cap`).
    pub staging: u32,
    /// Strata's route tail rank; 0 disables the skip.
    pub tail: u32,
}

impl ExpertPlan<'_> {
    /// The plan's own geometry check. It never consults a device or a Mapping.
    pub fn check(&self) -> Result<()> {
        let routed = self.routed as usize;
        if self.top_k == 0
            || self.rows == 0
            || routed > MAX_EXPERTS
            || self.order.len() < routed
            || self.bounds.len() < routed + 1
            || self.targets.entries() < routed
        {
            return Err(Error::Capacity);
        }
        if self.share > 256 || self.staging > 64 {
            return Err(Error::Invalid);
        }
        // Bounds are the row interval of each routed Expert: monotone, within
        // the layer's pairs, and starting at 0.
        let pairs = u64::from(self.rows) * u64::from(self.top_k);
        if self.bounds[0] != 0 || u64::from(self.bounds[routed]) > pairs {
            return Err(Error::Invalid);
        }
        for i in 0..routed {
            if self.bounds[i + 1] < self.bounds[i] || self.order[i] as usize >= MAX_EXPERTS {
                return Err(Error::Invalid);
            }
        }
        Ok(())
    }
    /// How many of the routed Experts the plan sends each way.
    pub fn counts(&self) -> Result<Counters> {
        let mut counters = Counters::default();
        for &expert in &self.order[..self.routed as usize] {
            match self.targets.target(expert)? {
                Target::Resident => counters.resident += 1,
                Target::Probe => counters.probe += 1,
                Target::Cpu => counters.cpu += 1,
            }
        }
        Ok(counters)
    }
}

/// One `prepare_sources` call's borrowed pool and staging slots. `release`
/// returns exactly what it borrowed: a cancelled or failed Step hands the
/// same slots back, and a landed fetch hands them back only once its reader
/// fenced.
#[derive(Clone, Copy, Debug, Default)]
pub struct SourceLeases<'a> {
    /// Pool slots this plan holds, by routed Expert's position in `order`.
    pub pool: &'a [u32],
    /// Staging slots the plan may use for its PCIe share.
    pub staging: u32,
    /// The fill epoch these leases were assigned under; a superseded epoch's
    /// leases are not reusable.
    pub epoch: u32,
}

impl SourceLeases<'_> {
    /// The slots a failed or cancelled `prepare_sources` must give back.
    pub fn held(&self) -> &[u32] {
        self.pool
    }
}

/// What a worker publishes so the GPU consumer in the same Program can
/// acquire it: exactly the dependency fields of `Op::Cpu`, plus the rows it
/// covered. Recording this is C2's job; interpreting it is C3's.
#[derive(Clone, Copy, Debug)]
pub struct ReadyDependency {
    pub producer: Producer,
    pub release: Release,
    pub rows: Rows,
}

impl ReadyDependency {
    /// A dependency with no producer (the fill starts at Step open) that
    /// publishes `release` when done: the shape a pre-Stage source has.
    pub const fn publishing(release: Release, rows: Rows) -> Self {
        Self {
            producer: Producer::NONE,
            release,
            rows,
        }
    }
    pub fn is_none(&self) -> bool {
        self.producer.is_none() && self.release.is_none()
    }
}

/// A completed source or group, as `observe` reads it: whether the fetch
/// landed, how many rows it contributed and what it cost. Counters are
/// recorded data, never a gate.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExpertCompletion {
    pub layer: u32,
    pub fetched: u32,
    pub landed: u32,
    pub skipped_tail: u32,
    pub rows: u32,
    pub elapsed_ns: u64,
}

/// Per-Expert-way counts and the run's running totals (Strata F2/F4/F5 keep
/// `swapped`, `gpu_share` and `tail_skipped` separately; these are the same
/// three sums plus the split they were chosen from).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    pub resident: u32,
    pub probe: u32,
    pub cpu: u32,
    pub swapped: u32,
    pub gpu_share: u32,
    pub tail_skipped: u32,
}

impl Counters {
    pub fn add(&mut self, done: &ExpertCompletion) {
        self.swapped += done.landed;
        self.gpu_share += done.fetched;
        self.tail_skipped += done.skipped_tail;
    }
}
/// One physical backing and the logical regions that share it. A backing is
/// charged once; regions on it differ by offset, so a pool that maps one
/// extent twice does not pay for it twice (`docs/design.md`: "Logical regions
/// that share a backing identify their respective ranges").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Backing {
    pub tier: Tier,
    /// Bytes this backing holds once.
    pub bytes: u64,
    pub alignment: u64,
    /// The already charged Object, when the activation holds one; `None`
    /// for a requirement still to be reserved.
    pub object: Option<ObjectId>,
    /// The Object placement version the requirement was measured against.
    pub version: u64,
}

/// A logical expert region: one Image-declared area placed on a backing.
/// `offset` is into the backing, so several regions may name the same one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub role: RegionRole,
    pub backing: u32,
    pub offset: u64,
    pub bytes: u64,
}

/// What a region is in the expert path. `Pool` is a source pool slot,
/// `Staging` a landed fetch waiting for a reader, `Table` the fixed Join
/// table C2 records, `Routed` the routed membership a Step writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum RegionRole {
    Pool = 0,
    Staging = 1,
    Table = 2,
    Routed = 3,
}

/// The requirement C6 publishes to C7 before activation: a generation, the
/// admitted shape's staging slot count, and allocation asks by tier. It is a
/// value, not a reservation; C7 answers with the same generation's granted
/// capacity and C6 keeps assignment, victims, I/O and release.
///
/// `backings` is small and fixed (the pool's RAM and VRAM extents plus the
/// tables), so a slice keeps it copyable without an allocator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertRequirements<'a> {
    /// Requirement generation; a grant is usable only at this generation.
    pub generation: u64,
    /// Staging slots the admitted shape may use (`staging_cap`).
    pub staging: u32,
    /// Pool slots the admitted shape may hold.
    pub slots: u32,
    /// Per-tier physical backings, each with any already charged Object.
    pub backings: &'a [Backing],
    /// Logical regions and the backing offsets they occupy.
    pub regions: &'a [Region],
}

impl Default for ExpertRequirements<'static> {
    /// No expert demand and no backing, at generation 0: the value an Image
    /// without an expert pool publishes.
    fn default() -> Self {
        Self {
            generation: 0,
            staging: 0,
            slots: 0,
            backings: &[],
            regions: &[],
        }
    }
}
impl<'a> ExpertRequirements<'a> {
    /// Bytes requested per tier, counting each shared backing once.
    pub fn bytes(&self, tier: Tier) -> u64 {
        self.backings
            .iter()
            .filter(|b| b.tier == tier)
            .map(|b| b.bytes)
            .sum()
    }
    /// The geometry check C6 makes before publishing: every region names a
    /// backing whose extent covers it, and no backing is empty.
    pub fn check(&self) -> Result<u64> {
        let mut total = 0u64;
        for backing in self.backings {
            if backing.bytes == 0 || !backing.alignment.is_power_of_two() {
                return Err(Error::Invalid);
            }
            total = total.checked_add(backing.bytes).ok_or(Error::Capacity)?;
        }
        for region in self.regions {
            let Some(backing) = self.backings.get(region.backing as usize) else {
                return Err(Error::Invalid);
            };
            let end = region
                .offset
                .checked_add(region.bytes)
                .ok_or(Error::Capacity)?;
            if region.bytes == 0 || end > backing.bytes {
                return Err(Error::Capacity);
            }
        }
        Ok(total)
    }
}
