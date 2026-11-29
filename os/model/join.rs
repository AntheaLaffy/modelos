// SPDX-License-Identifier: MIT
//! Image-declared Join points and borrowed policy split tables.
//! No strategy selection, allocation, source acquisition or device execution.
use super::graph::{self, Graph, Operand, Places, Resolved, Vocabulary};
use crate::{Error, Result};
use core::cell::{RefCell, UnsafeCell};

pub const OPERATION: &str = "join";
mod plan;
pub use plan::{
    Backing, Counters, ExpertCompletion, ExpertPlan, ExpertRequirements, ReadyDependency, Region,
    RegionRole, SourceLeases, MAX_EXPERTS,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Strategy {
    Resident = 0,
    Probe = 1,
    Scan = 2,
}
impl TryFrom<u32> for Strategy {
    type Error = Error;
    fn try_from(value: u32) -> Result<Self> {
        match value {
            0 => Ok(Self::Resident),
            1 => Ok(Self::Probe),
            2 => Ok(Self::Scan),
            _ => Err(Error::Invalid),
        }
    }
}
/// Per-key destination written by the policy. Source lookup still needs its
/// actual retained cache/tier assignment; a table entry grants no Mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Target {
    Resident = 0,
    Probe = 1,
    Cpu = 2,
}
impl TryFrom<u32> for Target {
    type Error = Error;
    fn try_from(value: u32) -> Result<Self> {
        match value {
            0 => Ok(Self::Resident),
            1 => Ok(Self::Probe),
            2 => Ok(Self::Cpu),
            _ => Err(Error::Invalid),
        }
    }
}

/// The stage's group kind and layer, routed keys, strategy and split-table
/// ports. Addresses describe metadata only; the owner supplies actual views.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Declaration {
    pub group: u32,
    pub layer: u32,
    pub rows: u32,
    pub top_k: u32,
    pub entries: u32,
    pub keys: Resolved,
    pub strategy: Resolved,
    pub table: Resolved,
}
impl Declaration {
    fn from_operands(layer: u32, rows: u32, operands: &[Resolved]) -> Result<Self> {
        let [group, keys, strategy, table, top_k, entries] = operands else {
            return Err(Error::Invalid);
        };
        if group.kind != Operand::CONSTANT
            || [keys, strategy, table]
                .iter()
                .any(|p| p.kind != Operand::LIVE)
            || top_k.kind != Operand::FACT
            || entries.kind != Operand::FACT
        {
            return Err(Error::Invalid);
        }
        let top_k = u32::try_from(top_k.value).map_err(|_| Error::Invalid)?;
        let entries = u32::try_from(entries.value).map_err(|_| Error::Invalid)?;
        let pairs = rows.checked_mul(top_k).ok_or(Error::Capacity)?;
        if rows == 0
            || top_k == 0
            || entries == 0
            || u64::from(pairs) * 4 > keys.bytes
            || strategy.bytes < 4
            || u64::from(entries) * 4 > table.bytes
        {
            return Err(Error::Capacity);
        }
        Ok(Self {
            group: u32::try_from(group.value).map_err(|_| Error::Invalid)?,
            layer,
            rows,
            top_k,
            entries,
            keys: *keys,
            strategy: *strategy,
            table: *table,
        })
    }
}
struct Reader<F>(RefCell<F>);
impl<F: FnMut(Declaration) -> Result<()>> Vocabulary for Reader<F> {
    fn emit(&self, operation: &str, layer: u32, rows: u32, operands: &[Resolved]) -> Result<()> {
        if operation != OPERATION {
            return Err(Error::Invalid);
        }
        (self.0.borrow_mut())(Declaration::from_operands(layer, rows, operands)?)
    }
}
/// Resolve the selected Join segment through the one OS composer. This
/// vocabulary reads declarations, without recording or posting another loop.
pub fn resolve(
    graph: &Graph<'_>,
    places: &dyn Places,
    layers: core::ops::Range<u32>,
    segment: u32,
    rows: u32,
    read: impl FnMut(Declaration) -> Result<()>,
) -> Result<usize> {
    if segment >= 32 {
        return Err(Error::Invalid);
    }
    graph::compose(
        graph,
        &Reader(RefCell::new(read)),
        places,
        layers,
        1 << segment,
        rows,
        0,
    )
}

/// Immutable, owner-published policy output, retained through its readers.
/// Version is the policy table's identity, not an initialization/fence receipt.
#[derive(Clone, Copy)]
pub struct Table<'a> {
    pub strategy: Strategy,
    pub version: u64,
    split: &'a [u32],
}
impl<'a> Table<'a> {
    pub fn from_policy(strategy: Strategy, version: u64, split: &'a [u32]) -> Self {
        Self {
            strategy,
            version,
            split,
        }
    }
    pub fn target(&self, key: u32) -> Result<Target> {
        self.split
            .get(key as usize)
            .copied()
            .ok_or(Error::Invalid)?
            .try_into()
    }
    pub fn entries(&self) -> usize {
        self.split.len()
    }
    /// Materialize the existing Expert row planner's mask by reading the
    /// policy's destinations. Duplicate routed keys have the same assignment.
    pub fn cpu_mask(&self, keys: &[i32], out: &mut [bool]) -> Result<()> {
        if out.len() < self.split.len() {
            return Err(Error::Capacity);
        }
        for &key in keys {
            self.target(u32::try_from(key).map_err(|_| Error::Invalid)?)?;
        }
        out.fill(false);
        for &key in keys {
            out[key as usize] = self.target(key as u32)? == Target::Cpu;
        }
        Ok(())
    }
}

/// Current source facts for a policy's key dictionary, independent of routing.
/// These booleans grant no source lease: a consumer still claims/checks the
/// actual cache or RAM-tier assignment and its Mapping after the real fences.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Eligibility {
    pub resident: bool,
    /// A warm RAM-tier blob has a currently retained GPU alias.
    pub probe: bool,
}

/// All Image-declared layer dictionaries, in the Instance's charged coherent
/// frame. Policies borrow this port between Steps; no model callback or route
/// keys are needed to publish their output. The owner retains its backing.
#[derive(Clone, Copy)]
pub struct Bank<'a> {
    layers: u32,
    entries: u32,
    strategies: &'a [UnsafeCell<u32>],
    targets: &'a [UnsafeCell<u32>],
    version: &'a UnsafeCell<u64>,
}
impl<'a> Bank<'a> {
    /// # Safety
    /// These are initialized coherent CPU aliases of the retained Instance
    /// frame. One owner controls publication; all readers/writers obey the
    /// accepted Step's actual fences, including failure and cancellation.
    pub unsafe fn from_coherent(
        layers: u32,
        entries: u32,
        strategies: &'a [UnsafeCell<u32>],
        targets: &'a [UnsafeCell<u32>],
        version: &'a UnsafeCell<u64>,
    ) -> Result<Self> {
        let cells = (layers as usize)
            .checked_mul(entries as usize)
            .ok_or(Error::Capacity)?;
        if layers == 0
            || entries == 0
            || strategies.len() != layers as usize
            || targets.len() != cells
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            layers,
            entries,
            strategies,
            targets,
            version,
        })
    }
    pub fn layers(&self) -> u32 {
        self.layers
    }
    pub fn entries(&self) -> u32 {
        self.entries
    }
    /// Coherent policy ports, for a loader's own borrowed ABI adapter. They
    /// confer no permission to write concurrently with an accepted reader.
    pub fn strategies(&self) -> &'a [UnsafeCell<u32>] {
        self.strategies
    }
    pub fn targets(&self) -> &'a [UnsafeCell<u32>] {
        self.targets
    }
    pub fn publication(&self) -> &'a UnsafeCell<u64> {
        self.version
    }
    /// # Safety
    /// Only read after publication and while no owner writes this bank.
    pub unsafe fn version(&self) -> u64 {
        self.version.get().read_volatile()
    }
    /// # Safety
    /// Exclusive owner between Steps. Every accepted reader drained, including
    /// cancelled/failed Ops; do not expose a partial publication to any reader.
    pub unsafe fn publish(
        &self,
        version: u64,
        mut write: impl FnMut(u32, &mut [u32]) -> Result<Strategy>,
    ) -> Result<()> {
        if version == 0 {
            return Err(Error::Invalid);
        }
        self.clear();
        for layer in 0..self.layers as usize {
            let targets = core::slice::from_raw_parts_mut(
                self.targets
                    .as_ptr()
                    .add(layer * self.entries as usize)
                    .cast_mut()
                    .cast::<u32>(),
                self.entries as usize,
            );
            let strategy = write(layer as u32, targets)?;
            self.strategies[layer].get().write_volatile(strategy as u32);
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        self.version.get().write_volatile(version);
        Ok(())
    }
    /// Version0 selects the model's compatibility publisher.
    /// # Safety
    /// Exclusive owner between Steps after every bank reader drained.
    pub unsafe fn clear(&self) {
        self.version.get().write_volatile(0);
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    }
    /// # Safety
    /// Publication fenced; retain this bank and exclude writes through every
    /// returned table's accepted CPU/GPU/source reader, including drainage.
    pub unsafe fn layer(&self, layer: u32) -> Result<Option<Table<'a>>> {
        if layer >= self.layers {
            return Err(Error::Invalid);
        }
        let version = self.version();
        if version == 0 {
            return Ok(None);
        }
        let strategy = self.strategies[layer as usize]
            .get()
            .read_volatile()
            .try_into()?;
        let targets = core::slice::from_raw_parts(
            self.targets
                .as_ptr()
                .add(layer as usize * self.entries as usize)
                .cast::<u32>(),
            self.entries as usize,
        );
        Ok(Some(Table::from_policy(strategy, version, targets)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn published_layer_bank_is_data_and_failures_leave_compatibility_selected() {
        let strategies = core::array::from_fn::<_, 3, _>(|_| UnsafeCell::new(0));
        let targets = core::array::from_fn::<_, 12, _>(|_| UnsafeCell::new(0));
        let version = UnsafeCell::new(0);
        let bank = unsafe { Bank::from_coherent(3, 4, &strategies, &targets, &version) }.unwrap();
        assert_eq!((bank.layers(), bank.entries()), (3, 4));
        assert!(unsafe { bank.layer(0) }.unwrap().is_none());
        unsafe {
            bank.publish(91, |layer, out| {
                out.fill(Target::Cpu as u32);
                out[layer as usize] = Target::Resident as u32;
                Ok([Strategy::Probe, Strategy::Resident, Strategy::Scan][layer as usize])
            })
        }
        .unwrap();
        for layer in 0..3 {
            let table = unsafe { bank.layer(layer) }.unwrap().unwrap();
            assert_eq!(table.version, 91);
            for e in 0..4 {
                assert_eq!(
                    table.target(e),
                    Ok(if e == layer {
                        Target::Resident
                    } else {
                        Target::Cpu
                    })
                );
            }
        }
        assert_eq!(
            unsafe {
                bank.publish(92, |layer, _| {
                    if layer == 1 {
                        Err(Error::Engine)
                    } else {
                        Ok(Strategy::Probe)
                    }
                })
            },
            Err(Error::Engine)
        );
        assert_eq!(unsafe { bank.version() }, 0);
        assert!(unsafe { bank.layer(2) }.unwrap().is_none());
    }
    #[test]
    fn split_destinations_are_policy_data_for_all_routed_rows() {
        let entries = [
            Target::Resident as u32,
            Target::Probe as u32,
            Target::Cpu as u32,
        ];
        let mut mask = [false; 3];
        for strategy in [Strategy::Resident, Strategy::Probe, Strategy::Scan] {
            let table = Table::from_policy(strategy, 17, &entries);
            table.cpu_mask(&[2, 0, 1, 2, 0, 1], &mut mask).unwrap();
            assert_eq!((table.strategy, table.version), (strategy, 17));
            assert_eq!(mask, [false, false, true]);
            assert_eq!(table.target(1), Ok(Target::Probe));
            let kept = mask;
            assert_eq!(table.cpu_mask(&[0, -1], &mut mask), Err(Error::Invalid));
            assert_eq!(mask, kept);
        }
    }
}
