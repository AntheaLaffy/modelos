// SPDX-License-Identifier: MIT
//! Image-declared Join points and borrowed policy split tables.
//! No strategy selection, allocation, source acquisition or device execution.
use super::graph::{self, Graph, Operand, Places, Resolved};
use crate::{Error, Result};
use core::cell::UnsafeCell;

pub const OPERATION: &str = "join";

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
/// Read the declarations emitted by the selected Join segment.
pub fn resolve(
    graph: &Graph<'_>,
    places: &dyn Places,
    layers: core::ops::Range<u32>,
    segment: u32,
    rows: u32,
    mut read: impl FnMut(Declaration) -> Result<()>,
) -> Result<usize> {
    if segment >= 32 {
        return Err(Error::Invalid);
    }
    graph::compose(
        graph,
        places,
        layers,
        1 << segment,
        rows,
        0,
        core::convert::identity,
        |operation, layer, rows, operands| {
            if operation != OPERATION {
                return Err(Error::Invalid);
            }
            read(Declaration::from_operands(layer, rows, operands)?)
        },
    )
}

/// Immutable, owner-published policy output, retained through its readers.
#[derive(Clone, Copy)]
pub struct Table<'a> {
    pub strategy: Strategy,
    split: &'a [u32],
}
impl<'a> Table<'a> {
    pub fn from_policy(strategy: Strategy, split: &'a [u32]) -> Self {
        Self {
            strategy,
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

/// The actual policy algorithm installed in the charged frame. Routing uses
/// this one writer for both compiled and loaded policy output.
pub type Writer = fn(Strategy, &[i32], &[bool], &[bool], u32, usize, &[u32], &mut [u32]) -> Result<Strategy>;

fn published_table(
    strategy: Strategy, _: &[i32], _: &[bool], _: &[bool], _: u32,
    _: usize, _: &[u32], _: &mut [u32],
) -> Result<Strategy> {
    Ok(strategy)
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
    writer: &'a UnsafeCell<Writer>,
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
        writer: &'a UnsafeCell<Writer>,
    ) -> Self {
        Self { layers, entries, strategies, targets, writer }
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
    /// # Safety
    /// Exclusive owner between Steps; every accepted reader has drained.
    /// The arrays are incoming policy output. Refuse the whole publication
    /// before changing any retained cell, then install its actual writer.
    pub unsafe fn publish(&self, strategies: &[u32], targets: &[u32], stride: usize) -> Result<()> {
        let layers = self.layers as usize;
        let entries = self.entries as usize;
        if strategies.len() != layers || stride < entries
            || targets.len() < (layers - 1) * stride + entries
            || strategies.iter().any(|&s| Strategy::try_from(s).is_err())
            || (0..layers).any(|layer| targets[layer * stride..layer * stride + entries]
                .iter().any(|&t| Target::try_from(t).is_err()))
        {
            return Err(Error::Invalid);
        }
        for layer in 0..layers {
            let out = core::slice::from_raw_parts_mut(
                self.targets.as_ptr().add(layer * entries).cast_mut().cast::<u32>(), entries);
            out.copy_from_slice(&targets[layer * stride..layer * stride + entries]);
            self.strategies[layer].get().write_volatile(strategies[layer]);
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        self.writer.get().write_volatile(published_table as Writer);
        Ok(())
    }
    /// Run the installed policy after the route producer fenced, before readers.
    /// # Safety
    /// The owner holds this initialized bank and the constructed layer/key
    /// dictionary exclusively through publication and retains it through every
    /// accepted table/source reader. GPU keys were validated at route ingress.
    pub unsafe fn route(
        &self, layer: u32, keys: &[i32], resident: &[bool], probe: &[bool],
        pcie: u32, room: usize, priority: &[u32],
    ) -> Result<Table<'a>> {
        let strategy = self.strategies[layer as usize].get().cast::<Strategy>();
        let split = core::slice::from_raw_parts_mut(
            self.targets.as_ptr().add(layer as usize * self.entries as usize)
                .cast_mut().cast::<u32>(), self.entries as usize,
        );
        strategy.write_volatile((self.writer.get().read())(
            strategy.read_volatile(), keys, resident, probe, pcie, room, priority, split,
        )?);
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        Ok(self.layer(layer))
    }
    /// # Safety
    /// Publication fenced; retain this bank and exclude writes through every
    /// returned table's accepted CPU/GPU/source reader, including drainage.
    pub unsafe fn layer(&self, layer: u32) -> Table<'a> {
        let strategy = self.strategies[layer as usize].get()
            .cast::<Strategy>().read_volatile();
        let targets = core::slice::from_raw_parts(
            self.targets
                .as_ptr()
                .add(layer as usize * self.entries as usize)
                .cast::<u32>(),
            self.entries as usize,
        );
        Table::from_policy(strategy, targets)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn published_layer_bank_keeps_prior_output_on_invalid_policy_data() {
        let strategies = core::array::from_fn::<_, 3, _>(|_| UnsafeCell::new(0));
        let targets = core::array::from_fn::<_, 12, _>(|_| UnsafeCell::new(0));
        let writer = UnsafeCell::new(crate::engine::policy::join_split as Writer);
        let bank = unsafe { Bank::from_coherent(3, 4, &strategies, &targets, &writer) };
        let input = [Strategy::Probe as u32, Strategy::Resident as u32, Strategy::Scan as u32];
        let mut split = [Target::Cpu as u32; 12];
        for layer in 0..3 { split[layer * 4 + layer] = Target::Resident as u32; }
        unsafe { bank.publish(&input, &split, 4) }.unwrap();
        for layer in 0..3 {
            let table = unsafe { bank.layer(layer) };
            assert_eq!(table.strategy as u32, input[layer as usize]);
            for key in 0..4 {
                assert_eq!(table.target(key).unwrap() as u32, split[layer as usize * 4 + key as usize]);
            }
        }
        let mut invalid = split;
        invalid[5] = 99;
        assert_eq!(unsafe { bank.publish(&input, &invalid, 4) }, Err(Error::Invalid));
        assert_eq!(unsafe { bank.publish(&[1, 99, 2], &split, 4) }, Err(Error::Invalid));
        for layer in 0..3 {
            let table = unsafe { bank.layer(layer) };
            assert_eq!(table.strategy as u32, input[layer as usize]);
            for key in 0..4 {
                assert_eq!(table.target(key).unwrap() as u32, split[layer as usize * 4 + key as usize]);
            }
        }
        let mut output = [Target::Cpu as u32; 4];
        let result = unsafe { (*writer.get())(Strategy::Scan, &[0], &[], &[], 0, 0, &[], &mut output) };
        assert_eq!(result, Ok(Strategy::Scan));
        assert_eq!(output, [Target::Cpu as u32; 4]);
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
            let table = Table::from_policy(strategy, &entries);
            table.cpu_mask(&[2, 0, 1, 2, 0, 1], &mut mask).unwrap();
            assert_eq!(table.strategy, strategy);
            assert_eq!(mask, [false, false, true]);
            assert_eq!(table.target(1), Ok(Target::Probe));
            let kept = mask;
            assert_eq!(table.cpu_mask(&[0, -1], &mut mask), Err(Error::Invalid));
            assert_eq!(mask, kept);
        }
    }
}
