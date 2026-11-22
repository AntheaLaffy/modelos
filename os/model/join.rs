// SPDX-License-Identifier: MIT
//! Image-declared Join points and borrowed policy split tables.
//! No strategy selection, allocation, source acquisition or device execution.
use super::graph::{self, Graph, Operand, Places, Resolved, Vocabulary};
use crate::{Error, Result};
use core::cell::RefCell;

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

#[cfg(test)]
mod tests {
    use super::*;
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
