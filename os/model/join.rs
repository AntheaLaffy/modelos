// SPDX-License-Identifier: MIT
//! Image-declared Join points and borrowed policy split tables.
//! No strategy selection, allocation, source acquisition or device execution.
use crate::{Error, Result};
use core::cell::UnsafeCell;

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
/// Per-key available source written by the policy. Source lookup still needs its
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

/// Immutable, owner-published policy output, retained through its readers.
#[derive(Clone, Copy)]
pub struct Table<'a> {
    pub strategy: Strategy,
    pub pcie: u32,
    pub room: u32,
    split: &'a [Target],
}
impl<'a> Table<'a> {
    pub fn from_policy(strategy: Strategy, split: &'a [Target], pcie: u32, room: u32) -> Self {
        Self {
            strategy, pcie, room,
            split,
        }
    }
    pub fn target(&self, key: u32) -> Target {
        self.split[key as usize]
    }
    pub fn entries(&self) -> usize {
        self.split.len()
    }
}

/// All Image-declared layer dictionaries, in the Instance's charged coherent
/// frame. Policies borrow this port between Steps; no model callback or route
/// keys are needed to publish their output. The owner retains its backing.
#[derive(Clone, Copy)]
pub struct Bank<'a> {
    layers: u32,
    entries: u32,
    // Layer strategies followed by the shared PCIe fraction and staging quota.
    strategies: &'a [UnsafeCell<u32>],
    targets: &'a [UnsafeCell<u32>],
}
impl<'a> Bank<'a> {
    /// # Safety
    /// Strategies has `layers + 2` cells: per-layer values, fraction, quota.
    /// These coherent CPU aliases of the retained Instance frame hold valid
    /// Strategy/Target values. One owner controls publication; readers/writers
    /// obey the accepted Step's fences, including failure and cancellation.
    pub unsafe fn from_coherent(
        layers: u32,
        entries: u32,
        strategies: &'a [UnsafeCell<u32>],
        targets: &'a [UnsafeCell<u32>],
    ) -> Self {
        Self { layers, entries, strategies, targets }
    }
    pub fn layers(&self) -> u32 {
        self.layers
    }
    pub fn entries(&self) -> u32 {
        self.entries
    }
    /// # Safety
    /// Exclusive owner between Steps; every accepted reader has drained.
    /// The arrays are incoming policy output. Refuse the whole publication
    /// before changing any retained cell.
    pub unsafe fn publish(&self, strategies: &[u32], targets: &[u32], stride: usize, pcie: u32, room: u32) -> Result<()> {
        let layers = self.layers as usize;
        let entries = self.entries as usize;
        if pcie > 256 || strategies.len() != layers || stride < entries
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
        self.strategies[layers].get().write_volatile(pcie);
        self.strategies[layers + 1].get().write_volatile(room);
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        Ok(())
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
                .cast::<Target>(),
            self.entries as usize,
        );
        Table::from_policy(strategy, targets,
            self.strategies[self.layers as usize].get().read_volatile(),
            self.strategies[self.layers as usize + 1].get().read_volatile())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn published_layer_bank_keeps_prior_output_on_invalid_policy_data() {
        let strategies = core::array::from_fn::<_, 5, _>(|_| UnsafeCell::new(0));
        let targets = core::array::from_fn::<_, 12, _>(|_| UnsafeCell::new(0));
        let bank = unsafe { Bank::from_coherent(3, 4, &strategies, &targets) };
        let input = [Strategy::Probe as u32, Strategy::Resident as u32, Strategy::Scan as u32];
        let mut split = [Target::Cpu as u32; 12];
        for layer in 0..3 { split[layer * 4 + layer] = Target::Resident as u32; }
        unsafe { bank.publish(&input, &split, 4, 128, 2) }.unwrap();
        for layer in 0..3 {
            let table = unsafe { bank.layer(layer) };
            assert_eq!((table.strategy as u32, table.pcie, table.room), (input[layer as usize], 128, 2));
            for key in 0..4 {
                assert_eq!(table.target(key) as u32, split[layer as usize * 4 + key as usize]);
            }
        }
        let mut invalid = split;
        invalid[5] = 99;
        assert_eq!(unsafe { bank.publish(&input, &invalid, 4, 128, 2) }, Err(Error::Invalid));
        assert_eq!(unsafe { bank.publish(&[1, 99, 2], &split, 4, 128, 2) }, Err(Error::Invalid));
        assert_eq!(unsafe { bank.publish(&input, &split, 4, 257, 1) }, Err(Error::Invalid));
        for layer in 0..3 {
            let table = unsafe { bank.layer(layer) };
            assert_eq!((table.strategy as u32, table.pcie, table.room), (input[layer as usize], 128, 2));
            for key in 0..4 {
                assert_eq!(table.target(key) as u32, split[layer as usize * 4 + key as usize]);
            }
        }
    }
    #[test]
    fn split_destinations_are_policy_data_for_all_routed_rows() {
        let entries = [
            Target::Resident,
            Target::Probe,
            Target::Cpu,
        ];
        for strategy in [Strategy::Resident, Strategy::Probe, Strategy::Scan] {
            let table = Table::from_policy(strategy, &entries, 256, 4);
            assert_eq!(table.strategy, strategy);
            assert_eq!(table.target(1), Target::Probe);
            assert_eq!(table.target(2), Target::Cpu);
        }
    }
}
