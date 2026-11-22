// SPDX-License-Identifier: MIT
//! The captured window's declared Join at its actual coherent ports. Policy
//! destinations do not prove source initialization or grant source ownership.
use core::sync::atomic::{fence, Ordering};
use modelos_core::{
    memory::state::transfer::MappedRange,
    model::join::{Declaration, Strategy, Table, Target},
    Error, Result,
};
#[derive(Clone, Copy)]
pub struct WindowJoin {
    declaration: Declaration,
    layers: u32,
    keys: *const i32,
    strategy: *mut u32,
    targets: *mut u32,
    version: u64,
    layer: u32,
    policy_version: *const u64,
}
impl WindowJoin {
    /// # Safety
    /// CPU pointers are the exact coherent aliases of these MMU-fenced ranges.
    /// `policy_version` is the retained frame's initialized coherent version word.
    /// The activation excludes policy/row writers while the Walk reads/writes
    /// them, and retains the backing and mappings through accepted Op drainage.
    pub unsafe fn after_mapping(
        declaration: Declaration,
        layers: u32,
        ranges: [MappedRange<'_>; 3],
        keys: *const i32,
        strategy: *mut u32,
        targets: *mut u32,
        policy_version: *const u64,
    ) -> Result<Self> {
        if ranges[1].bytes() < u64::from(layers) * 4
            || ranges[2].bytes() < u64::from(layers) * u64::from(declaration.entries) * 4
        {
            return Err(Error::Invalid);
        }
        for (d, range) in [declaration.keys, declaration.strategy, declaration.table]
            .into_iter()
            .zip(ranges)
        {
            if d.value != range.address() || d.bytes > range.bytes() {
                return Err(Error::Invalid);
            }
        }
        if policy_version.is_null()
            || policy_version as usize % 8 != 0
            || layers == 0
            || [keys as usize, strategy as usize, targets as usize]
                .iter()
                .any(|&p| p == 0 || p % 4 != 0)
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            declaration,
            layers,
            keys,
            strategy,
            targets,
            version: 0,
            layer: 0,
            policy_version,
        })
    }
    pub fn declaration(&self) -> Declaration {
        self.declaration
    }
    pub(super) fn keys(&self) -> *const i32 {
        self.keys
    }
    /// Compatibility publication of the current placement's resident entries.
    /// This is the old writer; group/source mechanisms below read the table.
    pub(super) unsafe fn publish_residency(
        &mut self,
        version: u64,
        layer: u32,
        rows: u32,
        mut resident: impl FnMut(u32) -> bool,
    ) -> Result<()> {
        self.publish(version, layer, rows, |_, split| {
            for (e, target) in split.iter_mut().enumerate() {
                *target = if resident(e as u32) {
                    Target::Resident
                } else {
                    Target::Cpu
                } as u32;
            }
            Ok(Strategy::Probe)
        })
    }
    /// Select the already-published bank; otherwise publish compatibility data
    /// into the captured Join's actual strategy/target CPU aliases.
    /// # Safety
    /// The captured route producer fenced. One owner excludes policy/row
    /// writers through publication and the ensuing Walk, whose accepted
    /// readers retain these mappings and derived source tables until drainage.
    pub unsafe fn publish(
        &mut self,
        version: u64,
        layer: u32,
        rows: u32,
        write: impl FnOnce(&[i32], &mut [u32]) -> Result<Strategy>,
    ) -> Result<()> {
        if layer >= self.layers || rows == 0 || rows > self.declaration.rows {
            return Err(Error::Invalid);
        }
        self.layer = layer;
        let prepared = self.policy_version.read_volatile();
        if prepared != 0 {
            self.version = prepared;
            return Ok(());
        }
        let keys =
            core::slice::from_raw_parts(self.keys, rows as usize * self.declaration.top_k as usize);
        let split = core::slice::from_raw_parts_mut(
            self.targets
                .add(layer as usize * self.declaration.entries as usize),
            self.declaration.entries as usize,
        );
        let strategy = write(keys, split)?;
        self.strategy
            .add(layer as usize)
            .write_volatile(strategy as u32);
        fence(Ordering::SeqCst);
        self.version = version;
        Ok(())
    }
    pub(super) unsafe fn prepared(&self) -> bool {
        self.policy_version.read_volatile() != 0
    }
    pub fn version(&self) -> u64 {
        self.version
    }
    pub(super) unsafe fn set_probe(&self, expert: u32) -> Result<()> {
        if expert >= self.declaration.entries {
            return Err(Error::Invalid);
        }
        self.targets
            .add(self.layer as usize * self.declaration.entries as usize + expert as usize)
            .write_volatile(Target::Probe as u32);
        fence(Ordering::SeqCst);
        Ok(())
    }
    /// Fresh immutable view only for this read; no slice crosses publication.
    pub unsafe fn target(&self, expert: u32) -> Result<Target> {
        let strategy: Strategy = self
            .strategy
            .add(self.layer as usize)
            .read_volatile()
            .try_into()?;
        if strategy != Strategy::Probe {
            return Err(Error::Invalid);
        }
        let split = core::slice::from_raw_parts(
            self.targets
                .add(self.layer as usize * self.declaration.entries as usize),
            self.declaration.entries as usize,
        );
        Table::from_policy(strategy, self.version, split).target(expert)
    }
}

/// Original captured group ports, borrowed through the Walk's route fence.
pub(super) struct ResidentRows<'a> {
    pub ids: &'a [i32],
    pub top_k: u32,
    pub width: usize,
    pub residency: &'a [i32],
    pub offsets: &'a [u64],
    pub cache_base: u64,
    pub pointers: &'a mut [u64],
    pub starts: &'a mut [i32],
    pub destinations: &'a mut [i32],
    pub tokens: &'a mut [i32],
    pub missing_output: &'a mut [f32],
}
/// Materialize the original groups by reading published destinations. The
/// current cache assignment remains the source proof; a target alone is not.
pub(super) unsafe fn resident_rows(
    join: &WindowJoin,
    p: ResidentRows<'_>,
    misses: &mut [u32],
) -> Result<(usize, usize, usize)> {
    let (mut groups, mut entries, mut missed) = (0, 0, 0);
    for (first, &expert) in p.ids.iter().enumerate() {
        if expert < 0 || expert as usize >= p.residency.len() {
            return Err(Error::Invalid);
        }
        if p.ids[..first].contains(&expert) {
            continue;
        }
        if join.target(expert as u32)? != Target::Resident {
            *misses.get_mut(missed).ok_or(Error::Capacity)? = expert as u32;
            missed += 1;
            continue;
        }
        let slot = p.residency[expert as usize];
        let offset = usize::try_from(slot)
            .ok()
            .and_then(|s| p.offsets.get(s))
            .ok_or(Error::State)?;
        p.pointers[groups] = p.cache_base + offset;
        p.starts[groups] = entries as i32;
        for i in first..p.ids.len() {
            if p.ids[i] == expert {
                p.destinations[entries] = i as i32;
                p.tokens[entries] = (i / p.top_k as usize) as i32;
                p.missing_output[i * p.width..(i + 1) * p.width].fill(0.0);
                entries += 1;
            }
        }
        groups += 1;
    }
    Ok((groups, entries, missed))
}
#[cfg(test)]
mod tests {
    use super::*;
    use modelos_core::model::graph::{Operand, Resolved};
    #[test]
    fn captured_groups_consume_targets_and_keep_original_pair_order() {
        let keys = [2, 0, 2, 1, 0, 3];
        let mut strategy = [Strategy::Probe as u32; 2];
        let mut split = [Target::Cpu as u32; 8];
        let policy_version = 0u64;
        let port = |value, bytes| Resolved {
            kind: Operand::LIVE,
            value,
            bytes,
        };
        let mut join = WindowJoin {
            declaration: Declaration {
                group: 0,
                layer: 0,
                rows: 3,
                top_k: 2,
                entries: 4,
                keys: port(0x1000, 24),
                strategy: port(0x2000, 4),
                table: port(0x3000, 16),
            },
            layers: 2,
            keys: keys.as_ptr(),
            strategy: strategy.as_mut_ptr(),
            targets: split.as_mut_ptr(),
            version: 0,
            layer: 0,
            policy_version: &policy_version,
        };
        let mut pointers = [0; 6];
        let mut starts = [0; 7];
        let mut dst = [0; 6];
        let mut tokens = [0; 6];
        let mut output = [17.; 12];
        let mut misses = [0; 4];
        // Expert0 is deliberately sent to CPU despite an owned cache slot.
        // Expert1 has a probe destination; only2 is a resident GPU group.
        unsafe {
            join.publish(91, 1, 3, |ids, out| {
                assert_eq!(ids, keys);
                out.copy_from_slice(&[2, 1, 0, 2]);
                Ok(Strategy::Probe)
            })
        }
        .unwrap();
        let result = unsafe {
            resident_rows(
                &join,
                ResidentRows {
                    ids: &keys,
                    top_k: 2,
                    width: 2,
                    residency: &[1, -1, 0, -1],
                    offsets: &[128, 4096],
                    cache_base: 0x100000,
                    pointers: &mut pointers,
                    starts: &mut starts,
                    destinations: &mut dst,
                    tokens: &mut tokens,
                    missing_output: &mut output,
                },
                &mut misses,
            )
        }
        .unwrap();
        assert_eq!(result, (1, 2, 3));
        assert_eq!(pointers[0], 0x100080);
        assert_eq!(&dst[..2], &[0, 2]);
        assert_eq!(&tokens[..2], &[0, 1]);
        assert_eq!(&misses[..3], &[0, 1, 3]);
        assert_eq!(
            output,
            [0., 0., 17., 17., 0., 0., 17., 17., 17., 17., 17., 17.]
        );
        unsafe { join.publish_residency(92, 1, 3, |e| [0, 2].contains(&e)) }.unwrap();
        assert_eq!(unsafe { join.target(0) }, Ok(Target::Resident));
        assert_eq!(unsafe { join.target(1) }, Ok(Target::Cpu));
        unsafe { join.set_probe(1) }.unwrap();
        assert_eq!(unsafe { join.target(1) }, Ok(Target::Probe));
    }
}

mod probe;
pub(super) use probe::{probe_rows, ProbeRows};
