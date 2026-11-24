// SPDX-License-Identifier: MIT
//! Channel INST descriptors from actual posted NV_CHANNEL_ALLOC_PARAMS and
//! matching live RM acknowledgements. This posts no additional control.
use super::Contexts;
use crate::gpu::{fault::Binding, gsp::Frame, page_tables::Hardware, runlist::Runlists};
use crate::memory::{Error, Location, Result, Tier};
fn word(p: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(p[at..at + 4].try_into().unwrap())
}
fn wide(p: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(p[at..at + 8].try_into().unwrap())
}
/// The existing channel allocation ABI: alloc/alloc_channel.h, eight
/// subdevices, instanceMem at 152 and flags at 20. ADDR_FBMEM is 2 in
/// g_mem_desc_nvoc.h; it is not the hardware aperture encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Allocation {
    client: u32,
    channel: u32,
    flags: u32,
    instance: u64,
    bytes: u64,
    address_space: u32,
}
impl Allocation {
    pub fn channel(self) -> u32 {
        self.channel
    }
    pub fn client(self) -> u32 {
        self.client
    }
    pub fn flags(self) -> u32 {
        self.flags
    }
    pub fn instance_bytes(self) -> u64 {
        self.bytes
    }
    /// No SYS aperture/coherence is guessed from a CPU cache attribute.
    pub fn framebuffer_instance(self) -> Option<Location> {
        (self.address_space == 2).then_some(Location {
            tier: Tier::Vram,
            address: self.instance,
        })
    }
    /// Original accepted flags, not a model ordinal or a channel role guess.
    pub fn privileged_methods(self) -> bool {
        self.flags & (1 << 5) != 0 && self.flags & (1 << 22) == 0
    }
    fn pdb(self, hw: &mut impl Hardware) -> Result<Option<u64>> {
        let Some(instance) = self.framebuffer_instance() else {
            return Ok(None);
        };
        hw.read(Location {
            address: instance.address + 0x200,
            ..instance
        })
        .map(Some)
    }
    fn matches_root(pdb: u64, root: Location) -> bool {
        let aperture_matches = match root.tier {
            Tier::Vram => pdb & 3 == 0,
            Tier::Ram => matches!(pdb & 3, 2 | 3),
            _ => false,
        };
        pdb & 0x000f_ffff_ffff_f000 == root.address && aperture_matches
    }
    /// Actual original INST/PDB address and aperture. A transfer needs the
    /// same private root, but does not require replayable-fault flags. This
    /// observes existing hardware; it neither maps nor attaches a context.
    pub fn shares_root(self, hw: &mut impl Hardware, root: Location) -> Result<bool> {
        Ok(self
            .pdb(hw)?
            .is_some_and(|pdb| Self::matches_root(pdb, root)))
    }
    /// Observe the acknowledged INST's actual primary PDB over the retained
    /// MMU port. Identity does not imply replay/root ownership: return a rooted
    /// Binding only when the observed address, aperture and replay flags agree.
    /// A refusal is optional observation failure, not a new bootstrap gate.
    pub fn binding(self, hw: &mut impl Hardware, root: Location) -> Result<Option<Binding>> {
        let Some(pdb) = self.pdb(hw)? else {
            return Ok(None);
        };
        if !Self::matches_root(pdb, root) || pdb & 0x30 != 0x30 {
            return Ok(None);
        }
        let binding = Binding {
            version: 1,
            channel: self.channel as u64,
            instance: self.instance,
            bytes: self.bytes,
            aperture: 0,
            roots: 1,
            owned: 1,
            reserved: 0,
        };
        binding.validate().map_err(|_| Error::Invalid)?;
        Ok(Some(binding))
    }
}
#[derive(Clone, Copy)]
struct Pending {
    index: usize,
    sequence: u32,
    allocation: Allocation,
}
#[derive(Default)]
pub(super) struct Trace {
    pending: Option<Pending>,
    channels: [Option<Allocation>; Runlists::MAX],
}
impl Trace {
    /// Actual accepted request only. Typed declared parameters may extend
    /// past RM's logical 64-byte header into the submitted original pages.
    pub(super) fn request(&mut self, frame: Frame<'_>, contexts: &Contexts<'_>) {
        let p = &frame.bytes()[24..];
        if frame.payload().len() < 64 || word(p, 12) != 0x67 || word(p, 44) != 0xc96f {
            return;
        }
        let client = word(p, 32);
        let channel = word(p, 40);
        let Some(index) = (0..contexts.len().min(Runlists::MAX)).find(|&index| {
            contexts.get(index).is_ok_and(|context| {
                context.channel() == channel && context.words[1] == client as u64
            })
        }) else {
            return;
        };
        self.channels[index] = None;
        self.pending = None;
        let declared = word(p, 52) as usize;
        if declared < 176 || declared > p.len() - 64 {
            return;
        }
        let params = &p[64..64 + declared];
        let instance = wide(params, 152);
        let bytes = wide(params, 160);
        if instance == 0
            || instance & 4095 != 0
            || bytes < 0x208
            || instance.checked_add(bytes).is_none_or(|end| end > 1 << 52)
        {
            return;
        }
        self.pending = Some(Pending {
            index,
            sequence: word(p, 24),
            allocation: Allocation {
                client,
                channel,
                flags: word(params, 20),
                instance,
                bytes,
                address_space: word(params, 168),
            },
        });
    }
    /// Same serialized ring and sequence as the accepted request. This records
    /// facts only; the existing Executor controls reply errors and progress.
    pub(super) fn reply(&mut self, p: &[u8]) {
        let Some(pending) = self.pending else { return };
        if p.len() < 32 || word(p, 12) != 0x67 || word(p, 24) != pending.sequence {
            return;
        }
        self.pending = None;
        if word(p, 16) == 0 && word(p, 20) == 0 {
            self.channels[pending.index] = Some(pending.allocation);
        }
    }
    pub(super) fn get(&self, index: usize) -> Option<Allocation> {
        self.channels.get(index).copied().flatten()
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::collections::BTreeMap;
    #[derive(Default)]
    struct Mmu {
        words: BTreeMap<(u32, u64), u64>,
        fail: bool,
    }
    impl Hardware for Mmu {
        type Fence = ();
        fn read(&mut self, at: Location) -> Result<u64> {
            if self.fail {
                return Err(Error::Uncertain);
            }
            Ok(*self.words.get(&(at.tier as u32, at.address)).unwrap_or(&0))
        }
        fn write(&mut self, _: Location, _: u64) -> Result<()> {
            unreachable!()
        }
        fn flush(&mut self) -> Result<()> {
            unreachable!()
        }
        fn invalidate(&mut self, _: Location) -> Result<()> {
            unreachable!()
        }
        fn completed(&mut self, _: &()) -> Result<bool> {
            unreachable!()
        }
    }
    fn allocation() -> Allocation {
        Allocation {
            client: 11,
            channel: 12,
            flags: 1 << 5,
            instance: 0x4b0000,
            bytes: 4096,
            address_space: 2,
        }
    }
    #[test]
    fn instantiated_channel_still_needs_actual_matching_replayable_pdb_readback() {
        let allocation = allocation();
        assert!(allocation.privileged_methods());
        assert!(!Allocation {
            flags: (1 << 5) | (1 << 22),
            ..allocation
        }
        .privileged_methods());
        let root = Location {
            tier: Tier::Vram,
            address: 0x40000,
        };
        let mut hw = Mmu::default();
        for (pdb, same_root) in [
            (0, false),
            (root.address, true),
            (root.address | 0x30 | 2, false),
            ((root.address + 4096) | 0x30, false),
        ] {
            hw.words.insert((Tier::Vram as u32, 0x4b0200), pdb);
            assert_eq!(allocation.binding(&mut hw, root), Ok(None));
            assert_eq!(allocation.shares_root(&mut hw, root), Ok(same_root));
        }
        let ram_root = Location {
            tier: Tier::Ram,
            ..root
        };
        for aperture in [2, 3] {
            hw.words
                .insert((Tier::Vram as u32, 0x4b0200), root.address | aperture);
            assert_eq!(allocation.shares_root(&mut hw, ram_root), Ok(true));
            assert_eq!(allocation.binding(&mut hw, ram_root), Ok(None));
            assert_eq!(allocation.shares_root(&mut hw, root), Ok(false));
        }
        hw.words
            .insert((Tier::Vram as u32, 0x4b0200), root.address | 0x30);
        let binding = allocation.binding(&mut hw, root).unwrap().unwrap();
        assert_eq!(
            (
                binding.channel,
                binding.instance,
                binding.aperture,
                binding.roots
            ),
            (12, 0x4b0000, 0, 1)
        );
        hw.fail = true;
        assert_eq!(allocation.binding(&mut hw, root), Err(Error::Uncertain));
        assert_eq!(allocation.shares_root(&mut hw, root), Err(Error::Uncertain));
        assert_eq!(
            Allocation {
                address_space: 1,
                ..allocation
            }
            .binding(&mut hw, root),
            Ok(None)
        );
    }
}
