// SPDX-License-Identifier: MIT
//! Immutable hardware facts from the SAME named Program, and exact resource
//! admission against PCI's actual BARs. Neither type grants device readiness.
use super::execution::{Access, Program, Space};
use crate::{
    gpu::{Error, Result},
    resources::Range,
};
/// Versioned op33 payload. Vendor/device/BDF/BAR bases/capacity come from the
/// original declared parameters and PCI records, not a model name or ordinal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Facts {
    words: [u64; 7],
}
impl Facts {
    /// Decode seven little-endian words without acquiring hardware resources.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() != 56 {
            return Err(Error::Invalid);
        }
        let mut words = [0; 7];
        for (w, b) in words.iter_mut().zip(bytes.chunks_exact(8)) {
            *w = u64::from_le_bytes(b.try_into().unwrap());
        }
        if words[0] != 1
            || words[1] != 0x10de
            || words[2] == 0
            || words[2] >= 0xffff
            || words[3] > 0xffff
            || words[4] == 0
            || words[5] == 0
            || (words[4] | words[5]) & 4095 != 0
            || words[4] == words[5]
            || words[6] == 0
            || words[6] > 1 << 40
        {
            return Err(Error::Invalid);
        }
        Ok(Self { words })
    }
    /// Exact function in domain zero; the current platform uses PCI type 1.
    pub fn bdf(self) -> u32 {
        self.words[3] as u32
    }
    /// Vendor and device as the actual PCI identity register must return them.
    pub fn identity(self) -> u32 {
        (self.words[2] as u32) << 16 | self.words[1] as u32
    }
    /// Original BAR0 physical base.
    pub fn bar0(self) -> u64 {
        self.words[4]
    }
    /// Original producer's other named BAR base; not a PCI array index.
    pub fn bar2(self) -> u64 {
        self.words[5]
    }
    /// Declared physical VRAM capacity; not free memory or placement authority.
    pub fn vram_bytes(self) -> u64 {
        self.words[6]
    }
}
fn contains(r: Range, a: u64, n: u64) -> bool {
    n != 0
        && a >= r.address
        && a.checked_add(n).is_some_and(|end| {
            r.address
                .checked_add(r.bytes)
                .is_some_and(|stop| end <= stop)
        })
}
fn overlaps(r: Range, a: u64, n: u64) -> bool {
    a.checked_add(n)
        .is_some_and(|end| r.address < end && a < r.address + r.bytes)
}
/// Exact UC windows required by this Program and native channel doorbells.
/// Six entries are PCI header geometry, never a model/Request capacity.
pub struct Plan {
    facts: Facts,
    required: [Option<Range>; 6],
}
impl Plan {
    /// Check actual assigned BARs and every referenced subrange before mapping.
    /// Unrelated BARs are not mapped; a large VRAM aperture is never mapped in
    /// full just to obtain a small native doorbell window.
    pub fn for_program(program: &Program<'_>, bars: [Option<Range>; 6]) -> Result<Self> {
        let facts = program.hardware().ok_or(Error::Missing)?;
        for (i, resource) in bars.iter().enumerate() {
            if let Some(r) = resource {
                if r.address == 0
                    || r.bytes == 0
                    || (r.address | r.bytes) & 4095 != 0
                    || r.address.checked_add(r.bytes).is_none()
                {
                    return Err(Error::Invalid);
                }
                for other in bars[..i].iter().flatten() {
                    if overlaps(*other, r.address, r.bytes) {
                        return Err(Error::Invalid);
                    }
                }
            }
        }
        if bars[0].is_none_or(|r| r.address != facts.bar0())
            || !bars.iter().flatten().any(|r| r.address == facts.bar2())
        {
            return Err(Error::Invalid);
        }
        let mut p = Self {
            facts,
            required: [None; 6],
        };
        program.visit_accesses(|access| {
            match access {
                Access::Register(offset) => p.include(
                    &bars,
                    facts.bar0().checked_add(offset).ok_or(Error::Bounds)?,
                    4,
                    true,
                )?,
                Access::Pci { bdf, offset, width } => {
                    if bdf != facts.bdf() as u64
                        || !matches!(width, 1 | 2 | 4)
                        || offset & (width - 1) != 0
                        || offset.checked_add(width).is_none_or(|n| n > 256)
                    {
                        return Err(Error::Invalid);
                    }
                }
                Access::Memory {
                    space: Space::Vram,
                    address,
                    bytes,
                } => {
                    if !contains(
                        Range {
                            address: 0,
                            bytes: facts.vram_bytes(),
                        },
                        address,
                        bytes,
                    ) {
                        return Err(Error::Bounds);
                    }
                }
                Access::Memory {
                    space: Space::Bar,
                    address,
                    bytes,
                } => p.include(&bars, address, bytes, false)?,
                Access::Memory {
                    space: Space::PhysicalBarOrRam,
                    address,
                    bytes,
                } => {
                    if bars.iter().flatten().any(|r| overlaps(*r, address, bytes)) {
                        p.include(&bars, address, bytes, false)?;
                    }
                }
                Access::Memory {
                    space: Space::Ram, ..
                } => {}
            }
            Ok(())
        })?;
        for i in 0..program.contexts().len() {
            let r = program.contexts().get(i)?.doorbell();
            p.include(&bars, r.address, r.bytes, false)?;
        }
        Ok(p)
    }
    fn include(&mut self, bars: &[Option<Range>; 6], a: u64, n: u64, register: bool) -> Result<()> {
        let i = bars
            .iter()
            .position(|r| r.is_some_and(|r| contains(r, a, n)))
            .ok_or(Error::Missing)?;
        if register && i != 0 {
            return Err(Error::Invalid);
        }
        // BAR0 must retain its base because register offsets are BAR-relative.
        let start = if register {
            self.facts.bar0()
        } else {
            a & !4095
        };
        let end = a
            .checked_add(n)
            .and_then(|end| end.checked_add(4095))
            .ok_or(Error::Bounds)?
            & !4095;
        let old = self.required[i];
        let lo = old.map_or(start, |r| r.address.min(start));
        let hi = old.map_or(end, |r| (r.address + r.bytes).max(end));
        if !contains(bars[i].unwrap(), lo, hi - lo) {
            return Err(Error::Bounds);
        }
        self.required[i] = Some(Range {
            address: lo,
            bytes: hi - lo,
        });
        Ok(())
    }
    /// Borrow-free physical window, still requiring an actual UC mapper/fence.
    pub fn window(&self, index: usize) -> Option<Range> {
        self.required.get(index).copied().flatten()
    }
    /// The exact original identity that was checked against these resources.
    pub fn facts(&self) -> Facts {
        self.facts
    }
}
