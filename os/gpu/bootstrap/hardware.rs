// SPDX-License-Identifier: MIT
//! Immutable hardware facts from the SAME named Program, and exact resource
//! admission against PCI's actual BARs. Metadata grants no device readiness.
use super::{execution::Program, record};
use crate::gpu::gsp::wide;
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
        let words: [u64; 7] = super::le_words(bytes)?;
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
fn overlaps(r: Range, a: u64, n: u64) -> bool {
    a.checked_add(n)
        .is_some_and(|end| r.address < end && a < r.address + r.bytes)
}
/// Actual PCI resource admission and page-rounded BAR windows for this tape.
/// Device facts and every referenced range are checked before any mapping.
pub fn windows(program: &Program<'_>, bars: [Option<Range>; 6]) -> Result<[Option<Range>; 6]> {
    let facts = program.hardware().ok_or(Error::Missing)?;
    for (i, resource) in bars.iter().enumerate() {
        if let Some(r) = resource {
            if r.address == 0 || r.bytes == 0 || (r.address | r.bytes) & 4095 != 0
                || r.address.checked_add(r.bytes).is_none()
                || bars[..i].iter().flatten().any(|other| overlaps(*other, r.address, r.bytes))
            {
                return Err(Error::Invalid);
            }
        }
    }
    if bars[0].is_none_or(|r| r.address != facts.bar0())
        || !bars.iter().flatten().any(|r| r.address == facts.bar2())
    {
        return Err(Error::Invalid);
    }
    let mut required: [Option<Range>; 6] = [None; 6];
    let mut include = |a: u64, n: u64, register: bool| -> Result<()> {
        let i = bars.iter().position(|r| r.is_some_and(|r| r.contains(a, n)))
            .ok_or(Error::Missing)?;
        if register && i != 0 {
            return Err(Error::Invalid);
        }
        // Register offsets remain relative to the original BAR0 base.
        let start = if register { facts.bar0() } else { a & !4095 };
        let end = a.checked_add(n).and_then(|end| end.checked_add(4095))
            .ok_or(Error::Bounds)? & !4095;
        let old = required[i];
        let lo = old.map_or(start, |r| r.address.min(start));
        let hi = old.map_or(end, |r| (r.address + r.bytes).max(end));
        if !bars[i].unwrap().contains(lo, hi - lo) {
            return Err(Error::Bounds);
        }
        required[i] = Some(Range { address: lo, bytes: hi - lo });
        Ok(())
    };
    let vram = Range { address: 0, bytes: facts.vram_bytes() };
    let mut at = 0;
    while at < program.tape.len() {
        let (kind, a, v, p, next) = record(program.tape, at)?;
        match kind {
            1 | 2 | 7 | 17 => include(facts.bar0().checked_add(a).ok_or(Error::Bounds)?, 4, true)?,
            13 | 14 => {
                let bytes = if kind == 14 { 4 } else { p.len() as u64 };
                if bars.iter().flatten().any(|r| overlaps(*r, a, bytes)) {
                    include(a, bytes, false)?;
                }
                if kind == 14 {
                    for offset in [0xbb0084, 0xbb0080] {
                        include(facts.bar0().checked_add(offset).ok_or(Error::Bounds)?, 4, true)?;
                    }
                }
            }
            23 => {
                if !vram.contains(a, p.len() as u64) {
                    return Err(Error::Bounds);
                }
            }
            6 => {
                for offset in [0x118f58, 0x118f54, 0x118df8, 0x118df4] {
                    include(facts.bar0().checked_add(offset).ok_or(Error::Bounds)?, 4, true)?;
                }
            }
            11 => {
                if wide(p, 0) != facts.bdf() as u64 || !matches!(v, 1 | 2 | 4)
                    || a & (v - 1) != 0 || a.checked_add(v).is_none_or(|end| end > 256)
                {
                    return Err(Error::Invalid);
                }
            }
            16 => include(facts.bar0(), 4, true)?,
            18 => include(a, p.len() as u64, false)?,
            19 => include(a, v, false)?,
            20 => include(facts.bar0().checked_add(0xb8300c).ok_or(Error::Bounds)?, 4, true)?,
            24 => {
                let bytes = wide(p, 8);
                if (wide(p, 16) == 1 && !vram.contains(wide(p, 0), bytes))
                    || (wide(p, 24) == 1 && !vram.contains(a, bytes))
                {
                    return Err(Error::Bounds);
                }
            }
            27 => {
                if v == 1 && !vram.contains(a, 16) {
                    return Err(Error::Bounds);
                }
            }
            29 => {
                let owned = program.owner.vram();
                if !vram.contains(owned.address, owned.bytes) {
                    return Err(Error::Bounds);
                }
            }
            _ => {}
        }
        at = next;
    }
    for offset in [0x110c00, 0x110c04, 0x110c80, 0x110c84, 0xb830b0] {
        include(facts.bar0().checked_add(offset).ok_or(Error::Bounds)?, 4, true)?;
    }
    for context in program.contexts() {
        let r = context.doorbell();
        include(r.address, r.bytes, false)?;
    }
    Ok(required)
}
