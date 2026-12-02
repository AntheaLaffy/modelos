// SPDX-License-Identifier: MIT
//! Checked immutable live ports. Workspace is charged to the same Model owner.
use super::record;
use core::mem::size_of;
use modelos_core::{Error, Result};

mod allocation;
pub use allocation::WindowPortsLayout;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Role {
    pub va: u64,
    pub bytes: u64,
}
/// One explicitly named original MTP cache append, with immutable captured
/// CB0 bytes. Only its five Q8 cache pointer arguments are bank dependent.
pub struct DraftAppend<'a> {
    pub template: u32,
    pub qmd: u32,
    pub parameters: u32,
    pub constants: &'a [u8],
}
pub struct DraftAppends<'a> {
    data: &'a [u8],
    left: u32,
}
impl<'a> Iterator for DraftAppends<'a> {
    type Item = Result<DraftAppend<'a>>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.left == 0 {
            return None;
        }
        self.left -= 1;
        let parsed = (|| {
            let [template, qmd, parameters, bytes]: [u32; 4] = record(self.data, 0)?;
            let end = 16usize.checked_add(bytes as usize).ok_or(Error::Invalid)?;
            let constants = self.data.get(16..end).ok_or(Error::Invalid)?;
            if parameters.checked_add(40).is_none_or(|n| n > bytes) {
                return Err(Error::Invalid);
            }
            self.data = &self.data[end..];
            Ok(DraftAppend {
                template,
                qmd,
                parameters,
                constants,
            })
        })();
        if parsed.is_err() {
            self.left = 0;
        }
        Some(parsed)
    }
}
/// Named MOSLIV01/v4 wire ports. Their addresses and extents are Image data;
/// the fixed schema has one field per operation, not a model-size array count.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Ports {
    pub tok: Role,
    pub step: Role,
    pub pos: Role,
    pub commit: Role,
    pub ple: Role,
    pub out: Role,
    pub nf: Role,
    pub x: Role,
    pub ids: Role,
    pub w: Role,
    pub seq: Role,
    pub flag: Role,
    pub flag_a: Role,
    pub flag_b: Role,
    pub plan_err: Role,
    pub ymiss: Role,
    pub plan: Role,
    /// Verifier::init_slots allocates this port only for batch windows.
    /// A solo Image may retain the source's absent port as (0, 0).
    pub commit_b: Role,
}
impl Ports {
    pub fn iter(&self) -> impl Iterator<Item = &Role> {
        [
            &self.tok,
            &self.step,
            &self.pos,
            &self.commit,
            &self.ple,
            &self.out,
            &self.nf,
            &self.x,
            &self.ids,
            &self.w,
            &self.seq,
            &self.flag,
            &self.flag_a,
            &self.flag_b,
            &self.plan_err,
            &self.ymiss,
            &self.plan,
            &self.commit_b,
        ]
        .into_iter()
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Plan {
    pub arrays: [u64; 8],
    pub sizes: [u64; 8],
    pub staging: u64,
    pub cache_base: u64,
    pub cache_blob: u64,
    pub staging_cap: u32,
    pub cap: u32,
    pub pcie_mode: u32,
    pub pcie_num: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Residency {
    pub va: u64,
    pub bytes: u64,
    pub layers: u32,
    pub experts: u32,
}
impl Residency {
    /// The slot offsets the device plan reads: the frame's next 64-byte
    /// aligned array after the table, one `u64` per Expert (`allocation`).
    pub fn offsets_va(&self) -> u64 {
        (self.va + self.bytes + 63) & !63
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Draft {
    pub ports: [Role; 6],
    pub context: u64,
    pub window: u64,
    pub heads: u32,
    pub max_rows: u32,
    pub max_drafts: u32,
    pub min_p_bits: u32,
    pub hc: u32,
    pub embedding: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Live {
    magic: [u8; 8],
    version: u32,
    header: u32,
    bytes: u64,
    pub max_tokens: u32,
    pub top_k: u32,
    pub shape: [u64; 9],
    pub plan: Plan,
    pub roles: Ports,
    pub residency: Residency,
    pub draft: Draft,
    pub slots: super::slots::Slots,
}
impl Live {
    /// Native deployment facts only; no Image pointer is a port binding.
    pub fn is_declaration(&self) -> bool {
        self.version == 7
    }
    /// The native numeric attention window.
    pub fn window_cells(&self, data: &[u8]) -> Result<u64> {
        if !self.is_declaration() {
            return Ok(0);
        }
        if data.len() as u64 != self.bytes {
            return Err(Error::Invalid);
        }
        record(data, size_of::<Live>() as u64)
    }
    /// Charge the verifier's coherent ports from its declared capacities.
    /// Their actual addresses come only from the activation's mapped Object.
    pub fn window_ports_layout(
        &self,
        geometry: super::WeightGeometry,
    ) -> Result<WindowPortsLayout> {
        WindowPortsLayout::new(
            geometry,
            self.max_tokens,
            self.plan.staging_cap,
            (if self.is_declaration() {
                self.slots.flags & 1 != 0
            } else {
                self.roles.commit_b.bytes != 0
            })
            .then_some(self.slots.count),
        )
    }
    /// Parse the live header and bound its slot table, draft input and
    /// every append site inside the part once, so readers find them in range.
    pub fn parse(data: &[u8]) -> Result<Self> {
        let l: Live = record(data, 0)?;
        if l.magic != *b"MOSLIV01"
            || !matches!(l.version, 4 | 5 | 6 | 7)
            || l.header != 32
            || l.bytes != data.len() as u64
            || l.top_k == 0
            || l.max_tokens == 0
            || l.slot_end()?.checked_add(l.extension_bytes()?) != Some(data.len())
        {
            return Err(Error::Invalid);
        }
        if !l.is_declaration() {
            super::slots::bank(data, &l, 0)?;
        }
        l.draft_input(data)?;
        l.draft_appends(data)?.try_for_each(|site| site.map(drop))?;
        Ok(l)
    }
    fn slot_end(&self) -> Result<usize> {
        (self.slots.count as usize)
            .checked_add(1)
            .and_then(|n| n.checked_mul(self.slots.ranges as usize))
            .and_then(|n| n.checked_mul(8))
            .and_then(|n| n.checked_add(self.slots.rows as usize))
            .ok_or(Error::Invalid)
    }
    pub(super) fn extension_bytes(&self) -> Result<usize> {
        match self.version {
            4 => Ok(0),
            5 => Ok(size_of::<Role>()),
            7 => Ok(8),
            6 => (self.bytes as usize)
                .checked_sub(self.slot_end()?)
                .ok_or(Error::Invalid),
            _ => Err(Error::Invalid),
        }
    }
    /// The original MTP protocol's input allocation. A v4 Image declares no
    /// such role; the captured window residual is never used as a substitute.
    pub fn draft_input(&self, data: &[u8]) -> Result<Option<Role>> {
        if self.version == 4 || self.is_declaration() {
            return Ok(None);
        }
        if !matches!(self.version, 5 | 6) || data.len() as u64 != self.bytes {
            return Err(Error::Invalid);
        }
        let at = self.slot_end()?;
        Ok(Some(record(data, at as u64)?))
    }
    pub fn draft_appends<'a>(&self, data: &'a [u8]) -> Result<DraftAppends<'a>> {
        if data.len() as u64 != self.bytes {
            return Err(Error::Invalid);
        }
        if self.version != 6 {
            return Ok(DraftAppends { data: &[], left: 0 });
        }
        let at = self
            .slot_end()?
            .checked_add(size_of::<Role>())
            .ok_or(Error::Invalid)?;
        let [count, _]: [u32; 2] = record(data, at as u64)?;
        Ok(DraftAppends {
            data: data.get(at + 8..).ok_or(Error::Invalid)?,
            left: count,
        })
    }
}

#[cfg(test)]
#[path = "live/tests.rs"]
mod tests;
