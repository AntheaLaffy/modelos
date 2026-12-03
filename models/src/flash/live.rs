// SPDX-License-Identifier: MIT
//! Checked immutable live ports. Workspace is charged to the same Model owner.
use super::alloc::vec::Vec;
use modelos_core::image::record;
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
/// Named MOSLIV01/v8 wire ports. Their addresses and extents are Image data;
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
    /// Bound and decode the Live part once, retaining its extension values
    /// and append constants borrowed from the immutable Image.
    pub fn parse(data: &[u8]) -> Result<(
        Self, modelos_core::image::bank_binding::Bank<'_>,
        u64, Option<Role>, Vec<DraftAppend<'_>>,
    )> {
        let l: Live = unsafe { record(data, 0) }?;
        if l.magic != *b"MOSLIV01"
            || l.version != 8
            || l.header != 32
            || l.bytes != data.len() as u64
            || l.top_k == 0
            || l.max_tokens == 0
        {
            return Err(Error::Invalid);
        }
        let slot_end = (l.slots.count as usize)
            .checked_add(1)
            .and_then(|n| n.checked_mul(l.slots.ranges as usize))
            .and_then(|n| n.checked_mul(8))
            .and_then(|n| n.checked_add(l.slots.rows as usize))
            .ok_or(Error::Invalid)?;
        let bank = if l.slots.ranges == 0 {
            modelos_core::image::bank_binding::Bank::identity()
        } else {
            modelos_core::image::bank_binding::Bank::new(
                data.get(l.slots.rows as usize..slot_end).ok_or(Error::Invalid)?,
                l.slots.count, 0,
            )?
        };
        let extension = data.get(slot_end..).ok_or(Error::Invalid)?;
        let window_cells = unsafe { record(extension, 0) }?;
        let input: Role = unsafe { record(extension, 8) }?;
        let [count, _]: [u32; 2] = unsafe { record(extension, 24) }?;
        let mut data = &extension[32..];
        let mut appends = Vec::new();
        for _ in 0..count {
            let [template, qmd, parameters, bytes]: [u32; 4] = unsafe { record(data, 0) }?;
            let end = 16usize.checked_add(bytes as usize).ok_or(Error::Invalid)?;
            let constants = data.get(16..end).ok_or(Error::Invalid)?;
            if parameters.checked_add(40).is_none_or(|n| n > bytes) {
                return Err(Error::Invalid);
            }
            appends.push(DraftAppend { template, qmd, parameters, constants });
            data = &data[end..];
        }
        Ok((l, bank, window_cells, (input.bytes != 0).then_some(input), appends))
    }
}

#[cfg(test)]
#[path = "live/tests.rs"]
mod tests;
