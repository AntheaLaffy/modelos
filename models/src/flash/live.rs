// SPDX-License-Identifier: MIT
//! Checked immutable live ports. Workspace is charged to the same Model owner.
use super::record;
use core::mem::size_of;
use modelos_core::{Error, Result};
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Role {
    pub va: u64,
    pub bytes: u64,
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
    pub fn get(&self, index: usize) -> Option<&Role> {
        self.iter().nth(index)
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
fn interval(at: u64, bytes: u64) -> Result<()> {
    if at == 0 || at & 3 != 0 || bytes == 0 || at >= 1 << 47 || bytes > (1 << 47) - at {
        Err(Error::Invalid)
    } else {
        Ok(())
    }
}
pub fn parse(data: &[u8]) -> Result<Live> {
    if data.len() < size_of::<Live>() {
        return Err(Error::Invalid);
    }
    let l: Live = record(data, 0)?;
    if l.magic != *b"MOSLIV01"
        || !matches!(l.version, 4 | 5)
        || l.header != 32
        || l.bytes != data.len() as u64
        || l.max_tokens == 0
        || l.top_k == 0
        || l.shape.iter().any(|&n| n == 0)
        || l.plan.cap == 0
        || l.plan.staging_cap == 0
        || !matches!(l.plan.pcie_mode, 1 | 2)
    {
        return Err(Error::Invalid);
    }
    super::slots::validate(data, &l)?;
    for (i, r) in l.roles.iter().enumerate() {
        interval(r.va, r.bytes)?;
        for p in l.roles.iter().take(i) {
            if r.va < p.va + p.bytes && p.va < r.va + r.bytes {
                return Err(Error::Invalid);
            }
        }
    }
    interval(l.residency.va, l.residency.bytes)?;
    if l.residency.layers == 0
        || l.residency.experts == 0
        || l.top_k > l.residency.experts
        || Some(l.residency.bytes)
            != u64::from(l.residency.layers)
                .checked_mul(u64::from(l.residency.experts))
                .and_then(|n| n.checked_mul(4))
    {
        return Err(Error::Invalid);
    }
    let t = u64::from(l.max_tokens);
    let pos = l.shape[0]
        .checked_add(l.shape[1])
        .and_then(|n| n.checked_add(l.shape[4]))
        .ok_or(Error::Invalid)?;
    for (index, bytes) in [
        (0, t.checked_mul(4)),
        (1, t.checked_mul(16)),
        (2, t.checked_mul(pos).and_then(|n| n.checked_mul(4))),
        (
            8,
            t.checked_mul(u64::from(l.top_k))
                .and_then(|n| n.checked_mul(4)),
        ),
    ] {
        if Some(l.roles.get(index).ok_or(Error::Invalid)?.bytes) != bytes {
            return Err(Error::Invalid);
        }
    }
    if l.roles.commit.bytes
        < t.checked_add(2)
            .and_then(|n| n.checked_mul(4))
            .ok_or(Error::Invalid)?
    {
        return Err(Error::Invalid);
    }
    let cap = u64::from(l.plan.cap);
    let staging = u64::from(l.plan.staging_cap);
    let sizes = [
        16,
        (cap + 1) * 4,
        cap * 4,
        cap * 4,
        cap * 8,
        cap * 8,
        (cap + 1) * 4,
        staging * 8,
    ];
    let r = l.roles.plan;
    for n in 0..8 {
        let at = l.plan.arrays[n];
        let bytes = l.plan.sizes[n];
        interval(at, bytes)?;
        if bytes != sizes[n] || at < r.va || at > r.va + r.bytes || bytes > r.va + r.bytes - at {
            return Err(Error::Invalid);
        }
        for k in 0..n {
            let p = l.plan.arrays[k];
            if at < p + l.plan.sizes[k] && p < at + bytes {
                return Err(Error::Invalid);
            }
        }
    }
    let draft_rows = u64::from(l.draft.max_rows);
    if draft_rows == 0 {
        if data[584..720].iter().any(|&b| b != 0) {
            return Err(Error::Invalid);
        }
    } else {
        let d = &l.draft;
        if draft_rows < 2
            || d.max_drafts == 0
            || d.heads == 0
            || d.hc == 0
            || d.embedding == 0
            || d.context < 2
            || d.min_p_bits > 0x3f800000
        {
            return Err(Error::Invalid);
        }
        for r in &d.ports {
            interval(r.va, r.bytes)?;
        }
        let pos = u64::from(d.heads)
            .checked_mul(2)
            .and_then(|n| n.checked_add(2))
            .and_then(|n| n.checked_mul(draft_rows))
            .and_then(|n| n.checked_mul(4))
            .ok_or(Error::Invalid)?;
        for (i, n) in [
            (0, draft_rows * 4),
            (1, draft_rows * 16),
            (2, pos),
            (3, draft_rows * 4),
            (4, u64::from(d.max_drafts) * 4),
            (5, u64::from(d.max_drafts) * 4),
        ] {
            if d.ports[i].bytes < n {
                return Err(Error::Invalid);
            }
        }
        let rows = draft_rows
            .checked_mul(u64::from(d.hc))
            .and_then(|n| n.checked_mul(u64::from(d.embedding)))
            .and_then(|n| n.checked_mul(4))
            .ok_or(Error::Invalid)?;
        interval(d.window, rows)?;
    }
    l.draft_input(data)?;
    Ok(l)
}

impl Live {
    /// Parse the Image's immutable live roles, including v5's captured Rin_.
    pub fn parse(data: &[u8]) -> Result<Self> {
        parse(data)
    }
    pub(super) fn extension_bytes(&self) -> usize {
        if self.version == 5 {
            core::mem::size_of::<Role>()
        } else {
            0
        }
    }
    /// The original MTP protocol's input allocation. A v4 Image declares no
    /// such role; the captured window residual is never used as a substitute.
    pub fn draft_input(&self, data: &[u8]) -> Result<Option<Role>> {
        if self.version == 4 {
            return Ok(None);
        }
        if self.version != 5 || data.len() as u64 != self.bytes {
            return Err(Error::Invalid);
        }
        let at = data
            .len()
            .checked_sub(self.extension_bytes())
            .ok_or(Error::Invalid)?;
        let role: Role = record(data, at as u64)?;
        interval(role.va, role.bytes)?;
        let d = self.draft;
        let bytes = u64::from(d.max_rows)
            .checked_mul(u64::from(d.hc))
            .and_then(|n| n.checked_mul(u64::from(d.embedding)))
            .and_then(|n| n.checked_mul(4))
            .ok_or(Error::Invalid)?;
        if bytes == 0 || role.bytes != bytes {
            return Err(Error::Invalid);
        }
        Ok(Some(role))
    }
}
