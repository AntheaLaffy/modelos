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
            if parameters < 0x380
                || parameters & 7 != 0
                || bytes & 15 != 0
                || parameters.checked_add(40).is_none_or(|n| n > bytes)
            {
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
        || !matches!(l.version, 4 | 5 | 6 | 7)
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
    if l.is_declaration() {
        if data.len() != size_of::<Live>() + 8
            || l.roles.iter().any(|r| r.va != 0 || r.bytes != 0)
            || l.plan.arrays != [0; 8]
            || l.plan.sizes != [0; 8]
            || l.plan.staging != 0
            || l.plan.cache_base != 0
            || l.plan.cache_blob == 0
            || l.residency.va != 0
            || l.residency.bytes != 0
            || l.residency.layers == 0
            || l.residency.experts < l.top_k
            || l.slots.count == 0
            || l.slots.ranges != 0
            || l.slots.port_va != 0
            || l.slots.port_bytes != 0
            || l.slots.rows as usize != size_of::<Live>()
            || l.slots.flags & !1 != 0
            || l.plan.cap != l.max_tokens.checked_mul(l.top_k).ok_or(Error::Capacity)?
            || l.draft.ports.iter().any(|r| r.va != 0 || r.bytes != 0)
            || l.draft.window != 0
        {
            return Err(Error::Invalid);
        }
        if l.draft.max_rows == 0 {
            if data[584..720].iter().any(|&b| b != 0) || l.window_cells(data)? != 0 {
                return Err(Error::Invalid);
            }
        } else if l.draft.max_rows < 2
            || l.draft.max_drafts == 0
            || l.draft.max_drafts >= l.draft.max_rows
            || l.draft.heads == 0
            || l.draft.hc == 0
            || l.draft.embedding == 0
            || l.draft.context < 2
            || l.draft.min_p_bits > 0x3f800000
        {
            return Err(Error::Invalid);
        }
        return Ok(l);
    }
    super::slots::validate(data, &l)?;
    for (i, r) in l.roles.iter().enumerate() {
        if i == 17 && l.slots.count == 1 && r.va == 0 && r.bytes == 0 {
            continue;
        }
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
    let mut appends = l.draft_appends(data)?;
    let mut previous = None;
    for site in appends.by_ref() {
        let site = site?;
        let key = (site.template, site.qmd);
        if previous.is_some_and(|p| p >= key) {
            return Err(Error::Invalid);
        }
        previous = Some(key);
    }
    if !appends.data.is_empty() {
        return Err(Error::Invalid);
    }
    Ok(l)
}

impl Live {
    /// Native deployment facts only; no Image pointer is a port binding.
    pub fn is_declaration(&self) -> bool {
        self.version == 7
    }
    /// The native numeric attention window is separate from legacy window_R_.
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
    /// Parse immutable live roles, captured Rin_ and declared MTP append sites.
    pub fn parse(data: &[u8]) -> Result<Self> {
        parse(data)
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
        let [count, reserved]: [u32; 2] = record(data, at as u64)?;
        if reserved != 0 {
            return Err(Error::Invalid);
        }
        Ok(DraftAppends {
            data: data.get(at + 8..).ok_or(Error::Invalid)?,
            left: count,
        })
    }
}
