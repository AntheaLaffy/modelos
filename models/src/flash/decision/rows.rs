// SPDX-License-Identifier: MIT
//! Device-produced Expert order, row bounds and guarded token placement.
//! Composition only: every operation is an existing opaque original module.
use super::*;
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct RowsLayout {
    pub host_bytes: u64,
    pub device_bytes: u64,
    pub tiers: u64,
    pub order: u64,
}
#[repr(C)]
pub struct RowsInput {
    pub ids: u64,
    pub slot: u64,
    pub src: u64,
    pub bounds: u64,
    pub rows: u32,
    pub top_k: u32,
    pub place_role: u32,
    pub choice: u32,
}
struct Rows {
    out: RowsLayout,
    diagonal: u64,
    identities: u64,
    dummy: u64,
    equal: u64,
    tier: u64,
    mask: u64,
    masked: u64,
    matrix: u64,
    pair: u64,
    fill: u64,
    starts: u64,
    active_ids: u64,
    cursor: u64,
    slot: u64,
    row_total: u64,
    active_total: u64,
    cnt: u64,
    off: u64,
    scan_fill: u64,
    ts: u64,
    tiles: u64,
}
impl Rows {
    fn new(e: u32, entries: u32) -> Result<Self> {
        let choice = Layout::new(e, entries)?;
        if e % 4 != 0 {
            return Err(Error::Invalid);
        }
        let e = u64::from(e);
        let mut h = Arena(choice.out.host_bytes);
        let tiers = h.words(2 * e);
        let diagonal = h.words(e);
        let identities = h.words(2 * e);
        let dummy = h.words(e);
        let equal = h.words(12);
        if h.0 > u64::from(u32::MAX) {
            return Err(Error::Capacity);
        }
        // Preserve the preceding decision flags until the shared H/END receipt.
        let mut d = Arena(choice.out.device_bytes);
        let tier = d.words(e);
        let mask = d.words(e);
        let masked = d.words(e);
        let matrix = d.words(e * e);
        let pair = d.words(2 * e);
        let fill = d.words(e + 1);
        let starts = d.words(e);
        let active_ids = d.words(e);
        let cursor = d.words(e);
        let slot = d.words(e);
        let row_total = d.words(1);
        let active_total = d.words(1);
        let cnt = d.words(e + 1);
        let off = d.words(e + 2);
        let scan_fill = d.words(e + 1);
        let ts = d.words(e + 2);
        let tiles = d.words(2 * (e + 2 + (u64::from(entries) + 63) / 64));
        let order = d.words(e + 3);
        Ok(Self {
            out: RowsLayout {
                host_bytes: h.0,
                device_bytes: d.0,
                tiers,
                order,
            },
            diagonal,
            identities,
            dummy,
            equal,
            tier,
            mask,
            masked,
            matrix,
            pair,
            fill,
            starts,
            active_ids,
            cursor,
            slot,
            row_total,
            active_total,
            cnt,
            off,
            scan_fill,
            ts,
            tiles,
        })
    }
}
pub fn rows_layout(e: u32, entries: u32) -> Result<RowsLayout> {
    Ok(Rows::new(e, entries)?.out)
}
/// Preserve the preceding choice seed, then initialize only the Rows suffix.
pub fn seed_rows(e: u32, entries: u32, ram: &mut [u32]) -> Result<()> {
    let r = Rows::new(e, entries)?;
    let ram = ram
        .get_mut(..r.out.host_bytes as usize / 4)
        .ok_or(Error::Capacity)?;
    let start = Layout::new(e, entries)?.out.host_bytes as usize / 4;
    ram[start..].fill(0);
    for i in 0..u64::from(e) {
        ram[r.out.tiers as usize / 4 + e as usize + i as usize] = 2;
        ram[r.diagonal as usize / 4 + i as usize] = (i * (u64::from(e) + 1)) as u32;
        ram[r.identities as usize / 4 + i as usize] = e;
        ram[r.identities as usize / 4 + e as usize + i as usize] = i as u32;
        ram[r.dummy as usize / 4 + i as usize] = e;
    }
    for group in 0..3 {
        ram[r.equal as usize / 4 + group * 4 + group] = 1;
    }
    Ok(())
}
impl Composer<'_, '_> {
    fn rows_scan(&mut self, r: &Rows, e: u32) -> Result<()> {
        self.op(
            1,
            1,
            (e + 31) & !31,
            0,
            &[
                self.d(r.cnt),
                self.d(r.off),
                self.d(r.scan_fill),
                self.d(r.ts),
                self.d(r.tiles),
                u64::from(e),
            ],
            &[8, 8, 8, 8, 8, 4],
        )
    }
    /// Select a vector element from two rows without arithmetic or a new kernel.
    fn rows_pick(&mut self, r: &Rows, source: u64, mask: u64, destination: u64) -> Result<()> {
        let e = self.input.experts;
        self.op(
            4,
            (e * e / 4 + 255) / 256,
            256,
            0,
            &[
                source,
                u64::from(e / 4),
                mask,
                u64::from(e),
                self.d(r.matrix),
            ],
            &[8, 8, 8, 8, 8],
        )?;
        self.copy(destination, self.h(r.diagonal), e)?;
        self.map(destination, self.d(r.matrix), e)
    }
    fn rows_place(
        &mut self,
        role: u32,
        ids: u64,
        n: u32,
        k: u32,
        fill: u64,
        slot: u64,
        src: u64,
    ) -> Result<()> {
        self.op_role(
            role,
            (n + 255) / 256,
            256,
            0,
            &[
                ids,
                u64::from(n),
                u64::from(k),
                u64::from(self.input.experts),
                0,
                0,
                fill,
                0,
                0,
                slot,
                src,
            ],
            &[8, 8, 4, 4, 8, 8, 8, 8, 8, 8, 8],
        )
    }
    fn rows(&mut self, r: &Rows, input: &RowsInput) -> Result<()> {
        let e = self.input.experts;
        let bytes = u64::from(e) * 4;
        let tier = self.d(r.tier);
        let mask = self.d(r.mask);
        let masked = self.d(r.masked);
        let pair = self.d(r.pair);
        let fill = self.d(r.fill);
        let starts = self.d(r.starts);
        let active_ids = self.d(r.active_ids);
        let cursor = self.d(r.cursor);
        let total = self.d(r.row_total);
        let active_total = self.d(r.active_total);
        let cnt = self.d(r.cnt);
        let off = self.d(r.off);
        let order = self.d(r.out.order);
        let flags = self.d(self.layout.flags);
        if input.choice == 0 {
            self.zero(flags, e + 1)?;
        }
        self.rows_pick(r, self.h(r.out.tiers), flags, tier)?;
        self.zero(fill, e + 1)?;
        self.zero(total, 1)?;
        self.zero(active_total, 1)?;
        self.copy(order, self.h(r.dummy), e)?;
        for group in 0..3 {
            self.copy(mask, tier, e)?;
            self.map(mask, self.h(r.equal) + group * 16, e)?;
            self.zero(pair, e)?;
            self.copy(pair + bytes, self.input.counts, e)?;
            self.rows_pick(r, pair, mask, masked)?;
            self.copy(cnt, total, 1)?;
            self.copy(cnt + 4, masked, e)?;
            self.rows_scan(r, e + 1)?;
            self.copy(total, off + u64::from(e + 1) * 4, 1)?;
            self.copy(starts, off + 4, e)?;
            self.copy(pair, fill, e)?;
            self.copy(pair + bytes, starts, e)?;
            self.rows_pick(r, pair, mask, fill)?;
            self.map(masked, self.h(self.layout.active_lut), e)?;
            self.copy(cnt, active_total, 1)?;
            self.copy(cnt + 4, masked, e)?;
            self.rows_scan(r, e + 1)?;
            self.copy(active_total, off + u64::from(e + 1) * 4, 1)?;
            self.copy(cursor, off + 4, e)?;
            self.rows_pick(r, self.h(r.identities), masked, active_ids)?;
            self.rows_place(
                input.place_role,
                active_ids,
                e,
                1,
                cursor,
                self.d(r.slot),
                order,
            )?;
            if group == 1 {
                self.copy(order + bytes + 4, active_total, 1)?;
                self.copy(order + bytes + 8, total, 1)?;
            }
        }
        self.copy(order + bytes, active_total, 1)?;
        // Bounds use immutable starts before original place advances its cursor.
        self.copy(fill + bytes, total, 1)?;
        self.copy(input.bounds, order, e)?;
        self.map(input.bounds, fill, e)?;
        self.copy(input.bounds + bytes, total, 1)?;
        self.rows_place(
            input.place_role,
            input.ids,
            input.rows * input.top_k,
            input.top_k,
            fill,
            input.slot,
            input.src,
        )
    }
}
fn validate_rows(input: &ChoiceInput, rows: &RowsInput) -> Result<Rows> {
    let r = Rows::new(input.experts, input.entries)?;
    if input.host == 0
        || input.host % 16 != 0
        || input.device == 0
        || input.device % 16 != 0
        || input.counts == 0
        || input.counts % 4 != 0
        || input.host.checked_add(r.out.host_bytes).is_none()
        || input.device.checked_add(r.out.device_bytes).is_none()
        || rows.choice > 1
        || rows.rows == 0
        || rows.top_k == 0
        || rows
            .rows
            .checked_mul(rows.top_k)
            .map_or(true, |n| n > input.entries)
        || [rows.ids, rows.slot, rows.src, rows.bounds]
            .iter()
            .any(|&p| p == 0 || p % 4 != 0)
    {
        return Err(Error::Invalid);
    }
    Ok(r)
}
pub fn compose_rows(
    input: &ChoiceInput,
    rows: &RowsInput,
    mut emit: impl FnMut(&ChoiceOp) -> Result<()>,
) -> Result<()> {
    let r = validate_rows(input, rows)?;
    let layout = Layout::new(input.experts, input.entries)?;
    Composer {
        input,
        layout,
        emit: &mut emit,
    }
    .rows(&r, rows)
}

/// Count this Join's routed keys with the original count/copy operators.
/// Counts are device outputs; policy targets are supplied in the Rows seed.
pub fn compose_join_rows(
    input: &ChoiceInput,
    rows: &RowsInput,
    mut emit: impl FnMut(&ChoiceOp) -> Result<()>,
) -> Result<()> {
    if rows.choice != 0 {
        return Err(Error::Invalid);
    }
    // Validate the complete recipe before emitting the count prelude.
    let r = validate_rows(input, rows)?;
    let layout = Layout::new(input.experts, input.entries)?;
    let mut composer = Composer {
        input,
        layout,
        emit: &mut emit,
    };
    composer.count(
        rows.ids,
        rows.rows * rows.top_k,
        input.experts,
        input.counts,
    )?;
    composer.rows(&r, rows)
}
