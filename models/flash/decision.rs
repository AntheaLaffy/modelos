// SPDX-License-Identifier: MIT
//! Host composition of the original integer/data operators for CPU Expert choice.
//! Counts, stable ranks, row budgets and the final split stay on the device.
//! This module emits parameter data; it contains no device implementation.
use core::{ffi::c_void, slice};
const INVALID: i32 = -22;
const SPACE: i32 = -28;
const CLASSES: u64 = 9;
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct ChoiceLayout {
    pub host_bytes: u64,
    pub device_bytes: u64,
    pub take: u64,
    pub cpu_patch: u64,
    pub gpu_patch: u64,
    pub flags: u64,
    pub device_flags: u64,
}
#[repr(C)]
pub struct ChoiceInput {
    pub experts: u32,
    pub entries: u32,
    pub cpu_patches: u32,
    pub gpu_patches: u32,
    pub host: u64,
    pub device: u64,
    pub counts: u64,
    // count, scan, map, patch, gather<uint4>, copy-strided, copy-i32
    pub roles: [u32; 7],
}
#[repr(C)]
pub struct ChoiceOp {
    pub role: u32,
    pub grid: u32,
    pub block: u32,
    pub shared: u32,
    pub used: u32,
    pub reserved: u32,
    pub args: [u8; 80],
}
pub type Emit = unsafe extern "C" fn(*mut c_void, *const ChoiceOp) -> i32;
struct Arena(u64);
impl Arena {
    fn words(&mut self, n: u64) -> u64 {
        let at = self.0;
        self.0 = (at + n * 4 + 15) & !15;
        at
    }
}
struct Layout {
    out: ChoiceLayout,
    tuples: u64,
    class_lut: u64,
    active_lut: u64,
    strides: u64,
    clamp: u64,
    row_lut: u64,
    marker_lut: u64,
    zero: u64,
    class: u64,
    active: u64,
    matrix: u64,
    diagonal: u64,
    sparse: u64,
    keys: u64,
    rank: u64,
    cost: u64,
    ranks: u64,
    costs: u64,
    hist: u64,
    streamed: u64,
    budget: u64,
    marker: u64,
    pairs: u64,
    cnt: u64,
    off: u64,
    fill: u64,
    ts: u64,
    tiles: u64,
    flags: u64,
}
impl Layout {
    fn new(e: u32, entries: u32) -> Result<Self, i32> {
        // scan has one thread per element and requires a warp multiple;
        // the carried prefix consumes one additional element.
        if e == 0 || e > 1023 || entries == 0 || entries > i32::MAX as u32 {
            return Err(INVALID);
        }
        let e = u64::from(e);
        let mut h = Arena(0);
        let tuples = h.words(CLASSES * e * 4);
        let class_lut = h.words(u64::from(entries) + 1);
        let active_lut = h.words(u64::from(entries) + 1);
        let strides = h.words(e);
        let take = h.words(e + 1);
        let clamp = h.words(2 * e + 1);
        let row_lut = h.words(8 * e + 1);
        let marker_lut = h.words(8);
        // Largest clear: both sparse count and weighted-count planes.
        let zero = h.words(2 * CLASSES * e);
        let cpu_patch = h.words(2 * e);
        let gpu_patch = h.words(2 * e);
        let flags = h.words(e + 1);
        if h.0 > u64::from(u32::MAX) {
            return Err(SPACE);
        }
        let mut d = Arena(0);
        let class = d.words(e);
        let active = d.words(e);
        let matrix = d.words(e * e * 4);
        let diagonal = d.words(e * 4);
        let sparse = d.words(2 * CLASSES * e);
        let keys = d.words(e);
        let rank = d.words(e);
        let cost = d.words(e);
        let ranks = d.words(CLASSES * e);
        let costs = d.words(CLASSES * e);
        let hist = d.words(CLASSES);
        let streamed = d.words(2);
        let budget = d.words(2);
        let marker = d.words(e + 1);
        let pairs = d.words(6);
        let cnt = d.words(e + 1);
        let off = d.words(e + 2);
        let fill = d.words(e + 1);
        let ts = d.words(e + 2);
        // The prefix seed may represent 8*E rows. scan also emits tiles
        // for that seed, even though this composition only reads offsets.
        let tiles = d.words(2 * (e + 2 + (8 * e + 63) / 64));
        let device_flags = d.words(e + 1);
        Ok(Self {
            out: ChoiceLayout {
                host_bytes: h.0,
                device_bytes: d.0,
                take,
                cpu_patch,
                gpu_patch,
                flags,
                device_flags,
            },
            tuples,
            class_lut,
            active_lut,
            strides,
            clamp,
            row_lut,
            marker_lut,
            zero,
            class,
            active,
            matrix,
            diagonal,
            sparse,
            keys,
            rank,
            cost,
            ranks,
            costs,
            hist,
            streamed,
            budget,
            marker,
            pairs,
            cnt,
            off,
            fill,
            ts,
            tiles,
            flags: device_flags,
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_flash_choice_layout(
    e: u32,
    entries: u32,
    out: *mut ChoiceLayout,
) -> i32 {
    if out.is_null() {
        return INVALID;
    }
    match Layout::new(e, entries) {
        Ok(l) => {
            out.write(l.out);
            0
        }
        Err(e) => e,
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_flash_choice_seed(
    e: u32,
    entries: u32,
    row_capacity: u32,
    host: *mut u8,
    bytes: u64,
) -> i32 {
    let l = match Layout::new(e, entries) {
        Ok(l) => l,
        Err(e) => return e,
    };
    if host.is_null() || (host as usize) % 4 != 0 {
        return INVALID;
    }
    if bytes < l.out.host_bytes {
        return SPACE;
    }
    let ram = slice::from_raw_parts_mut(host.cast::<u32>(), l.out.host_bytes as usize / 4);
    ram.fill(0);
    let mut set = |base: u64, index: u64, v: u32| {
        ram[base as usize / 4 + index as usize] = v;
    };
    let e = u64::from(e);
    for c in 0..CLASSES {
        for expert in 0..e {
            let key = c * e + expert;
            for (i, v) in [key as u32, 1, (CLASSES * e + key) as u32, c as u32]
                .iter()
                .enumerate()
            {
                set(l.tuples, key * 4 + i as u64, *v);
            }
        }
    }
    for n in 0..=entries {
        set(
            l.class_lut,
            u64::from(n),
            if (1..=8).contains(&n) { n } else { 0 },
        );
        set(l.active_lut, u64::from(n), u32::from(n != 0));
    }
    for n in 0..e {
        set(l.strides, n, 4 * n as u32);
    }
    for n in 0..=2 * e {
        set(l.clamp, n, n.min(e) as u32);
    }
    for n in 0..=8 * e {
        set(l.row_lut, n, u32::from(n <= u64::from(row_capacity)));
    }
    set(l.marker_lut, 1, 1);
    0
}
struct Composer<'a> {
    input: &'a ChoiceInput,
    layout: Layout,
    context: *mut c_void,
    emit: Emit,
}
impl Composer<'_> {
    fn h(&self, at: u64) -> u64 {
        self.input.host + at
    }
    fn d(&self, at: u64) -> u64 {
        self.input.device + at
    }
    fn op_role(
        &mut self,
        role: u32,
        grid: u32,
        block: u32,
        shared: u32,
        args: &[u64],
        widths: &[u32],
    ) -> Result<(), i32> {
        let mut op = ChoiceOp {
            role,
            grid,
            block,
            shared,
            used: 0,
            reserved: 0,
            args: [0; 80],
        };
        for (&arg, &width) in args.iter().zip(widths) {
            let align = u64::from(width);
            op.used = ((u64::from(op.used) + align - 1) & !(align - 1)) as u32;
            let at = op.used as usize;
            op.args[at..at + width as usize].copy_from_slice(&arg.to_le_bytes()[..width as usize]);
            op.used += width;
        }
        let rc = unsafe { (self.emit)(self.context, &op) };
        if rc == 0 {
            Ok(())
        } else {
            Err(rc)
        }
    }
    fn op(
        &mut self,
        role: usize,
        grid: u32,
        block: u32,
        shared: u32,
        args: &[u64],
        widths: &[u32],
    ) -> Result<(), i32> {
        self.op_role(self.input.roles[role], grid, block, shared, args, widths)
    }
    fn copy(&mut self, dst: u64, src: u64, n: u32) -> Result<(), i32> {
        self.op(6, 1, 128, 0, &[dst, src, u64::from(n)], &[8, 8, 4])
    }
    fn zero(&mut self, dst: u64, n: u32) -> Result<(), i32> {
        self.copy(dst, self.h(self.layout.zero), n)
    }
    fn map(&mut self, dst: u64, table: u64, n: u32) -> Result<(), i32> {
        self.op(
            2,
            1,
            (n + 31) & !31,
            0,
            &[dst, table, u64::from(n)],
            &[8, 8, 4],
        )
    }
    fn patch(&mut self, dst: u64, pairs: u64, n: u32) -> Result<(), i32> {
        if n == 0 {
            return Ok(());
        }
        self.op(
            3,
            (n + 255) / 256,
            256,
            0,
            &[dst, pairs, u64::from(n)],
            &[8, 8, 4],
        )
    }
    fn count(&mut self, src: u64, n: u32, classes: u32, dst: u64) -> Result<(), i32> {
        self.zero(dst, classes)?;
        self.op(
            0,
            (n + 255) / 256,
            256,
            classes * 4,
            &[src, u64::from(n), u64::from(classes), dst],
            &[8, 8, 4, 8],
        )
    }
    fn scan(&mut self, n: u32) -> Result<(), i32> {
        self.op(
            1,
            1,
            (n + 31) & !31,
            0,
            &[
                self.d(self.layout.cnt),
                self.d(self.layout.off),
                self.d(self.layout.fill),
                self.d(self.layout.ts),
                self.d(self.layout.tiles),
                u64::from(n),
            ],
            &[8, 8, 8, 8, 8, 4],
        )
    }
    fn compose(&mut self) -> Result<(), i32> {
        let e = self.input.experts;
        let d = |at| self.d(at);
        let class = d(self.layout.class);
        let active = d(self.layout.active);
        let matrix = d(self.layout.matrix);
        let diagonal = d(self.layout.diagonal);
        let sparse = d(self.layout.sparse);
        let keys = d(self.layout.keys);
        let rank = d(self.layout.rank);
        let cost = d(self.layout.cost);
        let ranks = d(self.layout.ranks);
        let costs = d(self.layout.costs);
        let hist = d(self.layout.hist);
        let streamed = d(self.layout.streamed);
        let budget = d(self.layout.budget);
        let marker = d(self.layout.marker);
        let pairs = d(self.layout.pairs);
        let cnt = d(self.layout.cnt);
        let off = d(self.layout.off);
        let flags = d(self.layout.flags);
        self.copy(class, self.input.counts, e)?;
        self.map(class, self.h(self.layout.class_lut), e)?;
        self.patch(
            class,
            self.h(self.layout.out.cpu_patch),
            self.input.cpu_patches,
        )?;
        self.copy(active, self.input.counts, e)?;
        self.map(active, self.h(self.layout.active_lut), e)?;
        self.patch(
            active,
            self.h(self.layout.out.gpu_patch),
            self.input.gpu_patches,
        )?;
        self.count(active, e, 2, streamed)?;
        self.count(class, e, 9, hist)?;
        // Each class chooses a fixed row of tuples. Taking the diagonal
        // gives a UNIQUE class*E+Expert key, independent of atomic ordering.
        self.op(
            4,
            (e * e + 255) / 256,
            256,
            0,
            &[
                self.h(self.layout.tuples),
                u64::from(e),
                class,
                u64::from(e),
                matrix,
            ],
            &[8, 8, 8, 8, 8],
        )?;
        self.op(
            5,
            (e + 255) / 256,
            256,
            0,
            &[diagonal, matrix, u64::from(e), 1, u64::from(e + 1)],
            &[8, 8, 8, 4, 4],
        )?;
        self.zero(sparse, 18 * e)?;
        self.patch(sparse, diagonal, 2 * e)?;
        self.copy(keys, self.h(self.layout.strides), e)?;
        self.map(keys, diagonal, e)?; // One original scan is limited to 1024 threads. Carry the preceding
                                      // segment's sum in element zero, then scan E unique sparse keys.
        for weighted in 0..2u32 {
            for c in 0..9u32 {
                if c == 0 {
                    self.zero(cnt, 1)?;
                } else {
                    self.copy(cnt, off + u64::from(e + 1) * 4, 1)?;
                }
                self.copy(cnt + 4, sparse + u64::from(weighted * 9 * e + c * e) * 4, e)?;
                self.scan(e + 1)?;
                // Rank is exclusive; row cost is inclusive.
                self.copy(
                    (if weighted == 0 { ranks } else { costs }) + u64::from(c * e) * 4,
                    off + if weighted == 0 { 4 } else { 8 },
                    e,
                )?;
            }
        }
        self.copy(rank, keys, e)?;
        self.map(rank, ranks, e)?;
        self.copy(cost, keys, e)?;
        self.map(cost, costs, e)?;
        self.map(cost, self.h(self.layout.row_lut), e)?;
        self.count(cost, e, 2, budget)?;
        // take is a policy table prepared before routing. Both the number
        // streamed and the candidate cap remain GPU data.
        self.copy(cnt, hist, 1)?;
        self.copy(cnt + 4, streamed + 4, 1)?;
        self.map(cnt + 4, self.h(self.layout.out.take), 1)?;
        self.scan(2)?;
        self.map(off + 8, self.h(self.layout.clamp), 1)?;
        self.zero(marker, e + 1)?;
        // Sequential patches are essential: coincident boundaries must
        // overwrite the start, selecting an empty interval.
        self.copy(pairs, hist, 1)?;
        self.copy(pairs + 8, off + 8, 1)?;
        self.copy(pairs + 16, budget + 4, 1)?;
        // Constants 1,2,4 from the seeded tuples' fourth words.
        self.copy(
            pairs + 4,
            self.h(self.layout.tuples) + u64::from(e) * 16 + 12,
            1,
        )?;
        self.copy(
            pairs + 12,
            self.h(self.layout.tuples) + u64::from(2 * e) * 16 + 12,
            1,
        )?;
        self.copy(
            pairs + 20,
            self.h(self.layout.tuples) + u64::from(4 * e) * 16 + 12,
            1,
        )?;
        for i in 0..3 {
            self.patch(marker, pairs + i * 8, 1)?;
        }
        self.copy(cnt, marker, e)?;
        self.scan(e)?;
        self.map(rank, off + 4, e)?; // INCLUSIVE marker prefix
        self.map(rank, self.h(self.layout.marker_lut), e)?;
        self.copy(flags, rank, e)?;
        self.copy(flags + u64::from(e) * 4, streamed + 4, 1)
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_flash_choice_compose(
    input: *const ChoiceInput,
    context: *mut c_void,
    emit: Option<Emit>,
) -> i32 {
    if input.is_null() || emit.is_none() {
        return INVALID;
    }
    let input = &*input;
    let layout = match Layout::new(input.experts, input.entries) {
        Ok(l) => l,
        Err(e) => return e,
    };
    if input.cpu_patches > input.experts
        || input.gpu_patches > input.experts
        || input.host % 16 != 0
        || input.device % 16 != 0
        || input.counts % 4 != 0
        || input.host == 0
        || input.device == 0
        || input.counts == 0
        || input.host.checked_add(layout.out.host_bytes).is_none()
        || input.device.checked_add(layout.out.device_bytes).is_none()
    {
        return INVALID;
    }
    match (Composer {
        input,
        layout,
        context,
        emit: emit.unwrap(),
    })
    .compose()
    {
        Ok(()) => 0,
        Err(e) => e,
    }
}
#[cfg(test)]
#[path = "decision_tests.rs"]
mod tests;

#[path = "decision_rows.rs"]
mod rows;
