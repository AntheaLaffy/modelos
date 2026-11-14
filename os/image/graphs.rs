// SPDX-License-Identifier: MIT
//! Image-owned Program templates and patch points, independent of model shape.
//! Opaque original QMD/PB bytes are borrowed, never synthesized here.
use super::record;
use core::{ffi::c_void, mem::size_of, ptr};

#[repr(C)]
#[derive(Clone, Copy)]
struct Header { count: u32, templates: u32, context: u32, reserved: u32 }
#[repr(C)]
#[derive(Clone, Copy)]
struct Wire {
    kind: u32, rows: u32, counters: u32, reserved: u32,
    qmds: u32, qmd_count: u32, pushes: u32, push_count: u32,
    counter: u32, fence: u32, fence_of: u32, waits: u32,
    wait_count: u32, ranks: u32, padding: [u32; 2],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct WirePush { bytes: u32, reserved: u32, tail: u64, length: u32, value: u32 }
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Context {
    pub local_window: u64, pub shared_window: u64,
    pub local_bytes: u64, pub valid_bytes: u64, pub pool_bytes: u64,
    pub local_size_hi: u32, pub local_size_lo: u32, pub local_count: u32,
    pub qmd_version: u32, pub spa_version: u32, pub texture_version: u32,
    pub header_limit: u32, pub sampler_limit: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Qmd { source: u64, words: [u32; 96] }
#[repr(C)]
#[derive(Clone, Copy)]
struct Counter { source: u64, target: u64, bytes: u32, reserved: u32 }
#[repr(C)]
#[derive(Clone, Copy)]
struct Fence { cpu: u64, value: u64, width: u32, reserved: u32 }
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Wait { producer: u32, consumer: u32, publication: u32, mode: u32, flag: u64, value: u32, reserved: u32 }
#[repr(C)]
struct Push { bytes: *const u8, tail: u64, length: u32, value: u32 }
#[repr(C)]
struct Frame { qmds: *const Qmd, pushes: *const Push, qmd_count: u32, push_count: u32 }
#[repr(C)]
pub struct Template {
    kind: u32, rows: u32, counters: u32, source: *const Frame,
    counter: *const Counter, fence: *const Fence, fence_of: *const u32,
    waits: *const Wait, wait_count: u32, ranks: *const u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct View {
    context: *const Context, templates: *const Template,
    count: u32, max_publications: u32, max_counters: u32, max_waits: u32,
}
/// Mutable provider records remain behind its ABI; only their strides matter.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Abi { pub submissions: u32, pub fences: u32, pub counters: u32, pub waits: u32 }
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Workspace {
    pub tables: u64, pub submissions: u64, pub fences: u64, pub counters: u64,
    pub waits: u64, pub selected: u64, pub end: u64,
}
pub struct Graphs<'a> {
    data: &'a [u8], header: Header, end: u64, pushes: u64,
    publications: u32, counters: u32, waits: u32,
}
fn align(n: u64) -> Result<u64, i32> { n.checked_add(7).map(|n| n & !7).ok_or(-22) }
fn extent(data: &[u8], at: u64, count: u64, stride: u64) -> Result<u64, i32> {
    let end = count.checked_mul(stride).and_then(|n| at.checked_add(n)).ok_or(-22)?;
    if at & 7 != 0 || end > data.len() as u64 { return Err(-22); }
    align(end)
}
fn address(at: u64, bytes: u64, alignment: u64) -> bool {
    at != 0 && at & (alignment - 1) == 0 && at < 1 << 57 && bytes <= (1 << 57) - at
}
impl<'a> Graphs<'a> {
    pub fn parse(data: &'a [u8], at: u32) -> Result<Self, i32> {
        let h: Header = record(data, at as usize)?;
        if at & 7 != 0 || h.count == 0 || h.reserved != 0
            || u64::from(h.context) != u64::from(at) + size_of::<Header>() as u64
            || u64::from(h.templates) != u64::from(h.context) + size_of::<Context>() as u64 {
            return Err(-22);
        }
        let ctx: Context = record(data, h.context as usize)?;
        if !address(ctx.local_window, 1, 4096)
            || !address(ctx.shared_window, 1 << 32, 4096)
            || ctx.local_window >= ctx.shared_window
            || [ctx.local_bytes, ctx.valid_bytes, ctx.pool_bytes].iter().any(|&n| n == 0 || n > 1 << 57) {
            return Err(-22);
        }
        let mut g = Self { data, header: h, end: 0, pushes: 0, publications: 0, counters: 0, waits: 0 };
        let mut end = extent(data, u64::from(h.templates), u64::from(h.count), size_of::<Wire>() as u64)?;
        for i in 0..h.count {
            let w = g.template(i)?;
            if w.kind > 3 || w.rows == 0 || w.counters == 0 || w.qmd_count == 0 || w.push_count == 0
                || w.reserved != 0 || w.padding != [0; 2] { return Err(-22); }
            for k in 0..i {
                let prior = g.template(k)?;
                if prior.kind == w.kind && prior.rows == w.rows { return Err(-22); }
            }
            if u64::from(w.qmds) != end { return Err(-22); }
            end = extent(data, end, u64::from(w.qmd_count), size_of::<Qmd>() as u64)?;
            let mut previous = 0;
            for k in 0..w.qmd_count {
                let q: Qmd = record(data, w.qmds as usize + k as usize * size_of::<Qmd>())?;
                if !address(q.source, 384, 256) || q.source <= previous { return Err(-22); }
                previous = q.source;
            }
            if u64::from(w.pushes) != end { return Err(-22); }
            end = extent(data, end, u64::from(w.push_count), size_of::<WirePush>() as u64)?;
            if u64::from(w.counter) != end { return Err(-22); }
            end = extent(data, end, u64::from(w.counters), size_of::<Counter>() as u64)?;
            if u64::from(w.fence) != end { return Err(-22); }
            end = extent(data, end, u64::from(w.counters), size_of::<Fence>() as u64)?;
            previous = 0;
            for k in 0..w.counters {
                let c: Counter = record(data, w.counter as usize + k as usize * size_of::<Counter>())?;
                let f: Fence = record(data, w.fence as usize + k as usize * size_of::<Fence>())?;
                if c.source <= previous || !address(c.source, u64::from(c.bytes), 4) || c.bytes == 0
                    || c.target != 0 || c.reserved != 0 || f.cpu != 0 || f.reserved != 0
                    || ![4, 8].contains(&f.width) || f.width > c.bytes
                    || (f.width == 4 && f.value > u32::MAX as u64) { return Err(-22); }
                previous = c.source;
            }
            if u64::from(w.fence_of) != end { return Err(-22); }
            end = extent(data, end, u64::from(w.push_count), 4)?;
            for k in 0..w.push_count {
                let index: u32 = record(data, w.fence_of as usize + k as usize * 4)?;
                if index >= w.counters { return Err(-22); }
            }
            if u64::from(w.waits) != end { return Err(-22); }
            end = extent(data, end, u64::from(w.wait_count), size_of::<Wait>() as u64)?;
            if u64::from(w.ranks) != end { return Err(-22); }
            end = extent(data, end, u64::from(w.qmd_count), 4)?;
            for k in 0..w.qmd_count {
                let rank: u32 = record(data, w.ranks as usize + k as usize * 4)?;
                if rank >= w.qmd_count { return Err(-22); }
            }
            for k in 0..w.wait_count {
                let wait: Wait = record(data, w.waits as usize + k as usize * size_of::<Wait>())?;
                if wait.producer >= w.qmd_count || wait.consumer >= w.qmd_count
                    || wait.publication >= w.push_count || wait.mode > 1
                    || !address(wait.flag, 4, 4) || wait.value == 0 || wait.value >= 1 << 31 || wait.reserved != 0 { return Err(-22); }
                let producer: u32 = record(data, w.ranks as usize + wait.producer as usize * 4)?;
                let consumer: u32 = record(data, w.ranks as usize + wait.consumer as usize * 4)?;
                if producer >= consumer { return Err(-22); }
            }
            for k in 0..w.push_count {
                let p = g.push(w, k)?;
                if u64::from(p.bytes) != end || p.reserved != 0 || p.length < 20
                    || p.length & 3 != 0 || p.length / 4 >= 1 << 21
                    || !address(p.tail, 16, 16) { return Err(-22); }
                end = extent(data, end, u64::from(p.length), 1)?;
            }
            g.pushes = g.pushes.checked_add(u64::from(w.push_count)).ok_or(-22)?;
            g.publications = g.publications.max(w.push_count);
            g.counters = g.counters.max(w.counters);
            g.waits = g.waits.max(w.wait_count);
        }
        g.end = end;
        Ok(g)
    }
    fn template(&self, i: u32) -> Result<Wire, i32> {
        record(self.data, self.header.templates as usize + i as usize * size_of::<Wire>())
    }
    fn push(&self, w: Wire, i: u32) -> Result<WirePush, i32> {
        record(self.data, w.pushes as usize + i as usize * size_of::<WirePush>())
    }
    pub fn end(&self) -> u64 { self.end }
    fn tables_bytes(&self) -> Result<u64, i32> {
        u64::from(self.header.count).checked_mul((size_of::<Template>() + size_of::<Frame>()) as u64)
            .and_then(|n| self.pushes.checked_mul(size_of::<Push>() as u64).and_then(|p| n.checked_add(p))).ok_or(-22)
    }
    pub fn workspace(&self, at: u64, abi: Abi) -> Result<Workspace, i32> {
        if [abi.submissions, abi.fences, abi.counters, abi.waits].iter().any(|&n| n == 0 || n & 7 != 0)
            || abi.fences as usize != size_of::<Fence>() || abi.counters as usize != size_of::<Counter>() { return Err(-22); }
        let tables = align(at)?;
        let mut end = tables.checked_add(self.tables_bytes()?).ok_or(-22)?;
        let mut take = |count: u32, stride: u32| -> Result<u64, i32> {
            let at = end;
            end = align(at.checked_add(u64::from(count) * u64::from(stride)).ok_or(-22)?)?;
            Ok(at)
        };
        let submissions = take(self.publications, abi.submissions)?;
        let fences = take(self.counters, abi.fences)?;
        let counters = take(self.counters, abi.counters)?;
        let waits = take(self.waits, abi.waits)?;
        let selected = take(self.waits, abi.waits)?;
        end = end.checked_add(63).map(|n| n & !63).ok_or(-22)?;
        if end > isize::MAX as u64 { return Err(-22); }
        Ok(Workspace { tables, submissions, fences, counters, waits, selected, end })
    }
    /// Reify only pointer tables in private charged RAM; source bytes stay immutable.
    unsafe fn bind(&self, storage: *mut u8, bytes: u64) -> Result<View, i32> {
        let required = self.tables_bytes()?;
        if storage.is_null() || storage as usize & 7 != 0 || self.data.as_ptr() as usize & 7 != 0
            || bytes != required || required > isize::MAX as u64
            || (storage as usize).checked_add(required as usize).is_none() { return Err(-22); }
        let source_start = self.data.as_ptr() as usize;
        let target = storage as usize;
        if target < source_start + self.data.len() && source_start < target + required as usize { return Err(-22); }
        let templates = storage.cast::<Template>();
        let frames = templates.add(self.header.count as usize).cast::<Frame>();
        let mut pushes = frames.add(self.header.count as usize).cast::<Push>();
        for i in 0..self.header.count {
            let w = self.template(i)?;
            let first = pushes;
            for k in 0..w.push_count {
                let p = self.push(w, k)?;
                ptr::write(pushes, Push { bytes: self.data.as_ptr().add(p.bytes as usize),
                    tail: p.tail, length: p.length, value: p.value });
                pushes = pushes.add(1);
            }
            let frame = frames.add(i as usize);
            ptr::write(frame, Frame { qmds: self.data.as_ptr().add(w.qmds as usize).cast(),
                pushes: first, qmd_count: w.qmd_count, push_count: w.push_count });
            ptr::write(templates.add(i as usize), Template {
                kind: w.kind, rows: w.rows, counters: w.counters, source: frame,
                counter: self.data.as_ptr().add(w.counter as usize).cast(),
                fence: self.data.as_ptr().add(w.fence as usize).cast(),
                fence_of: self.data.as_ptr().add(w.fence_of as usize).cast(),
                waits: self.data.as_ptr().add(w.waits as usize).cast(),
                wait_count: w.wait_count, ranks: self.data.as_ptr().add(w.ranks as usize).cast(),
            });
        }
        Ok(View { context: self.data.as_ptr().add(self.header.context as usize).cast(),
            templates, count: self.header.count, max_publications: self.publications,
            max_counters: self.counters, max_waits: self.waits })
    }
}
/// # Safety
/// Stable immutable raw, private disjoint aligned storage, disjoint writable out.
/// The owner keeps both backing Objects through the Program's last fence.
#[no_mangle]
pub unsafe extern "C" fn mos_image_graph_bind(raw: *const c_void, bytes: u64,
    storage: *mut c_void, storage_bytes: u64, out: *mut View) -> i32 {
    if raw.is_null() || out.is_null() || bytes > isize::MAX as u64 { return -22; }
    let input = core::slice::from_raw_parts(raw.cast::<u8>(), bytes as usize);
    let value = super::directory::Directory::parse(input)
        .and_then(|image| image.graphs.bind(storage.cast(), storage_bytes));
    match value { Ok(view) => { out.write(view); 0 }, Err(error) => error }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn image_graph_wire_and_pointer_abi() {
        assert_eq!(size_of::<Header>(), 16);
        assert_eq!(size_of::<Wire>(), 64);
        assert_eq!(size_of::<Context>(), 72);
        assert_eq!(size_of::<Qmd>(), 392);
        assert_eq!(size_of::<WirePush>(), 24);
        assert_eq!(size_of::<Template>(), 72);
        assert_eq!(size_of::<Frame>(), 24);
        assert_eq!(size_of::<Push>(), 24);
        assert_eq!(size_of::<View>(), 32);
        assert_eq!(size_of::<Workspace>(), 56);
        assert_eq!(size_of::<Abi>(), 16);
    }
}
