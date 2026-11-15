// SPDX-License-Identifier: MIT
//! Image-owned Program templates and patch points, independent of model shape.
//! Opaque original QMD/PB bytes are borrowed, never synthesized here.
use super::record;
use core::mem::size_of;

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
pub struct Qmd { pub source: u64, pub words: [u32; 96] }
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Counter { pub source: u64, pub target: u64, pub bytes: u32, reserved: u32 }
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Fence { pub cpu: u64, pub value: u64, pub width: u32, reserved: u32 }
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Wait { pub producer: u32, pub consumer: u32, pub publication: u32, pub mode: u32, pub flag: u64, pub value: u32, reserved: u32 }
/// A borrowed original pushbuffer; commands are not a private pointer table.
pub struct Push<'a> { pub bytes: &'a [u8], pub tail: u64, pub value: u32 }
pub struct Template<'a> { data: &'a [u8], wire: Wire }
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
        if i >= self.header.count { return Err(-22); }
        record(self.data, self.header.templates as usize + i as usize * size_of::<Wire>())
    }
    fn push(&self, w: Wire, i: u32) -> Result<WirePush, i32> {
        record(self.data, w.pushes as usize + i as usize * size_of::<WirePush>())
    }
    pub fn end(&self) -> u64 { self.end }
    pub fn count(&self) -> u32 { self.header.count }
    pub fn context(&self) -> Result<Context, i32> { record(self.data, self.header.context as usize) }
    pub fn get(&self, index: u32) -> Result<Template<'a>, i32> {
        Ok(Template { data: self.data, wire: self.template(index)? })
    }
}
impl<'a> Template<'a> {
    pub fn kind(&self) -> u32 { self.wire.kind }
    pub fn rows(&self) -> u32 { self.wire.rows }
    pub fn qmds(&self) -> u32 { self.wire.qmd_count }
    pub fn pushes(&self) -> u32 { self.wire.push_count }
    pub fn counters(&self) -> u32 { self.wire.counters }
    pub fn waits(&self) -> u32 { self.wire.wait_count }
    pub fn qmd(&self,index:u32)->Result<Qmd,i32> {
        if index>=self.qmds(){return Err(-22);}
        record(self.data,self.wire.qmds as usize+index as usize*size_of::<Qmd>())
    }
    pub fn push(&self,index:u32)->Result<Push<'a>,i32> {
        if index>=self.pushes(){return Err(-22);}
        let p:WirePush=record(self.data,self.wire.pushes as usize+index as usize*size_of::<WirePush>())?;
        let bytes=self.data.get(p.bytes as usize..p.bytes as usize+p.length as usize).ok_or(-22)?;
        Ok(Push { bytes,tail:p.tail,value:p.value })
    }
    pub fn counter(&self,index:u32)->Result<Counter,i32> {
        if index>=self.counters(){return Err(-22);}
        record(self.data,self.wire.counter as usize+index as usize*size_of::<Counter>())
    }
    pub fn fence(&self,index:u32)->Result<Fence,i32> {
        if index>=self.counters(){return Err(-22);}
        record(self.data,self.wire.fence as usize+index as usize*size_of::<Fence>())
    }
    pub fn fence_of(&self,index:u32)->Result<u32,i32> {
        if index>=self.pushes(){return Err(-22);}
        record(self.data,self.wire.fence_of as usize+index as usize*4)
    }
    pub fn wait(&self,index:u32)->Result<Wait,i32> {
        if index>=self.waits(){return Err(-22);}
        record(self.data,self.wire.waits as usize+index as usize*size_of::<Wait>())
    }
    pub fn rank(&self,index:u32)->Result<u32,i32> {
        if index>=self.qmds(){return Err(-22);}
        record(self.data,self.wire.ranks as usize+index as usize*4)
    }
}
#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    /// One Template wire over a buffer holding `count` Wait records, enough to
    /// drive `waits::cuts` without the whole layout chain `parse` checks.
    fn template_with_waits(waits: &[Wait]) -> std::vec::Vec<u8> {
        let mut bytes = std::vec![0u8; size_of::<Wire>() + waits.len() * size_of::<Wait>()];
        let wire = Wire {
            kind: 0, rows: 1, counters: 1, reserved: 0,
            qmds: 0, qmd_count: 1, pushes: 0, push_count: 1,
            counter: 0, fence: 0, fence_of: 0,
            waits: size_of::<Wire>() as u32,
            wait_count: waits.len() as u32,
            ranks: 0, padding: [0; 2],
        };
        // Safety: `Wire` is plain data and the buffer is exactly its size.
        unsafe {
            core::ptr::copy_nonoverlapping(
                &wire as *const Wire as *const u8,
                bytes.as_mut_ptr(),
                size_of::<Wire>(),
            );
        }
        for (i, w) in waits.iter().enumerate() {
            // Safety: same, inside the allocated tail.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    w as *const Wait as *const u8,
                    bytes.as_mut_ptr().add(size_of::<Wire>() + i * size_of::<Wait>()),
                    size_of::<Wait>(),
                );
            }
        }
        bytes
    }

    #[test]
    fn a_templates_waits_become_cuts_in_image_order() {
        let waits = [
            Wait { producer: 0, consumer: 1, publication: 0, mode: 0, flag: 0x1000, value: 1, reserved: 0 },
            Wait { producer: 1, consumer: 2, publication: 0, mode: 1, flag: 0x2000, value: 7, reserved: 0 },
        ];
        let bytes = template_with_waits(&waits);
        let template = Template { data: &bytes, wire: record(&bytes, 0).unwrap() };
        let mut cuts = [crate::gpu::waits::Cut { producer: 9, consumer: 9, flag: 0, value: 0, mode: 9 }; 4];
        let count = crate::gpu::waits::cuts(&template, &mut cuts).unwrap();
        assert_eq!(count, 2);
        assert_eq!((cuts[0].producer, cuts[0].consumer, cuts[0].mode, cuts[0].value), (0, 1, 0, 1));
        assert_eq!(cuts[0].flag, 0x1000);
        assert_eq!((cuts[1].producer, cuts[1].consumer, cuts[1].mode, cuts[1].value), (1, 2, 1, 7));
        assert_eq!(cuts[2].mode, 9, "only the first `count` slots are written");
    }

    #[test]
    fn cuts_refuses_a_slice_too_small_for_the_waits() {
        let waits = [
            Wait { producer: 0, consumer: 1, publication: 0, mode: 0, flag: 0x1000, value: 1, reserved: 0 },
            Wait { producer: 1, consumer: 2, publication: 0, mode: 0, flag: 0x2000, value: 2, reserved: 0 },
        ];
        let bytes = template_with_waits(&waits);
        let template = Template { data: &bytes, wire: record(&bytes, 0).unwrap() };
        let mut cuts = [crate::gpu::waits::Cut { producer: 0, consumer: 0, flag: 0, value: 0, mode: 0 }; 1];
        assert_eq!(crate::gpu::waits::cuts(&template, &mut cuts), Err(crate::gpu::Error::Bounds));
    }

    #[test]
    fn original_graph_wire_stays_unchanged() {
        assert_eq!(size_of::<Header>(),16); assert_eq!(size_of::<Wire>(),64);
        assert_eq!(size_of::<Context>(),72); assert_eq!(size_of::<Qmd>(),392);
        assert_eq!(size_of::<WirePush>(),24); assert_eq!(size_of::<Wait>(),32);
    }
}
