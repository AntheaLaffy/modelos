// SPDX-License-Identifier: MIT
//! Image-owned Program templates and patch points, independent of model shape.
//! Opaque original QMD/PB bytes are borrowed, never synthesized here. An Image
//! using registered kernels alone may leave Context to the activation owner.
use super::record;
use super::{Error, Result};
use core::mem::size_of;

#[repr(C)]
#[derive(Clone, Copy)]
struct Header {
    count: u32,
    templates: u32,
    context: u32,
    reserved: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Wire {
    kind: u32,
    rows: u32,
    counters: u32,
    reserved: u32,
    qmds: u32,
    qmd_count: u32,
    pushes: u32,
    push_count: u32,
    counter: u32,
    fence: u32,
    fence_of: u32,
    waits: u32,
    wait_count: u32,
    ranks: u32,
    padding: [u32; 2],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct WirePush {
    bytes: u32,
    reserved: u32,
    tail: u64,
    length: u32,
    value: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Context {
    pub local_window: u64,
    pub shared_window: u64,
    pub local_bytes: u64,
    pub valid_bytes: u64,
    pub pool_bytes: u64,
    pub local_size_hi: u32,
    pub local_size_lo: u32,
    pub local_count: u32,
    pub qmd_version: u32,
    pub spa_version: u32,
    pub texture_version: u32,
    pub header_limit: u32,
    pub sampler_limit: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qmd {
    pub source: u64,
    pub words: [u32; 96],
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Counter {
    pub source: u64,
    pub target: u64,
    pub bytes: u32,
    reserved: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Fence {
    pub cpu: u64,
    pub value: u64,
    pub width: u32,
    reserved: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Wait {
    pub producer: u32,
    pub consumer: u32,
    pub publication: u32,
    pub mode: u32,
    pub flag: u64,
    pub value: u32,
    reserved: u32,
}
/// A borrowed original pushbuffer; commands are not a private pointer table.
#[derive(Clone, Copy)]
pub struct Push<'a> {
    pub bytes: &'a [u8],
    pub tail: u64,
    pub value: u32,
}
#[derive(Clone, Copy)]
pub struct Template<'a> {
    data: &'a [u8],
    wire: Wire,
}
#[derive(Clone, Copy)]
pub struct Graphs<'a> {
    data: &'a [u8],
    header: Header,
    pushes: u64,
    publications: u32,
    counters: u32,
    waits: u32,
}
fn align(n: u64) -> Result<u64> {
    n.checked_add(7).map(|n| n & !7).ok_or(Error::Invalid)
}
fn extent(data: &[u8], at: u64, count: u64, stride: u64) -> Result<u64> {
    let end = count
        .checked_mul(stride)
        .and_then(|n| at.checked_add(n))
        .ok_or(Error::Invalid)?;
    if at & 7 != 0 || end > data.len() as u64 {
        return Err(Error::Invalid);
    }
    align(end)
}
fn address(at: u64, bytes: u64, alignment: u64) -> bool {
    at != 0 && at & (alignment - 1) == 0 && at < 1 << 57 && bytes <= (1 << 57) - at
}
impl<'a> Graphs<'a> {
    pub fn parse(data: &'a [u8], at: u32) -> Result<Self> {
        let h: Header = record(data, at as usize)?;
        if at & 7 != 0
            || h.reserved != 0
            || u64::from(h.context) != u64::from(at) + size_of::<Header>() as u64
            || u64::from(h.templates) != u64::from(h.context) + size_of::<Context>() as u64
        {
            return Err(Error::Invalid);
        }
        let ctx: Context = record(data, h.context as usize)?;
        if (h.count != 0 || ctx != Context::default())
            && (!address(ctx.local_window, 1, 4096)
                || !address(ctx.shared_window, 1 << 32, 4096)
                || ctx.local_window >= ctx.shared_window
                || [ctx.local_bytes, ctx.valid_bytes, ctx.pool_bytes]
                    .iter()
                    .any(|&n| n == 0 || n > 1 << 57))
        {
            return Err(Error::Invalid);
        }
        let mut g = Self {
            data,
            header: h,
            pushes: 0,
            publications: 0,
            counters: 0,
            waits: 0,
        };
        extent(
            data,
            u64::from(h.templates),
            u64::from(h.count),
            size_of::<Wire>() as u64,
        )?;
        // Per template: every table it names lies inside the directory, its
        // indices stay inside their own tables and its addresses are canonical.
        for i in 0..h.count {
            let w = g.template(i)?;
            if w.kind > 4 || w.rows == 0 || w.counters == 0 || w.qmd_count == 0 || w.push_count == 0
            {
                return Err(Error::Invalid);
            }
            let table = |at: u32, count: u32, stride: usize| {
                extent(data, u64::from(at), u64::from(count), stride as u64)
            };
            table(w.qmds, w.qmd_count, size_of::<Qmd>())?;
            table(w.pushes, w.push_count, size_of::<WirePush>())?;
            table(w.counter, w.counters, size_of::<Counter>())?;
            table(w.fence, w.counters, size_of::<Fence>())?;
            table(w.fence_of, w.push_count, 4)?;
            table(w.waits, w.wait_count, size_of::<Wait>())?;
            table(w.ranks, w.qmd_count, 4)?;
            for k in 0..w.qmd_count {
                let q: Qmd = record(data, w.qmds as usize + k as usize * size_of::<Qmd>())?;
                if !address(q.source, 384, 256) {
                    return Err(Error::Invalid);
                }
            }
            for k in 0..w.counters {
                let c: Counter =
                    record(data, w.counter as usize + k as usize * size_of::<Counter>())?;
                let f: Fence = record(data, w.fence as usize + k as usize * size_of::<Fence>())?;
                if !address(c.source, u64::from(c.bytes), 4)
                    || c.bytes == 0
                    || ![4, 8].contains(&f.width)
                    || f.width > c.bytes
                {
                    return Err(Error::Invalid);
                }
            }
            for k in 0..w.push_count {
                let index: u32 = record(data, w.fence_of as usize + k as usize * 4)?;
                let p = g.push(w, k)?;
                if index >= w.counters
                    || p.length < 20
                    || p.length & 3 != 0
                    || !address(p.tail, 16, 16)
                {
                    return Err(Error::Invalid);
                }
                extent(data, u64::from(p.bytes), u64::from(p.length), 1)?;
            }
            for k in 0..w.qmd_count {
                let rank: u32 = record(data, w.ranks as usize + k as usize * 4)?;
                if rank >= w.qmd_count {
                    return Err(Error::Invalid);
                }
            }
            for k in 0..w.wait_count {
                let wait: Wait = record(data, w.waits as usize + k as usize * size_of::<Wait>())?;
                if wait.producer >= w.qmd_count
                    || wait.consumer >= w.qmd_count
                    || wait.publication >= w.push_count
                    || !address(wait.flag, 4, 4)
                {
                    return Err(Error::Invalid);
                }
            }
            g.pushes = g
                .pushes
                .checked_add(u64::from(w.push_count))
                .ok_or(Error::Invalid)?;
            g.publications = g.publications.max(w.push_count);
            g.counters = g.counters.max(w.counters);
            g.waits = g.waits.max(w.wait_count);
        }
        Ok(g)
    }
    fn template(&self, i: u32) -> Result<Wire> {
        if i >= self.header.count {
            return Err(Error::Invalid);
        }
        record(
            self.data,
            self.header.templates as usize + i as usize * size_of::<Wire>(),
        )
    }
    fn push(&self, w: Wire, i: u32) -> Result<WirePush> {
        record(
            self.data,
            w.pushes as usize + i as usize * size_of::<WirePush>(),
        )
    }
    pub fn count(&self) -> u32 {
        self.header.count
    }
    /// Original replay Context, or Missing when the activation leases windows.
    pub fn context(&self) -> Result<Context> {
        let context = record(self.data, self.header.context as usize)?;
        if context == Context::default() {
            return Err(Error::Missing);
        }
        Ok(context)
    }
    pub fn get(&self, index: u32) -> Result<Template<'a>> {
        Ok(Template {
            data: self.data,
            wire: self.template(index)?,
        })
    }
}
/// The template kinds, in the wire order `kernels/capture/image/
/// program_templates.py` writes them: `KINDS.index(kind)`. A template
/// carries the number, so a reader names it rather than comparing to 0.
pub const WINDOW: u32 = 0;
pub const WINDOW_SLOTS: u32 = 1;
pub const DRAFT_PROMPT: u32 = 2;
pub const DRAFT: u32 = 3;
pub const PREFILL: u32 = 4;

impl<'a> Template<'a> {
    /// The kind's wire number; compare with the constants above.
    pub fn kind(&self) -> u32 {
        self.wire.kind
    }
    pub fn rows(&self) -> u32 {
        self.wire.rows
    }
    pub fn qmds(&self) -> u32 {
        self.wire.qmd_count
    }
    pub fn pushes(&self) -> u32 {
        self.wire.push_count
    }
    pub fn counters(&self) -> u32 {
        self.wire.counters
    }
    pub fn waits(&self) -> u32 {
        self.wire.wait_count
    }
    pub fn qmd(&self, index: u32) -> Result<Qmd> {
        if index >= self.qmds() {
            return Err(Error::Invalid);
        }
        record(
            self.data,
            self.wire.qmds as usize + index as usize * size_of::<Qmd>(),
        )
    }
    pub fn push(&self, index: u32) -> Result<Push<'a>> {
        if index >= self.pushes() {
            return Err(Error::Invalid);
        }
        let p: WirePush = record(
            self.data,
            self.wire.pushes as usize + index as usize * size_of::<WirePush>(),
        )?;
        let bytes = self
            .data
            .get(p.bytes as usize..p.bytes as usize + p.length as usize)
            .ok_or(Error::Invalid)?;
        Ok(Push {
            bytes,
            tail: p.tail,
            value: p.value,
        })
    }
    pub fn counter(&self, index: u32) -> Result<Counter> {
        if index >= self.counters() {
            return Err(Error::Invalid);
        }
        record(
            self.data,
            self.wire.counter as usize + index as usize * size_of::<Counter>(),
        )
    }
    pub fn fence(&self, index: u32) -> Result<Fence> {
        if index >= self.counters() {
            return Err(Error::Invalid);
        }
        record(
            self.data,
            self.wire.fence as usize + index as usize * size_of::<Fence>(),
        )
    }
    pub fn fence_of(&self, index: u32) -> Result<u32> {
        if index >= self.pushes() {
            return Err(Error::Invalid);
        }
        record(self.data, self.wire.fence_of as usize + index as usize * 4)
    }
    pub fn wait(&self, index: u32) -> Result<Wait> {
        if index >= self.waits() {
            return Err(Error::Invalid);
        }
        record(
            self.data,
            self.wire.waits as usize + index as usize * size_of::<Wait>(),
        )
    }
    pub fn rank(&self, index: u32) -> Result<u32> {
        if index >= self.qmds() {
            return Err(Error::Invalid);
        }
        record(self.data, self.wire.ranks as usize + index as usize * 4)
    }
}
#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    #[test]
    fn original_graph_wire_stays_unchanged() {
        assert_eq!(size_of::<Header>(), 16);
        assert_eq!(size_of::<Wire>(), 64);
        assert_eq!(size_of::<Context>(), 72);
        assert_eq!(size_of::<Qmd>(), 392);
        assert_eq!(size_of::<WirePush>(), 24);
        assert_eq!(size_of::<Wait>(), 32);
    }
}
