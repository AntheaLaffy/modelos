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
fn extent(data: &[u8], at: u64, count: u64, stride: u64) -> Result<u64> {
    let end = count
        .checked_mul(stride)
        .and_then(|n| at.checked_add(n))
        .ok_or(Error::Invalid)?;
    if at & 7 != 0 || end > data.len() as u64 {
        return Err(Error::Invalid);
    }
    end.checked_next_multiple_of(8).ok_or(Error::Invalid)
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
    const CONTEXT: usize = 16;
    const TEMPLATE: usize = 88;
    const QMD: usize = 152;
    const PUSH: usize = 544;
    const COUNTER: usize = 568;
    const FENCE: usize = 592;
    const FENCE_OF: usize = 616;
    const WAIT: usize = 624;
    const RANK: usize = 656;
    const BYTES: usize = 664;
    const END: usize = 688;

    fn put<T: Copy>(data: &mut [u8], at: usize, value: T) {
        let bytes =
            unsafe { core::slice::from_raw_parts(&value as *const T as *const u8, size_of::<T>()) };
        data[at..at + bytes.len()].copy_from_slice(bytes);
    }
    fn get<T: Copy>(data: &[u8], at: usize) -> T {
        record(data, at).unwrap()
    }
    /// One template of every table at one entry, with canonical addresses.
    fn image() -> std::vec::Vec<u8> {
        let mut d = std::vec![0u8; END];
        put(
            &mut d,
            0,
            Header {
                count: 1,
                templates: TEMPLATE as u32,
                context: CONTEXT as u32,
                reserved: 0,
            },
        );
        put(
            &mut d,
            CONTEXT,
            Context {
                local_window: 1 << 20,
                shared_window: 1 << 40,
                local_bytes: 4096,
                valid_bytes: 4096,
                pool_bytes: 4096,
                ..Context::default()
            },
        );
        put(
            &mut d,
            TEMPLATE,
            Wire {
                kind: PREFILL,
                rows: 1,
                counters: 1,
                reserved: 0,
                qmds: QMD as u32,
                qmd_count: 1,
                pushes: PUSH as u32,
                push_count: 1,
                counter: COUNTER as u32,
                fence: FENCE as u32,
                fence_of: FENCE_OF as u32,
                waits: WAIT as u32,
                wait_count: 1,
                ranks: RANK as u32,
                padding: [0; 2],
            },
        );
        put(
            &mut d,
            QMD,
            Qmd {
                source: 1 << 20,
                words: [0; 96],
            },
        );
        put(
            &mut d,
            PUSH,
            WirePush {
                bytes: BYTES as u32,
                reserved: 0,
                tail: 1 << 20,
                length: 20,
                value: 7,
            },
        );
        put(
            &mut d,
            COUNTER,
            Counter {
                source: 1 << 20,
                target: 0,
                bytes: 8,
                reserved: 0,
            },
        );
        put(
            &mut d,
            FENCE,
            Fence {
                cpu: 0,
                value: 0,
                width: 8,
                reserved: 0,
            },
        );
        put(
            &mut d,
            WAIT,
            Wait {
                producer: 0,
                consumer: 0,
                publication: 0,
                mode: 0,
                flag: 1 << 20,
                value: 1,
                reserved: 0,
            },
        );
        d
    }
    fn refused(edit: impl FnOnce(&mut std::vec::Vec<u8>)) -> bool {
        let mut d = image();
        edit(&mut d);
        matches!(Graphs::parse(&d, 0), Err(Error::Invalid))
    }
    fn edit_wire(d: &mut [u8], f: impl FnOnce(&mut Wire)) {
        let mut w: Wire = get(d, TEMPLATE);
        f(&mut w);
        put(d, TEMPLATE, w);
    }

    #[test]
    fn a_well_formed_directory_reads_back_every_record() {
        let d = image();
        let g = Graphs::parse(&d, 0).unwrap();
        assert_eq!(g.count(), 1);
        assert_eq!(g.context().unwrap().local_bytes, 4096);
        let t = g.get(0).unwrap();
        assert_eq!(t.kind(), PREFILL);
        assert_eq!(
            (t.qmds(), t.pushes(), t.counters(), t.waits()),
            (1, 1, 1, 1)
        );
        assert_eq!(t.qmd(0).unwrap().source, 1 << 20);
        let p = t.push(0).unwrap();
        assert_eq!((p.bytes.len(), p.value, p.tail), (20, 7, 1 << 20));
        assert_eq!(t.counter(0).unwrap().bytes, 8);
        assert_eq!(t.fence(0).unwrap().width, 8);
        assert_eq!(t.fence_of(0).unwrap(), 0);
        assert_eq!(t.wait(0).unwrap().flag, 1 << 20);
        assert_eq!(t.rank(0).unwrap(), 0);
        assert!(g.get(1).is_err());
        for r in [
            t.qmd(1).map(|_| ()),
            t.push(1).map(|_| ()),
            t.counter(1).map(|_| ()),
            t.fence(1).map(|_| ()),
            t.fence_of(1).map(|_| ()),
            t.wait(1).map(|_| ()),
            t.rank(1).map(|_| ()),
        ] {
            assert!(matches!(r, Err(Error::Invalid)));
        }
    }

    #[test]
    fn an_empty_context_is_missing_and_an_empty_directory_parses() {
        let mut d = image();
        put(
            &mut d,
            0,
            Header {
                count: 0,
                templates: TEMPLATE as u32,
                context: CONTEXT as u32,
                reserved: 0,
            },
        );
        put(&mut d, CONTEXT, Context::default());
        let g = Graphs::parse(&d, 0).unwrap();
        assert_eq!(g.count(), 0);
        assert!(matches!(g.context(), Err(Error::Missing)));
    }

    #[test]
    fn the_header_must_chain_context_and_templates_in_place() {
        assert!(refused(|d| d[12] = 1));
        assert!(refused(|d| d[8] = (CONTEXT + 8) as u8));
        assert!(refused(|d| d[4] = (TEMPLATE + 8) as u8));
        let d = image();
        assert!(Graphs::parse(&d, 4).is_err());
        assert!(Graphs::parse(&d[..TEMPLATE + 8], 0).is_err());
    }

    #[test]
    fn the_context_windows_must_be_canonical_and_ordered() {
        let edit = |f: fn(&mut Context)| {
            refused(|d| {
                let mut c: Context = get(d, CONTEXT);
                f(&mut c);
                put(d, CONTEXT, c);
            })
        };
        assert!(edit(|c| c.local_window = 0));
        assert!(edit(|c| c.local_window = (1 << 20) + 1));
        assert!(edit(|c| c.shared_window = c.local_window));
        assert!(edit(|c| c.shared_window = 1 << 57));
        assert!(edit(|c| c.local_bytes = 0));
        assert!(edit(|c| c.valid_bytes = (1 << 57) + 1));
        assert!(edit(|c| c.pool_bytes = 0));
    }

    #[test]
    fn a_template_names_tables_inside_the_file() {
        assert!(refused(|d| edit_wire(d, |w| w.kind = 5)));
        assert!(refused(|d| edit_wire(d, |w| w.rows = 0)));
        assert!(refused(|d| edit_wire(d, |w| w.counters = 0)));
        assert!(refused(|d| edit_wire(d, |w| w.qmd_count = 0)));
        assert!(refused(|d| edit_wire(d, |w| w.push_count = 0)));
        assert!(refused(|d| edit_wire(d, |w| w.qmds = END as u32)));
        assert!(refused(|d| edit_wire(d, |w| w.qmds = (QMD + 4) as u32)));
        assert!(refused(|d| edit_wire(d, |w| w.qmd_count = 2)));
        assert!(refused(|d| edit_wire(d, |w| w.pushes = u32::MAX - 7)));
        assert!(refused(|d| edit_wire(d, |w| w.wait_count = 3)));
        assert!(refused(|d| edit_wire(d, |w| w.ranks = (END - 4) as u32)));
    }

    #[test]
    fn qmd_counter_and_fence_records_keep_addresses_and_widths_valid() {
        assert!(refused(|d| put(
            d,
            QMD,
            Qmd {
                source: (1 << 20) + 128,
                words: [0; 96]
            }
        )));
        assert!(refused(|d| put(
            d,
            QMD,
            Qmd {
                source: 0,
                words: [0; 96]
            }
        )));
        let counter = |source: u64, bytes: u32| {
            move |d: &mut std::vec::Vec<u8>| {
                put(
                    d,
                    COUNTER,
                    Counter {
                        source,
                        target: 0,
                        bytes,
                        reserved: 0,
                    },
                )
            }
        };
        assert!(refused(counter(1 << 20, 0)));
        assert!(refused(counter((1 << 20) + 2, 8)));
        assert!(refused(counter(1 << 57, 4)));
        let fence = |width: u32| {
            move |d: &mut std::vec::Vec<u8>| {
                put(
                    d,
                    FENCE,
                    Fence {
                        cpu: 0,
                        value: 0,
                        width,
                        reserved: 0,
                    },
                )
            }
        };
        assert!(refused(fence(2)));
        assert!(refused(fence(16)));
        let mut d = image();
        put(
            &mut d,
            COUNTER,
            Counter {
                source: 1 << 20,
                target: 0,
                bytes: 4,
                reserved: 0,
            },
        );
        assert!(
            Graphs::parse(&d, 0).is_err(),
            "a width-8 fence over a 4-byte counter"
        );
        put(
            &mut d,
            FENCE,
            Fence {
                cpu: 0,
                value: 0,
                width: 4,
                reserved: 0,
            },
        );
        assert!(Graphs::parse(&d, 0).is_ok());
    }

    #[test]
    fn push_fence_rank_and_wait_indices_stay_inside_their_tables() {
        assert!(refused(|d| put(d, FENCE_OF, 1u32)));
        assert!(refused(|d| put(d, RANK, 1u32)));
        let wait = |f: fn(&mut Wait)| {
            refused(|d| {
                let mut w: Wait = get(d, WAIT);
                f(&mut w);
                put(d, WAIT, w);
            })
        };
        assert!(wait(|w| w.producer = 1));
        assert!(wait(|w| w.consumer = 1));
        assert!(wait(|w| w.publication = 1));
        assert!(wait(|w| w.flag = 0));
        assert!(wait(|w| w.flag = (1 << 20) + 2));
    }

    #[test]
    fn a_pushbuffer_is_whole_words_inside_the_file_with_an_aligned_tail() {
        let push = |bytes: u32, tail: u64, length: u32| {
            move |d: &mut std::vec::Vec<u8>| {
                put(
                    d,
                    PUSH,
                    WirePush {
                        bytes,
                        reserved: 0,
                        tail,
                        length,
                        value: 7,
                    },
                )
            }
        };
        assert!(refused(push(BYTES as u32, 1 << 20, 16)));
        assert!(refused(push(BYTES as u32, 1 << 20, 22)));
        assert!(refused(push(BYTES as u32, (1 << 20) + 8, 20)));
        assert!(refused(push(BYTES as u32, 0, 20)));
        assert!(refused(push(BYTES as u32 + 4, 1 << 20, 20)));
        assert!(refused(push(END as u32, 1 << 20, 20)));
        assert!(refused(push(u32::MAX, 1 << 20, 20)));
    }
}
