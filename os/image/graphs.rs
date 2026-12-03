// SPDX-License-Identifier: MIT
//! Image-owned Program templates and patch points, independent of model shape.
//! Opaque original QMD/PB bytes are borrowed, never synthesized here. An Image
//! using registered kernels alone may leave Context to the activation owner.
use super::record;
use super::{Error, Result};
use core::{mem::size_of, ptr};

#[repr(C)]
#[derive(Clone, Copy)]
struct Header {
    count: u32,
    templates: u32,
    context: u32,
    producer: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Wire {
    kind: u32,
    rows: u32,
    counters: u32,
    patch_before: u32,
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
    inputs: u32,
    input_count: u32,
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
    qmds: &'a [[u8; size_of::<Qmd>()]],
    pushes: &'a [[u8; size_of::<WirePush>()]],
    waits: &'a [[u8; size_of::<Wait>()]],
}
#[derive(Clone, Copy)]
pub struct Graphs<'a> {
    data: &'a [u8],
    header: Header,
    templates: &'a [[u8; size_of::<Wire>()]],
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
// Called only after parse has bounded the table; byte arrays need no alignment.
fn table<const N: usize>(data: &[u8], at: u32, count: u32) -> &[[u8; N]] {
    data[at as usize..][..count as usize * N].as_chunks().0
}
impl<'a> Graphs<'a> {
    pub fn parse(data: &'a [u8], at: u32) -> Result<Self> {
        let h: Header = unsafe { record(data, at as u64) }?;
        unsafe { record::<Context>(data, h.context as u64) }?;
        if h.producer > 1 { return Err(Error::Invalid); }
        extent(data, u64::from(h.templates), u64::from(h.count), size_of::<Wire>() as u64)?;
        let mut g = Self {
            data,
            header: h,
            templates: table(data, h.templates, h.count),
            pushes: 0,
            publications: 0,
            counters: 0,
            waits: 0,
        };
        // Per template: every table it names lies inside the directory.
        for i in 0..h.count {
            let w: Wire = unsafe { ptr::read_unaligned(g.templates[i as usize].as_ptr().cast()) };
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
            table(w.inputs, w.input_count, 24)?;
            for index in 0..w.input_count {
                let input: [u32; 6] = unsafe { record(data, w.inputs as u64 + index as u64 * 24) }?;
                table(input[3], input[4], 1)?;
                if input[2] < 0x380 || input[4] < 0x380
                    || input[2] as u64 + 8 > u64::from(input[4])
                    || 0x380 + u64::from(input[5]) > u64::from(input[4]) {
                    return Err(Error::Invalid);
                }
            }
            for bytes in self::table::<{ size_of::<WirePush>() }>(data, w.pushes, w.push_count) {
                let p: WirePush = unsafe { ptr::read_unaligned(bytes.as_ptr().cast()) };
                extent(data, u64::from(p.bytes), u64::from(p.length), 1)?;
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
    /// Image configuration: composition by default, captured windows when selected.
    pub fn captured(&self) -> bool { self.header.producer == 1 }
    pub fn count(&self) -> u32 {
        self.header.count
    }
    /// Original replay Context, or Missing when the activation leases windows.
    pub fn context(&self) -> Result<Context> {
        let context = unsafe { record(self.data, self.header.context as u64) }?;
        if context == Context::default() {
            return Err(Error::Missing);
        }
        Ok(context)
    }
    pub fn get(&self, index: u32) -> Result<Template<'a>> {
        let bytes = self.templates.get(index as usize).ok_or(Error::Invalid)?;
        let wire: Wire = unsafe { ptr::read_unaligned(bytes.as_ptr().cast()) };
        Ok(Template { data: self.data, wire,
            qmds: table(self.data, wire.qmds, wire.qmd_count),
            pushes: table(self.data, wire.pushes, wire.push_count),
            waits: table(self.data, wire.waits, wire.wait_count),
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
    /// QMD consuming the inserted outputs, qmds() for the tail, or MAX for none.
    pub fn patch_before(&self) -> u32 { self.wire.patch_before }
    pub fn qmds(&self) -> u32 {
        self.wire.qmd_count
    }
    pub fn pushes(&self) -> u32 {
        self.wire.push_count
    }
    pub fn waits(&self) -> u32 {
        self.wire.wait_count
    }
    pub fn qmd(&self, index: u32) -> Qmd {
        unsafe { ptr::read_unaligned(self.qmds[index as usize].as_ptr().cast()) }
    }
    pub fn push(&self, index: u32) -> Push<'a> {
        let p: WirePush = unsafe { ptr::read_unaligned(self.pushes[index as usize].as_ptr().cast()) };
        Push {
            bytes: &self.data[p.bytes as usize..][..p.length as usize],
            tail: p.tail,
            value: p.value,
        }
    }
    pub fn wait(&self, index: u32) -> Wait {
        unsafe { ptr::read_unaligned(self.waits[index as usize].as_ptr().cast()) }
    }
    pub fn inputs(&self) -> u32 { self.wire.input_count }
    /// Declared QMD, Live role, pointer offset and original CB0 bytes.
    pub fn input(&self, index: u32) -> Result<(u32, u32, usize, &'a [u8], usize)> {
        let [qmd, role, parameter, at, bytes, parameters]: [u32; 6] =
            unsafe { record(self.data, self.wire.inputs as u64 + index as u64 * 24) }?;
        Ok((qmd, role, parameter as usize, &self.data[at as usize..][..bytes as usize], parameters as usize))
    }
    pub fn rank(&self, index: u32) -> Result<u32> {
        unsafe { record(self.data, self.wire.ranks as u64 + index as u64 * 4) }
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
        unsafe { record(data, at as u64) }.unwrap()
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
                producer: 0,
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
                patch_before: 1,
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
                inputs: 0,
                input_count: 0,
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
        assert_eq!(t.patch_before(), t.qmds());
        assert_eq!((t.qmds(), t.pushes(), t.waits()), (1, 1, 1));
        assert!(std::panic::catch_unwind(|| t.qmd(t.qmds())).is_err());
        assert!(std::panic::catch_unwind(|| t.push(t.pushes())).is_err());
        assert_eq!(t.qmd(0).source, 1 << 20);
        let p = t.push(0);
        assert_eq!((p.bytes.len(), p.value, p.tail), (20, 7, 1 << 20));
        assert_eq!(t.wait(0).flag, 1 << 20);
        assert_eq!(t.rank(0).unwrap(), 0);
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
                producer: 0,
            },
        );
        put(&mut d, CONTEXT, Context::default());
        let g = Graphs::parse(&d, 0).unwrap();
        assert_eq!(g.count(), 0);
        assert!(matches!(g.context(), Err(Error::Missing)));
    }

    #[test]
    fn the_header_is_inside_the_file() {
        let d = image();
        assert!(Graphs::parse(&d, 4).is_err());
        assert!(Graphs::parse(&d[..TEMPLATE + 8], 0).is_err());
    }

    #[test]
    fn a_template_names_tables_inside_the_file() {
        assert!(refused(|d| edit_wire(d, |w| w.qmds = END as u32)));
        assert!(refused(|d| edit_wire(d, |w| w.qmds = (QMD + 4) as u32)));
        assert!(refused(|d| edit_wire(d, |w| w.qmd_count = 2)));
        assert!(refused(|d| edit_wire(d, |w| w.pushes = u32::MAX - 7)));
        assert!(refused(|d| edit_wire(d, |w| w.wait_count = 3)));
        assert!(refused(|d| edit_wire(d, |w| w.ranks = (END - 4) as u32)));
    }

    #[test]
    fn a_pushbuffer_lies_inside_the_file() {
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
        assert!(refused(push(BYTES as u32 + 4, 1 << 20, 20)));
        assert!(refused(push(END as u32, 1 << 20, 20)));
        assert!(refused(push(u32::MAX, 1 << 20, 20)));
    }
}
