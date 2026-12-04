// SPDX-License-Identifier: MIT
//! Shared actual ObjectMemory/PageTables CPU fixture; no hardware evidence.
#[path = "../../tools/native_input.rs"]
pub mod source_input;
extern crate std;
use self::std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    vec,
    vec::Vec,
};
use modelos_core::{
    gpu::page_tables::{Hardware, Mapping, PageTables, Quiescent},

    memory::{self, Kind, Location, ObjectMemory, Range, Tier},
};
#[cfg(test)]
mod paths {
    extern crate std;
    include!("paths.rs");
}
#[derive(Default)]
struct Mmu {
    words: BTreeMap<u64, u64>,
    ready: bool,
}
impl Hardware for Mmu {
    type Fence = u64;
    fn read(&mut self, p: Location) -> memory::Result<u64> {
        Ok(*self.words.get(&p.address).unwrap_or(&0))
    }
    fn write(&mut self, p: Location, v: u64) -> memory::Result<()> {
        self.words.insert(p.address, v);
        Ok(())
    }
    fn flush(&mut self) -> memory::Result<()> {
        Ok(())
    }
    fn invalidate(&mut self, _: Location) -> memory::Result<u64> {
        Ok(1)
    }
    fn completed(&mut self, _: &u64) -> memory::Result<bool> {
        Ok(self.ready)
    }
}
pub struct Owner {
    pub memory: ObjectMemory<{ modelos_core::platform::objects::OBJECTS }, { modelos_core::platform::objects::RANGES }>,
    tables: PageTables<2048>,
    hw: Mmu,
    q: Quiescent,
}
impl Owner {
    pub fn new() -> Self {
        let mut memory = ObjectMemory::new(19);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 0x100000,
                    // Automatic prompt chunks also map their coherent routed
                    // output here. This is emulated allocator capacity only.
                    bytes: 4 << 30,
                },
            )
            .unwrap();
        memory
            .add_range(
                Tier::Vram,
                Range {
                    address: 2 << 20,
                    bytes: 40 << 30,
                },
            )
            .unwrap();
        Self {
            memory,
            tables: PageTables::new_in(
                Location {
                    tier: Tier::Ram,
                    address: 0x1000,
                },
                Range {
                    address: 0x10000,
                    bytes: (1 << 47) - 0x10000,
                },
                Tier::Ram,
            ),
            hw: Mmu::default(),
            q: unsafe { Quiescent::after_work_fence() },
        }
    }
    pub fn map(&mut self, va: u64, bytes: u64) -> Mapping {
        self.map_in(Tier::Vram, va, bytes)
    }
    pub fn map_in(&mut self, tier: Tier, va: u64, bytes: u64) -> Mapping {
        let bytes = (bytes + 4095) & !4095;
        let id = self
            .memory
            .allocate(Kind::Program, tier, bytes, 2 << 20)
            .unwrap();
        self.map_object(id, va)
    }
    /// Map an already allocated real Object without a second allocator/copy.
    pub fn map_object(&mut self, id: memory::ObjectId, va: u64) -> Mapping {
        self.hw.ready = false;
        let p = self
            .tables
            .map(&mut self.memory, &mut self.hw, id, va, &self.q)
            .unwrap();
        let (e, p) = p.finish(&mut self.tables, &mut self.hw).err().unwrap();
        assert_eq!(e, memory::Error::Busy);
        self.hw.ready = true;
        p.finish(&mut self.tables, &mut self.hw).ok().unwrap()
    }
    /// A class arena's existing bank alias, backed by a part of its Object.
    pub fn part(&mut self, m: &Mapping, offset: u64, bytes: u64, va: u64) -> Mapping {
        self.hw.ready = true;
        let pending = unsafe { self
            .tables
            .map_part(
                &mut self.memory,
                &mut self.hw,
                m.object(),
                offset,
                bytes,
                va) }
            .unwrap();
        pending.finish(&mut self.tables, &mut self.hw).ok().unwrap()
    }
    pub fn alias(&mut self, m: &Mapping, va: u64) -> Mapping {
        self.hw.ready = true;
        let pending = self
            .tables
            .map(&mut self.memory, &mut self.hw, m.object(), va, &self.q)
            .unwrap();
        pending.finish(&mut self.tables, &mut self.hw).ok().unwrap()
    }
    pub fn unmap(&mut self, m: Mapping) {
        let pending = self
            .tables
            .unmap(&mut self.memory, &mut self.hw, m, &self.q)
            .ok()
            .unwrap();
        pending
            .finish(&mut self.tables, &mut self.hw)
            .ok()
            .unwrap()
            .release(&mut self.memory);
    }
    pub fn retire(&mut self, m: Mapping) {
        let id = m.object();
        self.unmap(m);
        self.memory.free(id).unwrap();
    }
}
pub fn preparation(storage: modelos_core::model::program::SlotStorage<'_>) -> modelos_core::model::PreparationSlot<'_> {
    modelos_core::model::PreparationSlot {
        storage, rows: &mut [], descriptor_source: &mut [], push: &mut [],
        readback: &mut [], signal: &mut [], relocations: &mut [], extra: &mut [],
    }
}
/// Current production declarations over the retained, unchanged source banks.
#[cfg(test)]
pub fn current(path: &str) -> (u64, [modelos_core::image::FileRange; 3], Vec<u8>, Vec<u8>) {
    use modelos_core::image::{FileRange, Part};
    let mut f = File::open(path).unwrap();
    #[cfg(test)]
    let _lease = paths::image_lease();
    let size = f.metadata().unwrap().len();
    let (directory, _) = paths::image_directory(std::path::Path::new(path));
    let native = directory.native.unwrap();
    let start = native.programs().map(|p| p.unwrap().offset).min().unwrap();
    let end = native.programs().map(|p| { let p = p.unwrap(); p.offset + p.bytes }).max().unwrap();
    let programs = FileRange { offset: start, bytes: end - start };
    let ranges = [directory.tensors.extent(0).unwrap(), directory.tensors.extent(1).unwrap(), programs];
    let raw = directory.part(Part::Live).unwrap().unwrap().to_vec();
    let mut data = vec![0; programs.bytes as usize];
    f.seek(SeekFrom::Start(programs.offset)).unwrap();
    f.read_exact(&mut data).unwrap();
    (size, ranges, raw, data)
}

/// Retire the emulated snapshot copy through its accepted Step.
#[allow(dead_code)]
pub fn snapshot_copy_step(
    ticket: modelos_core::step::Ticket,
) -> (modelos_core::step::Step<'static>, modelos_core::step::Completion) {
    let result = complete_step(ticket.step, &[]);
    assert_eq!(result.1.ticket, ticket);
    result
}

/// An accepted modeled Device Op and its completion through the actual Step.
pub fn complete_step(
    id: u64,
    batch: &[modelos_core::Work],
) -> (modelos_core::step::Step<'_>, modelos_core::step::Completion) {
    use modelos_core::{
        step::{Completion, Node, Op, Posted, Step, Ticket},
        Device, Result, Work,
    };

    struct CopyDevice(Option<Ticket>);
    impl Device for CopyDevice {
        fn post(&mut self, ticket: Ticket, _: &Op<'_>, _: &[Work]) -> Result<Posted> {
            assert!(self.0.replace(ticket).is_none());
            Ok(Posted::Accepted)
        }

        fn poll(&mut self) -> Result<Option<Completion>> {
            Ok(self.0.take().map(|ticket| Completion {
                ticket,
                result: Ok(()),
                busy_ns: 0,
            }))
        }
    }

    let nodes = [Node {
        device: 0,
        op: Op::Gpu,
        after: 0,
    }];
    let mut step = Step::new(id, &nodes, batch).unwrap();
    let mut device = CopyDevice(None);
    assert_eq!(step.post_ready(&mut [&mut device]), Ok(1));
    let completion = device.poll().unwrap().unwrap();
    step.complete(0, completion).unwrap();
    (step, completion)
}

/// Seed a reservation's actual Version through the fenced state interface.
#[allow(dead_code)]
pub fn publish_kv(
    lease: &modelos_core::memory::KvReservation,
    position: u32,
    tokens: &[i32],
    keep: u32,
) {
    use modelos_core::{
        memory::state::commit_batch,
        model::program::next_id,
        Work,
    };

    let batch = [Work {
        handle: lease.handle(),
        request: lease.request(),
        position,
        count: u32::try_from(tokens.len()).unwrap(),
        token: 0,
    }];
    let id = next_id(0).unwrap();
    lease.begin_write(id, position);
    let (step, _) = complete_step(id, &batch);
    let Some(done) = (unsafe { step.retirement() }) else {
        panic!("the modeled KV writer must complete");
    };
    let record = lease.commit_item(&done, tokens, keep);
    unsafe { commit_batch(&record, 1) };
    unsafe { lease.release_writer_after_fence() };
}

/// Retain the recorder's real mapped commands through the common device port.
pub unsafe fn submission<'a>(
    storage: &modelos_core::gpu::program::Storage<'a>,
    recording: modelos_core::gpu::program::Recording,
    mappings: &'a [&'a Mapping],
) -> modelos_core::Result<modelos_core::gpu::execution::Submission<'a>> {
    Ok(modelos_core::gpu::execution::Submission::new(
        storage.push.head(recording.words as u64 * 4),
        storage.signal_cpu, storage.value, mappings,
    ))
}

/// Compile through the public Sequence and seal the actual relocation trace.
pub fn record<'a>(
    storage: &mut Option<modelos_core::gpu::program::Storage<'a>>,
    workers: &[&modelos_core::gpu::program::CoherentFlag<'_>],
    emit: impl FnOnce(&mut modelos_core::gpu::program::Sequence<'_>) -> modelos_core::gpu::Result<Vec<modelos_core::gpu::program::CopySlot>>,
) -> modelos_core::gpu::Result<(modelos_core::gpu::program::Recording, modelos_core::gpu::program::Storage<'a>, Vec<modelos_core::gpu::program::CopySlot>)> {
    use modelos_core::gpu::program::RelocationSlot;
    let held = storage.as_mut().unwrap();
    let mut sites = vec![core::mem::MaybeUninit::uninit(); held.descriptor_bytes.len()/256 + held.push_words.len()/6 + 1024];
    let mut sequence = held.record(RelocationSlot::initialize(&mut sites), workers);
    let copies = emit(&mut sequence)?;
    let recorded = sequence.finish_template()?;
    assert!(!recorded.relocations.is_empty());
    let recording = recorded.recording;
    Ok((recording, storage.take().unwrap(), copies))
}

pub fn module_info<'a>(source: modelos_core::image::Program<'a>, payload: modelos_core::image::ProgramPayload<'a>) -> modelos_core::image::modules::upload::ModuleInfo<'a> {
    use modelos_core::image::modules::upload::{Layout, ModuleInfo};
    let mut info = [ModuleInfo::new(source, 0)];
    Layout::for_image(&mut info, payload).unwrap();
    info[0]
}
