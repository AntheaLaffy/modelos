// SPDX-License-Identifier: MIT
//! Shared actual ObjectMemory/PageTables CPU fixture; no hardware evidence.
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
    image::NativeHeader,
    memory::{self, Kind, Location, ObjectMemory, Range, Tier},
};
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
    pub memory: ObjectMemory<1024, 2048>,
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
            )
            .unwrap(),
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
        let pending = self
            .tables
            .map_part(
                &mut self.memory,
                &mut self.hw,
                m.object(),
                offset,
                bytes,
                va,
                &self.q,
            )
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
            .finish(&mut self.memory, &mut self.tables, &mut self.hw)
            .ok()
            .unwrap();
    }
    pub fn retire(&mut self, m: Mapping) {
        let id = m.object();
        self.unmap(m);
        self.memory.free(id).unwrap();
    }
}
pub fn current(path: &str) -> (NativeHeader, Vec<u8>, Vec<u8>) {
    let mut f = File::open(path).unwrap();
    let size = f.metadata().unwrap().len();
    let mut h = [0; 4096];
    f.read_exact(&mut h).unwrap();
    let h = NativeHeader::parse(&h, size).unwrap();
    let mut read = |r: modelos_core::image::FileRange| {
        let mut data = vec![0; r.bytes as usize];
        f.seek(SeekFrom::Start(r.offset)).unwrap();
        f.read_exact(&mut data).unwrap();
        data
    };
    (h, read(h.directory()), read(h.programs()))
}

/// Retire the emulated snapshot copy through its accepted Step.
#[allow(dead_code)]
pub fn snapshot_copy_step(
    ticket: modelos_core::step::Ticket,
) -> (modelos_core::step::Step<'static, 1>, modelos_core::step::Completion) {
    let result = complete_step(ticket.step, &[]);
    assert_eq!(result.1.ticket, ticket);
    result
}

/// An accepted modeled Device Op and its completion through the actual Step.
pub fn complete_step(
    id: u64,
    batch: &[modelos_core::Work],
) -> (modelos_core::step::Step<'_, 1>, modelos_core::step::Completion) {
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
        op: Op::Gpu {
            program: 1,
            segment: 0,
            bindings: id,
        },
        after: &[],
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
        memory::state::{commit, KeptRows, StepWrites, WriteIntent, WriteKind},
        model::program::StepId,
        Work,
    };

    let batch = [Work {
        handle: lease.handle(),
        request: lease.request(),
        position,
        count: u32::try_from(tokens.len()).unwrap(),
        token: 0,
    }];
    let intents = [WriteIntent {
        work: batch[0],
        lease,
        tokens,
        kind: WriteKind::Private,
    }];
    let id = StepId::reserve_after(0).unwrap();
    let mut writes = StepWrites::begin(&id, &intents).unwrap();
    let (step, _) = complete_step(id.get(), &batch);
    let Some(done) = (unsafe { step.retirement() }) else {
        panic!("the modeled KV writer must complete");
    };
    assert!(done.succeeded());
    commit(
        &done,
        &mut writes,
        &[KeptRows { handle: lease.handle(), count: keep }],
    )
    .unwrap();
}
