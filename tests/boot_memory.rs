// SPDX-License-Identifier: MIT
//! Actual canonical Memory allocator/pins over original system catalogue data.
//! No payload reads, CPU mappings, device DMA/bootstrap or Ready are simulated
//! as successful here: this scope proves reservations and rollback only.
use modelos_core::{
    image::{
        boot_memory::{Scope, Slot},
        BootCatalogue, BootRamSource,
    },
    memory::{self, Kind, Location, ObjectMemory, Range, Tier},
};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
};
#[path = "support/paths.rs"]
mod paths;
fn p32(b: &mut [u8], n: usize, x: u32) {
    b[n..n + 4].copy_from_slice(&x.to_le_bytes());
}
fn p64(b: &mut [u8], n: usize, x: u64) {
    b[n..n + 8].copy_from_slice(&x.to_le_bytes());
}
fn crc(b: &[u8]) -> u32 {
    let mut c = !0u32;
    for x in b {
        c ^= *x as u32;
        for _ in 0..8 {
            c = (c >> 1) ^ (0xedb88320u32 & (c & 1).wrapping_neg());
        }
    }
    !c
}
fn sign(b: &mut [u8]) {
    p32(b, 12, 0);
    let c = crc(b);
    p32(b, 12, c);
}
fn catalogue(arenas: usize) -> (Vec<u8>, u64) {
    let bytes = (32 + 3 * 40 + arenas * 24).div_ceil(512) * 512;
    let mut b = vec![0; bytes];
    b[..8].copy_from_slice(b"MOSGPU01");
    p32(&mut b, 8, 5);
    p32(&mut b, 16, 3);
    p32(&mut b, 20, arenas as u32);
    p32(&mut b, 24, bytes as u32);
    p32(&mut b, 28, 40);
    for (i, (kind, device, physical, n, sector)) in [
        (4, 0, 0x10000000, 513, bytes as u64 / 512),
        (1, 0, 0x11000000, 512, bytes as u64 / 512 + 2),
        (6, 1, 0, 4096, 0),
    ]
    .into_iter()
    .enumerate()
    {
        let at = 32 + i * 40;
        p32(&mut b, at, kind);
        p32(&mut b, at + 4, device);
        p64(&mut b, at + 8, physical);
        p64(&mut b, at + 16, n);
        p64(&mut b, at + 24, sector);
    }
    for i in 0..arenas {
        let at = 32 + 120 + i * 24;
        p64(&mut b, at, 0x100000 + i as u64 * 8192);
        p64(&mut b, at + 8, 4096);
        p32(&mut b, at + 16, 4);
    }
    sign(&mut b);
    (b, bytes as u64 + 1536)
}
fn add<const O: usize, const R: usize>(m: &mut ObjectMemory<O, R>, c: &BootCatalogue<'_>) {
    for i in 0..c.ram_count().unwrap() {
        m.add_range(Tier::Ram, c.ram(i).unwrap().range).unwrap();
    }
}
#[test]
fn registered_graph_keeps_an_empty_program_descriptor_without_a_ram_owner() {
    use modelos_core::image::ModelSource;
    let (mut raw, capacity) = catalogue(0);
    p32(&mut raw, 16, 5);
    for (i, kind, bytes, source) in [(3, 7, 0, 0), (4, 8, 4096, 2)] {
        let at = 32 + i * 40;
        p32(&mut raw, at, kind);
        p32(&mut raw, at + 4, 3);
        p64(&mut raw, at + 16, bytes);
        p64(&mut raw, at + 24, if kind == 7 { 2 } else { 1 });
        p32(&mut raw, at + 36, source);
    }
    sign(&mut raw);
    let c = BootCatalogue::parse(&raw, capacity).unwrap();
    assert_eq!(c.model_count(), 2);
    assert_eq!(c.ram_count().unwrap(), 2);
    let ModelSource::Graph {
        programs,
        initializer,
        source_device,
    } = c.model(1).unwrap()
    else {
        panic!("registered graph descriptor");
    };
    // An empty interval also has no overlap when its marker lies inside the
    // initializer. No Program read or reservation is created at that marker.
    assert_eq!((programs.bytes, programs.sector), (0, 2));
    assert_eq!(
        (initializer.bytes, initializer.sector, source_device),
        (4096, 1, 2)
    );
    // Only the optional external Program payload is empty; an empty model
    // initializer or internal bootstrap remains invalid.
    for at in [32 + 4 * 40 + 16, 32 + 16] {
        let mut bad = raw.clone();
        p64(&mut bad, at, 0);
        sign(&mut bad);
        assert!(BootCatalogue::parse(&bad, capacity).is_err());
    }
}

#[test]
fn dynamic_original_extents_exceed_old_header_and_request_counts() {
    let (b, capacity) = catalogue(513);
    let c = BootCatalogue::parse(&b, capacity).unwrap();
    assert!(b.len() > 8192);
    assert_eq!(BootCatalogue::header_bytes(&b[..32], capacity), Ok(b.len()));
    assert_eq!(c.ram_count(), Ok(515));
    assert_eq!(c.model_count(), 1);
    assert_eq!(c.bootstrap().unwrap().physical, 0x10000000);
    let mut m = ObjectMemory::<1024, 1024>::new(11);
    add(&mut m, &c);
    let mut slots: Vec<_> = (0..c.ram_count().unwrap()).map(|_| Slot::FREE).collect();
    let scope = Scope::import(&mut m, c, &mut slots).ok().unwrap();
    assert_eq!(scope.len(), 515);
    assert!(scope.complete());
    let text = scope.catalogue().tokenizer().unwrap();
    assert_eq!(text.kind, 1);
    assert_eq!(text.device, 0);
    assert_eq!(text.bytes, 512);
    assert_ne!(text, scope.catalogue().bootstrap().unwrap());
    assert_eq!(
        scope.descriptor(513).unwrap().source,
        BootRamSource::Segment(0)
    );
    assert_eq!(scope.descriptor(513).unwrap().range.bytes, 1024);
    let object = scope.object(&m, 513).unwrap();
    assert_eq!(scope.lease(513).unwrap().object(), object.id);
    assert_eq!(m.free(object.id), Err(memory::Error::Busy));
    assert!(matches!(
        m.begin_move(object.id, Tier::Ram, 512),
        Err(memory::Error::Busy)
    ));
    let accounted = m.stats(Tier::Ram).allocated_bytes;
    assert_eq!(accounted, 513 * 4096 + 1024 + 512);
    let slots = scope.retire(&mut m).ok().unwrap();
    assert_eq!(slots.len(), 515);
    assert_eq!(m.stats(Tier::Ram).allocated_bytes, 0);
    println!("515 SAME-table objects/pins; {}B exact header; {}B reserved including padded last sector; no model DMA",b.len(),accounted);
}
#[test]
fn partial_collision_returns_only_its_own_pins_and_preserves_foreign_object() {
    let (b, capacity) = catalogue(3);
    let c = BootCatalogue::parse(&b, capacity).unwrap();
    let mut m = ObjectMemory::<16, 32>::new(12);
    add(&mut m, &c);
    let foreign = m
        .import(Kind::Program, Tier::Ram, c.ram(1).unwrap().range)
        .unwrap();
    let before = m.stats(Tier::Ram).allocated_bytes;
    let mut slots: Vec<_> = (0..c.ram_count().unwrap()).map(|_| Slot::FREE).collect();
    let (e, scope) = Scope::import(&mut m, c, &mut slots).err().unwrap();
    assert_eq!(e, memory::Error::NoSpace);
    assert_eq!(scope.len(), 1);
    assert!(!scope.complete());
    assert!(scope.lease(0).is_err());
    assert_eq!(m.stats(Tier::Ram).allocated_bytes, before + 4096);
    scope.retire(&mut m).ok().unwrap();
    assert_eq!(m.stats(Tier::Ram).allocated_bytes, before);
    assert_eq!(m.get(foreign).unwrap().id, foreign);
    m.free(foreign).unwrap();
}
#[test]
fn wrong_table_or_last_external_reader_keeps_exact_remaining_owner() {
    let (b, capacity) = catalogue(1);
    let c = BootCatalogue::parse(&b, capacity).unwrap();
    let mut m = ObjectMemory::<16, 32>::new(13);
    add(&mut m, &c);
    let mut slots: Vec<_> = (0..c.ram_count().unwrap()).map(|_| Slot::FREE).collect();
    let scope = Scope::import(&mut m, c, &mut slots).ok().unwrap();
    let id = scope.object(&m, 2).unwrap().id;
    let extra = m.pin(id).unwrap();
    let mut foreign = ObjectMemory::<16, 32>::new(99);
    let (_, scope) = scope.retire(&mut foreign).err().unwrap();
    assert_eq!(m.free(id), Err(memory::Error::Busy));
    let (e, scope) = scope.retire(&mut m).err().unwrap();
    assert_eq!(e, memory::Error::Busy);
    assert_eq!(scope.len(), 3);
    assert_eq!(m.free(id), Err(memory::Error::Busy));
    m.unpin(extra).unwrap();
    scope.retire(&mut m).ok().unwrap();
    assert_eq!(m.stats(Tier::Ram).allocated_bytes, 0);
    assert!(m.get(id).is_err());
}
#[test]
fn whole_geometry_kind_and_padded_sector_overlap_refuse_before_import() {
    for mode in 0..2 {
        let (mut b, capacity) = catalogue(2);
        if mode == 0 {
            p32(&mut b, 32 + 120 + 24 + 16, 99);
        } else {
            p64(&mut b, 32 + 120, 0x10000000 + 600);
            p64(&mut b, 32 + 120 + 8, 64);
        }
        sign(&mut b);
        let c = BootCatalogue::parse(&b, capacity).unwrap();
        let mut m = ObjectMemory::<16, 32>::new(14);
        m.add_range(
            Tier::Ram,
            Range {
                address: 0x100000,
                bytes: 0x12000000,
            },
        )
        .unwrap();
        let before = m.stats(Tier::Ram);
        let mut slots: Vec<_> = (0..c.ram_count().unwrap()).map(|_| Slot::FREE).collect();
        let (e, scope) = Scope::import(&mut m, c, &mut slots).err().unwrap();
        assert_eq!(e, memory::Error::Invalid);
        assert!(scope.is_empty());
        scope.retire(&mut m).ok().unwrap();
        assert_eq!(m.stats(Tier::Ram), before);
    }
    let (b, capacity) = catalogue(1);
    assert!(BootCatalogue::header_bytes(&b[..31], capacity).is_err());
    assert!(BootCatalogue::header_bytes(&b[..32], b.len() as u64 - 1).is_err());
}
#[test]
fn canonical_current_system_image_reserves_ram_but_not_external_model_disks() {
    let Ok(path) = std::env::var("MODELOS_SYSTEM_IMAGE") else {
        eprintln!("set MODELOS_SYSTEM_IMAGE to select the canonical current system Image; actual-header check not run");
        return;
    };
    let mut f = File::open(path).unwrap();
    let mut capacity = f.metadata().unwrap().len();
    let mut prefix = [0u8; 32];
    f.read_exact(&mut prefix).unwrap();
    let mut base = 0;
    if &prefix[..8] != b"MOSGPU01" {
        f.seek(SeekFrom::Start(512)).unwrap();
        let mut primary = [0u8; 512];
        f.read_exact(&mut primary).unwrap();
        let h = modelos_core::image::gpt::Header::parse(&primary, capacity, 512).unwrap();
        let mut array = vec![0u8; h.entry_bytes()];
        f.seek(SeekFrom::Start(h.entry_read().address)).unwrap();
        f.read_exact(&mut array).unwrap();
        let part = h.image(&array).unwrap();
        base = part.range().address;
        capacity = part.range().bytes;
        f.seek(SeekFrom::Start(base)).unwrap();
        f.read_exact(&mut prefix).unwrap();
    }
    let n = BootCatalogue::header_bytes(&prefix, capacity).unwrap();
    let mut bytes = vec![0; n];
    f.seek(SeekFrom::Start(base)).unwrap();
    f.read_exact(&mut bytes).unwrap();
    let c = BootCatalogue::parse(&bytes, capacity).unwrap();
    let count = c.ram_count().unwrap();
    let models = c.model_count();
    let mut cursor = modelos_core::image::loading::NativeSources::new();
    let mut selected = Vec::new();
    while let Some((index, source)) = cursor.next(&c).unwrap() {
        assert!(matches!(
            source,
            modelos_core::image::ModelSource::Native { .. }
        ));
        assert!(selected.iter().all(|(old, _)| *old != index));
        selected.push((index, source));
    }
    assert_eq!(
        selected.len(),
        modelos_core::image::loading::NativeSources::count(&c).unwrap()
    );
    assert_eq!(
        selected.len(),
        2,
        "the actual selected canonical inputs contain two Native Images"
    );
    assert!(cursor.next(&c).unwrap().is_none());
    let mut m = ObjectMemory::<64, 128>::new(15);
    add(&mut m, &c);
    let mut slots: Vec<_> = (0..count).map(|_| Slot::FREE).collect();
    let scope = Scope::import(&mut m, c, &mut slots).ok().unwrap();
    assert!(scope.complete());
    let allocated = m.stats(Tier::Ram).allocated_bytes;
    assert_eq!(m.objects().count(), count);
    scope.retire(&mut m).ok().unwrap();
    assert_eq!(m.stats(Tier::Ram).allocated_bytes, 0);
    println!("actual current system catalogue {}B: {} RAM owners / {}B / {} external models, no payload/boot qualification",n,count,allocated,models);
}

use modelos_core::{
    disk::{BlockQueue, DiskDevice},
    engine::{Device, Posted, Status, Step},
};
use std::{cell::RefCell, collections::BTreeMap, rc::Rc};
struct Io {
    source: Vec<u8>,
    targets: BTreeMap<u64, Vec<u8>>,
    active: Option<(u64, u64, u32)>,
    busy: bool,
    wait: bool,
    posted: usize,
}
#[derive(Clone)]
struct Queue(Rc<RefCell<Io>>);
// This is CPU DMA simulation only. The Device/Step/Move and canonical Memory
// pins are real code; no actual NVMe controller, DMA or CPU mapping is claimed.
impl BlockQueue for Queue {
    fn validate(&self, source: u64, bytes: u64) -> modelos_core::Result<()> {
        if source
            .checked_add(bytes)
            .is_some_and(|end| end <= self.0.borrow().source.len() as u64)
        {
            Ok(())
        } else {
            Err(modelos_core::Error::Invalid)
        }
    }
    fn max_bytes(&self, _: u64, _: Location, _: u32) -> u32 {
        512
    }
    fn post(&mut self, source: u64, destination: Location, bytes: u32) -> modelos_core::Result<Posted> {
        let mut s = self.0.borrow_mut();
        if s.busy {
            s.busy = false;
            return Ok(Posted::Busy);
        }
        assert!(s.active.is_none());
        s.active = Some((source, destination.address, bytes));
        s.wait = true;
        s.posted += 1;
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> modelos_core::Result<Option<modelos_core::Result<()>>> {
        let mut s = self.0.borrow_mut();
        if s.wait {
            s.wait = false;
            return Ok(None);
        }
        let Some((source, destination, bytes)) = s.active.take() else {
            return Ok(None);
        };
        let data = s.source[source as usize..source as usize + bytes as usize].to_vec();
        let (base, target) = s
            .targets
            .iter_mut()
            .find(|(base, buf)| {
                destination >= **base && destination + bytes as u64 <= **base + buf.len() as u64
            })
            .unwrap();
        let offset = (destination - *base) as usize;
        target[offset..offset + data.len()].copy_from_slice(&data);
        Ok(Some(Ok(())))
    }
}
#[test]
fn original_payloads_use_one_disk_device_and_exact_whole_step_fences() {
    let (mut b, _) = catalogue(1);
    // Explicit simulated DMA/CPU alias over a logical payload spanning three
    // CRC polls. Padding is transferred and retained but never checksummed.
    let data_bytes = 8193usize;
    p64(&mut b, 32 + 16, data_bytes as u64);
    let payload_sector = b.len() as u64 / 512;
    p64(&mut b, 32 + 40 + 24, payload_sector + 17);
    let pattern: Vec<u8> = (0..data_bytes).map(|i| (i % 251) as u8).collect();
    p32(&mut b, 32 + 32, crc(&pattern));
    p32(&mut b, 32 + 40 + 32, crc(&vec![0x37; 512]));
    sign(&mut b);
    let capacity = b.len() as u64 + 18 * 512;
    let c = BootCatalogue::parse(&b, capacity).unwrap();
    let mut m = ObjectMemory::<16, 32>::new(16);
    add(&mut m, &c);
    m.add_range(
        Tier::Disk,
        Range {
            address: 0,
            bytes: capacity,
        },
    )
    .unwrap();
    let source = m
        .import(
            Kind::Program,
            Tier::Disk,
            Range {
                address: 0,
                bytes: capacity,
            },
        )
        .unwrap();
    let pin = m.pin(source).unwrap();
    let mut slots: Vec<_> = (0..c.ram_count().unwrap()).map(|_| Slot::FREE).collect();
    let scope = Scope::import(&mut m, c, &mut slots).ok().unwrap();
    assert_eq!(scope.payload_count(), Ok(2));
    let first = unsafe { scope.payload(&m, &pin, 0, 83) }.unwrap();
    let second = unsafe { scope.payload(&m, &pin, 1, 83) }.unwrap();
    assert_eq!(first.objects().0, source);
    assert_eq!(m.free(first.objects().1), Err(memory::Error::Busy));
    assert_eq!(m.free(source), Err(memory::Error::Busy));
    assert!(unsafe { scope.payload(&m, &pin, 2, 83) }.is_err());
    assert!(unsafe { scope.payload(&m, &pin, 0, 0) }.is_err());
    let mut data = vec![0xcc; capacity as usize];
    let offset = first.segment().sector as usize * 512;
    for (i, x) in data[offset..offset + data_bytes].iter_mut().enumerate() {
        *x = (i % 251) as u8;
    }
    let second_offset = second.segment().sector as usize * 512;
    data[second_offset..second_offset + 512].fill(0x37);
    let mut targets = BTreeMap::new();
    for i in 1..3 {
        let o = scope.object(&m, i).unwrap();
        targets.insert(o.location.address, vec![0xa5; o.bytes as usize]);
    }
    let io = Rc::new(RefCell::new(Io {
        source: data,
        targets,
        active: None,
        busy: true,
        wait: false,
        posted: 0,
    }));
    let mut device = DiskDevice::new(Queue(io.clone()), 4096).unwrap();
    let nodes = [first.node(0), second.node(0)];
    let mut step = Step::<2>::new(83, &nodes, &[]).unwrap();
    let empty = Step::<2>::new(83, &[], &[]).unwrap();
    assert!(first.fenced(&empty, 0, 0).is_err());
    assert_eq!(step.post_ready(&mut [&mut device]), Ok(1));
    assert!(first.fenced(&step, 0, 0).is_err());
    let mut first_fenced = false;
    for _ in 0..100 {
        if let Some(c) = device.poll().unwrap() {
            let op = c.ticket.op;
            step.complete(0, c).unwrap();
            if op == 0 {
                assert_ne!(step.status(), Status::Complete);
                assert!(first.fenced(&step, 0, 0).is_err());
                first_fenced = true;
            }
        }
        step.post_ready(&mut [&mut device]).unwrap();
        if step.status() == Status::Complete {
            break;
        }
    }
    assert!(first_fenced);
    assert_eq!(step.status(), Status::Complete);
    assert!(first.fenced(&step, 1, 0).is_err());
    assert!(first.fenced(&step, 0, 1).is_err());
    let fenced = first.fenced(&step, 0, 0).unwrap();
    assert_eq!(fenced.transferred_bytes(), 8704);
    assert_eq!(fenced.segment().bytes, data_bytes as u64);
    assert_eq!(fenced.object(), first.objects().1);
    assert_eq!(io.borrow().posted, 18);
    let dest = scope.object(&m, 1).unwrap().location.address;
    assert_eq!(
        &io.borrow().targets[&dest][..data_bytes],
        &io.borrow().source[offset..offset + data_bytes]
    );
    assert!(io.borrow().targets[&dest][data_bytes..]
        .iter()
        .all(|v| *v == 0xcc));
    // Unsafe coherent aliases below are SIMULATED by this CPU queue's target
    // Vec, not physical DMA, a mapped kernel address or a GPU boot proof.
    let cpu_owner = io.borrow();
    let cpu = &cpu_owner.targets[&dest];
    assert!(unsafe {
        first
            .fenced(&step, 0, 0)
            .unwrap()
            .checking(&m, &cpu[..data_bytes])
    }
    .is_err());
    let wrong = ObjectMemory::<16, 32>::new(999);
    assert!(unsafe { first.fenced(&step, 0, 0).unwrap().checking(&wrong, cpu) }.is_err());
    let mut checking = unsafe { fenced.checking(&m, cpu) }.unwrap();
    checking = checking.finish().err().unwrap();
    assert_eq!(checking.advance(), Ok(false));
    checking = checking.finish().err().unwrap();
    assert_eq!(checking.advance(), Ok(false));
    assert_eq!(checking.advance(), Ok(true));
    let verified = checking.finish().ok().unwrap();
    assert_eq!(verified.object(), first.objects().1);
    assert_eq!(verified.bytes(), &pattern);
    assert_eq!(verified.segment().bytes, data_bytes as u64);
    assert_eq!(m.free(verified.object()), Err(memory::Error::Busy));
    drop(verified);
    drop(cpu_owner);
    let mut corrupted = io.borrow().targets[&dest].clone();
    corrupted[0] ^= 1;
    let mut bad = unsafe { first.fenced(&step, 0, 0).unwrap().checking(&m, &corrupted) }.unwrap();
    assert_eq!(bad.advance(), Ok(false));
    assert_eq!(bad.advance(), Ok(false));
    assert_eq!(bad.advance(), Err(memory::Error::Invalid));
    assert_eq!(bad.advance(), Err(memory::Error::Invalid));
    assert!(bad.finish().is_err());
    // Altering padding does not alter logical verification.
    corrupted[0] ^= 1;
    corrupted[data_bytes..].fill(0x81);
    let mut padded =
        unsafe { first.fenced(&step, 0, 0).unwrap().checking(&m, &corrupted) }.unwrap();
    assert_eq!(padded.advance(), Ok(false));
    assert_eq!(padded.advance(), Ok(false));
    assert_eq!(padded.advance(), Ok(true));
    assert_eq!(padded.finish().ok().unwrap().bytes(), &pattern);
    drop(step);
    drop(first);
    drop(second);
    // A cancelled bootstrap load can drain its already accepted first payload,
    // but must never acquire a successful FencedLoad or permit GPU parsing.
    let load = unsafe { scope.payload(&m, &pin, 0, 84) }.unwrap();
    let mut step = Step::<1>::new(84, &[load.node(0)], &[]).unwrap();
    step.post_ready(&mut [&mut device]).unwrap();
    step.cancel();
    assert_eq!(step.status(), Status::Draining);
    for _ in 0..100 {
        if let Some(c) = device.poll().unwrap() {
            step.complete(0, c).unwrap();
            break;
        }
    }
    assert_eq!(step.status(), Status::Cancelled);
    assert!(load.fenced(&step, 0, 0).is_err());
    assert_eq!(m.free(load.objects().1), Err(memory::Error::Busy));
    drop(step);
    drop(load);
    drop(device);
    scope.retire(&mut m).ok().unwrap();
    m.unpin(pin).unwrap();
    m.free(source).unwrap();
    assert_eq!(m.stats(Tier::Ram).allocated_bytes, 0);
    assert_eq!(m.stats(Tier::Disk).allocated_bytes, 0);
}

#[test]
fn catalogue_cursor_and_actual_native_staging_keep_all_source_extents() {
    use modelos_core::image::{
        loading::{NativeSources, StagingRanges},
        NativeHeader, NativePart,
    };
    // The original system descriptor admits Native sources by format, not by
    // assuming the first model's device ordinal or Image identity.
    let (mut raw, capacity) = catalogue(0);
    p32(&mut raw, 32 + 2 * 40 + 4, 7);
    sign(&mut raw);
    let c = BootCatalogue::parse(&raw, capacity).unwrap();
    let mut cursor = NativeSources::new();
    assert_eq!(NativeSources::count(&c).unwrap(), 1);
    let (index, source) = cursor.next(&c).unwrap().unwrap();
    assert_eq!(index, 0);
    assert!(matches!(source,modelos_core::image::ModelSource::Native{image}if image.device==7));
    assert!(cursor.next(&c).unwrap().is_none());
    assert!(cursor.next(&c).unwrap().is_none());
    let mut memory = ObjectMemory::<
        { modelos_core::platform::objects::OBJECTS },
        { modelos_core::platform::objects::RANGES },
    >::new(99);
    // These two free intervals are separated by the canonical boot arena at
    // 16..18GiB. Allocation/leases are real Memory; RAM data and I/O are absent.
    memory
        .add_range(
            Tier::Ram,
            Range {
                address: 1536 << 20,
                bytes: (16 << 30) - (1536 << 20),
            },
        )
        .unwrap();
    memory
        .add_range(
            Tier::Ram,
            Range {
                address: 18 << 30,
                bytes: 14 << 30,
            },
        )
        .unwrap();
    let mut pieces = 0;
    for path in [paths::native_image("0.6b"), paths::native_image("8b")] {
        let mut f = File::open(paths::present(path)).unwrap();
        let mut page = [0; 4096];
        f.read_exact(&mut page).unwrap();
        let h = NativeHeader::parse(&page, f.metadata().unwrap().len()).unwrap();
        if h.weights().bytes > 14 << 30 {
            assert!(memory
                .allocate(Kind::Program, Tier::Ram, h.weights().bytes, 2 << 20)
                .is_err());
        }
        let plan = StagingRanges::new(NativePart::Weights, h.weights()).unwrap();
        let mut end = 0;
        for i in 0..plan.len().unwrap() {
            let part = plan.get(i).unwrap();
            assert_eq!(StagingRanges::destination(h.weights(), part).unwrap(), end);
            let backing = (part.bytes + (2 << 20) - 1) & !((2 << 20) - 1);
            let object = memory
                .allocate(Kind::Program, Tier::Ram, backing, 2 << 20)
                .unwrap();
            let pin = memory.pin(object).unwrap();
            assert_eq!(pin.object(), object);
            end += part.bytes;
            pieces += 1;
        }
        assert_eq!(end, h.weights().bytes);
        assert!(plan.get(plan.len().unwrap()).is_err());
        let whole = StagingRanges::new(NativePart::Programs, h.programs()).unwrap();
        assert_eq!(whole.len().unwrap(), 1);
        assert_eq!(whole.get(0).unwrap(), h.programs());
        assert!(StagingRanges::destination(h.weights(), h.programs()).is_err());
    }
    assert!(pieces > 2);
    println!("actual Native headers: {} staged weight Objects fit fragmented32GiB layout; no payload reads, upload, GPU or Ready claim",pieces);
}
