// SPDX-License-Identifier: MIT
//! Actual canonical Memory allocator/pins over original system catalogue data.
//! No payload reads, CPU mappings, device DMA/bootstrap or Ready are simulated
//! as successful here: this scope proves reservations and rollback only.
use modelos_core::{
    image::{BootCatalogue, BootRamSource},
    memory::{
        self,
        boot::{Scope, Slot},
        Kind, ObjectMemory, Range, Tier,
    },
};
use std::{fs::File, io::Read};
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
    let capacity = f.metadata().unwrap().len();
    let mut prefix = [0; 512];
    f.read_exact(&mut prefix).unwrap();
    let n = BootCatalogue::header_bytes(&prefix, capacity).unwrap();
    let mut bytes = vec![0; n];
    bytes[..512].copy_from_slice(&prefix);
    f.read_exact(&mut bytes[512..]).unwrap();
    let c = BootCatalogue::parse(&bytes, capacity).unwrap();
    let count = c.ram_count().unwrap();
    let models = c.model_count();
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
