// SPDX-License-Identifier: MIT
//! The actual Flash slot schema + real Object/lease/PTE owners. CPU fences only.
use modelos_core::{
    gpu::page_tables::{Hardware, Mapping, PageTables, Quiescent},
    image::{BankBinding, BankObject},
    memory::{self, state::Region, Kind, Location, ObjectMemory, Range, Tier},
};
use modelos_models::flash;
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
};
#[path = "support/paths.rs"]
mod paths;
/// The Flash parts disk to read: `MODELOS_FLASH_PARTS` when set, else the
/// one this Workspace's build writes, as `paths.toml` names it.
fn parts_path() -> std::path::PathBuf {
    paths::flash_parts()
}
fn current() -> Vec<u8> {
    let mut f = File::open(parts_path()).unwrap();
    let mut h = [0; 512];
    f.read_exact(&mut h).unwrap();
    let n = |at| u64::from_le_bytes(h[at..at + 8].try_into().unwrap());
    let at = n(48);
    let bytes = n(56);
    let mut data = vec![0; bytes as usize];
    f.seek(SeekFrom::Start(at)).unwrap();
    f.read_exact(&mut data).unwrap();
    data
}
#[derive(Default)]
struct Mmu {
    words: BTreeMap<(u32, u64), u64>,
    fenced: bool,
}
impl Hardware for Mmu {
    type Fence = u64;
    fn read(&mut self, p: Location) -> memory::Result<u64> {
        Ok(*self.words.get(&(p.tier as u32, p.address)).unwrap_or(&0))
    }
    fn write(&mut self, p: Location, v: u64) -> memory::Result<()> {
        self.words.insert((p.tier as u32, p.address), v);
        Ok(())
    }
    fn flush(&mut self) -> memory::Result<()> {
        Ok(())
    }
    fn invalidate(&mut self, _: Location) -> memory::Result<u64> {
        Ok(1)
    }
    fn completed(&mut self, _: &u64) -> memory::Result<bool> {
        Ok(self.fenced)
    }
}
struct Owner {
    memory: ObjectMemory<1024, 2048>,
    tables: PageTables<1024>,
    hw: Mmu,
    q: Quiescent,
}
impl Owner {
    fn new() -> Self {
        let mut memory = ObjectMemory::new(17);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 0x100000,
                    bytes: 512 << 20,
                },
            )
            .unwrap();
        memory
            .add_range(
                Tier::Vram,
                Range {
                    address: 2 << 20,
                    bytes: 64 << 30,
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
                    address: 4096,
                    bytes: (1 << 47) - 4096,
                },
                Tier::Ram,
            )
            .unwrap(),
            hw: Mmu::default(),
            q: unsafe { Quiescent::after_work_fence() },
        }
    }
    fn map(&mut self, id: memory::ObjectId, va: u64) -> Mapping {
        self.hw.fenced = false;
        let p = self
            .tables
            .map(&mut self.memory, &mut self.hw, id, va, &self.q)
            .unwrap();
        let (e, p) = p.finish(&mut self.tables, &mut self.hw).err().unwrap();
        assert_eq!(e, memory::Error::Busy);
        self.hw.fenced = true;
        p.finish(&mut self.tables, &mut self.hw).ok().unwrap()
    }
    fn unmap(&mut self, m: Mapping) {
        let p = self
            .tables
            .unmap(&mut self.memory, &mut self.hw, m, &self.q)
            .ok()
            .unwrap();
        p.finish(&mut self.memory, &mut self.tables, &mut self.hw)
            .ok()
            .unwrap();
    }
}
fn actual() {
    let data = current();
    let model = flash::Model::parse(&data).unwrap();
    let slots = model.live().slots.count;
    if model.slot_schema(0).unwrap().ranges() == 0 {
        // A solo Image has identity addresses. Exercise its actual retained
        // backing rather than require another captured slot to exist.
        assert_eq!(slots, 1);
        let raw = model
            .image()
            .part(modelos_core::image::Part::State)
            .unwrap()
            .unwrap();
        let (gdn, bytes) = flash::state::gdn_layer(raw, 0).unwrap();
        let tensors = &model.image().tensors;
        let alias = (0..tensors.maps())
            .map(|i| tensors.alias(i).unwrap())
            .find(|a| {
                let bank = tensors.bank(a.bank).unwrap();
                a.va <= gdn && gdn + bytes <= a.va + bank.bytes
            })
            .unwrap();
        let schema = model.slot_schema(0).unwrap();
        let mut owner = Owner::new();
        let object = owner
            .memory
            .allocate(
                Kind::Tensor,
                Tier::Vram,
                tensors.bank(alias.bank).unwrap().bytes,
                2 << 20,
            )
            .unwrap();
        let mapping = owner.map(object, alias.va);
        {
            let retained = [&mapping];
            let binding = unsafe { BankBinding::after_activation(schema, &retained) }.unwrap();
            let bound = binding.range(gdn, bytes).unwrap();
            assert_eq!(
                (
                    bound.object(),
                    bound.address(),
                    bound.offset(),
                    bound.bytes()
                ),
                (object, gdn, gdn - alias.va, bytes)
            );
            assert_eq!(owner.memory.free(object), Err(memory::Error::Busy));
            let mut runtime = flash::runtime::FlashSlot::device_less(99, &model);
            let mut banks = [None; flash::runtime::MAX_REQUESTS];
            banks[0] = Some(&binding);
            runtime.bind_state_banks(banks);
            let view = modelos_core::model::Runtime::access_view(
                &runtime,
                gdn.next_multiple_of(65536),
                65536,
            )
            .unwrap()
            .unwrap();
            assert_eq!(
                (
                    view.range.object(),
                    view.range.address(),
                    view.bank,
                    view.role,
                    view.layer
                ),
                (object, gdn, 0, 0, 0)
            );
            let absent = unsafe { BankBinding::after_activation(schema, &[]) }.unwrap();
            assert!(absent.range(gdn, bytes).is_err());
            let duplicate = [&mapping, &mapping];
            let ambiguous = unsafe { BankBinding::after_activation(schema, &duplicate) }.unwrap();
            assert!(ambiguous.range(gdn, bytes).is_err());
            assert!(binding.range(alias.va + mapping.bytes() - 4, 8).is_err());
            // An identity schema by itself supplies no retained generation.
            assert!(model.bind_slot(0, &[]).unwrap().range(gdn, bytes).is_err());
        }
        owner.unmap(mapping);
        owner.memory.free(object).unwrap();
        return;
    }
    for slot in [0, slots - 1] {
        let schema = model.slot_schema(slot).unwrap();
        assert!(schema.ranges() > 1);
        let mut owner = Owner::new();
        let mut leases = Vec::new();
        let mut maps = Vec::new();
        for i in 0..schema.ranges() {
            let r = schema.range(i).unwrap();
            let id = owner
                .memory
                .allocate(Kind::Tensor, Tier::Vram, r.bytes, 2 << 20)
                .unwrap();
            leases.push(owner.memory.pin(id).unwrap());
            maps.push(Some(owner.map(id, r.selected)));
        }
        {
            let objects: Vec<_> = maps
                .iter()
                .enumerate()
                .map(|(i, m)| BankObject {
                    range: i as u32,
                    owner: &leases[i],
                    mapping: m.as_ref().unwrap(),
                })
                .collect();
            let binding = model.bind_slot(slot, &objects).unwrap();
            let retained: Vec<_> = maps.iter().map(|m| m.as_ref().unwrap()).collect();
            let mapped = unsafe { BankBinding::after_activation(schema, &retained) }.unwrap();
            let mut runtime = flash::runtime::FlashSlot::device_less(99, &model);
            let mut banks = [None; flash::runtime::MAX_REQUESTS];
            banks[slot as usize] = Some(&mapped);
            runtime.bind_state_banks(banks);
            assert_eq!(runtime.state_bank(slot as usize).unwrap().selected(), slot);
            assert!(runtime.state_bank(flash::runtime::MAX_REQUESTS).is_none());
            // The original captured schema identifies individual state views
            // inside these Tensor banks. It is not a whole-bank KV label.
            let raw = model
                .image()
                .part(modelos_core::image::Part::State)
                .unwrap()
                .unwrap();
            let (gdn, bytes) = flash::state::gdn_layer(raw, 0).unwrap();
            let region = flash::state::access_region(raw, gdn, 4).unwrap().unwrap();
            assert_eq!(
                (region.address, region.bytes, region.role, region.layer),
                (gdn, bytes, 0, 0)
            );
            assert!(flash::state::access_region(raw, gdn + bytes - 4, 8)
                .unwrap()
                .is_none());
            assert!(flash::state::access_region(raw, u64::MAX - 3, 8).is_err());
            let q = flash::state::qsa_layer(raw, 0).unwrap();
            for (address, role) in [
                (q.running.tail, 2),
                (q.running.dead, 3),
                (q.running.block_position, 4),
                (q.pool.key, 5),
                (q.pool.value, 6),
                (q.pool.key_scale, 7),
                (q.pool.value_scale, 8),
                (q.pool.pooled, 9),
                (q.pool.page_table_va, 10),
            ] {
                let view = flash::state::access_region(raw, address, 4)
                    .unwrap()
                    .unwrap();
                assert_eq!((view.role, view.layer), (role, 0));
                mapped.range(view.address, view.bytes).unwrap();
            }
            let (ple, ple_bytes) = flash::state::ple_history(raw).unwrap();
            let ple = flash::state::access_region(raw, ple, 4).unwrap().unwrap();
            assert_eq!((ple.role, ple.bytes), (1, ple_bytes));
            let draft = flash::state::draft_pool(raw).unwrap();
            let draft_view = flash::state::access_region(raw, draft.key, 4)
                .unwrap()
                .unwrap();
            assert_eq!((draft_view.role, draft_view.layer), (5, draft.layer));
            use modelos_core::{
                gpu::{access::Event, fault::Binding},
                memory::access::{observe_state, StateView},
            };
            let view = StateView {
                range: mapped.range(region.address, region.bytes).unwrap(),
                bank: slot,
                role: region.role,
                layer: region.layer,
                counter: None,
            };
            let at = view.range.address().next_multiple_of(65536);
            assert!(at + 65536 <= view.range.address() + view.range.bytes());
            let runtime_view = modelos_core::model::Runtime::access_view(&runtime, at, 65536)
                .unwrap()
                .unwrap();
            assert_eq!(
                (
                    runtime_view.range.object(),
                    runtime_view.bank,
                    runtime_view.role,
                    runtime_view.layer
                ),
                (view.range.object(), slot, 0, 0)
            );
            assert_eq!(runtime_view.range.address(), view.range.address());
            assert!(modelos_core::model::Runtime::access_view(
                &runtime,
                view.range.address() + view.range.bytes() - 4,
                8
            )
            .unwrap()
            .is_none());
            if slot != 0 {
                assert!(modelos_core::model::Runtime::access_view(
                    &runtime,
                    gdn.next_multiple_of(65536),
                    65536
                )
                .unwrap()
                .is_none());
            }
            let rooted = Binding {
                version: 1,
                channel: 9,
                instance: 0x20000,
                bytes: 4096,
                aperture: 2,
                roots: 1,
                owned: 1,
                reserved: 0,
            };
            let event = Event {
                address: at,
                instance: rooted.instance,
                instance_aperture: 2,
                aperture: 0,
                physical: false,
                count: 23,
                subregions: 5,
                bank: 1,
                tag: 3,
                engine: 0,
                peer: 0,
            };
            let mut usage = None;
            let first = unsafe {
                observe_state(&owner.memory, &mut usage, &view, event, &rooted, 65536, 7)
            }
            .unwrap()
            .unwrap();
            assert_eq!(
                (
                    first.object,
                    first.bank,
                    first.role,
                    first.layer,
                    first.bytes
                ),
                (view.range.object(), slot, 0, 0, bytes)
            );
            assert_eq!(owner.memory.get(first.object).unwrap().kind, Kind::Tensor);
            assert_eq!(
                first.offset,
                view.range.mapping().object_offset() + view.range.offset()
            );
            let second = unsafe {
                observe_state(&owner.memory, &mut usage, &view, event, &rooted, 65536, 7)
            }
            .unwrap()
            .unwrap();
            assert_eq!(
                (
                    second.counts.notifications,
                    second.counts.accesses,
                    second.counts.subregions
                ),
                (2, 46, 5)
            );
            let next = unsafe {
                observe_state(&owner.memory, &mut usage, &view, event, &rooted, 65536, 8)
            }
            .unwrap()
            .unwrap();
            assert_eq!(
                next.counts.accesses, 23,
                "a new epoch starts its own view interval"
            );
            for rejected in [
                Event {
                    instance: event.instance + 4096,
                    ..event
                },
                Event {
                    physical: true,
                    ..event
                },
            ] {
                assert!(unsafe {
                    observe_state(
                        &owner.memory,
                        &mut usage,
                        &view,
                        rejected,
                        &rooted,
                        65536,
                        8,
                    )
                }
                .unwrap()
                .is_none());
            }
            assert!(unsafe {
                observe_state(&owner.memory, &mut usage, &view, event, &rooted, 65536, 0)
            }
            .unwrap()
            .is_none());
            // A complete Mapping granule that crosses this specific layer
            // cannot be charged to that layer, despite sharing its Tensor.
            let outside = Event {
                address: view.range.address() + view.range.bytes() - 4,
                ..event
            };
            assert!(unsafe {
                observe_state(&owner.memory, &mut usage, &view, outside, &rooted, 65536, 8)
            }
            .unwrap()
            .is_none());
            assert_eq!(usage, Some(next));
            let foreign = ObjectMemory::<16, 16>::new(18);
            assert!(unsafe {
                observe_state(&foreign, &mut usage, &view, event, &rooted, 65536, 8)
            }
            .is_err());
            assert_eq!(usage, Some(next));
            assert!(unsafe {
                BankBinding::after_activation(schema, &retained[..retained.len() - 1])
            }
            .is_err());
            let duplicate: Vec<_> = retained.iter().copied().chain([retained[0]]).collect();
            assert!(unsafe { BankBinding::after_activation(schema, &duplicate) }.is_err());
            assert_eq!(binding.selected(), slot);
            for i in 0..schema.ranges() {
                let r = schema.range(i).unwrap();
                let bound = binding.range(r.canonical + 4, 8).unwrap();
                assert_eq!(bound.address(), r.selected + 4);
                let actual = mapped.range(r.canonical + 4, 8).unwrap();
                assert_eq!(
                    (
                        actual.object(),
                        actual.address(),
                        actual.offset(),
                        actual.bytes()
                    ),
                    (
                        bound.object(),
                        bound.address(),
                        bound.offset(),
                        bound.bytes()
                    )
                );
                assert_eq!(bound.object(), leases[i as usize].object());
                assert_eq!(bound.mapping().object(), bound.object());
                assert_eq!(bound.offset(), 4);
                assert_eq!(bound.bytes(), 8);
                assert_eq!(owner.memory.free(bound.object()), Err(memory::Error::Busy));
            }
            let (a, b) = (schema.range(0).unwrap(), schema.range(1).unwrap());
            let mut regions = [Region {
                address: a.canonical + 8,
                mirror: b.canonical + 4,
                bytes: 8,
                offset: 0,
                role: 6,
                layer: 7,
            }];
            binding.project(&mut regions).unwrap();
            assert_eq!(
                (regions[0].address, regions[0].mirror),
                (a.selected + 8, b.selected + 4)
            );
            assert_eq!((regions[0].role, regions[0].layer), (6, 7));
            let mut bad = [
                Region {
                    address: a.canonical + 4,
                    bytes: 4,
                    ..Region::default()
                },
                Region {
                    address: b.canonical + b.bytes - 4,
                    bytes: 8,
                    ..Region::default()
                },
            ];
            let before = bad;
            assert!(binding.project(&mut bad).is_err());
            assert_eq!(bad, before);
            assert!(model.bind_slot(slots, &objects).is_err());
            assert!(model
                .bind_slot(slot, &objects[..objects.len() - 1])
                .is_err());
        }
        // The same nominal selected VA now maps a different Object. The retained
        // bank lease still names the old generation, so rebinding must fail.
        let first = schema.range(0).unwrap();
        owner.unmap(maps[0].take().unwrap());
        let foreign = owner
            .memory
            .allocate(Kind::KvBlock, Tier::Vram, first.bytes, 2 << 20)
            .unwrap();
        maps[0] = Some(owner.map(foreign, first.selected));
        let objects: Vec<_> = maps
            .iter()
            .enumerate()
            .map(|(i, m)| BankObject {
                range: i as u32,
                owner: &leases[i],
                mapping: m.as_ref().unwrap(),
            })
            .collect();
        assert!(matches!(
            BankBinding::new(schema, &objects),
            Err(modelos_core::image::Error::Stale)
        ));
        assert!(matches!(
            model.bind_slot(slot, &objects),
            Err(modelos_core::Error::Stale)
        ));
        drop(objects);
        for m in maps {
            owner.unmap(m.unwrap());
        }
        owner.memory.free(foreign).unwrap();
        for lease in leases {
            let id = lease.object();
            owner.memory.unpin(lease).unwrap();
            owner.memory.free(id).unwrap();
        }
        println!("actual Flash slot {slot}/{slots}: {} ranges, retained identities/main+mirror/late-error/rebound-alias refusal; CPU only",schema.ranges());
    }
}
#[test]
fn actual_flash_slots_borrow_retained_objects_and_refuse_rebound_aliases() {
    std::thread::Builder::new()
        .stack_size(8 << 20)
        .spawn(actual)
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn activation_binding_uses_mappings_own_pin_and_subrange_offset() {
    // One selected state range inside an activation-owned allocation. No
    // separate Object lease is created: the actual Mapping retains it.
    let mut owner = Owner::new();
    let object = owner
        .memory
        .allocate(Kind::Tensor, Tier::Vram, 16384, 4096)
        .unwrap();
    let mapping = owner.map(object, 0x100000000);
    let rows: Vec<u8> = [4096u64, 0x100001000]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect();
    let schema = memory::Bank::new(&rows, 1, 0).unwrap();
    {
        let mappings = [&mapping];
        let binding = unsafe { BankBinding::after_activation(schema, &mappings) }.unwrap();
        let range = binding.range(0x100001004, 8).unwrap();
        assert_eq!(range.object(), object);
        assert_eq!(
            (range.offset(), range.address(), range.bytes()),
            (4100, 0x100001004, 8)
        );
        assert_eq!(owner.memory.free(object), Err(memory::Error::Busy));
        assert!(binding.range(0x100001ffc, 8).is_err());
        let view = memory::access::StateView {
            range: binding.range(0x100001000, 4096).unwrap(),
            bank: 0,
            role: 5,
            layer: 2,
            counter: None,
        };
        let rooted = modelos_core::gpu::fault::Binding {
            version: 1,
            channel: 9,
            instance: 0x20000,
            bytes: 4096,
            aperture: 2,
            roots: 1,
            owned: 1,
            reserved: 0,
        };
        let event = modelos_core::gpu::access::Event {
            address: 0x100001000,
            instance: rooted.instance,
            instance_aperture: 2,
            aperture: 0,
            physical: false,
            count: 11,
            subregions: 3,
            bank: 0,
            tag: 1,
            engine: 0,
            peer: 0,
        };
        let mut usage = None;
        let row = unsafe {
            memory::access::observe_state(&owner.memory, &mut usage, &view, event, &rooted, 4096, 1)
        }
        .unwrap()
        .unwrap();
        assert_eq!(
            (
                row.object,
                row.offset,
                row.bytes,
                row.role,
                row.layer,
                row.counts.accesses
            ),
            (object, 4096, 4096, 5, 2, 11)
        );
        assert_eq!(owner.memory.get(object).unwrap().kind, Kind::Tensor);
    }
    owner.unmap(mapping);
    owner.memory.free(object).unwrap();
}

#[test]
fn a_selected_bank_across_kv_extents_binds_through_each_extent() {
    // A KV in three 2 MiB extents, none physically after the one before
    // it, mapped back to back in one VA range (`Space::reserve_run`).
    let mut owner = Owner::new();
    let mut extents = Vec::new();
    for _ in 0..3 {
        extents.push(
            owner
                .memory
                .allocate(Kind::KvBlock, Tier::Vram, 2 << 20, 2 << 20)
                .unwrap(),
        );
        owner
            .memory
            .allocate(Kind::Tensor, Tier::Vram, 2 << 20, 2 << 20)
            .unwrap();
    }
    let base = 0x100000000u64;
    let maps: Vec<Mapping> = extents
        .iter()
        .enumerate()
        .map(|(k, &id)| owner.map(id, base + k as u64 * (2 << 20)))
        .collect();
    let other = owner
        .memory
        .allocate(Kind::Tensor, Tier::Vram, 4096, 4096)
        .unwrap();
    let other = owner.map(other, 0x200000000);
    // One selected bank: 5 MiB from 512 KiB into the KV, across both seams.
    let rows: Vec<u8> = [5u64 << 20, base + (512 << 10)]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect();
    let schema = memory::Bank::new(&rows, 1, 0).unwrap();
    let seam = base + (2 << 20);
    {
        // As Resources::mappings lists them: the first extent among the
        // format roles, the others one after another after them.
        let live = [&maps[0], &other, &maps[1], &maps[2]];
        let binding = unsafe { BankBinding::after_activation(schema, &live) }.unwrap();
        let across = binding.range(seam - 4096, 8192).unwrap();
        assert_eq!(
            (
                across.object(),
                across.address(),
                across.offset(),
                across.bytes()
            ),
            (extents[0], seam - 4096, (2 << 20) - 4096, 8192)
        );
        assert_eq!(across.more().len(), 1);
        assert!(core::ptr::eq(across.more()[0], &maps[1]));
        let range = across.mapped().unwrap();
        assert_eq!(
            (range.address(), range.bytes(), range.more().len()),
            (seam - 4096, 8192, 1)
        );
        let whole = binding.range(base + (512 << 10), 5 << 20).unwrap();
        assert_eq!(whole.more().len(), 2);
        // A range inside the second extent is that extent's alone.
        let inside = binding.range(seam + 4096, 4096).unwrap();
        assert_eq!(
            (inside.object(), inside.offset(), inside.more().len()),
            (extents[1], 4096, 0)
        );
        assert!(binding
            .range(base + (512 << 10) + (5 << 20) - 4, 8)
            .is_err());
        assert_eq!(owner.memory.free(extents[1]), Err(memory::Error::Busy));
    }
    // The extents after the first follow one another, each once, or the
    // bank does not bind.
    for apart in [
        [&maps[0], &maps[1], &other, &maps[2]],
        [&maps[0], &maps[1], &maps[1], &maps[2]],
        [&maps[0], &other, &maps[2], &maps[1]],
    ] {
        assert!(unsafe { BankBinding::after_activation(schema, &apart) }.is_err());
    }
    assert!(unsafe { BankBinding::after_activation(schema, &[&maps[0], &other]) }.is_err());
    for m in maps.into_iter().chain([other]) {
        owner.unmap(m);
    }
}

/// A KV in three 8 MiB extents, none physically after the one before it,
/// mapped back to back from `base` in one VA range (`Space::reserve_run`).
fn kv_extents(owner: &mut Owner, base: u64) -> (Vec<memory::ObjectId>, Vec<Mapping>) {
    let mut extents = Vec::new();
    for _ in 0..3 {
        extents.push(
            owner
                .memory
                .allocate(Kind::KvBlock, Tier::Vram, 8 << 20, 2 << 20)
                .unwrap(),
        );
        owner
            .memory
            .allocate(Kind::Tensor, Tier::Vram, 2 << 20, 2 << 20)
            .unwrap();
    }
    let maps = extents
        .iter()
        .enumerate()
        .map(|(k, &id)| owner.map(id, base + k as u64 * (8 << 20)))
        .collect();
    (extents, maps)
}

#[test]
fn a_state_view_across_kv_extents_counts_each_object_it_covers() {
    use memory::access::{observe_state, StateCounter, StateCounters, StateView};
    use modelos_core::gpu::{access::Event, fault::Binding};
    let mut owner = Owner::new();
    let base = 0x100000000u64;
    let (extents, maps) = kv_extents(&mut owner, base);
    // One selected bank over the whole 24 MiB KV.
    let rows: Vec<u8> = [24u64 << 20, base]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect();
    let schema = memory::Bank::new(&rows, 1, 0).unwrap();
    {
        let live = [&maps[0], &maps[1], &maps[2]];
        let binding = unsafe { BankBinding::after_activation(schema, &live) }.unwrap();
        let row = StateCounter::new();
        let view = StateView {
            range: binding.range(base, 24 << 20).unwrap(),
            bank: 0,
            role: 2,
            layer: 1,
            counter: Some(&row),
        };
        assert_eq!(view.range.more().len(), 2);
        let rooted = Binding {
            version: 1,
            channel: 9,
            instance: 0x20000,
            bytes: 4096,
            aperture: 2,
            roots: 1,
            owned: 1,
            reserved: 0,
        };
        let event = |address: u64, count: u16| Event {
            address,
            instance: rooted.instance,
            instance_aperture: 2,
            aperture: 0,
            physical: false,
            count,
            subregions: 1,
            bank: 0,
            tag: 1,
            engine: 0,
            peer: 0,
        };
        let counted = |row: &StateCounter| {
            StateCounters::new(core::slice::from_ref(row))
                .observations()
                .map(|r| {
                    (
                        r.object,
                        r.offset,
                        r.bytes,
                        r.counts.notifications,
                        r.counts.accesses,
                    )
                })
                .collect::<Vec<_>>()
        };
        let mut usage = None;
        // A 64 KiB granule in the second extent counts toward that Object
        // alone, with the view's part in it.
        let second = unsafe {
            observe_state(
                &owner.memory,
                &mut usage,
                &view,
                event(base + (8 << 20) + (64 << 10), 11),
                &rooted,
                64 << 10,
                5,
            )
        }
        .unwrap()
        .unwrap();
        assert_eq!(
            (
                second.object,
                second.offset,
                second.bytes,
                second.counts.accesses
            ),
            (extents[1], 0, 8 << 20, 11)
        );
        // A 16 MiB granule covers the first two extents: it counts toward
        // each, in that Object's entry of the view's row.
        let both = unsafe {
            observe_state(
                &owner.memory,
                &mut usage,
                &view,
                event(base, 7),
                &rooted,
                16 << 20,
                5,
            )
        }
        .unwrap()
        .unwrap();
        assert_eq!(
            (both.object, both.counts.notifications, both.counts.accesses),
            (extents[1], 2, 18)
        );
        assert_eq!(
            counted(&row),
            [
                (extents[0], 0, 8 << 20, 1, 7),
                (extents[1], 0, 8 << 20, 2, 18)
            ]
        );
        let third = unsafe {
            observe_state(
                &owner.memory,
                &mut usage,
                &view,
                event(base + (20 << 20), 3),
                &rooted,
                64 << 10,
                5,
            )
        }
        .unwrap()
        .unwrap();
        assert_eq!((third.object, third.counts.accesses), (extents[2], 3));
        assert_eq!(usage, Some(third));
        assert_eq!(counted(&row).len(), 3);
    }
    for m in maps {
        owner.unmap(m);
    }
}

#[test]
fn an_alias_of_a_later_kv_extent_overlaps_the_kv_range() {
    use modelos_core::{gpu::program::overlap, memory::state::transfer::MappedRange};
    let mut owner = Owner::new();
    let base = 0x100000000u64;
    let (extents, maps) = kv_extents(&mut owner, base);
    // A second Mapping of the third extent's Object, apart in VA.
    owner.hw.fenced = true;
    let alias = owner
        .tables
        .map(
            &mut owner.memory,
            &mut owner.hw,
            extents[2],
            0x200000000,
            &owner.q,
        )
        .unwrap()
        .finish(&mut owner.tables, &mut owner.hw)
        .ok()
        .unwrap();
    {
        let more = [&maps[1], &maps[2]];
        let kv = MappedRange::over(&maps[0], &more, 0, 24 << 20).unwrap();
        let later = MappedRange::new(&alias, 4096, 4096).unwrap();
        assert!(overlap(kv, later) && overlap(later, kv));
        // Only the bytes a range covers in that Object alias it.
        let front = MappedRange::over(&maps[0], &more, 0, 16 << 20).unwrap();
        assert!(!overlap(front, later));
        let beside = MappedRange::over(&maps[0], &more, (16 << 20) + 8192, 4096).unwrap();
        assert!(!overlap(beside, later));
        let hit = MappedRange::over(&maps[0], &more, (16 << 20) + 4096, 4096).unwrap();
        assert!(overlap(hit, later));
    }
    owner.unmap(alias);
    for m in maps {
        owner.unmap(m);
    }
}

#[test]
fn installed_parts_admit_native_commit_and_mtp_without_catalogue_override() {
    let bytes = current();
    let model = flash::Model::parse(&bytes).unwrap();
    let prompt = model.prompt();
    for key in [
        flash::native_commit::CONV_KEY,
        flash::native_commit::STEP_KEY,
        flash::native_commit::COPY_KEY,
        flash::native_commit::index_key(false),
        flash::native_commit::index_key(true),
        flash::native_moe::SWIGLU_KEY,
        flash::native_mtp_head::PROBABILITY_KEY,
        flash::native_mtp_head::MAP_KEY,
        flash::native_mtp_head::SELECT_KEY,
    ] {
        assert!(prompt.kernel_role(key).unwrap().is_some(), "{key}");
    }
    for role in 0..10 {
        let weight = prompt.weights().draft_tensor(role).unwrap();
        // Native Q8_0 dense planes use the native field; their ordinary
        // data field is intentionally absent in the original producer.
        let address = if weight.kind == 8 {
            weight.native
        } else {
            weight.data
        };
        assert!(address != 0 && weight.ne0 != 0, "draft tensor {role}");
    }
}

#[path = "support/gpu_program.rs"]
mod activation_owner;

#[test]
fn native_factory_retire_ends_views_before_the_same_backing_is_rebound() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            use modelos_core::image::{Directory, TensorBinding};
            use modelos_core::memory::state::transfer::MappedRange;
            use modelos_core::model::activation::Factory as _;
            use modelos_models::activation::{FlashContext, FACTORY};
            use std::{
                alloc::{alloc_zeroed, dealloc, Layout},
                cell::UnsafeCell,
            };
            let path =
                paths::root("build").join("capture/flash-8k/strata-model-initialization.bin");
            let input = std::fs::read(path).unwrap();
            let directory = Directory::parse(&input).unwrap();
            let parsed = flash::Model::parse(&input).unwrap();
            assert_eq!(parsed.image().graphs.count(), 0);
            assert!(parsed.prompt().weights().is_relative());
            let state = flash::state::allocation::StateLayout::for_model(&parsed).unwrap();
            let mut owner = activation_owner::Owner::new();
            let mut tensors = Vec::new();
            for i in 0..directory.tensors.maps() {
                let alias = directory.tensors.alias(i).unwrap();
                let bank = directory.tensors.bank(alias.bank).unwrap();
                let object = owner
                    .memory
                    .allocate(Kind::Tensor, Tier::Vram, bank.bytes, 2 << 20)
                    .unwrap();
                tensors
                    .push(owner.map_object(object, 0x200000000000 + u64::from(i) * 0x1000000000));
            }
            let views: Vec<_> = tensors.iter().collect();
            let cpu = unsafe { alloc_zeroed(state.metadata) };
            assert!(!cpu.is_null());
            let physical = Range {
                address: cpu as u64,
                bytes: state.metadata.size() as u64,
            };
            owner.memory.add_range(Tier::Ram, physical).unwrap();
            let object = owner
                .memory
                .import(Kind::Program, Tier::Ram, physical)
                .unwrap();
            let source = owner.map_object(object, 0xf100000000);
            let destination = owner.map(0xf200000000, state.metadata.size() as u64);
            let object = owner
                .memory
                .allocate(
                    Kind::KvBlock,
                    Tier::Vram,
                    state.device.size() as u64,
                    2 << 20,
                )
                .unwrap();
            let kv = owner.map_object(object, 0xf300000000);
            let output_layout = Layout::from_size_align(4096, 4096).unwrap();
            let output_cpu = unsafe { alloc_zeroed(output_layout) };
            assert!(!output_cpu.is_null());
            let physical = Range {
                address: output_cpu as u64,
                bytes: 4096,
            };
            owner.memory.add_range(Tier::Ram, physical).unwrap();
            let object = owner
                .memory
                .import(Kind::Program, Tier::Ram, physical)
                .unwrap();
            let output = owner.map_object(object, 0xf400000000);
            let layout = FACTORY.graph_layout(&directory).unwrap();
            let mut context = Box::<FlashContext<'_>>::new_uninit();
            let model = unsafe {
                FACTORY.bind_graph(
                    &directory,
                    core::slice::from_raw_parts_mut(context.as_mut_ptr().cast(), layout.size()),
                )
            }
            .unwrap();
            for _ in 0..2 {
                let bind_tensors = || unsafe {
                    model.bind_tensors(
                        TensorBinding::after_residency(directory.tensors, &views).unwrap(),
                    )
                };
                bind_tensors().unwrap();
                assert_eq!(bind_tensors(), Err(modelos_core::Error::State));
                let initialize = || unsafe {
                    model.initialize_metadata(
                        MappedRange::new(&source, 0, state.metadata.size() as u64).unwrap(),
                        core::slice::from_raw_parts(
                            cpu.cast::<UnsafeCell<u8>>(),
                            state.metadata.size(),
                        ),
                        MappedRange::new(&destination, 0, state.metadata.size() as u64).unwrap(),
                        MappedRange::new(&kv, 0, kv.bytes()).unwrap(),
                    )
                };
                initialize().unwrap();
                assert_eq!(initialize(), Err(modelos_core::Error::State));
                let initialize_output = || unsafe {
                    model.initialize_output(
                        MappedRange::new(&output, 0, u64::from(model.facts().batch) * 8).unwrap(),
                        core::slice::from_raw_parts(
                            output_cpu.cast::<UnsafeCell<i64>>(),
                            model.facts().batch as usize,
                        ),
                    )
                };
                initialize_output().unwrap();
                assert_eq!(initialize_output(), Err(modelos_core::Error::State));
                // The actual activation callback clears all three typed views.
                // No resource Object or MMU mapping has been retired between cycles.
                unsafe { model.retire() };
            }
            drop(unsafe { context.assume_init() });
            drop(views);
            for mapping in tensors.into_iter().chain([source, destination, kv, output]) {
                owner.retire(mapping);
            }
            unsafe {
                dealloc(cpu, state.metadata);
                dealloc(output_cpu, output_layout);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
