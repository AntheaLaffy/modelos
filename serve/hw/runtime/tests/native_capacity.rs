// SPDX-License-Identifier: MIT
//! Actual owner metadata bounds with a checkpoint-sized mapping. Mock MMU only;
//! never a GPU allocation, native inference or performance qualification.
#[path = "../../../../kernel/role/capacity.rs"]
mod capacity;
use modelos_core::memory::{Error, Kind, Location, ObjectMemory, Range, Tier};
use modelos_gpu_memory::{Hardware, PageTables, Quiescent};
use std::collections::HashMap;

#[derive(Default)]
struct Device {
    words: HashMap<(u32, u64), u64>,
    ready: bool,
}
impl Hardware for Device {
    type Fence = u64;
    fn read(&mut self, at: Location) -> Result<u64, Error> {
        Ok(*self.words.get(&(at.tier as u32, at.address)).unwrap_or(&0))
    }
    fn write(&mut self, at: Location, value: u64) -> Result<(), Error> {
        if value == 0 {
            self.words.remove(&(at.tier as u32, at.address));
        } else {
            self.words.insert((at.tier as u32, at.address), value);
        }
        Ok(())
    }
    fn flush(&mut self) -> Result<(), Error> {
        Ok(())
    }
    fn invalidate(&mut self, _: Location) -> Result<u64, Error> {
        Ok(1)
    }
    fn completed(&mut self, _: &u64) -> Result<bool, Error> {
        Ok(self.ready)
    }
}

#[test]
fn owner_capacity_maps_a_full_weight_pack_and_preserves_fenced_retirement() {
    std::thread::Builder::new().stack_size(16 << 20).spawn(|| {
        type Memory = ObjectMemory<{capacity::OBJECTS}, {capacity::RANGES}>;
        let mut memory = Memory::new(1);
        // Backing off the 2 MiB grid keeps every leaf at 4 KiB; the table pool
        // must still hold a checkpoint-sized object mapped that way.
        memory.add_range(Tier::Ram, Range { address: (18 << 30) + 4096, bytes: 2 << 30 }).unwrap();
        memory.add_range(Tier::Vram, Range { address: 4 << 30, bytes: 4 << 30 }).unwrap();
        let root = Location { tier: Tier::Vram, address: 0x100000 };
        // Exclude the actual reservation's first 8 GiB for generic windows.
        let base = 0x4200000000;
        let mut tables = PageTables::<{capacity::TABLES}>::new(root, Range { address: base, bytes: 24 << 30 }).unwrap();
        let bytes = (1_192_429_568u64 + 4095) & !4095;
        let object = memory.allocate(Kind::Tensor, Tier::Ram, bytes, 4096).unwrap();
        let backing = memory.get(object).unwrap().location.address;
        let mut hw = Device::default();
        let quiescent = unsafe { Quiescent::after_work_fence() };
        let allocated = memory.stats(Tier::Vram).allocated_bytes;
        assert!(tables.map(&mut memory, &mut hw, object, base - 4096, &quiescent).is_err());
        assert_eq!(memory.stats(Tier::Vram).allocated_bytes, allocated);
        assert!(hw.words.is_empty());
        let pending = tables.map(&mut memory, &mut hw, object, base, &quiescent).ok().unwrap();
        assert_eq!(memory.free(object), Err(Error::Busy));
        let (error, pending) = pending.finish(&mut tables, &mut hw).err().unwrap();
        assert_eq!(error, Error::Busy);
        hw.ready = true;
        let mapping = pending.finish(&mut tables, &mut hw).ok().unwrap();
        assert_eq!((mapping.virtual_address(), mapping.bytes()), (base, bytes));
        let table_count = memory.objects().filter(|o| o.kind == Kind::Program).count();
        assert!(table_count > 64 && table_count < capacity::TABLES);
        let mut entries: Vec<_> = hw.words.values().filter(|v| **v & 1 != 0).copied().collect();
        entries.sort_unstable();
        assert_eq!(entries.len() as u64, bytes / 4096);
        for (i, value) in entries.into_iter().enumerate() {
            // Exact SYS_COH uncached PTE policy, not a cached stale CPU alias.
            assert_eq!(value, (backing + i as u64 * 4096) | 0xd);
        }
        hw.ready = false;
        let pending = tables.unmap(&mut memory, &mut hw, mapping, &quiescent).ok().unwrap();
        let (error, pending) = pending.finish(&mut memory, &mut tables, &mut hw).err().unwrap();
        assert_eq!(error, Error::Busy);
        assert_eq!(memory.free(object), Err(Error::Busy));
        hw.ready = true;
        pending.finish(&mut memory, &mut tables, &mut hw).ok().unwrap();
        memory.free(object).unwrap();
        assert!(hw.words.values().all(|v| v & 1 == 0));
        assert_eq!(memory.objects().count(), table_count);
        assert_eq!(memory.stats(Tier::Vram).allocated_bytes, table_count as u64 * 4096);
        assert!(std::mem::size_of::<Memory>() < 2 << 20);
        const { assert!(capacity::MAPPINGS >= 56 + 15 + 15 + 16) };
        eprintln!("native weights mock-map bytes={bytes} private_tables={table_count} object_metadata_bytes={}",std::mem::size_of::<Memory>());
    }).unwrap().join().unwrap();
}

#[test]
fn model_can_use_the_vram_grant_without_starving_system_page_tables() {
    std::thread::Builder::new().stack_size(16 << 20).spawn(|| {
        type Memory = ObjectMemory<{capacity::OBJECTS}, {capacity::RANGES}>;
        let mut memory = Memory::new(91);
        let bytes = 20 << 30;
        memory.add_range(Tier::Ram,Range {address:32<<30,bytes:4<<20}).unwrap();
        memory.add_range(Tier::Vram,Range {address:4<<30,bytes}).unwrap();
        let root=Location {tier:Tier::Vram,address:0x100000};
        let va=0x4200000000;
        let mut tables=PageTables::<{capacity::TABLES}>::new_in(root,Range {address:va,bytes},Tier::Ram).unwrap();
        let object=memory.allocate(Kind::Expert,Tier::Vram,bytes,2<<20).unwrap();
        assert_eq!(memory.stats(Tier::Vram).allocated_bytes,bytes);
        let mut hw=Device::default();
        let quiet=unsafe {Quiescent::after_work_fence()};
        let pending=tables.map(&mut memory,&mut hw,object,va,&quiet).ok().unwrap();
        assert_eq!(memory.free(object),Err(Error::Busy));
        let (error,pending)=pending.finish(&mut tables,&mut hw).err().unwrap();
        assert_eq!(error,Error::Busy);hw.ready=true;
        let mapping=pending.finish(&mut tables,&mut hw).ok().unwrap();
        assert_eq!(mapping.bytes(),bytes);
        assert!(memory.objects().filter(|o|o.kind==Kind::Program).all(|o|o.location.tier==Tier::Ram));
        assert!(memory.stats(Tier::Ram).allocated_bytes>0);
        assert_eq!(memory.stats(Tier::Vram).allocated_bytes,bytes);
        let pending=tables.unmap(&mut memory,&mut hw,mapping,&quiet).ok().unwrap();
        pending.finish(&mut memory,&mut tables,&mut hw).ok().unwrap();
        memory.free(object).unwrap();
        assert_eq!(memory.stats(Tier::Vram).allocated_bytes,0);
    }).unwrap().join().unwrap();
}
