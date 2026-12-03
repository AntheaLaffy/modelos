// SPDX-License-Identifier: MIT
use modelos_core::gpu::page_tables::{bar::*, Hardware, PageTables};
use modelos_core::memory::{Error, Location, ObjectMemory, Range, Tier};
use std::collections::BTreeMap;
#[derive(Default)]
pub struct Mmu {
    pub words: BTreeMap<u64, u64>,
    pub ready: bool,
    pub tamper: bool,
    pub next: u64,
}
impl Hardware for Mmu {
    type Fence = u64;
    fn read(&mut self, at: Location) -> Result<u64, Error> {
        let value = *self.words.get(&at.address).unwrap_or(&0);
        Ok(if self.tamper && value & 1 != 0 {
            value ^ 4096
        } else {
            value
        })
    }
    fn write(&mut self, at: Location, value: u64) -> Result<(), Error> {
        self.words.insert(at.address, value);
        Ok(())
    }
    fn flush(&mut self) -> Result<(), Error> {
        Ok(())
    }
    fn invalidate(&mut self, _: Location) -> Result<u64, Error> {
        self.next += 1;
        Ok(self.next)
    }
    fn completed(&mut self, ticket: &u64) -> Result<bool, Error> {
        Ok(self.ready && *ticket != 0 && *ticket <= self.next)
    }
}
pub fn memory() -> ObjectMemory<64, 64> {
    let mut memory = ObjectMemory::new(81);
    memory
        .add_range(
            Tier::Ram,
            Range {
                address: 0x100000,
                bytes: 0x1000000,
            },
        )
        .unwrap();
    memory
}
pub fn tables(bytes: u64) -> PageTables<32> {
    PageTables::new_in(
        Location {
            tier: Tier::Ram,
            address: 0x1000,
        },
        Range { address: 0, bytes },
        Tier::Ram,
    )
}
pub fn finish(
    mut pending: PendingWindow<u64>,
    memory: &mut ObjectMemory<64, 64>,
    tables: &mut PageTables<32>,
    hw: &mut Mmu,
) -> Window {
    for _ in 0..64 {
        match pending.finish(memory, tables, hw) {
            Ok(window) => return window,
            Err((Error::Busy, held)) => pending = held,
            Err((e, _)) => panic!("{e:?}"),
        }
    }
    panic!("bounded readback did not finish")
}
