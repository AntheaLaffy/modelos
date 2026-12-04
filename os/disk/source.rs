// SPDX-License-Identifier: MIT
//! One retained read source per catalogue device, including the original NVMe
//! queue and its shared PeerDma route. Device zero is the admitted GPT partition.
use super::{BlockQueue, Reader};
use crate::{memory::{Kind, Lease, ObjectId, Range, Tier}, platform::objects, resources::SourceExtent, Error, Result};
use alloc::{boxed::Box, vec::Vec};

pub(crate) type SourceReader = Reader<Box<dyn BlockQueue>>;
pub(crate) struct Source {
    pub reader: SourceReader,
    pub extent: SourceExtent,
    object: Option<ObjectId>,
    pin: Option<Lease>,
    range_added: bool,
}
static mut SOURCES: Vec<(u32, Box<Source>)> = Vec::new();

/// Publish the original system queue only after its GPT/metadata Step fenced.
/// # Safety
/// Serialized boot owner; the original queue, partition and pin stay retained.
pub(crate) unsafe fn system(reader: SourceReader, extent: SourceExtent, pin: &Lease) -> Result<()> {
    Source::root(0, || Ok(Source {
        reader, extent, object: Some(pin.object()),
        pin: Some(objects::with_memory(|m| m.pin(pin.object()))?), range_added: true,
    }))?;
    Ok(())
}

impl Source {
    unsafe fn root(device: u32, open: impl FnOnce() -> Result<Self>) -> Result<&'static mut Self> {
        let roots = &mut *core::ptr::addr_of_mut!(SOURCES);
        let index = match roots.iter().position(|(id, _)| *id == device) {
            Some(index) => index,
            None => {
                roots.try_reserve(1)?;
                roots.push((device, Box::new(open()?)));
                roots.len() - 1
            }
        };
        Ok(&mut roots[index].1)
    }
    /// Open a catalogue source once. Failed domain admission retains its rings.
    /// # Safety
    /// Serialized owner; read these facts before the next source call, and
    /// retain the source pins through every Move.
    pub unsafe fn open(device: u32) -> Result<&'static Self> {
        let source = Self::root(device, || {
            let index = u16::try_from(device.checked_sub(1).ok_or(Error::State)?)?;
            let disk = super::virtio_blk::ModelDisk::open(index, false).map_err(|_| Error::Engine)?;
            let bytes = disk.bytes();
            if bytes == 0 || bytes > 1 << 48 { return Err(Error::Invalid); }
            Ok(Self {
                reader: Reader::new(Box::new(disk) as Box<dyn BlockQueue>),
                extent: SourceExtent { logical: (u64::from(index) + 3) << 48, physical: 0, bytes },
                object: None, pin: None, range_added: false,
            })
        })?;
        let range = Range { address: source.extent.logical, bytes: source.extent.bytes };
        if !source.range_added {
            objects::with_memory(|m| m.add_range(Tier::Disk, range))?;
            source.range_added = true;
        }
        if source.object.is_none() {
            source.object = Some(objects::with_memory(|m| m.import(Kind::Program, Tier::Disk, range))?);
        }
        if source.pin.is_none() {
            source.pin = Some(objects::with_memory(|m| m.pin(source.object.unwrap()))?);
        }
        Ok(source)
    }
    pub fn object(&self) -> ObjectId { self.object.unwrap() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{disk::weights::{SourceDisk, WeightReader}, image::FileRange, memory::{Location, MemoryRegion}, step::Posted};
    use {alloc::rc::Rc, core::cell::{Cell, RefCell}};
    struct Wire {
        visible: Rc<Cell<bool>>,
        pending: Rc<RefCell<Option<(u64, Location, u32)>>>,
    }
    impl BlockQueue for Wire {
        fn post(&mut self, source: u64, destination: Location, bytes: u32) -> Result<Posted> {
            *self.pending.borrow_mut() = Some((source, destination, bytes));
            Ok(Posted::Accepted)
        }
        fn poll(&mut self) -> Result<Option<Result<()>>> {
            if !self.visible.get() { return Ok(None); }
            Ok(self.pending.borrow_mut().take().map(|(source, destination, bytes)| {
                unsafe { (destination.address as *mut u8).write_bytes((source / 512) as u8, bytes as usize); }
                Ok(())
            }))
        }
    }
    #[test]
    fn system_source_reuses_the_queue_and_projects_weights_until_the_original_fence() {
        let _pool = objects::HostPool::new(1 << 20);
        let range = Range { address: 0, bytes: 65536 };
        let pin = unsafe { objects::with_memory(|m| {
            m.add_range(Tier::Disk, range).unwrap();
            let id = m.import(Kind::Program, Tier::Disk, range).unwrap();
            m.pin(id).unwrap()
        }) };
        let visible = Rc::new(Cell::new(false));
        let pending = Rc::new(RefCell::new(None));
        let queue = Reader::new(Box::new(Wire { visible: visible.clone(), pending: pending.clone() }) as Box<dyn BlockQueue>);
        let extent = SourceExtent { logical: 0, physical: 8192, bytes: 32768 };
        let mut catalogue = Box::new([0u8; 152]);
        catalogue[..8].copy_from_slice(b"MOSCAT02");
        for (at, value) in [(8, 2u32), (12, 128), (40, 1)] { catalogue[at..at + 4].copy_from_slice(&value.to_le_bytes()); }
        for (at, value) in [(16, 152u64), (48, 128), (136, 1024), (144, 4096)] { catalogue[at..at + 8].copy_from_slice(&value.to_le_bytes()); }
        unsafe {
            system(queue, extent, &pin).unwrap();
            assert_eq!(Source::open(0).unwrap().object(), pin.object());
            assert_eq!(Source::open(0).unwrap().extent, extent);
            let disk = SourceDisk::open(0, Box::leak(catalogue)).unwrap();
            let mut reader = WeightReader::new(disk, 1, 1);
            assert_eq!(reader.capacity(), 32768);
            let target = MemoryRegion::allocate_ram(Kind::Expert, 4096, 4096).unwrap();
            assert!(reader.read(FileRange { offset: 0, bytes: 512 }, &target, 512, 42).unwrap());
            for _ in 0..4 { assert_eq!(reader.poll(), Ok(None)); }
            assert_eq!(*pending.borrow(), Some((9216, Location { tier: Tier::Ram, address: target.physical().address + 512 }, 512)));
            visible.set(true);
            assert_eq!(reader.poll(), Ok(Some(42)));
            assert_eq!(core::slice::from_raw_parts(target.pointer().add(512), 512), &[18; 512]);
            reader.retire().unwrap();
            SOURCES = Vec::new();
        }
    }
}
