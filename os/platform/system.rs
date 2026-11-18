// SPDX-License-Identifier: MIT
//! The actual boot System Image: the same NVMe owner, checked GPT partition,
//! charged immutable catalogue and original Scope/Object pins. Only small
//! metadata reads are synchronous. Payload initialization uses the existing
//! ExtentQueue -> DiskDevice -> Step path, with no second transport or loop.
use super::{
    boot::ImageSource,
    objects::{self, RamBuffer},
};
use crate::{
    disk::{BlockQueue, DiskDevice, ExtentQueue},
    image::{
        boot_memory::{Scope, Slot},
        gpt::{Header, Partition},
        BootCatalogue,
    },
    memory::{Kind, Lease, Tier},
    resources::{ObjectId, Range, SourceExtent},
};
use core::{
    mem::{align_of, size_of},
    ptr,
};
type Result<T> = crate::Result<T>;

/// An Image parse failure as this module's typed result, keeping its class.
fn image_error(error: crate::image::Error) -> crate::Error {
    match error {
        crate::image::Error::Invalid => crate::Error::Invalid,
        crate::image::Error::Unsupported => crate::Error::Engine,
        crate::image::Error::Missing => crate::Error::State,
        crate::image::Error::Stale => crate::Error::Stale,
        crate::image::Error::NoDevice => crate::Error::State,
    }
}
/// A partition translation failure: an offset outside the partition.
fn partition_error(_: crate::image::Error) -> crate::Error {
    crate::Error::Invalid
}

/// All original owners survive partial construction or possible DMA failure.
/// No destructor drops pins, frees memory, resets a controller or grants Ready.
#[must_use = "Retain the same original source and imported Scope through all users"]
pub struct System<S> {
    source: Option<S>,
    partition: Option<Partition>,
    arrays: Option<RamBuffer>,
    header: Option<RamBuffer>,
    metadata: Option<RamBuffer>,
    scope: Option<Scope<'static, 'static>>,
    source_object: Option<ObjectId>,
    source_pin: Option<Lease>,
    extent: *mut SourceExtent,
}
impl<S: ImageSource> System<S> {
    /// Read and validate the actual firmware namespace, then import original
    /// RAM extents/pins in the SAME platform ObjectMemory table. A failure
    /// returns every accepted owner; no raw-disk/model-header fallback exists.
    /// # Safety
    /// Boot/serialized owner only after actual RAM/direct-map/cache setup. S is
    /// the actual retained, exclusively owned read-only system namespace; its
    /// ImageSource reads return only after DMA drainage/CPU visibility. No
    /// consumer writes this catalogue or metadata, or original boot placements,
    /// while their retained owners are live. Failure is not a reset/fence.
    pub unsafe fn open(source: S, block_bytes: u32) -> core::result::Result<Self, (crate::Error, Self)> {
        let mut system = Self {
            source: Some(source),
            partition: None,
            arrays: None,
            header: None,
            metadata: None,
            scope: None,
            source_object: None,
            source_pin: None,
            extent: ptr::null_mut(),
        };
        match system.prepare(block_bytes) {
            Ok(()) => Ok(system),
            Err(e) => Err((e, system)),
        }
    }
    unsafe fn prepare(&mut self, block_bytes: u32) -> Result<()> {
        // Namespace::new supports 512 through 4096-byte logical blocks. This
        // stack block is that wire geometry, not a catalogue-size bound.
        if !block_bytes.is_power_of_two() || !(512..=4096).contains(&block_bytes) {
            return Err(crate::Error::Invalid);
        }
        let mut block = [0u8; 4096];
        let block = &mut block[..block_bytes as usize];
        let source = self.source.as_mut().ok_or(crate::Error::State)?;
        let capacity = source.capacity();
        source.read(block_bytes as u64, block)?;
        let header = Header::parse(block, capacity, block_bytes).map_err(image_error)?;
        let array = header.entry_read();
        let owned = RamBuffer::allocate(4, array.bytes, 4096).map_err(|_| crate::Error::Capacity)?;
        self.arrays = Some(owned);
        let target = core::slice::from_raw_parts_mut(
            self.arrays.as_ref().unwrap().pointer(),
            array.bytes as usize,
        );
        source.read(array.address, target)?;
        let partition = header.image(&target[..header.entry_bytes()]).map_err(image_error)?;
        self.partition = Some(partition);
        source.read(partition.translate(0, block_bytes as u64).map_err(partition_error)?, block)?;
        let n = BootCatalogue::header_bytes(&block[..32], partition.range().bytes).map_err(image_error)?;
        let retained =
            (n as u64).checked_add(block_bytes as u64 - 1).ok_or(crate::Error::Capacity)? & !(block_bytes as u64 - 1);
        if retained > partition.range().bytes || retained > isize::MAX as u64 {
            return Err(crate::Error::Capacity);
        }
        self.header = Some(RamBuffer::allocate(4, retained, 4096).map_err(|_| crate::Error::Capacity)?);
        let cpu = self.header.as_ref().unwrap().pointer();
        source.read(
            partition.translate(0, retained).map_err(partition_error)?,
            core::slice::from_raw_parts_mut(cpu, retained as usize),
        )?;
        // Both aliases refer to the SAME original pinned allocation, retained
        // by System for boot lifetime. No public API exports this static slice.
        let catalogue =
            BootCatalogue::parse(core::slice::from_raw_parts(cpu, n), partition.range().bytes).map_err(image_error)?;
        let count = catalogue.ram_count().map_err(image_error)?;
        let slots = count.checked_mul(size_of::<Slot>()).ok_or(crate::Error::Capacity)?;
        let extent_at = slots
            .checked_add(align_of::<SourceExtent>() - 1)
            .ok_or(crate::Error::Capacity)?
            & !(align_of::<SourceExtent>() - 1);
        let bytes = extent_at
            .checked_add(size_of::<SourceExtent>())
            .ok_or(crate::Error::Capacity)?;
        if count == 0 || bytes > isize::MAX as usize {
            return Err(crate::Error::Capacity);
        }
        self.metadata = Some(
            RamBuffer::allocate(
                4,
                bytes as u64,
                align_of::<Slot>().max(align_of::<SourceExtent>()) as u64,
            )
            .map_err(|_| crate::Error::Capacity)?,
        );
        let metadata = self.metadata.as_ref().unwrap().pointer();
        for i in 0..count {
            metadata.cast::<Slot>().add(i).write(Slot::FREE);
        }
        self.extent = metadata.add(extent_at).cast::<SourceExtent>();
        self.extent.write(partition.extent());
        let storage = core::slice::from_raw_parts_mut(metadata.cast::<Slot>(), count);
        let scope = objects::with_memory(|memory| Scope::import(memory, catalogue, storage));
        match scope {
            Ok(scope) => self.scope = Some(scope),
            Err((_, scope)) => {
                self.scope = Some(scope);
                return Err(crate::Error::Invalid);
            }
        }
        let object = objects::with_memory(|memory| {
            let range = Range {
                address: 0,
                bytes: partition.range().bytes,
            };
            memory.add_range(Tier::Disk, range)?;
            memory.import(Kind::Program, Tier::Disk, range)
        })
        .map_err(|_| crate::Error::Invalid)?;
        self.source_object = Some(object);
        self.source_pin = Some(objects::with_memory(|m| m.pin(object)).map_err(|_| crate::Error::Invalid)?);
        // This metadata transfer fenced before reads returned. Only that exact
        // temporary array allocation is retired; catalogue and Scope remain.
        let arrays = self.arrays.take().unwrap();
        if let Err((_, arrays)) = arrays.retire() {
            self.arrays = Some(arrays);
            return Err(crate::Error::State);
        }
        Ok(())
    }
    /// Parsed catalogue is metadata only, never loaded bootstrap/model bytes.
    pub fn catalogue(&self) -> Result<&BootCatalogue<'_>> {
        Ok(self.scope.as_ref().ok_or(crate::Error::State)?.catalogue())
    }
    /// Actual original system Image partition; no model geometry is inferred.
    pub fn partition(&self) -> Option<Partition> {
        self.partition
    }
}
/// Split borrows of the SAME original owners for one initialization Step.
/// The transport and pins keep the whole System borrowed through drainage.
pub struct Parts<'a, S: BlockQueue> {
    /// Original RAM reservations, not unowned raw physical addresses.
    pub scope: &'a Scope<'static, 'static>,
    /// Original whole logical system Image pin at Disk0.
    pub source: &'a Lease,
    /// Existing device over the original partition's same immutable extent.
    pub disk: DiskDevice<ExtentQueue<'a, S>>,
}
impl<S: ImageSource + BlockQueue> System<S> {
    /// Transfer the SAME live transport into the existing disk Step adapter.
    /// Metadata error preserves it in this System; repeated takes are refused.
    pub fn take_parts(&mut self, max_bytes: u32) -> Result<Parts<'_, S>> {
        if max_bytes == 0
            || self.scope.as_ref().is_none_or(|s| !s.complete())
            || self.source_pin.is_none()
            || self.extent.is_null()
        {
            return Err(crate::Error::Invalid);
        }
        let source = self.source.take().ok_or(crate::Error::State)?;
        let capacity = source.capacity();
        let extents = unsafe { core::slice::from_raw_parts(self.extent, 1) };
        let queue = match ExtentQueue::try_new(source, extents, capacity) {
            Ok(q) => q,
            Err((_, source)) => {
                self.source = Some(source);
                return Err(crate::Error::Invalid);
            }
        };
        // max_bytes has already been admitted; Device::new has no I/O/failure
        // branch left. Do not fabricate a new queue or return a lost owner.
        let disk = DiskDevice::new(queue, max_bytes).map_err(|_| crate::Error::Invalid)?;
        Ok(Parts {
            scope: self.scope.as_ref().unwrap(),
            source: self.source_pin.as_ref().unwrap(),
            disk,
        })
    }
}

mod initialize;
/// Same original disk activation, advanced by the existing owner passes.
pub use initialize::{Initialize, Initialized};
