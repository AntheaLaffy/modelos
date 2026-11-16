// SPDX-License-Identifier: MIT
//! Catalogue iteration and retained completed Image activations.
//! These own data and pins only; the original boot/Engine pass progresses every
//! disk, mapping, upload and binding through its existing stages.
use super::{
    acceptance::Acceptance, body::Body, code::Code, resources::Resources, upload::Upload,
    Activation,
};
use crate::{
    engine::step::Status,
    image::{loading::NativeSources, BootCatalogue},
    platform::objects::RamBuffer,
    Error, Result,
};
use core::{
    mem::{align_of, size_of},
    ptr,
};

/// All original stage owners after binding. Their references target pinned
/// charged frames, never the address of this movable collection of handles.
#[must_use = "Retain all source, payload, mapping and compiler pins through final users or reset"]
pub struct Completed {
    image: Activation,
    body: Body,
    upload: Upload<'static>,
    code: Code<'static>,
    resources: Resources<'static>,
    acceptance: Acceptance,
}
impl Completed {
    /// Collect existing owners without constructing or copying any resource.
    /// Validation before retention checks their actual completed handoffs.
    pub fn new(
        image: Activation,
        body: Body,
        upload: Upload<'static>,
        code: Code<'static>,
        resources: Resources<'static>,
        acceptance: Acceptance,
    ) -> Self {
        Self {
            image,
            body,
            upload,
            code,
            resources,
            acceptance,
        }
    }
    fn validate(&self) -> Result<()> {
        let id = self.body.instance();
        if id == 0
            || self.code.instance() != id
            || self.resources.instance() != id
            || self.acceptance.instance() != id
            || !self.acceptance.is_complete()
            || self.image.directory()?.metadata().key != self.body.directory()?.metadata().key
            || !core::ptr::eq(self.resources.model(), self.code.model()?)
            || self.upload.completed_step()?.status() != Status::Complete
            || self.code.completed_step()?.status() != Status::Complete
            || self.resources.completed_step()?.status() != Status::Complete
        {
            return Err(Error::State);
        }
        Ok(())
    }
}
/// One exact charged table keeps the original completed stage owners alive.
/// No second object registry, allocation policy, model cache or device loop.
#[must_use = "Keep completed activations until all original users drain or actual reset"]
pub struct Retained {
    _metadata: Option<RamBuffer>,
    slots: *mut Completed,
    len: usize,
    capacity: usize,
}
impl Retained {
    /// # Safety
    /// The serialized original owner, after Memory/direct-map initialization.
    /// All sources/frames must remain pinned; dropping this table grants no free.
    pub unsafe fn new(catalogue: &BootCatalogue<'_>) -> Result<Self> {
        let capacity = NativeSources::count(catalogue)?;
        if capacity == 0 {
            return Ok(Self {
                _metadata: None,
                slots: ptr::null_mut(),
                len: 0,
                capacity,
            });
        }
        let bytes = capacity
            .checked_mul(size_of::<Completed>())
            .filter(|n| *n <= isize::MAX as usize)
            .ok_or(Error::Capacity)?;
        let metadata = RamBuffer::allocate(4, bytes as u64, align_of::<Completed>() as u64)
            .map_err(|_| Error::Capacity)?;
        let slots = metadata.pointer().cast();
        Ok(Self {
            _metadata: Some(metadata),
            slots,
            len: 0,
            capacity,
        })
    }
    /// Transfer successful owners only. Any refusal returns every original
    /// resource handle intact so the caller can retain it for recovery.
    pub fn push(&mut self, completed: Completed) -> core::result::Result<(), (Error, Completed)> {
        let admitted = completed.validate().and_then(|()| {
            if self.len >= self.capacity {
                Err(Error::Capacity)
            } else {
                Ok(())
            }
        });
        if let Err(e) = admitted {
            return Err((e, completed));
        }
        unsafe {
            self.slots.add(self.len).write(completed);
        }
        self.len += 1;
        Ok(())
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}
