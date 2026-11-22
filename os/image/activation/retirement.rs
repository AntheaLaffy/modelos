// SPDX-License-Identifier: MIT
//! Resource retirement shared by the original Image stages. Actual map Steps
//! precede backing release; every refusal returns ownership to the same field.
use crate::{
    engine::{Node, Step},
    gpu::device::space::{Mapped, Pending, Reservation, Space},
    memory::{ObjectId, Tier},
    platform::objects,
    platform::objects::RamBuffer,
    resources::{Op, Status},
    Error, Result,
};
/// One Image-owned retirement Step and its original VA capability.
#[must_use = "Retain original retirement/VA ownership through failure or reset"]
pub(crate) struct Retirement {
    mapping: crate::gpu::retirement::Unmap<u64>,
    step: Step<'static, 1>,
    reservation: Option<Reservation>,
}
impl Retirement {
    /// # Safety
    /// The Image detached and drained every old compiler, CPU and device user.
    unsafe fn new(mapped: Mapped, step_id: u64) -> core::result::Result<Self, (Error, Mapped)> {
        let mapping = mapped.mapping();
        let node = Node {
            device: 0,
            op: Op::Unmap {
                object: mapping.object(),
                virtual_address: mapping.virtual_address(),
                bytes: mapping.bytes(),
            },
            after: &[],
        };
        let step = match Step::new(step_id, &[node], &[]) {
            Ok(step) => step,
            Err(error) => return Err((error, mapped)),
        };
        let (mapping, reservation) = mapped.into_unmap();
        Ok(Self {
            mapping,
            step,
            reservation: Some(reservation),
        })
    }
    fn poll(&mut self, space: &mut Space<'_>) -> Result<bool> {
        let step = &mut self.step;
        space
            .with_unmap_device(&mut self.mapping, |device| {
                if let Some(completion) = device.poll()? {
                    step.complete(0, completion)?;
                }
                if step.status() != Status::Complete {
                    step.post_ready(&mut [device])?;
                }
                Ok(())
            })
            .map_err(|error| {
                if let Some(cause) = self.mapping.error() {
                    refusal(c"unmap", cause, None, 0);
                }
                error
            })?;
        if self.step.status() != Status::Complete {
            return Ok(false);
        }
        if let Some(reservation) = self.reservation.take() {
            if let Err((error, reservation)) = space.release(reservation) {
                refusal(c"release_va", error, None, 0);
                self.reservation = Some(reservation);
                return Err(Error::Engine);
            }
        }
        Ok(true)
    }
}

/// One Image allocation slot shared by initialization and retirement owners.
/// It stores original capabilities, not another object table or allocator.
pub(crate) struct Allocation {
    pub id: Option<ObjectId>,
    pub reservation: Option<Reservation>,
    pub pending: Option<Pending>,
    pub mapped: Option<Mapped>,
    retiring: Option<Retirement>,
}
impl Allocation {
    pub fn new() -> Self {
        Self {
            id: None,
            reservation: None,
            pending: None,
            mapped: None,
            retiring: None,
        }
    }
    /// Post this slot's map, or finish the one it posted. `Ok(true)` once
    /// the mapping is fenced: the MMU's one invalidate has then completed,
    /// so the caller posts the next slot's map in the same call. An error
    /// is the MMU's, `true` when it came from the finish, with the slot's
    /// capabilities back in place.
    /// # Safety
    /// As for `Space::map`: nothing uses the slot's VA until it is fenced.
    pub unsafe fn map_step(
        &mut self,
        space: &mut Space<'_>,
    ) -> core::result::Result<bool, (crate::memory::Error, bool)> {
        if let Some(pending) = self.pending.take() {
            return match pending.finish(space) {
                Ok(mapped) => {
                    self.mapped = Some(mapped);
                    Ok(true)
                }
                Err((crate::memory::Error::Busy, pending)) => {
                    self.pending = Some(pending);
                    Ok(false)
                }
                Err((error, pending)) => {
                    self.pending = Some(pending);
                    Err((error, true))
                }
            };
        }
        let id = self.id.ok_or((crate::memory::Error::Invalid, false))?;
        let reservation = self
            .reservation
            .take()
            .ok_or((crate::memory::Error::Invalid, false))?;
        match space.map(id, reservation) {
            Ok(pending) => {
                self.pending = Some(pending);
                Ok(false)
            }
            Err((error, reservation)) => {
                self.reservation = Some(reservation);
                Err((error, false))
            }
        }
    }
    /// Includes a retirement whose Mapping already moved into the real MMU Step.
    pub fn has_ownership(&self) -> bool {
        self.id.is_some()
            || self.reservation.is_some()
            || self.pending.is_some()
            || self.mapped.is_some()
            || self.retiring.is_some()
    }
    /// # Safety
    /// All old model users and typed views have been detached after actual
    /// drainage. The containing charged frame stays live through this operation.
    pub unsafe fn retire(
        &mut self,
        space: &mut Space<'_>,
        next: &mut u64,
        last: &mut Option<Retirement>,
    ) -> crate::Result<bool> {
        if self.pending.is_some() {
            return Err(crate::Error::State);
        }
        if self.mapped.is_some() {
            let serial = next
                .checked_add(1)
                .filter(|_| *next != 0)
                .ok_or(crate::Error::Capacity)?;
            if self.retiring.is_some() {
                return Err(crate::Error::State);
            }
            let mapped = self.mapped.take().unwrap();
            match Retirement::new(mapped, *next) {
                Ok(r) => self.retiring = Some(r),
                Err((e, m)) => {
                    self.mapped = Some(m);
                    return Err(e);
                }
            }
            *next = serial;
        }
        if let Some(retiring) = self.retiring.as_mut() {
            if !retiring.poll(space)? {
                return Ok(false);
            }
            *last = self.retiring.take();
        }
        if let Some(reservation) = self.reservation.take() {
            if let Err((_e, r)) = space.release(reservation) {
                self.reservation = Some(r);
                return Err(crate::Error::Engine);
            }
        }
        if let Some(id) = self.id {
            let object = objects::with_memory(|m| m.get(id)).map_err(|_| crate::Error::Stale)?;
            if object.location.tier == Tier::Vram {
                space.free(id).map_err(|error| {
                    refusal(c"free_vram", error, Some(id), object.bytes);
                    crate::Error::Engine
                })?;
            }
            // RAM remains owned by its existing RamBuffer, retired by that owner.
            self.id = None;
        }
        Ok(true)
    }
}

impl Retirement {
    /// Original empty-batch Step after actual MMU and VA retirement.
    pub(crate) fn completed_step(&self) -> crate::Result<&crate::step::Step<'static, 1>> {
        if self.reservation.is_some()
            || !self.mapping.finished()
            || self.step.status() != crate::step::Status::Complete
        {
            return Err(crate::Error::State);
        }
        Ok(&self.step)
    }
}

/// # Safety
/// The caller detached every old model reader. `slots` remains in its original
/// charged frame through all MMU operations and uncertain completions.
pub(super) unsafe fn allocations(
    slots: *mut Allocation,
    cursor: &mut usize,
    space: &mut Space<'_>,
    next: &mut u64,
    last: &mut Option<Retirement>,
) -> Result<bool> {
    if *cursor != 0 {
        if (*slots.add(*cursor - 1)).retire(space, next, last)? {
            *cursor -= 1;
        }
        return Ok(false);
    }
    Ok(true)
}
/// # Safety
/// Every original CPU/device/mapping user has actually drained or retired.
pub(crate) unsafe fn buffer(slot: &mut Option<RamBuffer>) -> Result<()> {
    objects::retire_buffer(slot).map_err(|error| {
        refusal(
            c"retire_ram",
            error,
            slot.as_ref().map(RamBuffer::object),
            slot.as_ref().map_or(0, |owner| owner.physical().bytes),
        );
        Error::Engine
    })
}

/// Name the original storage refusal before a stage erases its error domain.
/// Observation only: ownership, retry and quarantine behavior are unchanged.
pub(crate) fn refusal(
    stage: &core::ffi::CStr,
    error: crate::memory::Error,
    object: Option<ObjectId>,
    bytes: u64,
) {
    #[cfg(all(feature = "kernel", target_os = "none"))]
    unsafe {
        use crate::log::{role_hex, write_str};
        write_str(c"ROLE_STORAGE_REFUSAL stage=".as_ptr().cast());
        write_str(stage.as_ptr().cast());
        write_str(c" memory_error=".as_ptr().cast());
        role_hex(error as u64);
        if let Some(object) = object {
            write_str(c" object=".as_ptr().cast());
            role_hex(u64::from(object.slot));
            write_str(c" generation=".as_ptr().cast());
            role_hex(u64::from(object.generation));
        }
        write_str(c" bytes=".as_ptr().cast());
        role_hex(bytes);
        write_str(c"; original_error_and_owners_retained\n".as_ptr().cast());
    }
    #[cfg(not(all(feature = "kernel", target_os = "none")))]
    let _ = (stage, error, object, bytes);
}
