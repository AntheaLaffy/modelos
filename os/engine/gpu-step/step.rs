// SPDX-License-Identifier: MIT
// The generic Image has two GPU entry points: prefill and decode. The native
// adapter chooses the captured bucket and retains its original segment fences.
use crate::step::{Completion, Device, Node, Op, Posted, Status, Step, Ticket};
use super::checked;
use crate::{Error, Phase, Result, Work};
static PREFILL_STEP: [Node<'static>; 1] = [Node {
    device: 0,
    op: Op::Gpu {
        program: 0,
        segment: 0,
        bindings: 0,
    },
    after: &[],
}];
static DECODE_STEP: [Node<'static>; 1] = [Node {
    device: 0,
    op: Op::Gpu {
        program: 1,
        segment: 0,
        bindings: 0,
    },
    after: &[],
}];
extern "C" {
    fn mos_engine_instance_submit(context: *mut core::ffi::c_void, phase: u32, count: u32, work: *const Work) -> i32;
    fn mos_engine_instance_poll(context: *mut core::ffi::c_void, output: *mut u32) -> i32;
    fn mos_engine_instance_placement_post(context: *mut core::ffi::c_void, resident: u32, step: u64) -> i32;
    fn mos_engine_instance_placement_poll(context: *mut core::ffi::c_void, step: u64) -> i32;
}
struct GpuDevice<'a> {
    context: *mut core::ffi::c_void,
    ticket: &'a mut Option<Ticket>,
    output: &'a mut [u32],
    placement: bool,
}
impl Device for GpuDevice<'_> {
    fn post(&mut self, ticket: Ticket, op: &Op<'_>, batch: &[Work]) -> Result<Posted> {
        if self.ticket.is_some() {
            return Ok(Posted::Busy);
        }
        let phase = match op {
            Op::Gpu {
                program,
                segment: 0,
                bindings: 0,
            } if *program <= 3 => *program,
            _ => return Err(Error::Invalid),
        };
        // Native post copies the descriptors before publishing the doorbell.
        if self.placement {
            if phase < 2 || !batch.is_empty() {
                return Err(Error::Invalid);
            }
            match unsafe { mos_engine_instance_placement_post(self.context, (phase - 2) as u32, ticket.step) } {
                -11 | -16 => return Ok(Posted::Busy),
                status => checked(status)?,
            }
        } else {
            if phase > 1 || batch.is_empty() {
                return Err(Error::Invalid);
            }
            match unsafe {
                mos_engine_instance_submit(self.context, phase as u32, batch.len() as u32, batch.as_ptr())
            } {
                -11 | -16 => return Ok(Posted::Busy),
                status => checked(status)?,
            }
        }
        *self.ticket = Some(ticket);
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> Result<Option<Completion>> {
        if self.ticket.is_none() {
            return Ok(None);
        }
        let status = unsafe {
            if self.placement {
                mos_engine_instance_placement_poll(self.context, self.ticket.unwrap().step)
            } else {
                mos_engine_instance_poll(self.context, self.output.as_mut_ptr())
            }
        };
        if status < 0 {
            return Err(Error::Engine);
        }
        if status == 0 {
            return Ok(None);
        }
        Ok(Some(Completion {
            ticket: self.ticket.take().unwrap(),
            result: Ok(()),
        }))
    }
}
pub(crate) struct Gpu {
    pub(crate) context: *mut core::ffi::c_void,
    task: Option<Step<'static, 1>>,
    ticket: Option<Ticket>,
    serial: u64,
    count: usize,
    batch:*mut Work,
    capacity:usize,
    placement: bool,
}
impl Gpu {
    pub(crate) const fn new() -> Self {
        Self {
            context: core::ptr::null_mut(),
            task: None,
            ticket: None,
            serial: 0,
            count: 0,
            batch:core::ptr::null_mut(),
            capacity:0,
            placement: false,
        }
    }
    /// Owner supplies one disjoint charged arena, retained through Task fence
    /// or recovery. Only this adapter writes its immutable posted Work copy.
    pub(crate) unsafe fn bind_batch_storage(&mut self,batch:*mut Work,capacity:usize) {
        debug_assert!(self.task.is_none()&&self.ticket.is_none());
        self.batch=batch;self.capacity=capacity;
    }
    pub(crate) fn post_gpu(&mut self, phase: Phase, work: &[Work]) -> Result<bool> {
        if self.task.is_some() || self.ticket.is_some() {
            return Err(Error::State);
        }
        if work.is_empty() || work.len() > self.capacity || self.batch.is_null() {
            return Err(Error::Invalid);
        }
        self.serial = self.serial.checked_add(1).ok_or(Error::Capacity)?;
        self.count = work.len();
        self.placement = false;
        // Copy into this Instance's charged Task arena before any post. The
        // borrow is stable through completion/quarantine, including Busy retry.
        // It never points into the caller's mutable admission/round buffer.
        unsafe {core::ptr::copy_nonoverlapping(work.as_ptr(),self.batch,work.len());}
        let batch=unsafe {core::slice::from_raw_parts(self.batch,work.len())};
        self.task = Some(Step::new(self.serial,
            if phase==Phase::Prefill {&PREFILL_STEP}else{&DECODE_STEP},batch)?);
        let mut device = GpuDevice {
            context: self.context,
            ticket: &mut self.ticket,
            output: &mut [],
            placement: self.placement,
        };
        self.task.as_mut().unwrap().post_ready(&mut [&mut device])?;
        Ok(false)
    }
    pub(crate) fn post_placement_step(&mut self, resident: bool) -> Result<u64> {
        if self.task.is_some() || self.ticket.is_some() {
            return Err(Error::State);
        }
        self.serial = self.serial.checked_add(1).ok_or(Error::Capacity)?;
        self.count = 0;
        self.placement = true;
        let nodes = [Node {
            device: 0,
            op: Op::Gpu {
                program: 2 + u64::from(resident),
                segment: 0,
                bindings: 0,
            },
            after: &[],
        }];
        self.task = Some(Step::new_owned(self.serial, &nodes, &[])?);
        let mut device = GpuDevice {
            context: self.context,
            ticket: &mut self.ticket,
            output: &mut [],
            placement: true,
        };
        self.task.as_mut().unwrap().post_ready(&mut [&mut device])?;
        Ok(self.serial)
    }
    pub(crate) fn poll_placement_step(&mut self, ticket: u64) -> Result<bool> {
        if !self.placement || self.serial != ticket || self.task.is_none() {
            return Err(Error::Stale);
        }
        if self.ticket.is_none() {
            let mut device = GpuDevice {
            context: self.context,
                ticket: &mut self.ticket,
                output: &mut [],
                placement: true,
            };
            self.task.as_mut().unwrap().post_ready(&mut [&mut device])?;
            if self.ticket.is_none() {
                return Ok(false);
            }
        }
        self.poll_task(&mut [])
    }
    pub(crate) fn poll_gpu(&mut self, output: &mut [u32]) -> Result<bool> {
        if self.placement {
            return Err(Error::State);
        }
        self.poll_task(output)
    }
    fn poll_task(&mut self, output: &mut [u32]) -> Result<bool> {
        if output.len() != self.count {
            return Err(Error::Invalid);
        }
        let task = self.task.as_mut().ok_or(Error::State)?;
        let mut device = GpuDevice {
            context: self.context,
            ticket: &mut self.ticket,
            output,
            placement: self.placement,
        };
        if device.ticket.is_none() {
            task.post_ready(&mut [&mut device])?;
            if device.ticket.is_none() { return Ok(false); }
        }
        match device.poll() {
            Ok(Some(completion)) => task.complete(0, completion)?,
            Ok(None) => return Ok(false),
            Err(_) => {
                task.quarantine();
                return Err(Error::Quarantined);
            }
        }
        if task.status() != Status::Complete {
            return Ok(false);
        }
        self.task = None;
        Ok(true)
    }
}
