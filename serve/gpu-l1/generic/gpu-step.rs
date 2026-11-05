// SPDX-License-Identifier: MIT
// The generic Image has two GPU entry points: prefill and decode. The native
// adapter chooses the captured bucket and retains its original segment fences.
use crate::{checked,Phase,Result,Error,SLOTS,Work,Handle};
use crate::step::{Completion, Device, Node, Op, Posted, Status, Step, Ticket};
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
const EMPTY_GPU_WORK: Work = Work {
    handle: Handle {
        slot: 0,
        generation: 0,
    },
    request: 0,
    position: 0,
    token: 0,
    count: 0,
};
// Separate from Instance storage: its immutable slice stays valid while the
// owner mutates unrelated admission state. Only this serialized GPU adapter
// writes it, after the previous Step has drained and dropped all references.
static mut GPU_STEP_BATCH: [Work; SLOTS] = [EMPTY_GPU_WORK; SLOTS];
extern "C" {
    fn mos_engine_submit(phase: u32, count: u32, work: *const Work) -> i32;
    fn mos_engine_poll(output: *mut u32) -> i32;
}
struct GpuDevice<'a> {
    ticket: &'a mut Option<Ticket>,
    output: &'a mut [u32],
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
            } if *program <= 1 => *program,
            _ => return Err(Error::Invalid),
        };
        // Native post copies the descriptors before publishing the doorbell.
        checked(unsafe { mos_engine_submit(phase as u32, batch.len() as u32, batch.as_ptr()) })?;
        *self.ticket = Some(ticket);
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> Result<Option<Completion>> {
        if self.ticket.is_none() {
            return Ok(None);
        }
        let status = unsafe { mos_engine_poll(self.output.as_mut_ptr()) };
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
    task: Option<Step<'static, 1>>,
    ticket: Option<Ticket>,
    serial: u64,
    count: usize,
}
impl Gpu {
    pub(crate) const fn new() -> Self {
        Self {
            task: None,
            ticket: None,
            serial: 0,
            count: 0,
        }
    }
    pub(crate) fn post_gpu(&mut self, phase: Phase, work: &[Work]) -> Result<bool> {
        if self.task.is_some() || self.ticket.is_some() {
            return Err(Error::State);
        }
        if work.is_empty() || work.len() > SLOTS {
            return Err(Error::Invalid);
        }
        self.serial = self.serial.checked_add(1).ok_or(Error::Capacity)?;
        self.count = work.len();
        // SAFETY: kernel SERVICE has exactly one serialized owner. No old Step
        // survives this point; on an uncertain fence it is retained forever,
        // so this storage is never overwritten while the device may own it.
        let batch = unsafe {
            core::ptr::copy_nonoverlapping(
                work.as_ptr(),
                core::ptr::addr_of_mut!(GPU_STEP_BATCH).cast::<Work>(),
                work.len(),
            );
            core::slice::from_raw_parts(
                core::ptr::addr_of!(GPU_STEP_BATCH).cast::<Work>(),
                work.len(),
            )
        };
        self.task = Some(Step::new(
            self.serial,
            if phase == Phase::Prefill {
                &PREFILL_STEP
            } else {
                &DECODE_STEP
            },
            batch,
        )?);
        let mut device = GpuDevice {
            ticket: &mut self.ticket,
            output: &mut [],
        };
        let posted = self.task.as_mut().unwrap().post_ready(&mut [&mut device])?;
        if posted != 1 {
            return Err(Error::State);
        }
        Ok(false)
    }
    pub(crate) fn poll_gpu(&mut self, output: &mut [u32]) -> Result<bool> {
        if output.len() != self.count {
            return Err(Error::Invalid);
        }
        let task = self.task.as_mut().ok_or(Error::State)?;
        let mut device = GpuDevice {
            ticket: &mut self.ticket,
            output,
        };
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
