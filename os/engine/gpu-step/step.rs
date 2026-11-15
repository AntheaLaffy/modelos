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
// The C engine context, for an Instance that has no native device. A test
// links no kernel, so these four are answered here; the answers are the same
// "nothing to do" the kernel's own C returns for an idle context, and no test
// that matters goes through them - the native device is the path under test.
#[cfg(test)]
mod c_engine {
    use super::Work;
    #[no_mangle]
    pub extern "C" fn mos_engine_instance_submit(_: *mut core::ffi::c_void, _: u32, _: u32, _: *const Work) -> i32 {
        -22
    }
    #[no_mangle]
    pub extern "C" fn mos_engine_instance_poll(_: *mut core::ffi::c_void, _: *mut u32) -> i32 { 0 }
    #[no_mangle]
    pub extern "C" fn mos_engine_instance_placement_post(_: *mut core::ffi::c_void, _: u32, _: u64) -> i32 { -22 }
    #[no_mangle]
    pub extern "C" fn mos_engine_instance_placement_poll(_: *mut core::ffi::c_void, _: u64) -> i32 { 0 }
    // The queries the owner loop reaches, answered as an idle C context does.
    #[no_mangle]
    pub extern "C" fn mos_engine_instance_batch(_: *mut core::ffi::c_void, _: u32, _: u32, _: *const Work, _: *mut u32) -> i32 { -22 }
    #[no_mangle]
    pub extern "C" fn mos_engine_instance_channel(_: *mut core::ffi::c_void) -> i32 { -1 }
    #[no_mangle]
    pub extern "C" fn mos_engine_instance_prefill_quantum(_: *mut core::ffi::c_void, requested: u32, _: u32, _: *const Work) -> i32 { requested as i32 }
    #[no_mangle]
    pub extern "C" fn mos_engine_instance_prefix_invalidate(_: *mut core::ffi::c_void) -> i32 { 0 }
    #[no_mangle]
    pub extern "C" fn mos_engine_instance_prefix_publish(_: *mut core::ffi::c_void, _: *const Work, _: u64) -> i32 { 1 }
    #[no_mangle]
    pub extern "C" fn mos_engine_instance_prefix_restore_poll(_: *mut core::ffi::c_void, _: u64) -> i32 { 1 }
    #[no_mangle]
    pub extern "C" fn mos_engine_instance_release(_: *mut core::ffi::c_void, _: *const Work) -> i32 { 0 }
}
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
/// The native device an Instance uses when it holds one: a real Channel and
/// the submissions its Program compiled.
///
/// This is the Rust replacement for `mos_engine_instance_submit`/`_poll`: the
/// same `Device` trait and Step protocol, with no C. `GpuDevice` borrows the
/// submission slice and the flight table, so both must outlive it.
pub(crate) struct Native<'a> {
    pub(crate) device: crate::gpu::execution::GpuDevice<'a>,
}

impl<'a> Native<'a> {
    /// `flights` is the owner's charged RAM Object and must be as deep as the
    /// Channel, which `GpuDevice::new` checks.
    pub(crate) fn new(
        channel: crate::gpu::channel::Channel,
        submissions: &'a [crate::gpu::execution::Submission<'a>],
        flights: &'a mut [crate::gpu::execution::Flight],
    ) -> Result<Self> {
        match crate::gpu::execution::GpuDevice::new(channel, submissions, flights) {
            Ok(device) => Ok(Self { device }),
            Err((error, _)) => Err(error),
        }
    }
}

pub(crate) struct Gpu {
    pub(crate) context: *mut core::ffi::c_void,
    /// Set when this Instance drives a native device. `context` is then only
    /// what the C identity calls still read.
    pub(crate) native: Option<Native<'static>>,
    /// The Image's format, recorded at load. `prefix_restore_serializes_steps`
    /// asks it on every Step, and a Graph Image is the one that has to
    /// serialize its restores.
    pub(crate) format: u32,
    /// Whether one Step may carry ready prompts and ready decode rows
    /// together. A capability of the model's Step builder, recorded when the
    /// engine is created, so a later Step does not ask the C context.
    pub(crate) mixed: bool,
    /// How long the owner waits for a prefill set to fill before it starts
    /// one. Recorded at creation, so a gather does not ask the C context.
    pub(crate) gather_ns: u64,
    /// The envelope, identity and name of the Image this engine was loaded
    /// from. They are what every one of the old `mos_engine_instance_*`
    /// metadata queries read, so the engine answers them itself.
    pub(crate) bounds: Option<crate::Envelope>,
    pub(crate) identity: Option<crate::Identity>,
    pub(crate) name: [u8; 256],
    /// The Image key this engine was loaded from. The typed path has no C
    /// context to ask, so the key is held here; a context path fills it from
    /// the C once, at creation.
    pub(crate) image_key: u64,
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
            native: None,
            format: 0,
            mixed: false,
            gather_ns: 0,
            bounds: None,
            identity: None,
            name: [0; 256],
            image_key: 0,
        }
    }
    /// An Instance that drives a native device from its first Step: no C
    /// context, and `post_gpu`/`poll_task` take the native branch.
    pub(crate) fn with_native(native: Native<'static>) -> Self {
        let mut gpu = Self::new();
        gpu.native = Some(native);
        gpu
    }
    /// Whether this Instance drives a native device.
    pub(crate) fn is_native(&self) -> bool {
        self.native.is_some()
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
        // A native Instance posts through its own Device.
        if let Some(native) = self.native.as_mut() {
            self.task.as_mut().unwrap().post_ready(&mut [&mut native.device])?;
            return Ok(false);
        }
        // With neither a native device nor a C context there is nothing to
        // post to. Say so, rather than posting to a null context.
        if self.context.is_null() {return Err(Error::Engine);}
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
        if let Some(native) = self.native.as_mut() {
            self.task.as_mut().unwrap().post_ready(&mut [&mut native.device])?;
            return Ok(self.serial);
        }
        if self.context.is_null() {return Err(Error::Engine);}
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
            if let Some(native) = self.native.as_mut() {
                self.task.as_mut().unwrap().post_ready(&mut [&mut native.device])?;
            } else {
                let mut device = GpuDevice {
                    context: self.context,
                    ticket: &mut self.ticket,
                    output: &mut [],
                    placement: true,
                };
                self.task.as_mut().unwrap().post_ready(&mut [&mut device])?;
            }
            if self.ticket.is_none() {
                return Ok(false);
            }
        }
        // A placement Step's Op is a GPU program like any other, so the
        // native branch in `poll_task` completes it; the empty output slice
        // matches `count == 0`.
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
        // The native device first: it is the same Step protocol over a real
        // Channel, and nothing about it needs the C context.
        //
        // `output` is not written here. The C's poll copied tokens into the
        // caller's buffer; a native Step leaves them where the compiled
        // Program put them (`Compiled::tokens_address`), because the device
        // wrote into a mapping the owner already holds. Copying them again
        // would be a second, uncosted transfer.
        if let Some(native) = self.native.as_mut() {
            let task = self.task.as_mut().ok_or(Error::State)?;
            if self.ticket.is_none() {
                task.post_ready(&mut [&mut native.device])?;
            }
            match native.device.poll() {
                Ok(Some(completion)) => {
                    self.ticket = None;
                    self.task.as_mut().ok_or(Error::State)?.complete(0, completion)?;
                }
                Ok(None) => return Ok(false),
                Err(_) => {
                    self.task.as_mut().ok_or(Error::State)?.quarantine();
                    return Err(Error::Quarantined);
                }
            }
            if self.task.as_ref().ok_or(Error::State)?.status() != Status::Complete {
                return Ok(false);
            }
            self.task = None;
            return Ok(true);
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

#[cfg(test)]
#[path = "native_tests.rs"]
mod native_tests;
