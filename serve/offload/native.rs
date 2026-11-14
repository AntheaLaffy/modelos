// SPDX-License-Identifier: MIT
//! Production expert row phases on the shared role mailbox, not AP spin rings.
use core::{cell::UnsafeCell, ffi::c_void, mem::MaybeUninit, ptr::addr_of_mut};
use modelos_core::{
    mailbox::{MailboxDevice, Roles, Slot},
    engine::{Device, Node, Op, Rows, Status, Step},
    Error, Result,
};
const WORKERS: usize = 18;
const TASKS: usize = 96;
pub(super) type Task = unsafe extern "C" fn(*mut c_void, u32) -> i32;
extern "C" {
    fn role_reconfigure(cpu: u32, role: u32, boundary: u64) -> i32;
    fn role_cpu_post(
        cpu: u32,
        run: unsafe extern "C" fn(*mut c_void),
        arg: *mut c_void,
        boundary: u64,
    ) -> i32;
    fn role_cpu_done(cpu: u32) -> i32;
    fn role_next_boundary() -> u64;
    static role_cpus: u32;
}
pub(super) struct Native;
// Safety: runtime.c publishes/dones with Release/Acquire and gives one AP the
// descriptor. Its error leaves our slots retained and this port quarantined.
unsafe impl Roles for Native {
    fn reconfigure(&mut self, cpu: u32, active: bool, boundary: u64) -> Result<()> {
        checked(unsafe { role_reconfigure(cpu, u32::from(active), boundary) })
    }
    unsafe fn post(
        &mut self,
        cpu: u32,
        run: unsafe extern "C" fn(*mut c_void),
        descriptor: *mut c_void,
        boundary: u64,
    ) -> Result<()> {
        checked(role_cpu_post(cpu, run, descriptor, boundary))
    }
    fn done(&mut self, cpu: u32) -> Result<bool> {
        match unsafe { role_cpu_done(cpu) } {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(Error::Engine),
        }
    }
}
fn checked(rc: i32) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(Error::Engine)
    }
}
fn errno(error: Error) -> i32 {
    match error {
        Error::Invalid => -22,
        Error::State => -16,
        Error::Capacity => -28,
        _ => -117,
    }
}
pub(super) unsafe extern "C" fn kernel(program: u64, args: u64, first: u32, count: u32) -> i32 {
    if count != 1 {
        return -22;
    }
    let task: Task = core::mem::transmute(program as usize);
    task(args as *mut c_void, first)
}
static mut SLOTS: [UnsafeCell<Slot>; WORKERS] =
    [const { UnsafeCell::new(Slot::new(kernel)) }; WORKERS];
static mut PORT: MaybeUninit<MailboxDevice<'static, Native, WORKERS>> = MaybeUninit::uninit();
static mut LIMIT: u32 = 0;
static mut LAST: u64 = 0;
static mut STOPPED: bool = false;
static mut POISONED: bool = false;
unsafe fn port() -> &'static mut MailboxDevice<'static, Native, WORKERS> {
    &mut *addr_of_mut!(PORT).cast()
}

/// Capacity of the actual booted worker set, bounded by the mailbox slots.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_capacity() -> u32 {
    WORKERS.min(role_cpus.saturating_sub(2) as usize) as u32
}

/// Serialized owner binding. Core 0 owns the engine, core 1 can coordinate an
/// outer CPU Op; rows use the remaining distinct booted cores, on demand.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_bind(count: u32) -> i32 {
    if (LIMIT != 0 && !STOPPED)
        || POISONED
        || count == 0
        || count as usize > WORKERS
        || count + 2 > role_cpus
    {
        return -22;
    }
    let cpus = core::array::from_fn(|i| i as u32 + 2);
    let device = match MailboxDevice::new(Native, &*addr_of_mut!(SLOTS), cpus) {
        Ok(port) => port,
        Err(error) => return errno(error),
    };
    addr_of_mut!(PORT).write(MaybeUninit::new(device));
    LIMIT = count;
    STOPPED = false;
    0
}
#[no_mangle]
pub unsafe extern "C" fn mos_offload_workers(count: u32, boundary: u64) -> i32 {
    if LIMIT == 0 || STOPPED || POISONED || count > LIMIT {
        return -16;
    }
    match port().resize(count as usize, boundary) {
        Ok(()) => 0,
        Err(error) => errno(error),
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_offload_tasks(
    _: *mut c_void,
    context: *mut c_void,
    count: u32,
    task: Option<Task>,
) -> i32 {
    if LIMIT == 0 || STOPPED || POISONED {
        return -16;
    }
    let Some(task) = task else {
        return -22;
    };
    if count as usize > TASKS || context.is_null() {
        return -22;
    }
    let device = port();
    if !device.is_drained() || device.workers() == 0 {
        return -16;
    }
    let Some(id) = LAST.checked_add(1) else {
        return -28;
    };
    LAST = id;
    let nodes: [Node<'_>; TASKS] = core::array::from_fn(|i| Node {
        device: 0,
        op: Op::Cpu {
            kernel: task as usize as u64,
            args: context as u64,
            rows: Rows {
                first: i as u32,
                count: 1,
            },
        },
        after: &[],
    });
    let mut step = match Step::<TASKS>::new(id, &nodes[..count as usize], &[]) {
        Ok(step) => step,
        Err(error) => return errno(error),
    };
    loop {
        match device.poll() {
            Ok(Some(completion)) => {
                if step.complete(0, completion).is_err() {
                    POISONED = true;
                    return -117;
                }
            }
            Ok(None) => {}
            Err(_) => {
                POISONED = true;
                return -117;
            }
        }
        if step.post_ready(&mut [device]).is_err() {
            POISONED = true;
            return -117;
        }
        match step.status() {
            Status::Complete => return 0,
            Status::Failed(_) => return -5,
            Status::Quarantined => {
                POISONED = true;
                return -117;
            }
            _ => core::hint::spin_loop(),
        }
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_offload_stop() -> i32 {
    if LIMIT == 0 || STOPPED || POISONED {
        return -16;
    }
    match port().resize(0, role_next_boundary()) {
        Ok(()) => {
            STOPPED = true;
            0
        }
        Err(error) => errno(error),
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_offload_stopped() -> i32 {
    STOPPED as i32
}

/// Functional boot check of the real mailbox CPU port. This deliberately uses
/// byte rows, not model output: the production expert oracle is a separate gate.
pub unsafe fn probe() -> Result<()> {
    unsafe extern "C" fn row(args: *mut c_void, first: u32) -> i32 {
        (args as *mut u64)
            .add(first as usize)
            .write(first as u64 ^ 0x5a5a);
        0
    }
    if role_cpus < 3 {
        return Err(Error::Capacity);
    }
    static mut PROBE_SLOTS: [UnsafeCell<Slot>; 2] =
        [const { UnsafeCell::new(Slot::new(kernel)) }; 2];
    static mut PROBE_OUTPUT: [u64; 8] = [0; 8];
    let mut device = MailboxDevice::new(Native, &*addr_of_mut!(PROBE_SLOTS), [1, 2])?;
    let output = &mut *addr_of_mut!(PROBE_OUTPUT);
    for workers in [1, 2] {
        device.resize(workers, role_next_boundary())?;
        let nodes: [Node<'_>; 8] = core::array::from_fn(|i| Node {
            device: 0,
            op: Op::Cpu {
                kernel: row as *const () as usize as u64,
                args: output.as_mut_ptr() as u64,
                rows: Rows {
                    first: i as u32,
                    count: 1,
                },
            },
            after: &[],
        });
        let mut step = Step::<8>::new(workers as u64, &nodes, &[])?;
        loop {
            if let Some(completion) = device.poll()? {
                step.complete(0, completion)?;
            }
            step.post_ready(&mut [&mut device])?;
            match step.status() {
                Status::Complete => break,
                Status::Failed(_) | Status::Quarantined => return Err(Error::Engine),
                _ => core::hint::spin_loop(),
            }
        }
        if output
            .iter()
            .enumerate()
            .any(|(i, v)| *v != i as u64 ^ 0x5a5a)
        {
            return Err(Error::Engine);
        }
        output.fill(0);
    }
    device.resize(0, role_next_boundary())?;
    extern "C" {
        fn role_puts(text: *const u8);
    }
    role_puts(
        c"ROLE_STEP_MAILBOX_PASS rows=16 workers=1,2 fpu=boot no_kthreads=1\n"
            .as_ptr()
            .cast(),
    );
    Ok(())
}
