// SPDX-License-Identifier: MIT
//! Production row-phase handoff: one fixed coordinator and fixed math roles.
//! The parent CPU Op retains all inputs/scratch while these child Steps drain.
use core::{
    ffi::c_void,
    mem::MaybeUninit,
    ptr::{addr_of, addr_of_mut},
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
};
use modelos_core::{
    step::{Device, Node, Op, Rows, Status, Step},
    worker::{CpuDevice, CpuKernels, CpuPool, CpuQueue, Worker},
    Error,
};
const WORKERS: usize = 18;
const TASKS: usize = 96;
type Task = unsafe extern "C" fn(*mut c_void, u32) -> i32;
#[derive(Clone, Copy)]
struct Phase {
    context: *mut c_void,
    task: Task,
}
static mut QUEUES: [CpuQueue<4>; WORKERS] = [const { CpuQueue::new() }; WORKERS];
static mut DEVICES: [MaybeUninit<CpuDevice<'static, 4>>; WORKERS] =
    [const { MaybeUninit::uninit() }; WORKERS];
static mut CONSUMERS: [MaybeUninit<Worker<'static, 4>>; WORKERS] =
    [const { MaybeUninit::uninit() }; WORKERS];
static mut NODES: [Node<'static>; TASKS] = [Node {
    device: 0,
    op: Op::Cpu {
        kernel: 1,
        args: 0,
        rows: Rows { first: 0, count: 1 },
    },
    after: &[],
}; TASKS];
static mut PHASE: MaybeUninit<Phase> = MaybeUninit::uninit();
static mut LAST: u64 = 0;
static mut ACTIVE: bool = false;
static mut POISONED: bool = false;
static READY: AtomicUsize = AtomicUsize::new(0);
static PARTICIPATING: AtomicUsize = AtomicUsize::new(0);
static STOP: AtomicBool = AtomicBool::new(false);
struct Kernels;
impl CpuKernels for Kernels {
    fn run(&mut self, kernel: u64, args: u64, rows: Rows) -> modelos_core::Result<()> {
        if kernel != 1 || args != addr_of!(PHASE) as u64 || rows.count != 1 {
            return Err(Error::Invalid);
        }
        let phase = unsafe { (*addr_of!(PHASE)).assume_init_read() };
        match unsafe { (phase.task)(phase.context, rows.first) } {
            0 => Ok(()),
            _ => Err(Error::Engine),
        }
    }
}
/// Serialized boot binding; each AP receives a distinct Image role index.
/// FPU and exception setup happen once in the role bootstrap, before polling.
#[no_mangle]
pub unsafe extern "C" fn mos_strata_role_phase_bind(count: u32) -> i32 {
    if count == 0 || count as usize > WORKERS || READY.load(Ordering::Acquire) != 0 {
        return -22;
    }
    for i in 0..count as usize {
        let queue = &mut *addr_of_mut!(QUEUES).cast::<CpuQueue<4>>().add(i);
        let Ok((device, worker)) = queue.split() else {
            return -5;
        };
        addr_of_mut!(DEVICES)
            .cast::<MaybeUninit<CpuDevice<'static, 4>>>()
            .add(i)
            .write(MaybeUninit::new(device));
        addr_of_mut!(CONSUMERS)
            .cast::<MaybeUninit<Worker<'static, 4>>>()
            .add(i)
            .write(MaybeUninit::new(worker));
    }
    PARTICIPATING.store(count as usize, Ordering::Release);
    READY.store(count as usize, Ordering::Release);
    0
}
/// Owner chooses queue participation between fenced phases; the platform
/// acknowledges actual core-role changes before posting more work.
#[no_mangle]
pub unsafe extern "C" fn mos_strata_role_phase_workers(count: u32) -> i32 {
    if ACTIVE
        || POISONED
        || STOP.load(Ordering::Acquire)
        || count == 0
        || count as usize > READY.load(Ordering::Acquire)
    {
        return -16;
    }
    PARTICIPATING.store(count as usize, Ordering::Release);
    0
}
/// One exclusive AP consumer per index. No scheduler or FPU ownership change.
#[no_mangle]
pub unsafe extern "C" fn mos_strata_role_worker_poll(index: u32) -> i32 {
    let count = READY.load(Ordering::Acquire);
    if count == 0 {
        return 0;
    }
    if index as usize >= count {
        return -22;
    }
    let worker = &mut *addr_of_mut!(CONSUMERS)
        .cast::<Worker<'static, 4>>()
        .add(index as usize);
    worker.run_one(&mut Kernels) as i32
}
/// Production cpu_tasks callback. Only the fixed coordinator calls this; never
/// concurrently or recursively. The caller retains context until this returns.
#[no_mangle]
pub unsafe extern "C" fn mos_strata_role_tasks(
    _: *mut c_void,
    context: *mut c_void,
    count: u32,
    task: Option<Task>,
) -> i32 {
    let workers = PARTICIPATING.load(Ordering::Acquire);
    if workers == 0 || ACTIVE || POISONED || STOP.load(Ordering::Acquire) {
        return -16;
    }
    let Some(task) = task else {
        return -22;
    };
    if count as usize > TASKS || context.is_null() {
        return -22;
    }
    if count == 0 {
        return 0;
    }
    let Some(id) = LAST.checked_add(1) else {
        return -28;
    };
    LAST = id;
    ACTIVE = true;
    addr_of_mut!(PHASE).write(MaybeUninit::new(Phase { context, task }));
    let nodes = addr_of_mut!(NODES).cast::<Node<'static>>();
    for i in 0..count as usize {
        nodes.add(i).write(Node {
            device: 0,
            op: Op::Cpu {
                kernel: 1,
                args: addr_of!(PHASE) as u64,
                rows: Rows {
                    first: i as u32,
                    count: 1,
                },
            },
            after: &[],
        });
    }
    let mut step =
        match Step::<TASKS>::new(id, core::slice::from_raw_parts(nodes, count as usize), &[]) {
            Ok(s) => s,
            Err(_) => {
                ACTIVE = false;
                return -22;
            }
        };
    let devices = core::slice::from_raw_parts_mut(
        addr_of_mut!(DEVICES).cast::<CpuDevice<'static, 4>>(),
        workers,
    );
    let mut pool = CpuPool::new(devices).unwrap();
    loop {
        match pool.poll() {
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
        if step.post_ready(&mut [&mut pool]).is_err() {
            POISONED = true;
            return -117;
        }
        match step.status() {
            Status::Complete => {
                ACTIVE = false;
                return 0;
            }
            Status::Failed(_) => {
                ACTIVE = false;
                return -5;
            }
            Status::Quarantined => {
                POISONED = true;
                return -117;
            }
            _ => core::hint::spin_loop(),
        }
    }
}
/// Drain-only stop, for teardown or a bounded component fixture. Poisoned or
/// active child graphs keep their descriptor storage and worker roles live.
#[no_mangle]
pub unsafe extern "C" fn mos_strata_role_phase_stop() -> i32 {
    if ACTIVE || POISONED || READY.load(Ordering::Acquire) == 0 {
        return -16;
    }
    STOP.store(true, Ordering::Release);
    0
}
#[no_mangle]
pub extern "C" fn mos_strata_role_phase_stopped() -> i32 {
    STOP.load(Ordering::Acquire) as i32
}
