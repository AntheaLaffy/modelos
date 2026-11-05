// SPDX-License-Identifier: MIT
//! Serialized CPL-0 bridge for disk activation Steps on the fixed-role image.
#![no_std]
#[cfg(feature = "cpu-worker")]
use core::sync::atomic::{AtomicBool, Ordering};
use core::{
    ffi::c_void,
    mem::MaybeUninit,
    ptr::{addr_of, addr_of_mut},
};
use modelos_core::{
    disk::{DiskDevice, RoleBlockQueue},
    step::{Device, Extent, Node, Op, Status, Step},
    Error,
};
#[cfg(feature = "cpu-worker")]
use modelos_core::{
    step::Rows,
    worker::{enable_role_fpu, CpuDevice, CpuKernels, CpuQueue, Worker},
};
const MAX: usize = 8;
#[cfg(feature = "cpu-worker")]
static mut CPU_QUEUE: CpuQueue<4> = CpuQueue::new();
#[cfg(feature = "cpu-worker")]
static mut WORKER: MaybeUninit<Worker<'static, 4>> = MaybeUninit::uninit();
#[cfg(feature = "cpu-worker")]
static WORKER_READY: AtomicBool = AtomicBool::new(false);
#[cfg(feature = "cpu-worker")]
static mut CPU_AFTER: [u16; MAX] = [0; MAX];
#[cfg(feature = "cpu-worker")]
struct Kernels;
#[cfg(feature = "cpu-worker")]
extern "C" {
    fn mos_core_role_cpu_kernel(kernel: u64, args: u64, first: u32, count: u32) -> i32;
}
#[cfg(feature = "cpu-worker")]
impl CpuKernels for Kernels {
    fn run(&mut self, kernel: u64, args: u64, rows: Rows) -> modelos_core::Result<()> {
        match unsafe { mos_core_role_cpu_kernel(kernel, args, rows.first, rows.count) } {
            0 => Ok(()),
            _ => Err(Error::Engine),
        }
    }
}
/// Enter once on the designated AP, with no interrupted FPU owner. This
/// function performs one role initialization, never one per descriptor.
#[cfg(feature = "cpu-worker")]
#[no_mangle]
pub unsafe extern "C" fn mos_core_role_worker_init() -> i32 {
    match enable_role_fpu() {
        Ok(()) => 0,
        Err(e) => errno(e),
    }
}
/// One consumer only. Production callers spin here; a functional fixture may
/// park after its single bounded work graph, once the owner has its fence.
#[cfg(feature = "cpu-worker")]
#[no_mangle]
pub unsafe extern "C" fn mos_core_role_worker_poll() -> i32 {
    if !WORKER_READY.load(Ordering::Acquire) {
        return 0;
    }
    let worker = &mut *addr_of_mut!(WORKER).cast::<Worker<'static, 4>>();
    worker.run_one(&mut Kernels) as i32
}

#[repr(C)]
pub struct Segment {
    sector: u64,
    destination: u64,
    bytes: u32,
}
struct Owner {
    device: DiskDevice<RoleBlockQueue, 1>,
    step: Option<Step<'static, MAX>>,
    last: u64,
    #[cfg(feature = "cpu-worker")]
    cpu: CpuDevice<'static, 4>,
}
static mut OWNER: MaybeUninit<Owner> = MaybeUninit::uninit();
static mut READY: bool = false;
static mut EXTENTS: [Extent; MAX] = [Extent {
    sector: 0,
    bytes: 0,
}; MAX];
static mut NODES: [Node<'static>; MAX] = [Node {
    device: 0,
    op: Op::Disk {
        extents: &[],
        destination: 0,
    },
    after: &[],
}; MAX];
extern "C" {
    fn mos_core_role_panic() -> !;
}
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    unsafe { mos_core_role_panic() }
}
unsafe fn owner() -> &'static mut Owner {
    &mut *addr_of_mut!(OWNER).cast::<Owner>()
}
fn errno(error: Error) -> i32 {
    match error {
        Error::Invalid => -22,
        Error::Capacity => -28,
        Error::State => -16,
        Error::Stale => -116,
        _ => -5,
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_core_role_disk_bind(disk: *mut c_void) -> i32 {
    if addr_of!(READY).read() {
        return -16;
    }
    let queue = match RoleBlockQueue::from_raw(disk) {
        Ok(q) => q,
        Err(e) => return errno(e),
    };
    let device = match DiskDevice::new(queue, 4096) {
        Ok(d) => d,
        Err(e) => return errno(e),
    };
    #[cfg(feature = "cpu-worker")]
    let (cpu, worker) = match (&mut *addr_of_mut!(CPU_QUEUE)).split() {
        Ok(pair) => pair,
        Err(e) => return errno(e),
    };
    #[cfg(feature = "cpu-worker")]
    addr_of_mut!(WORKER).write(MaybeUninit::new(worker));
    addr_of_mut!(OWNER).write(MaybeUninit::new(Owner {
        device,
        step: None,
        last: 0,
        #[cfg(feature = "cpu-worker")]
        cpu,
    }));
    #[cfg(feature = "cpu-worker")]
    WORKER_READY.store(true, Ordering::Release);
    addr_of_mut!(READY).write(true);
    0
}
#[no_mangle]
pub unsafe extern "C" fn mos_core_role_disk_post(
    id: u64,
    segments: *const Segment,
    count: u32,
) -> i32 {
    post(id, segments, count, None)
}
#[cfg(feature = "cpu-worker")]
#[no_mangle]
pub unsafe extern "C" fn mos_core_role_disk_cpu_post(
    id: u64,
    segments: *const Segment,
    count: u32,
    kernel: u64,
    args: u64,
    first: u32,
    rows: u32,
) -> i32 {
    if kernel == 0 || args == 0 || rows == 0 || first.checked_add(rows).is_none() {
        return -22;
    }
    post(
        id,
        segments,
        count,
        Some(Op::Cpu {
            kernel,
            args,
            rows: Rows { first, count: rows },
        }),
    )
}
unsafe fn post(id: u64, segments: *const Segment, count: u32, cpu: Option<Op<'static>>) -> i32 {
    if !addr_of!(READY).read() {
        return -19;
    }
    let s = owner();
    if s.step.is_some() {
        return -16;
    }
    if segments.is_null()
        || count == 0
        || count as usize + usize::from(cpu.is_some()) > MAX
        || id <= s.last
    {
        return -22;
    }
    let input = core::slice::from_raw_parts(segments, count as usize);
    for segment in input {
        if segment.bytes == 0
            || segment.bytes % 512 != 0
            || segment.destination % 512 != 0
            || segment
                .sector
                .checked_add((segment.bytes / 512) as u64)
                .is_none()
            || segment
                .destination
                .checked_add(segment.bytes as u64)
                .is_none()
        {
            return -22;
        }
    }
    // The previous graph has been dropped only after a full fence. These
    // static metadata arrays are not modified while a Step borrows them.
    let extents = addr_of_mut!(EXTENTS).cast::<Extent>();
    let nodes = addr_of_mut!(NODES).cast::<Node<'static>>();
    for i in 0..MAX {
        nodes.add(i).write(Node {
            device: 0,
            op: Op::Disk {
                extents: &[],
                destination: 0,
            },
            after: &[],
        });
    }
    for (i, segment) in input.iter().enumerate() {
        extents.add(i).write(Extent {
            sector: segment.sector,
            bytes: segment.bytes,
        });
        nodes.add(i).write(Node {
            device: 0,
            op: Op::Disk {
                extents: core::slice::from_raw_parts(extents.add(i), 1),
                destination: segment.destination,
            },
            after: &[],
        });
    }
    #[cfg(feature = "cpu-worker")]
    if let Some(op) = cpu {
        let after = addr_of_mut!(CPU_AFTER).cast::<u16>();
        for i in 0..count as usize {
            after.add(i).write(i as u16);
        }
        nodes.add(count as usize).write(Node {
            device: 1,
            op,
            after: core::slice::from_raw_parts(after, count as usize),
        });
    }
    let graph = core::slice::from_raw_parts(nodes, count as usize + usize::from(cpu.is_some()));
    s.step = match Step::new(id, graph, &[]) {
        Ok(step) => Some(step),
        Err(e) => return errno(e),
    };
    s.last = id;
    0
}
#[no_mangle]
pub unsafe extern "C" fn mos_core_role_disk_poll() -> i32 {
    if !addr_of!(READY).read() {
        return -19;
    }
    let s = owner();
    let Some(step) = s.step.as_mut() else {
        return -2;
    };
    match s.device.poll() {
        Ok(Some(completion)) => {
            if let Err(e) = step.complete(0, completion) {
                step.quarantine();
                return errno(e);
            }
        }
        Ok(None) => {}
        Err(e) => {
            step.quarantine();
            return errno(e);
        }
    }
    #[cfg(feature = "cpu-worker")]
    match s.cpu.poll() {
        Ok(Some(completion)) => {
            if let Err(e) = step.complete(1, completion) {
                step.quarantine();
                return errno(e);
            }
        }
        Ok(None) => {}
        Err(e) => {
            step.quarantine();
            return errno(e);
        }
    }
    #[cfg(feature = "cpu-worker")]
    let posted = step.post_ready(&mut [&mut s.device, &mut s.cpu]);
    #[cfg(not(feature = "cpu-worker"))]
    let posted = step.post_ready(&mut [&mut s.device]);
    if let Err(e) = posted {
        return errno(e);
    }
    match step.status() {
        Status::Complete => {
            s.step = None;
            1
        }
        Status::Failed(e) => {
            s.step = None;
            errno(e)
        }
        Status::Quarantined => -5,
        _ => 0,
    }
}
