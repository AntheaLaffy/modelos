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
    memory::{Kind, Location, Move, ObjectMemory, Range, Tier},
    step::{Device, Node, Op, Status, Step},
    Error,
};
#[cfg(feature = "cpu-worker")]
use modelos_core::{
    step::Rows,
    worker::{enable_role_fpu, CpuDevice, CpuKernels, CpuQueue, Worker},
};
#[cfg(feature = "expert-workers")]
#[path = "role-experts.rs"]
mod experts;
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
    fn move_object(
        &mut self,
        object: modelos_core::memory::Object,
        destination: Location,
    ) -> modelos_core::Result<()> {
        extern "C" {
            fn memcpy(dst: *mut c_void, src: *const c_void, bytes: usize) -> *mut c_void;
        }
        const DIRECT: u64 = 0xffff888000000000;
        let src = DIRECT
            .checked_add(object.location.address)
            .ok_or(Error::Invalid)?;
        let dst = DIRECT
            .checked_add(destination.address)
            .ok_or(Error::Invalid)?;
        src.checked_add(object.bytes).ok_or(Error::Invalid)?;
        dst.checked_add(object.bytes).ok_or(Error::Invalid)?;
        unsafe {
            memcpy(
                dst as *mut c_void,
                src as *const c_void,
                object.bytes as usize,
            );
        }
        Ok(())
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
    device: DiskDevice<RoleBlockQueue>,
    initial: Option<ObjectMemory<MAX, MAX>>,
    initial_count: usize,
    poisoned: bool,
    step: Option<Step<'static, MAX>>,
    last: u64,
    #[cfg(feature = "cpu-worker")]
    cpu: CpuDevice<'static, 4>,
}
static mut OWNER: MaybeUninit<Owner> = MaybeUninit::uninit();
static mut READY: bool = false;
static mut MOVES: [MaybeUninit<Move>; MAX] = [const { MaybeUninit::uninit() }; MAX];
static mut NODES: [Node<'static>; MAX] = [Node {
    device: 0,
    op: Op::Cpu {
        kernel: 0,
        args: 0,
        rows: modelos_core::engine::Rows { first: 0, count: 0 },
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
        initial: None,
        initial_count: 0,
        poisoned: false,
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
/// Legacy boot manifest adapter only. M4 has already admitted and delegated
/// these destination subranges; this table owns their disk-to-RAM activation.
/// New runtime users pass the SAME owner ObjectMemory's plans to moves_post.
unsafe fn post(id: u64, segments: *const Segment, count: u32, cpu: Option<Op<'static>>) -> i32 {
    if !addr_of!(READY).read() {
        return -19;
    }
    let s = owner();
    if s.step.is_some() || s.last != 0 || s.poisoned {
        return -16;
    }
    if segments.is_null() || count == 0 || count as usize + usize::from(cpu.is_some()) > MAX {
        return -22;
    }
    let input = core::slice::from_raw_parts(segments, count as usize);
    let mut memory = ObjectMemory::<MAX, MAX>::new(0x434f5245);
    const DIRECT: u64 = 0xffff888000000000;
    for segment in input {
        let Some(source) = segment.sector.checked_mul(512) else {
            return -22;
        };
        let Some(destination) = segment.destination.checked_sub(DIRECT) else {
            return -22;
        };
        if segment.bytes == 0
            || memory
                .add_range(
                    Tier::Disk,
                    Range {
                        address: source,
                        bytes: segment.bytes as u64,
                    },
                )
                .is_err()
            || memory
                .add_range(
                    Tier::Ram,
                    Range {
                        address: destination,
                        bytes: segment.bytes as u64,
                    },
                )
                .is_err()
        {
            return -22;
        }
    }
    let plans = addr_of_mut!(MOVES).cast::<MaybeUninit<Move>>();
    for (i, segment) in input.iter().enumerate() {
        let id = match memory.import(
            Kind::Program,
            Tier::Disk,
            Range {
                address: segment.sector * 512,
                bytes: segment.bytes as u64,
            },
        ) {
            Ok(id) => id,
            Err(_) => return -22,
        };
        let plan = match memory.begin_move_at(
            id,
            Location {
                tier: Tier::Ram,
                address: segment.destination - DIRECT,
            },
        ) {
            Ok(plan) => plan,
            Err(_) => return -22,
        };
        plans.add(i).write(MaybeUninit::new(plan));
    }
    s.initial = Some(memory);
    s.initial_count = count as usize;
    let mut pointers = [core::ptr::null(); MAX];
    for (i, pointer) in pointers[..count as usize].iter_mut().enumerate() {
        *pointer = plans.add(i).cast::<Move>();
    }
    build(s, id, &pointers[..count as usize], cpu)
}
/// One serialized owner; each opaque pointer is a live Move reserved in the
/// owner's ObjectMemory. The owner retains all plans/objects until the complete
/// Step fence, including mapping/TLB Ops where relevant. No immutable Image map.
#[no_mangle]
pub unsafe extern "C" fn mos_core_role_moves_post(
    id: u64,
    plans: *const *const Move,
    count: u32,
) -> i32 {
    if !addr_of!(READY).read() {
        return -19;
    }
    if plans.is_null() || count as usize > MAX {
        return -22;
    }
    build(
        owner(),
        id,
        core::slice::from_raw_parts(plans, count as usize),
        None,
    )
}
unsafe fn build(s: &mut Owner, id: u64, plans: &[*const Move], cpu: Option<Op<'static>>) -> i32 {
    if s.step.is_some() || s.poisoned {
        return -16;
    }
    if id <= s.last
        || plans.len() + usize::from(cpu.is_some()) > MAX
        || plans.iter().any(|p| p.is_null())
    {
        return -22;
    }
    let nodes = addr_of_mut!(NODES).cast::<Node<'static>>();
    for (i, plan) in plans.iter().enumerate() {
        let plan = &**plan;
        let device = match (plan.object().location.tier, plan.destination().tier) {
            (Tier::Disk, Tier::Ram) => 0,
            #[cfg(feature = "cpu-worker")]
            (Tier::Ram, Tier::Ram) => 1,
            _ => return -22,
        };
        nodes.add(i).write(Node {
            device,
            op: Op::Move { plan },
            after: &[],
        });
    }
    #[cfg(feature = "cpu-worker")]
    if let Some(op) = cpu {
        let after = addr_of_mut!(CPU_AFTER).cast::<u16>();
        for i in 0..plans.len() {
            after.add(i).write(i as u16);
        }
        nodes.add(plans.len()).write(Node {
            device: 1,
            op,
            after: core::slice::from_raw_parts(after, plans.len()),
        });
    }
    s.step = match Step::new(
        id,
        core::slice::from_raw_parts(nodes, plans.len() + usize::from(cpu.is_some())),
        &[],
    ) {
        Ok(step) => Some(step),
        Err(e) => return errno(e),
    };
    s.last = id;
    0
}
unsafe fn retire_initial(s: &mut Owner, commit: bool) -> i32 {
    // Drop every graph reference before consuming non-Copy Move reservations.
    s.step = None;
    let nodes = addr_of_mut!(NODES).cast::<Node<'static>>();
    for i in 0..MAX {
        nodes.add(i).write(Node {
            device: 0,
            op: Op::Cpu {
                kernel: 0,
                args: 0,
                rows: modelos_core::engine::Rows { first: 0, count: 0 },
            },
            after: &[],
        });
    }
    if let Some(memory) = s.initial.as_mut() {
        for i in 0..s.initial_count {
            let slot = addr_of_mut!(MOVES).cast::<MaybeUninit<Move>>().add(i);
            let plan = (*slot).assume_init_read();
            let result = if commit {
                memory.commit_move(plan)
            } else {
                memory.abort_move(plan)
            };
            if let Err((_, plan)) = result {
                slot.write(MaybeUninit::new(plan));
                s.poisoned = true;
                return -5;
            }
        }
        s.initial_count = 0;
    }
    if commit {
        1
    } else {
        -5
    }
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
        Status::Complete => retire_initial(s, true),
        Status::Failed(_) => retire_initial(s, false),
        Status::Quarantined => -5,
        _ => 0,
    }
}
