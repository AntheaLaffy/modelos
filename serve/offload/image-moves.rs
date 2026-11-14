// SPDX-License-Identifier: MIT
//! Image and cold-object reads are Move Steps in the original M4 table.
//! Only the boot/Instance owner calls this bridge, with exclusive disk access.
use super::offload::{kernel, Native, Task};
use core::{cell::UnsafeCell, ffi::c_void, ptr::addr_of_mut};
use modelos_core::{
    disk::{BlockQueue, DiskDevice, Extent, ExtentQueue, RoleBlockQueue},
    mailbox::{MailboxDevice, Slot},
    memory::{Kind, Lease, Location, Move, ObjectId, Range, Tier},
    engine::{Device, Node, Op, Posted, Rows, Status, Step},
};
// Eight boot descriptors can all remain parked; input scratch must not alias
// the last descriptor. Keep the C moves.h slot boundary identical.
const OBJECTS: usize = 9;
static mut PLANS: [Option<Move>; OBJECTS] = [const { None }; OBJECTS];
static mut RESIDENT: [Option<ObjectId>; OBJECTS] = [None; OBJECTS];
static mut FILLS: [Option<(Lease, Lease)>; OBJECTS] = [const { None }; OBJECTS];
static mut BORROWED: [Option<Lease>; OBJECTS] = [const { None }; OBJECTS];
struct Active {
    id: u64,
    slot: Option<usize>,
    step: Step<'static, 2>,
    disk: Option<DiskDevice<ExtentQueue<'static, RoleBlockQueue>>>,
    coordinator: MailboxDevice<'static, Native, 1>,
    cpu: bool,
    copy_fence_ns: *mut u64,
}
static mut ACTIVE: Option<Active> = None;
// Cold rows are a few sectors each and share the physical queue at once. A
// Move Step carries one object; this path carries a whole row batch.
const SECTOR: u64 = 512;
const ROW_READS: usize = 256;
#[derive(Clone, Copy)]
struct RowRead {
    source: u64,
    destination: u64,
    bytes: u32,
}
static mut ROW_TABLE: [RowRead; ROW_READS] = [RowRead { source: 0, destination: 0, bytes: 0 }; ROW_READS];
struct RowBatch {
    queue: RoleBlockQueue,
    source: usize,
    count: usize,
    posted: usize,
    done: usize,
    failed: bool,
}
static mut ROW_BATCH: Option<RowBatch> = None;
// Bootstrap0, Expert view1, writable cache2, eight external model devices3..10.
// The readonly adapter never admits the cache namespace.
const SOURCES: usize = 3 + 8;
// Each source keeps its own binding: a resident model holds the timing pack
// for its life while another model's Image reads use the bootstrap source.
static mut DISK: [*mut c_void; SOURCES] = [core::ptr::null_mut(); SOURCES];
const EXTENTS: usize = 8192;
// A Disk-tier address names its source: source n byte b is n*DOMAIN+b.
// Reservations and row batches carry it, as the M4 table's Disk ranges do.
const DOMAIN: u64 = 1 << 48;
struct Source {
    initialized: bool,
    capacity: u64,
    logical_bytes: u64,
    count: usize,
    extents: [Extent; EXTENTS],
}
impl Source {
    const EMPTY: Self = Self {
        initialized: false,
        capacity: 0,
        logical_bytes: 0,
        count: 0,
        extents: [Extent {
            logical: 0,
            physical: 0,
            bytes: 0,
        }; EXTENTS],
    };
}
static mut SOURCE: [Source; SOURCES] = [const { Source::EMPTY }; SOURCES];
static mut ORIGIN: [usize; OBJECTS] = [0; OBJECTS];
static mut LAST: u64 = 0;
static mut POISONED: bool = false;
static mut COORDINATOR: [UnsafeCell<Slot>; 1] = [UnsafeCell::new(Slot::new(kernel))];
extern "C" {
    fn mos_strata_disk_bytes(disk: *mut c_void) -> u64;
    fn mos_strata_disk_read_limit(disk: *mut c_void) -> u32;
    fn role_runtime_fault() -> !;
    fn role_next_boundary() -> u64;
    fn role_now_ns() -> u64;
    static role_cpus: u32;
}

unsafe fn uncertain(plan: &Move) -> ! {
    POISONED = true;
    let _ = super::memory().quarantine(plan);
    role_runtime_fault()
}

/// The source holding `bytes` at Disk-tier `address`, and the offset. A
/// reservation needs only the source's admitted view (a parked Move posts
/// once the source is bound); a row batch reads at once and needs it bound.
unsafe fn locate(address: u64, bytes: u64, bound: bool) -> Result<(usize, u64), i32> {
    let source = (address / DOMAIN) as usize;
    let offset = address % DOMAIN;
    if source >= SOURCES || (bound && (*addr_of_mut!(DISK))[source].is_null()) {
        return Err(-22);
    }
    let view = &(*addr_of_mut!(SOURCE))[source];
    if !view.initialized {
        return Err(-22);
    }
    if offset > view.logical_bytes || bytes > view.logical_bytes - offset {
        return Err(-22);
    }
    Ok((source, offset))
}

/// Call after the header's boot-only read has fenced, before reserving payload
/// objects. The disk may close only after no Move Step is active. No parallel
/// blocking reader or queue owner may borrow this handle.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_image_bind(disk: *mut c_void) -> i32 {
    if disk.is_null() || !(*addr_of_mut!(DISK))[0].is_null() || POISONED {
        return -16;
    }
    let bytes = mos_strata_disk_bytes(disk);
    let extent = Extent {
        logical: 0,
        physical: 0,
        bytes,
    };
    mos_offload_image_bind_view(disk, 0, &extent, 1)
}

/// Bind a pinned immutable model view. Its logical extents start at zero and
/// cover its complete source interval without gaps; physical extents may be
/// noncontiguous. A source's table/capacity cannot change after first
/// admission. Source0 is the existing bootstrap namespace; source1 is the
/// timing pack; source2 is reserved for writable cache, and source3..10
/// name the eight model devices. Each binding retains its own immutable
/// geometry while other devices bind. Pending Moves keep their original
/// namespace across unbind.
/// # Safety
/// The owner holds the fixed-path immutable device exclusively. Input arrays
/// remain stable through this call; they are copied into owner metadata.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_image_bind_view(
    disk: *mut c_void,
    source: u32,
    extents: *const Extent,
    count: u32,
) -> i32 {
    if disk.is_null() || POISONED {
        return -16;
    }
    if source == 2 || source as usize >= SOURCES
        || extents.is_null()
        || extents as usize % core::mem::align_of::<Extent>() != 0
        || count == 0
        || count as usize > EXTENTS
    {
        return -22;
    }
    if !(*addr_of_mut!(DISK))[source as usize].is_null() {
        return -16;
    }
    let input = core::slice::from_raw_parts(extents, count as usize);
    let bytes = mos_strata_disk_bytes(disk);
    let limit = mos_strata_disk_read_limit(disk);
    if bytes == 0 || limit < 512 || limit & 511 != 0 {
        return -22;
    }
    let queue = match RoleBlockQueue::from_raw(disk) {
        Ok(q) => q,
        Err(_) => return -22,
    };
    if ExtentQueue::new(queue, input, bytes).is_err() {
        return -22;
    }
    let mut end = 0;
    for extent in input {
        if extent.logical != end {
            return -22;
        }
        end = match extent.logical.checked_add(extent.bytes) {
            Some(end) if end <= DOMAIN => end,
            _ => return -22,
        };
    }
    let base = source as u64 * DOMAIN;
    let view = &mut (*addr_of_mut!(SOURCE))[source as usize];
    if view.initialized {
        if view.capacity != bytes || view.count != input.len() {
            return -22;
        }
        for (old, new) in view.extents[..view.count].iter().zip(input) {
            if *old
                != (Extent {
                    logical: base + new.logical,
                    ..*new
                })
            {
                return -22;
            }
        }
    } else {
        // Adding the Disk range changes the M4 table, as an import does.
        if (*addr_of_mut!(ACTIVE)).is_some() {
            return -16;
        }
        // One contiguous logical namespace, backed entirely by the validated
        // extent table. No physical pack space is guessed or made writable.
        if super::memory()
            .add_range(
                Tier::Disk,
                Range {
                    address: base,
                    bytes: end,
                },
            )
            .is_err()
        {
            return -22;
        }
        for (target, extent) in view.extents.iter_mut().zip(input) {
            *target = Extent {
                logical: base + extent.logical,
                ..*extent
            };
        }
        view.capacity = bytes;
        view.count = input.len();
        view.logical_bytes = end;
        view.initialized = true;
    }
    (*addr_of_mut!(DISK))[source as usize] = disk;
    0
}

/// A nonzero destination is an explicit admitted physical interval, initially
/// free in the same M4 table. Zero asks that table to place a cold object in
/// RAM. Neither path creates a delegated allocator or imports a second owner.
/// `source` is a Disk-tier address (source*2^48+offset) in an admitted
/// source; it need not be bound until the Move is posted.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_image_reserve(
    slot: u32,
    source: u64,
    destination: u64,
    bytes: u64,
) -> i32 {
    mos_offload_image_reserve_typed(slot, source, destination, bytes, Kind::Program as u32)
}

/// Semantic cold objects use the same table and Move as Image payloads.
/// kind follows the shared object ABI: tensor/KV/expert/gradient/program.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_image_reserve_typed(
    slot: u32,
    source: u64,
    destination: u64,
    bytes: u64,
    kind: u32,
) -> i32 {
    let kind = match kind {
        0 => Kind::Tensor,
        1 => Kind::KvBlock,
        2 => Kind::Expert,
        3 => Kind::Gradient,
        4 => Kind::Program,
        _ => return -22,
    };
    let (i,id,origin)=match import_source(slot,source,bytes,kind) {
        Ok(value)=>value,Err(error)=>return error,
    };
    let memory=super::memory();
    let plans=&mut *addr_of_mut!(PLANS);
    let plan = if destination == 0 {
        memory.begin_move(id, Tier::Ram, if kind == Kind::Program { 4096 } else { 64 })
    } else {
        memory.begin_move_at(
            id,
            Location {
                tier: Tier::Ram,
                address: destination,
            },
        )
    };
    match plan {
        Ok(plan) => {
            plans[i] = Some(plan);
            (*addr_of_mut!(ORIGIN))[i] = origin;
            0
        }
        Err(_) => {
            if memory.free(id).is_err() {
                role_runtime_fault();
            }
            -22
        }
    }
}

unsafe fn import_source(slot:u32,source:u64,bytes:u64,kind:Kind)->Result<(usize,ObjectId,usize),i32> {
    if (*addr_of_mut!(ACTIVE)).is_some() {
        return Err(-16);
    }
    if POISONED || slot as usize >= OBJECTS || bytes == 0 {
        return Err(-22);
    }
    let (origin, _) = locate(source, bytes, false)?;
    let i = slot as usize;
    let plans = &*addr_of_mut!(PLANS);
    let resident = &*addr_of_mut!(RESIDENT);
    if plans[i].is_some() || resident[i].is_some() {
        return Err(-16);
    }
    let memory = super::memory();
    let id = match memory.import(
        kind,
        Tier::Disk,
        Range {
            address: source,
            bytes,
        },
    ) {
        Ok(id) => id,
        Err(_) => return Err(-22),
    };
    Ok((i,id,origin))
}

/// Initialize a caller-owned Model Object directly from the selected Image.
/// No scratch backing, CPU memcpy or placement change is needed. The same
/// Move Step/extent queue pins the source and the existing destination.
/// # Safety
/// The serialized owner excludes readers/writers of the destination interval
/// until image_poll fences. A reserved fill cannot be retired before posting.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_image_reserve_into(
    slot:u32,source:u64,destination:u64,bytes:u64,
) -> i32 {
    let Some(end)=destination.checked_add(bytes) else {return -22;};
    let target={
        let memory=super::memory();
        memory.objects().find(|o|o.location.tier==Tier::Ram &&
            o.location.address<=destination && end<=o.location.address+o.bytes)
    };
    let Some(target)=target else {return -22;};
    let (i,id,origin)=match import_source(slot,source,bytes,target.kind) {
        Ok(value)=>value,Err(error)=>return error,
    };
    let memory=super::memory();
    let source=match memory.pin(id) {
        Ok(lease)=>lease,Err(_)=>{if memory.free(id).is_err(){role_runtime_fault();}return -22;},
    };
    let target_lease=match memory.pin(target.id) {
        Ok(lease)=>lease,Err(_)=>{
            if memory.unpin(source).is_err()||memory.free(id).is_err(){role_runtime_fault();}
            return -16;
        },
    };
    let plan=match memory.copy_range(&source,&target_lease,0,destination-target.location.address,bytes) {
        Ok(plan)=>plan,Err(_)=>{
            if memory.unpin(source).is_err()||memory.unpin(target_lease).is_err()||memory.free(id).is_err(){role_runtime_fault();}
            return -22;
        },
    };
    (*addr_of_mut!(PLANS))[i]=Some(plan);
    (*addr_of_mut!(FILLS))[i]=Some((source,target_lease));
    (*addr_of_mut!(ORIGIN))[i]=origin;
    0
}

/// Boot is allowed to drive this Step synchronously, before serving begins.
/// Its transport is still post/poll: data and ownership commit at the same
/// fence as later runtime Move Ops. Uncertain DMA halts with both ranges held.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_image_load(slot: u32) -> i32 {
    load(slot, None, core::ptr::null_mut())
}

/// The boot caller owns coordinator core1 exclusively and keeps callback/code
/// and context through this complete Step. Expert code runs there, after the
/// disk fence, while the owner polls. Its child row Steps use distinct cores.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_image_load_cpu(
    slot: u32,
    task: Option<Task>,
    context: *mut c_void,
    copy_fence_ns: *mut u64,
) -> i32 {
    match task {
        Some(task) if !context.is_null() => load(slot, Some((task, context)), copy_fence_ns),
        _ => -22,
    }
}
unsafe fn start(slot: u32, cpu: Option<(Task, *mut c_void)>, copy_fence_ns: *mut u64) -> i32 {
    if (*addr_of_mut!(ACTIVE)).is_some() || (*addr_of_mut!(ROW_BATCH)).is_some() {
        return -16;
    }
    if POISONED || slot as usize >= OBJECTS {
        return -22;
    }
    let i = slot as usize;
    // The Move reads the source it was reserved in, which must be bound now.
    let origin = (*addr_of_mut!(ORIGIN))[i];
    let disk = (*addr_of_mut!(DISK))[origin];
    if disk.is_null() {
        return -16;
    }
    let plans = &*addr_of_mut!(PLANS);
    let Some(plan) = plans[i].as_ref() else {
        return -16;
    };
    let Some(id) = LAST.checked_add(1) else {
        return -28;
    };
    LAST = id;
    // One Move owns the object. Its extent adapter fills the physical queue
    // with disjoint slices and publishes only after every DMA fence.
    let source = &(*addr_of_mut!(SOURCE))[origin];
    let queue = match RoleBlockQueue::from_raw(disk) {
        Ok(q) => q,
        Err(_) => return -22,
    };
    let queue = match ExtentQueue::new(queue, &source.extents[..source.count], source.capacity) {
        Ok(q) => q,
        Err(_) => return -22,
    };
    let disk = match DiskDevice::new(queue, u32::MAX) {
        Ok(d) => d,
        Err(_) => return -22,
    };
    let coordinator = match MailboxDevice::new(Native, &*addr_of_mut!(COORDINATOR), [1]) {
        Ok(port) => port,
        Err(_) => return -22,
    };
    let mut step = match Step::<2>::open(id, &[]) {
        Ok(step) => step,
        Err(_) => return -22,
    };
    if step
        .append(Node {
            device: 0,
            op: Op::Move { plan },
            after: &[],
        })
        .is_err()
    {
        return -22;
    }
    if let Some((task, context)) = cpu {
        if step
            .append(Node {
                device: 1,
                op: Op::Cpu {
                    kernel: task as usize as u64,
                    args: context as u64,
                    rows: Rows { first: 0, count: 1 },
                },
                after: &[0],
            })
            .is_err()
        {
            return -22;
        }
    }
    if step.seal().is_err() {
        return -22;
    }
    *addr_of_mut!(ACTIVE) = Some(Active {
        id,
        slot: Some(i),
        step,
        disk: Some(disk),
        coordinator,
        cpu: cpu.is_some(),
        copy_fence_ns,
    });
    0
}

/// Read `count` rows of `bytes` from one bound source, all in flight together.
/// offsets[n] are Disk-tier addresses (source*2^48+offset) in that source.
/// Row n lands sector-aligned at destination+n*stride; shifts[n] is the row's
/// byte offset inside that landing area. -16 while the queue has another user.
/// # Safety
/// Serialized owner only. Destination stays pinned and writable until poll
/// returns nonzero; offsets and shifts hold `count` entries.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_rows_post(
    offsets: *const u64,
    count: u32,
    bytes: u32,
    destination: u64,
    stride: u64,
    shifts: *mut u32,
) -> i32 {
    if (*addr_of_mut!(ACTIVE)).is_some() || (*addr_of_mut!(ROW_BATCH)).is_some() {
        return -16;
    }
    if POISONED || offsets.is_null() || shifts.is_null() || count == 0 || bytes == 0 {
        return -22;
    }
    let origin = match locate(*offsets, bytes as u64, true) {
        Ok((origin, _)) => origin,
        Err(error) => return error,
    };
    let source = &(*addr_of_mut!(SOURCE))[origin];
    let extents = &source.extents[..source.count];
    let reads = &mut *addr_of_mut!(ROW_TABLE);
    let mut total = 0;
    for n in 0..count as usize {
        // Extents carry each source in its own DOMAIN, as import_source does.
        let mut at = *offsets.add(n);
        match locate(at, bytes as u64, true) {
            Ok((row, _)) if row == origin => {}
            _ => return -22,
        }
        let mut left = bytes as u64;
        let start = destination + n as u64 * stride;
        let mut place = start;
        while left > 0 {
            let index = extents.partition_point(|e| e.logical <= at);
            let Some(extent) = index.checked_sub(1).and_then(|i| extents.get(i)) else {
                return -22;
            };
            let within = at - extent.logical;
            if within >= extent.bytes || total == ROW_READS {
                return -22;
            }
            let run = left.min(extent.bytes - within);
            let physical = extent.physical + within;
            let first = physical & !(SECTOR - 1);
            let end = (physical + run + SECTOR - 1) & !(SECTOR - 1);
            if place + (end - first) > start + stride {
                return -22;
            }
            if place == start {
                shifts.add(n).write((physical - first) as u32);
            }
            reads[total] = RowRead { source: first, destination: place, bytes: (end - first) as u32 };
            total += 1;
            place += end - first;
            at += run;
            left -= run;
        }
    }
    let queue = match RoleBlockQueue::from_raw((*addr_of_mut!(DISK))[origin]) {
        Ok(q) => q,
        Err(_) => return -22,
    };
    *addr_of_mut!(ROW_BATCH) = Some(RowBatch { queue, source: origin, count: total, posted: 0, done: 0, failed: false });
    0
}

/// Zero is pending, one is every row fenced, -5 is a fenced read failure.
/// # Safety
/// Serialized owner only, after a successful post.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_rows_poll() -> i32 {
    let Some(batch) = (&mut *addr_of_mut!(ROW_BATCH)).as_mut() else {
        return -16;
    };
    loop {
        match batch.queue.poll() {
            Ok(None) => break,
            Ok(Some(result)) => {
                batch.done += 1;
                batch.failed |= result.is_err();
            }
            Err(_) => {
                POISONED = true;
                role_runtime_fault()
            }
        }
    }
    while batch.posted < batch.count {
        let read = (*addr_of_mut!(ROW_TABLE))[batch.posted];
        match batch.queue.post(read.source, read.destination, read.bytes) {
            Ok(Posted::Accepted) => batch.posted += 1,
            Ok(Posted::Busy) => break,
            Err(_) => {
                POISONED = true;
                role_runtime_fault()
            }
        }
    }
    if batch.done < batch.count {
        return 0;
    }
    let failed = batch.failed;
    *addr_of_mut!(ROW_BATCH) = None;
    if failed { -5 } else { 1 }
}

/// Post a Move Step without lending the queue or object table to a worker.
/// Only the same serialized owner may poll; do not unbind until it completes.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_image_post(slot: u32) -> i32 {
    start(slot, None, core::ptr::null_mut())
}

/// Post the same Move-to-CPU graph without blocking the owner.
/// # Safety
/// The serialized owner retains callback/context until a fenced terminal poll;
/// the callback accesses only its admitted arguments after the disk fence.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_image_post_cpu(
    slot: u32,
    task: Option<Task>,
    context: *mut c_void,
) -> i32 {
    match task {
        Some(task) if !context.is_null() => {
            start(slot, Some((task, context)), core::ptr::null_mut())
        }
        _ => -22,
    }
}

/// Zero is pending, one is a committed RAM placement, negative is a fenced
/// failure. Uncertain transport ownership halts with the Move retained.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_image_poll() -> i32 {
    let result = {
        let Some(a) = (&mut *addr_of_mut!(ACTIVE)).as_mut() else {
            return -16;
        };
        let Some(slot) = a.slot else { return -16; };
        let plan = (*addr_of_mut!(PLANS))[slot].as_ref().unwrap();
        match a.disk.as_mut().unwrap().poll() {
            Ok(Some(completion)) => {
                let succeeded = completion.result.is_ok();
                if a.step.complete(0, completion).is_err() {
                    uncertain(plan);
                }
                if succeeded && !a.copy_fence_ns.is_null() {
                    a.copy_fence_ns.write(role_now_ns());
                }
                if succeeded && a.cpu && a.coordinator.resize(1, role_next_boundary()).is_err() {
                    uncertain(plan);
                }
            }
            Ok(None) => {}
            Err(_) => {
                uncertain(plan);
            }
        }
        match a.coordinator.poll() {
            Ok(Some(completion)) => {
                if a.step.complete(1, completion).is_err() {
                    uncertain(plan);
                }
            }
            Ok(None) => {}
            Err(_) => {
                uncertain(plan);
            }
        }
        if a.step
            .post_ready(&mut [a.disk.as_mut().unwrap(), &mut a.coordinator])
            .is_err()
        {
            uncertain(plan);
        }
        match a.step.status() {
            Status::Complete | Status::Failed(_) => {
                if a.coordinator.resize(0, role_next_boundary()).is_err() {
                    uncertain(plan);
                }
                a.step.status() == Status::Complete
            }
            _ => return 0,
        }
    };
    let i = {
        let active = (*addr_of_mut!(ACTIVE)).take().unwrap();
        active.slot.unwrap()
    }; // End every graph/queue borrow before changing the Move reservation.
    let rc = finish(i, result);
    if rc == 0 {
        1
    } else {
        rc
    }
}
/// Post a coordinator-only CPU Step on the same port/core used by Move->CPU.
/// No disk binding or synthetic Move is needed. The owner pins every operand.
/// # Safety
/// Retain task/code/context until its matching poll fences. A -117 result
/// retains the port and every operand even if the callback may have executed.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_coordinator_post(
    task: Option<Task>, context: *mut c_void, ticket: *mut u64,
) -> i32 {
    if ticket.is_null() { return -22; }
    ticket.write(0);
    let Some(task) = task else { return -22; };
    if context.is_null() { return -22; }
    if POISONED { return -117; }
    if (*addr_of_mut!(ACTIVE)).is_some() { return -16; }
    if role_cpus < 2 { return -28; }
    let Some(id) = LAST.checked_add(1) else { return -28; };
    let coordinator = match MailboxDevice::new(Native, &*addr_of_mut!(COORDINATOR), [1]) {
        Ok(port) => port, Err(_) => return -22,
    };
    let mut step = match Step::<2>::open(id, &[]) {
        Ok(step) => step, Err(_) => return -22,
    };
    if step.append(Node {
        device: 0,
        op: Op::Cpu {
            kernel: task as usize as u64, args: context as u64,
            rows: Rows { first: 0, count: 1 },
        },
        after: &[],
    }).is_err() || step.seal().is_err() { return -22; }
    LAST = id;
    *addr_of_mut!(ACTIVE) = Some(Active {
        id, slot: None, step, disk: None, coordinator, cpu: true,
        copy_fence_ns: core::ptr::null_mut(),
    });
    ticket.write(id);
    let a = (&mut *addr_of_mut!(ACTIVE)).as_mut().unwrap();
    // Publish ownership before any role command or worker descriptor can
    // escape. Error is uncertain, never permission to free the callback.
    if a.coordinator.resize(1, role_next_boundary()).is_err()
        || a.step.post_ready(&mut [&mut a.coordinator]).is_err() {
        POISONED = true; return -117;
    }
    0
}

/// Matching ticket only: 0 pending,1 complete,-5 fenced callback failure;
/// -116 is foreign/stale and -117 retains uncertain roles/context.
/// # Safety
/// Only the serialized owner polls; retain the original task and operands.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_coordinator_poll(ticket: u64) -> i32 {
    let result = {
        let Some(a) = (&mut *addr_of_mut!(ACTIVE)).as_mut() else { return -116; };
        if a.slot.is_some() || a.id != ticket { return -116; }
        if POISONED { return -117; }
        match a.coordinator.poll() {
            Ok(Some(completion)) => {
                if a.step.complete(0, completion).is_err() { POISONED=true; return -117; }
            },
            Ok(None) => {},
            Err(_) => { POISONED=true; return -117; },
        }
        if a.step.post_ready(&mut [&mut a.coordinator]).is_err() {
            POISONED=true; return -117;
        }
        match a.step.status() {
            Status::Complete | Status::Failed(_) => {
                if a.coordinator.resize(0, role_next_boundary()).is_err() {
                    POISONED=true; return -117;
                }
                if a.step.status()==Status::Complete {1} else {-5}
            },
            Status::Quarantined => { POISONED=true; return -117; },
            _ => return 0,
        }
    };
    // All worker and role fences precede ending this graph's argument borrow.
    let _ = (*addr_of_mut!(ACTIVE)).take();
    result
}

unsafe fn load(slot: u32, cpu: Option<(Task, *mut c_void)>, copy_fence_ns: *mut u64) -> i32 {
    let rc = start(slot, cpu, copy_fence_ns);
    if rc != 0 {
        return rc;
    }
    loop {
        match mos_offload_image_poll() {
            0 => core::hint::spin_loop(),
            1 => return 0,
            error => return error,
        }
    }
}

unsafe fn finish(i: usize, result: bool) -> i32 {
    // ACTIVE was dropped: no graph or transport still borrows this Move.
    let plans = &mut *addr_of_mut!(PLANS);
    let plan = plans[i].take().unwrap();
    let object = plan.object().id;
    let memory = super::memory();
    if let Some((source,target))=(*addr_of_mut!(FILLS))[i].take() {
        // Ended Step and every DMA fence precede returning these leases.
        // Destination storage stays owned by its original Model Object.
        if memory.unpin(source).is_err()||memory.unpin(target).is_err()||memory.free(object).is_err() {
            role_runtime_fault();
        }
        return if result {0} else {-5};
    }
    let finished = if result {
        memory.commit_move(plan)
    } else {
        memory.abort_move(plan)
    };
    if let Err((_, plan)) = finished {
        plans[i] = Some(plan);
        POISONED = true;
        role_runtime_fault();
    }
    if result {
        (*addr_of_mut!(RESIDENT))[i] = Some(object);
        0
    } else {
        if memory.free(object).is_err() {
            role_runtime_fault();
        }
        -5
    }
}

#[no_mangle]
pub unsafe extern "C" fn mos_offload_image_location(
    slot: u32,
    address: *mut u64,
    bytes: *mut u64,
) -> i32 {
    if POISONED || slot as usize >= OBJECTS || address.is_null() || bytes.is_null() {
        return -22;
    }
    let Some(id) = (*addr_of_mut!(RESIDENT))[slot as usize] else {
        return -16;
    };
    match super::memory().get(id) {
        Ok(object) if object.location.tier == Tier::Ram => {
            address.write(object.location.address);
            bytes.write(object.bytes);
            0
        }
        _ => -16,
    }
}

/// Borrow a fenced Image for an owner-held model lifetime. This is a real pin
/// in the same ObjectMemory, retained even after its temporary GPU mapping is
/// unmapped. The serialized owner must return it after all CPU/ELF/GPU users.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_image_acquire(slot: u32, output: *mut ObjectId) -> i32 {
    if POISONED || slot as usize >= OBJECTS || output.is_null() {
        return -22;
    }
    let i = slot as usize;
    if (*addr_of_mut!(BORROWED))[i].is_some() {
        return -16;
    }
    let Some(id) = (*addr_of_mut!(RESIDENT))[i] else {
        return -16;
    };
    let memory = super::memory();
    if !matches!(memory.get(id), Ok(o) if o.location.tier == Tier::Ram) {
        return -16;
    }
    match memory.pin(id) {
        Ok(lease) => {
            (*addr_of_mut!(BORROWED))[i] = Some(lease);
            output.write(id);
            0
        }
        Err(_) => -16,
    }
}

/// # Safety
/// The same owner has fenced all users of the acquired Image. It must not
/// retain raw ELF/tensor input pointers beyond this return. A duplicate put
/// fails; no generation or placement version can be released twice.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_image_put(slot: u32) -> i32 {
    if POISONED || slot as usize >= OBJECTS {
        return -22;
    }
    let Some(lease) = (*addr_of_mut!(BORROWED))[slot as usize].take() else {
        return -116;
    };
    if super::memory().unpin(lease).is_err() {
        role_runtime_fault();
    }
    0
}

/// Release only a resident, fenced object. Image payloads stay resident; a
/// consumed cold scratch object can return its RAM without touching the pack.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_image_release(slot: u32) -> i32 {
    if POISONED || slot as usize >= OBJECTS {
        return -22;
    }
    let resident = &mut *addr_of_mut!(RESIDENT);
    // A native model releases its Image right after loading it.
    let Some(id) = resident[slot as usize] else {
        return 0;
    };
    if super::memory().free(id).is_err() {
        return -16;
    }
    resident[slot as usize] = None;
    0
}

/// Unbind the bootstrap source.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_image_unbind() -> i32 {
    unbind(0)
}

/// Unbind one source. A Move or row batch reading it keeps it bound; Moves,
/// row batches and coordinator Ops on other sources do not.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_image_unbind_view(source: u32) -> i32 {
    if source == 2 || source as usize >= SOURCES {
        return -22;
    }
    unbind(source as usize)
}

unsafe fn unbind(source: usize) -> i32 {
    let disk = &mut (*addr_of_mut!(DISK))[source];
    if POISONED || disk.is_null() {
        return -16;
    }
    if let Some(Active { slot: Some(i), .. }) = (*addr_of_mut!(ACTIVE)).as_ref() {
        if (*addr_of_mut!(ORIGIN))[*i] == source {
            return -16;
        }
    }
    if matches!((*addr_of_mut!(ROW_BATCH)).as_ref(), Some(batch) if batch.source == source) {
        return -16;
    }
    // CPU absent-device boots deliberately leave GPU objects parked on disk
    // with their RAM destinations reserved. No DMA is posted for those plans.
    *disk = core::ptr::null_mut();
    0
}

/// Owner-only view for a dependent CPU Op's arguments. It is reserved storage,
/// not a published RAM placement. Retain the plan through the entire Step.
#[no_mangle]
pub unsafe extern "C" fn mos_offload_image_target(
    slot: u32,
    address: *mut u64,
    bytes: *mut u64,
) -> i32 {
    if POISONED || slot as usize >= OBJECTS || address.is_null() || bytes.is_null() {
        return -22;
    }
    let Some(plan) = (*addr_of_mut!(PLANS))[slot as usize].as_ref() else {
        return -16;
    };
    address.write(plan.destination().address);
    bytes.write(plan.object().bytes);
    0
}
