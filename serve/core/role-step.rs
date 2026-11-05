// SPDX-License-Identifier: MIT
//! Serialized CPL-0 bridge for disk activation Steps on the fixed-role image.
#![no_std]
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
const MAX: usize = 8;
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
    addr_of_mut!(OWNER).write(MaybeUninit::new(Owner {
        device,
        step: None,
        last: 0,
    }));
    addr_of_mut!(READY).write(true);
    0
}
#[no_mangle]
pub unsafe extern "C" fn mos_core_role_disk_post(
    id: u64,
    segments: *const Segment,
    count: u32,
) -> i32 {
    if !addr_of!(READY).read() {
        return -19;
    }
    let s = owner();
    if s.step.is_some() {
        return -16;
    }
    if segments.is_null() || count == 0 || count as usize > MAX || id <= s.last {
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
    let graph = core::slice::from_raw_parts(nodes, count as usize);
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
    if let Err(e) = step.post_ready(&mut [&mut s.device]) {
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
