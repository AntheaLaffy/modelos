// SPDX-License-Identifier: MIT
//! Batched checkpoint Move on the existing native CE/channel ports.
//! Unknown completion retains operands; cancellation drains its actual ticket.
use crate::state::{add, extent, mul, overlap, storage, Region};
use crate::{
    channel::Channel,
    dma::{self, DmaCopy},
};
use core::{mem::size_of, ptr};
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Io {
    pub copies: *mut DmaCopy,
    pub copy_capacity: usize,
    pub commands: *mut u32,
    pub command_capacity: usize,
    pub push: u64,
    pub release: u64,
    pub release_cpu: *mut u32,
    pub value: u32,
}
#[repr(C)]
pub struct Copy {
    pub channel: *mut Channel,
    pub io: Io,
    pub ticket: u64,
    pub payload_bytes: u64,
    pub transfer_bytes: u64,
    pub completed_bytes: u64,
    pub copies: u32,
    pub words: u32,
    pub phase: u32,
    pub cancel: u32,
    pub error: i32,
}
const EMPTY: u32 = 0;
const POST: u32 = 1;
const POLL: u32 = 2;
const DONE: u32 = 3;
const UNKNOWN: u32 = 4;
extern "C" {
    fn mos_native_post(
        channel: *mut Channel,
        push: u64,
        words: u32,
        release: *mut u32,
        value: u32,
        ticket: *mut u64,
    ) -> i32;
    fn mos_native_poll(channel: *mut Channel, ticket: u64) -> i32;
}
fn status(e: crate::Error) -> i32 {
    match e {
        crate::Error::Busy => -16,
        crate::Error::Bounds => -34,
        _ => -22,
    }
}
unsafe fn post(j: &mut Copy) -> i32 {
    let rc = mos_native_post(
        j.channel,
        j.io.push,
        j.words,
        j.io.release_cpu,
        j.io.value,
        &mut j.ticket,
    );
    if j.ticket != 0 {
        j.phase = POLL;
        if rc != 0 {
            j.error = rc
        }
        return rc;
    }
    if rc == -16 || rc == -11 {
        return 0;
    }
    if rc == 0 {
        j.error = -5;
        j.phase = UNKNOWN;
        return j.error;
    }
    j.error = rc;
    j.phase = DONE;
    rc
}
/// # Safety
/// Caller owns all descriptors, CPU/GPU mappings, channel and snapshot through
/// exact terminal retirement. Physical aliases require ObjectMemory leases.
#[no_mangle]
pub unsafe extern "C" fn mos_checkpoint_copy_start(
    job: *mut Copy,
    channel: *mut Channel,
    regions: *const Region,
    count: u32,
    snapshot: u64,
    snapshot_bytes: u64,
    direction: u32,
    io: *const Io,
) -> i32 {
    let result = (|| {
        storage(job, 1)?;
        storage(channel, 1)?;
        storage(io, 1)?;
        storage(regions, count as u64)?;
        if count == 0 || direction > 1 {
            return Err(-22);
        }
        let previous = &*job;
        if previous.ticket != 0 || matches!(previous.phase, POST | POLL | UNKNOWN) {
            return Err(-16);
        }
        let io_value = ptr::read(io);
        let mut total = 0;
        let mut transferred = 0;
        let mut n = 0;
        for i in 0..count {
            let r = ptr::read(regions.add(i as usize));
            if r.offset != total {
                return Err(-22);
            }
            extent(r.address, r.bytes, 1 << 57)?;
            if r.mirror != 0 {
                extent(r.mirror, r.bytes, 1 << 57)?
            }
            for k in 0..=i {
                let p = ptr::read(regions.add(k as usize));
                if (k < i && overlap(r.address, r.bytes, p.address, p.bytes))
                    || overlap(
                        r.mirror,
                        if r.mirror != 0 { r.bytes } else { 0 },
                        p.address,
                        p.bytes,
                    )
                    || (k < i
                        && overlap(
                            r.address,
                            r.bytes,
                            p.mirror,
                            if p.mirror != 0 { p.bytes } else { 0 },
                        ))
                    || (k < i
                        && overlap(
                            r.mirror,
                            if r.mirror != 0 { r.bytes } else { 0 },
                            p.mirror,
                            if p.mirror != 0 { p.bytes } else { 0 },
                        ))
                {
                    return Err(-22);
                }
            }
            let parts = (r.bytes - 1) / (1 << 30) + 1;
            let mult = 1 + u64::from(direction == 1 && r.mirror != 0);
            n = add(n, mul(parts, mult)?)?;
            transferred = add(transferred, mul(r.bytes, mult)?)?;
            total = add(total, r.bytes)?;
        }
        if snapshot_bytes < total || n > ((1 << 21) - 7) / 11 {
            return Err(-22);
        }
        extent(snapshot, total, 1 << 57)?;
        let words = n * 11 + 6;
        let command_bytes = words * 4;
        if n > io_value.copy_capacity as u64 || words > io_value.command_capacity as u64 {
            return Err(-28);
        }
        extent(io_value.push, command_bytes, 1 << 40)?;
        extent(io_value.release, 4, 1 << 57)?;
        if overlap(io_value.push, command_bytes, io_value.release, 4) {
            return Err(-22);
        }
        storage(io_value.copies, n)?;
        storage(io_value.commands, words)?;
        storage(io_value.release_cpu, 1)?;
        let output = [
            (job as usize as u64, size_of::<Copy>() as u64),
            (
                io_value.copies as usize as u64,
                n * size_of::<DmaCopy>() as u64,
            ),
            (io_value.commands as usize as u64, command_bytes),
            (io_value.release_cpu as usize as u64, 4),
        ];
        for i in 0..4 {
            let (a, an) = output[i];
            if overlap(a, an, io as usize as u64, size_of::<Io>() as u64)
                || overlap(
                    a,
                    an,
                    regions as usize as u64,
                    count as u64 * size_of::<Region>() as u64,
                )
                || overlap(a, an, channel as usize as u64, size_of::<Channel>() as u64)
            {
                return Err(-22);
            }
            for k in 0..i {
                if overlap(a, an, output[k].0, output[k].1) {
                    return Err(-22);
                }
            }
        }
        if overlap(snapshot, total, io_value.push, command_bytes)
            || overlap(snapshot, total, io_value.release, 4)
        {
            return Err(-22);
        }
        for i in 0..count {
            let r = ptr::read(regions.add(i as usize));
            for a in [r.address, r.mirror] {
                if a != 0
                    && (overlap(a, r.bytes, snapshot, total)
                        || overlap(a, r.bytes, io_value.push, command_bytes)
                        || overlap(a, r.bytes, io_value.release, 4))
                {
                    return Err(-22);
                }
            }
        }
        let mut at = 0;
        for i in 0..count {
            let r = ptr::read(regions.add(i as usize));
            for mirror in 0..1 + u32::from(direction == 1 && r.mirror != 0) {
                let mut offset = 0;
                while offset < r.bytes {
                    let bytes = (r.bytes - offset).min(1 << 30) as u32;
                    let live = if mirror != 0 { r.mirror } else { r.address } + offset;
                    let packed = snapshot + r.offset + offset;
                    ptr::write(
                        io_value.copies.add(at),
                        DmaCopy {
                            source: if direction == 0 { live } else { packed },
                            destination: if direction == 0 { packed } else { live },
                            release: io_value.release,
                            bytes,
                            value: io_value.value,
                        },
                    );
                    at += 1;
                    offset += bytes as u64;
                }
            }
        }
        // The validation above proves disjoint writes and excludes every
        // snapshot/live overlap. Repeated mirror sources are read-only.
        // Preserve the first non-pipelined drain. Only its independent
        // successors pipeline. Both packets come from the existing encoder;
        // no CE method words or dependency patching are duplicated here.
        let copies = core::slice::from_raw_parts(io_value.copies, n as usize);
        let output = core::slice::from_raw_parts_mut(io_value.commands, words as usize);
        let written = dma::batch(copies, output).map_err(status)?;
        if copies.len() > 1 {
            dma::batch_pipelined(&copies[1..], &mut output[11..written]).map_err(status)?;
        }
        ptr::write(
            job,
            Copy {
                channel,
                io: io_value,
                ticket: 0,
                payload_bytes: total,
                transfer_bytes: transferred,
                completed_bytes: 0,
                copies: n as u32,
                words: written as u32,
                phase: POST,
                cancel: 0,
                error: 0,
            },
        );
        Ok(post(&mut *job))
    })();
    match result {
        Ok(rc) => rc,
        Err(rc) => rc,
    }
}
/// # Safety
/// job and all submitted operands remain exclusively owned and live.
#[no_mangle]
pub unsafe extern "C" fn mos_checkpoint_copy_poll(job: *mut Copy) -> i32 {
    if storage(job, 1).is_err() {
        return -22;
    }
    let j = &mut *job;
    if j.channel.is_null() || j.phase == EMPTY {
        return -22;
    }
    if j.phase == UNKNOWN {
        return j.error;
    }
    if j.phase == DONE {
        return if j.error != 0 { j.error } else { 1 };
    }
    if j.phase == POST {
        if j.cancel != 0 {
            j.phase = DONE;
            j.error = -125;
            return j.error;
        }
        return post(j);
    }
    if j.phase != POLL {
        return -22;
    }
    let rc = mos_native_poll(j.channel, j.ticket);
    if rc < 0 {
        if j.error == 0 {
            j.error = rc
        }
        return rc;
    }
    if rc == 0 {
        return 0;
    }
    j.ticket = 0;
    j.completed_bytes = j.transfer_bytes;
    j.phase = DONE;
    if j.error == 0 && j.cancel != 0 {
        j.error = -125
    }
    if j.error != 0 {
        j.error
    } else {
        1
    }
}
/// # Safety
/// job is stable exclusive owner storage. Cancel never reclaims a live ticket.
#[no_mangle]
pub unsafe extern "C" fn mos_checkpoint_copy_cancel(job: *mut Copy) {
    if storage(job, 1).is_ok() {
        (*job).cancel = 1
    }
}

/// Parent Image lifetime is an existing owner port. The opaque generation-bearing
/// Object ID in its view is validated by that port; this adapter never invents it.
#[repr(C)]
pub struct DataPin {
    pub image: *mut core::ffi::c_void,
    pub next: *mut DataPin,
}
#[repr(C)]
struct DataView {
    object: [u64; 2],
    cpu: *mut core::ffi::c_void,
    offset: u64,
    bytes: u64,
    va: u64,
    bank: u32,
}
#[repr(C)]
pub struct ImageCopy {
    pub copy: Copy,
    pub pin: DataPin,
}
extern "C" {
    fn mos_data_image_region(
        image: *const core::ffi::c_void,
        address: u64,
        bytes: u64,
        view: *mut DataView,
    ) -> i32;
    fn mos_data_image_pin(image: *mut core::ffi::c_void, pin: *mut DataPin) -> i32;
    fn mos_data_image_unpin(pin: *mut DataPin) -> i32;
}
unsafe fn finish_image(j: &mut ImageCopy, rc: i32) -> i32 {
    if !j.pin.image.is_null() && matches!(j.copy.phase, EMPTY | DONE) {
        let unpin = mos_data_image_unpin(&mut j.pin);
        if unpin != 0 {
            return unpin;
        }
    }
    rc
}
/// # Safety
/// job/pin are stable disjoint owner storage. Image, bank writer, snapshot and
/// all transport operands remain leased through exact completion/recovery.
#[no_mangle]
pub unsafe extern "C" fn mos_checkpoint_image_copy_start(
    job: *mut ImageCopy,
    image: *mut core::ffi::c_void,
    channel: *mut Channel,
    regions: *const Region,
    count: u32,
    snapshot: u64,
    snapshot_bytes: u64,
    direction: u32,
    io: *const Io,
) -> i32 {
    if storage(job, 1).is_err()
        || image.is_null()
        || count == 0
        || storage(regions, count as u64).is_err()
        || storage(io, 1).is_err()
    {
        return -22;
    }
    let bytes = size_of::<ImageCopy>() as u64;
    let address = job as usize as u64;
    let input = ptr::read(io);
    if overlap(
        address,
        bytes,
        regions as usize as u64,
        count as u64 * size_of::<Region>() as u64,
    ) || overlap(address, bytes, io as usize as u64, size_of::<Io>() as u64)
        || overlap(
            address,
            bytes,
            channel as usize as u64,
            size_of::<Channel>() as u64,
        )
        || overlap(
            address,
            bytes,
            input.copies as usize as u64,
            match mul(input.copy_capacity as u64, size_of::<DmaCopy>() as u64) {
                Ok(n) => n,
                Err(e) => return e,
            },
        )
        || overlap(
            address,
            bytes,
            input.commands as usize as u64,
            match mul(input.command_capacity as u64, 4) {
                Ok(n) => n,
                Err(e) => return e,
            },
        )
        || overlap(address, bytes, input.release_cpu as usize as u64, 4)
    {
        return -22;
    }
    let j = &mut *job;
    if !j.pin.image.is_null() || j.copy.ticket != 0 || matches!(j.copy.phase, POST | POLL | UNKNOWN)
    {
        return -16;
    }
    for n in 0..count {
        let r = ptr::read(regions.add(n as usize));
        let mut view = core::mem::MaybeUninit::<DataView>::uninit();
        let rc = mos_data_image_region(image, r.address, r.bytes, view.as_mut_ptr());
        if rc != 0 {
            return rc;
        }
        if r.mirror != 0 {
            let rc = mos_data_image_region(image, r.mirror, r.bytes, view.as_mut_ptr());
            if rc != 0 {
                return rc;
            }
        }
    }
    let rc = mos_data_image_pin(image, &mut j.pin);
    if rc != 0 {
        return rc;
    }
    let rc = mos_checkpoint_copy_start(
        &mut j.copy,
        channel,
        regions,
        count,
        snapshot,
        snapshot_bytes,
        direction,
        io,
    );
    finish_image(j, rc)
}
/// # Safety
/// Same stable owner storage and retained leases as start.
#[no_mangle]
pub unsafe extern "C" fn mos_checkpoint_image_copy_poll(job: *mut ImageCopy) -> i32 {
    if storage(job, 1).is_err() {
        return -22;
    }
    let j = &mut *job;
    let rc = mos_checkpoint_copy_poll(&mut j.copy);
    finish_image(j, rc)
}
/// # Safety
/// Stable exclusive storage; cancellation does not unlink a live Image pin.
#[no_mangle]
pub unsafe extern "C" fn mos_checkpoint_image_copy_cancel(job: *mut ImageCopy) {
    if storage(job, 1).is_ok() {
        mos_checkpoint_copy_cancel(&mut (*job).copy)
    }
}

// The state transaction owns one existing ImageCopy child, used first for
// current page-table readback and then for the logical state payload.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct StateInput {
    pub image: *mut core::ffi::c_void,
    pub channel: *mut Channel,
    pub layout: crate::state::Layout,
    pub version: *const crate::state::Version,
    pub scratch: *mut crate::state::Q8,
    pub regions: *mut Region,
    pub scratch_capacity: u32,
    pub region_capacity: u32,
    pub maps_cpu: *mut core::ffi::c_void,
    pub maps_va: u64,
    pub maps_bytes: u64,
    pub snapshot: u64,
    pub snapshot_bytes: u64,
    pub io: Io,
    pub direction: u32,
    pub bank: crate::state::Bank,
}
#[repr(C)]
pub struct StateCopy {
    pub transfer: ImageCopy,
    pub input: StateInput,
    pub version: crate::state::Version,
    pub layout: crate::state::Layout,
    pub payload_bytes: u64,
    pub phase: u32,
    pub cancel: u32,
    pub error: i32,
}
unsafe fn state_payload(j: &mut StateCopy) -> i32 {
    let mut count = 0;
    let mut bytes = 0;
    let rc = crate::state::mos_checkpoint_state_plan(
        &j.layout, j.version.position, j.input.regions, j.input.region_capacity,
        &mut count, &mut bytes);
    if rc != 0 { return rc; }
    let rc=crate::state::mos_checkpoint_bank_project(&j.input.bank,j.input.regions,count);
    if rc!=0{return rc;}
    j.payload_bytes = bytes;
    j.phase = 2;
    mos_checkpoint_image_copy_start(&mut j.transfer, j.input.image, j.input.channel,
        j.input.regions, count, j.input.snapshot, j.input.snapshot_bytes,
        j.input.direction, &j.input.io)
}
/// # Safety
/// Stable exclusive job and private, charged staging. All layout/schema/map
/// owners, version, bank writer lease, snapshot, Image, channel and IO stay
/// borrowed through terminal poll or recovery. Source version is immutable:
/// SAVE uses the producing bank's actual Commit, RESTORE the saved Commit.
/// RAM/VRAM mappings must exclude physical aliases. No key/cache publication
/// is implied by start or a page-table fence.
#[no_mangle]
pub unsafe extern "C" fn mos_checkpoint_state_copy_start(
    job: *mut StateCopy, input: *const StateInput,
) -> i32 {
    if storage(job, 1).is_err() || storage(input, 1).is_err() { return -22; }
    let i = ptr::read(input);
    if storage(i.version, 1).is_err() || i.direction > 1 { return -22; }
    let rc=crate::state::mos_checkpoint_bank_validate(&i.bank);if rc!=0{return rc;}
    let version = match (*i.version).checkpoint() { Ok(v) => v, Err(rc) => return rc };
    let j = &mut *job;
    if matches!(j.phase, 1 | 2) || !j.transfer.pin.image.is_null()
        || matches!(j.transfer.copy.phase, POST | POLL | UNKNOWN) { return -16; }
    if version.position != 0 && (i.layout.positional_count == 0
        || i.scratch_capacity < i.layout.positional_count) { return -22; }
    j.input = i;
    j.version = version;
    j.layout = i.layout;
    j.payload_bytes = 0;
    j.cancel = 0;
    j.error = 0;
    let rc = if version.position == 0 {
        j.layout.positional = ptr::null();
        j.layout.positional_count = 0;
        state_payload(j)
    } else {
        let mut count = 0;
        let mut bytes = 0;
        let rc = crate::state::mos_checkpoint_map_plan(
            &j.layout, i.regions, i.region_capacity, &mut count, &mut bytes);
        if rc != 0 { j.phase = 3; j.error = rc; return rc; }
        let rc=crate::state::mos_checkpoint_bank_project(&j.input.bank,i.regions,count);
        if rc!=0 {j.phase=3;j.error=rc;return rc;}
        if storage(i.maps_cpu.cast::<u32>(), bytes / 4).is_err()
            || i.maps_bytes < bytes { j.phase = 3; j.error = -22; return -22; }
        j.phase = 1;
        mos_checkpoint_image_copy_start(&mut j.transfer, i.image, i.channel,
            i.regions, count, i.maps_va, i.maps_bytes, 0, &i.io)
    };
    if rc != 0 {
        j.error = rc;
        if !matches!(j.transfer.copy.phase, POST | POLL | UNKNOWN) { j.phase = 3; }
    }
    rc
}
/// # Safety
/// Same complete ownership as start. Only 1 proves BOTH readback and payload
/// fences and an unchanged source Commit. Negative/uncertain completion never
/// permits publication or bank reuse; actual child pins survive its ticket.
#[no_mangle]
pub unsafe extern "C" fn mos_checkpoint_state_copy_poll(job: *mut StateCopy) -> i32 {
    if storage(job, 1).is_err() { return -22; }
    let j = &mut *job;
    if j.phase == 3 { return if j.error == 0 { 1 } else { j.error }; }
    if !matches!(j.phase, 1 | 2) { return -22; }
    let rc = mos_checkpoint_image_copy_poll(&mut j.transfer);
    if rc != 1 {
        if rc < 0 { j.error = rc; }
        if j.transfer.copy.phase == DONE { j.phase = 3; }
        return if j.error != 0 { j.error } else { 0 };
    }
    let rc = if j.error != 0 { j.error }
        else if j.cancel != 0 { -125 }
        else if ptr::read(j.input.version) != j.version { -116 }
        else { 0 };
    if rc != 0 { j.phase = 3; j.error = rc; return rc; }
    if j.phase == 2 { j.phase = 3; return 1; }
    let rc = crate::state::mos_checkpoint_maps_bind(
        &j.input.layout, j.input.maps_cpu.cast::<u8>(), j.input.maps_bytes,
        j.input.scratch, j.input.scratch_capacity, &mut j.layout);
    let rc = if rc != 0 { rc } else { state_payload(j) };
    if rc != 0 {
        j.error = rc;
        if !matches!(j.transfer.copy.phase, POST | POLL | UNKNOWN) { j.phase = 3; }
    }
    rc
}
/// # Safety
/// Cancellation drains the actual child and never publishes a partial restore.
#[no_mangle]
pub unsafe extern "C" fn mos_checkpoint_state_copy_cancel(job: *mut StateCopy) {
    if storage(job, 1).is_ok() && matches!((*job).phase, 1 | 2) {
        (*job).cancel = 1;
        mos_checkpoint_image_copy_cancel(&mut (*job).transfer);
    }
}

/// All private staging and payload for one committed version, in one charged
/// mapped RAM Object. No maximum-context allocation or initial-map assumption.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameLayout {
    pub space: crate::state::SchemaWorkspace,
    pub maps: u64, pub copies: u64, pub commands: u64,
    pub release: u64, pub payload: u64, pub bytes: u64,
    pub copy_capacity: u32, pub command_capacity: u32,
}
fn frame_layout(space: crate::state::SchemaWorkspace) -> Result<FrameLayout, i32> {
    use core::mem::size_of;
    let q8_end = add(space.q8, mul(space.positional_capacity as u64, size_of::<crate::state::Q8>() as u64)?)?;
    let end = add(space.regions, mul(space.region_capacity as u64, size_of::<Region>() as u64)?)?;
    if space.q8 & 7 != 0 || space.regions & 7 != 0 || q8_end > space.regions
        || end != space.bytes || space.region_capacity == 0 || space.payload_bytes == 0
        || (space.map_bytes | space.payload_bytes) & 3 != 0
        || (space.map_bytes != 0 && space.positional_capacity == 0) { return Err(-22); }
    // Every region can cross 1GiB boundaries. RESTORE may also copy each
    // region to its mirror; this bound covers both the payload and map pass.
    let regions = (space.region_capacity as u64).max(space.positional_capacity as u64);
    let largest = space.payload_bytes.max(space.map_bytes);
    let worst_copies = mul(2, add(regions, (largest - 1) / (1 << 30))?)?;
    // Metadata covers the whole prefix. A real native GPFIFO entry carries
    // at most 21 bits of words; capacity is bounded by that existing transport
    // limit, not a claim that every possible physical fragmentation fits one
    // post. The actual planner/copy_start checks its coalesced region count.
    let copies = worst_copies.min(((1u64 << 21) - 1 - 6) / 11);
    let words = add(mul(copies, 11)?, 6)?;
    if words >= 1 << 21 { return Err(-28); }
    let align = |n: u64, a: u64| -> Result<u64, i32> { Ok(add(n, a - 1)? & !(a - 1)) };
    let maps = align(space.bytes, 8)?;
    let copy_at = align(add(maps, space.map_bytes)?, 8)?;
    let commands = align(add(copy_at, mul(copies, size_of::<DmaCopy>() as u64)?)?, 8)?;
    let release = align(add(commands, mul(words, 4)?)?, 8)?;
    let payload = align(add(release, 4)?, 4096)?;
    let bytes = align(add(payload, space.payload_bytes)?, 4096)?;
    if bytes > isize::MAX as u64 { return Err(-22); }
    Ok(FrameLayout { space, maps, copies: copy_at, commands, release, payload, bytes,
        copy_capacity: copies as u32, command_capacity: words as u32 })
}
/// Pure layout query; out publishes only after complete checked sizing.
#[no_mangle]
pub unsafe extern "C" fn mos_checkpoint_frame_layout(
    space: *const crate::state::SchemaWorkspace, out: *mut FrameLayout,
) -> i32 {
    if storage(space, 1).is_err() || storage(out, 1).is_err()
        || overlap(space as usize as u64, size_of::<crate::state::SchemaWorkspace>() as u64,
            out as usize as u64, size_of::<FrameLayout>() as u64) { return -22; }
    match frame_layout(ptr::read(space)) { Ok(v) => { ptr::write(out, v); 0 }, Err(rc) => rc }
}
/// Bind an actually mapped, independently owned RAM Object. This does not
/// allocate, submit work or invent a mapping/Commit fence. The owner fills
/// image/channel/layout/version/direction before passing this to StateCopy.
#[no_mangle]
pub unsafe extern "C" fn mos_checkpoint_frame_bind(
    layout: *const FrameLayout, cpu: *mut u8, va: u64, bytes: u64, out: *mut StateInput,
) -> i32 {
    if storage(layout, 1).is_err() || storage(out, 1).is_err() { return -22; }
    let f = ptr::read(layout);
    if frame_layout(f.space) != Ok(f) || bytes < f.bytes
        || cpu as usize & 4095 != 0 || storage(cpu, bytes).is_err()
        || va & 4095 != 0 || extent(va, bytes, 1 << 57).is_err()
        || overlap(cpu as usize as u64, bytes, out as usize as u64, size_of::<StateInput>() as u64)
        || overlap(layout as usize as u64, size_of::<FrameLayout>() as u64,
            out as usize as u64, size_of::<StateInput>() as u64) { return -22; }
    let push = match add(va, f.commands) { Ok(v) => v, Err(rc) => return rc };
    if extent(push, f.command_capacity as u64 * 4, 1 << 40).is_err() { return -22; }
    let mut input: StateInput = core::mem::zeroed();
    input.scratch = cpu.add(f.space.q8 as usize).cast();
    input.regions = cpu.add(f.space.regions as usize).cast();
    input.scratch_capacity = f.space.positional_capacity;
    input.region_capacity = f.space.region_capacity;
    input.maps_cpu = cpu.add(f.maps as usize).cast();
    input.maps_va = va + f.maps; input.maps_bytes = f.space.map_bytes;
    input.snapshot = va + f.payload; input.snapshot_bytes = f.space.payload_bytes;
    input.io = Io { copies: cpu.add(f.copies as usize).cast(), copy_capacity: f.copy_capacity as usize,
        commands: cpu.add(f.commands as usize).cast(), command_capacity: f.command_capacity as usize,
        push, release: va + f.release, release_cpu: cpu.add(f.release as usize).cast(), value: 1 };
    ptr::write(out, input); 0
}
