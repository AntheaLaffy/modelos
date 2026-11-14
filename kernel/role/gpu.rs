// SPDX-License-Identifier: MIT
//! Single-owner C binding to the canonical object allocator and PTE writer.
//! All object storage is the same ObjectMemory used by CPU and move Ops.
use super::{capacity, memory};
use core::{mem::MaybeUninit, ptr::addr_of_mut};
use modelos_core::memory::{AddressReservations, Error, Kind, Location, ObjectId, Range, Tier};
use modelos_gpu_memory::{
    kernel::KernelHardware, CopyComplete, Mapping, PageTables, PendingCopyDestination, PendingMap,
    PendingRelocation, PendingUnmap, Quiescent, Relocation,
};

enum State {
    Empty,
    Mapping(PendingMap<u64>),
    Live(Mapping),
    Unmapping(PendingUnmap<u64>),
    CopyMapping(PendingCopyDestination<u64>),
    CopyReady(Relocation),
    Rebinding(PendingRelocation<u64>),
    // Failed/uncertain publication retains both backing ranges and its proof.
    MoveHeld(Relocation),
    CopyHeld(CopyComplete),
}
struct Slot {
    ticket: u64,
    range: Range,
    alias: Option<Range>,
    state: State,
}
struct Owner {
    tables: PageTables<{ capacity::TABLES }>,
    root: Location,
    primary: Range,
    image_addresses: Option<AddressReservations<{ capacity::MAPPINGS }>>,
    hw: KernelHardware,
    addresses: AddressReservations<{ capacity::MAPPINGS }>,
    next: u64,
    slots: [Slot; capacity::MAPPINGS],
}
static mut OWNER: MaybeUninit<Owner> = MaybeUninit::uninit();
static mut OWNER_READY: bool = false;

fn code(error: Error) -> i32 {
    match error {
        Error::Invalid => -22,
        Error::Capacity | Error::NoSpace => -28,
        Error::Stale => -116,
        Error::Busy => -11,
        Error::Uncertain => -5,
    }
}
unsafe fn owner() -> Result<&'static mut Owner, i32> {
    if !*addr_of_mut!(OWNER_READY) { return Err(-19); }
    Ok(&mut *addr_of_mut!(OWNER).cast::<Owner>())
}

/// Register only a producer-reserved VRAM arena, never unused-looking BAR space.
/// The owner guarantees no firmware/channel/model allocation overlaps it.
#[no_mangle]
pub unsafe extern "C" fn mos_role_memory_add_vram(address: u64, bytes: u64) -> i32 {
    match memory().add_range(Tier::Vram, Range { address, bytes }) {
        Ok(()) => 0,
        Err(e) => code(e),
    }
}

/// Called after bring-up, with a VA interval reserved by the Image for runtime
/// objects. The root is inherited; its existing mappings are never replaced.
#[no_mangle]
pub unsafe extern "C" fn mos_role_gpu_init(root: u64, tier: u32, va: u64, bytes: u64) -> i32 {
    if *addr_of_mut!(OWNER_READY) {
        return -16;
    }
    let tier = match tier {
        0 => Tier::Ram,
        1 => Tier::Vram,
        _ => return -22,
    };
    let tables = match PageTables::new_in(
        Location {
            tier,
            address: root,
        },
        Range { address: va, bytes },
        Tier::Vram,
    ) {
        Ok(t) => t,
        Err(e) => return code(e),
    };
    let addresses = match AddressReservations::new(Range { address: va, bytes }) {
        Ok(a) => a,
        Err(e) => return code(e),
    };
    // Construct the owner in its static storage. A whole Owner temporary grows
    // with object metadata and can exceed the boot stack before publication.
    let target = addr_of_mut!(OWNER).cast::<Owner>();
    addr_of_mut!((*target).tables).write(tables);
    addr_of_mut!((*target).root).write(Location { tier, address: root });
    addr_of_mut!((*target).primary).write(Range { address: va, bytes });
    addr_of_mut!((*target).image_addresses).write(None);
    addr_of_mut!((*target).hw).write(KernelHardware::new());
    addr_of_mut!((*target).addresses).write(addresses);
    addr_of_mut!((*target).next).write(0);
    let slots = addr_of_mut!((*target).slots).cast::<Slot>();
    for index in 0..capacity::MAPPINGS {
        slots.add(index).write(Slot {
            ticket: 0,
            range: Range { address: 0, bytes: 0 },
            alias: None,
            state: State::Empty,
        });
    }
    addr_of_mut!(OWNER_READY).write(true);
    0
}

/// Adopt only the typed, successful private-root handoff before any mapping.
/// Physical VRAM capacity and the original first-fit arena do not change.
#[no_mangle]
pub unsafe extern "C" fn mos_role_gpu_image_domain(
    root: u64, tier: u32, va: u64, bytes: u64,
    protected_va: u64, protected_bytes: u64, owner_va: u64, owner_bytes: u64,
) -> i32 {
    let o = match owner() { Ok(o)=>o, Err(e)=>return e };
    if o.image_addresses.is_some() || o.next != 0 || o.tables.uncertain() { return -16; }
    if root != o.root.address || tier != o.root.tier as u32 ||
        (va,bytes)!=(4096,(1<<47)-4096) ||
        owner_va.checked_add(owner_bytes) != o.primary.address.checked_add(o.primary.bytes) ||
        owner_va > o.primary.address || owner_bytes <= o.primary.bytes ||
        (protected_va|protected_bytes|owner_va|owner_bytes)&4095 != 0 { return -22; }
    let mut addresses = match AddressReservations::new(Range { address:va, bytes }) {
        Ok(a)=>a, Err(e)=>return code(e)
    };
    let excluded=[Range {address:owner_va,bytes:owner_bytes},
                  Range {address:protected_va,bytes:protected_bytes}];
    for range in excluded {
        if let Err(e)=addresses.exclude(range) { return code(e); }
    }
    let tables=match PageTables::new_in(o.root,Range { address:va, bytes },Tier::Vram) {
        Ok(t)=>t, Err(e)=>return code(e)
    };
    // A successful private-root scope does not make inherited mappings free.
    // Import occupied directory coverage before first-fit can issue a lease.
    if let Err(e)=tables.inherited_ranges(&mut o.hw,&excluded,|r|addresses.exclude(r)) {
        return code(e);
    }
    o.tables=tables;
    o.image_addresses=Some(addresses);
    0
}
const IMAGE_TICKET:u64=1<<63;
fn image_or_primary(o:&Owner,range:Range)->bool {
    let Some(end)=range.address.checked_add(range.bytes) else {return false};
    range.bytes!=0 && ((range.address>=o.primary.address && end<=o.primary.address+o.primary.bytes) ||
        o.image_addresses.as_ref().is_some_and(|a|
            a.covering(range).is_ok()))
}
/// Exact Image VA metadata lease. Live PTEs still reject transactionally in
/// mos_role_gpu_map; no inferred free physical memory or pointer rewriting.
#[no_mangle]
pub unsafe extern "C" fn mos_role_gpu_va_acquire_at(va:u64,bytes:u64,ticket:*mut u64)->i32 {
    if ticket.is_null() || (va|bytes)&4095!=0 {return -22;}
    let o=match owner(){Ok(o)=>o,Err(e)=>return e};
    if o.tables.uncertain(){return code(Error::Uncertain);}
    let Some(a)=o.image_addresses.as_mut() else {return -19};
    match a.reserve_at(Range {address:va,bytes},4096) {
        Ok(l)=>{ticket.write(l.ticket|IMAGE_TICKET);0},Err(e)=>code(e)
    }
}

/// Reserve only the VA interval admitted at bring-up. This consumes no VRAM.
/// # Safety
/// Serialize with the device owner; output pointers must be writable.
#[no_mangle]
pub unsafe extern "C" fn mos_role_gpu_va_acquire(
    bytes: u64,
    alignment: u64,
    ticket: *mut u64,
    address: *mut u64,
) -> i32 {
    if ticket.is_null() || address.is_null() {
        return -22;
    }
    let o = match owner() {
        Ok(o) => o,
        Err(e) => return e,
    };
    // The private root handoff admits a complete user address domain. Its
    // broker already excludes server/owner windows and exact Image bindings;
    // it must also own dynamic leases, independently of physical VRAM size.
    let image = o.image_addresses.is_some();
    // Page tables are retained until device reset, so a released small object
    // leaves its directory behind. A large object moves past such ranges and
    // keeps 2 MiB leaves; 4 KiB leaves would exhaust the table pool.
    const LARGE_LEAF: u64 = 2 << 20;
    let large = alignment >= LARGE_LEAF && bytes & (LARGE_LEAF - 1) == 0;
    let mut skipped = [0u64; 8];
    let mut held = 0;
    let result = loop {
        let result = match o.image_addresses.as_mut() {
            Some(addresses) => addresses.reserve(bytes, alignment),
            None => o.addresses.reserve(bytes, alignment),
        };
        let Ok(lease) = result else { break result };
        if !large
            || held == skipped.len()
            || o.tables.large_slots_free(memory(), &mut o.hw, lease.range.address, bytes)
        {
            break result;
        }
        skipped[held] = lease.ticket;
        held += 1;
    };
    for ticket in &skipped[..held] {
        let _ = match o.image_addresses.as_mut() {
            Some(addresses) => addresses.release(*ticket),
            None => o.addresses.release(*ticket),
        };
    }
    match result {
        Ok(lease) => {
            ticket.write(lease.ticket | if image { IMAGE_TICKET } else { 0 });
            address.write(lease.range.address);
            0
        }
        Err(e) => code(e),
    }
}
fn overlaps(a: Range, b: Range) -> bool {
    a.address < b.address + b.bytes && b.address < a.address + a.bytes
}
/// # Safety
/// Serialize with the owner and fence every device user before retiring maps.
/// Pending maps, unmaps, moves and uncertain publication keep the VA reserved.
#[no_mangle]
pub unsafe extern "C" fn mos_role_gpu_va_release(ticket: u64) -> i32 {
    let o = match owner() {
        Ok(o) => o,
        Err(e) => return e,
    };
    let image = ticket & IMAGE_TICKET != 0;
    let raw = ticket & !IMAGE_TICKET;
    let range = match if image {
        o.image_addresses.as_ref().ok_or(Error::Invalid).and_then(|a|a.get(raw))
    } else { o.addresses.get(ticket) } {
        Ok(r) => r,
        Err(e) => return code(e),
    };
    if o.tables.uncertain() {
        return code(Error::Uncertain);
    }
    if o.slots.iter().any(|s| {
        !matches!(s.state, State::Empty)
            && (overlaps(range, s.range) || s.alias.is_some_and(|a| overlaps(range, a)))
    }) {
        return -11;
    }
    match if image {o.image_addresses.as_mut().unwrap().release(raw)}
          else {o.addresses.release(ticket)} {
        Ok(()) => 0,
        Err(e) => code(e),
    }
}

#[no_mangle]
pub unsafe extern "C" fn mos_role_vram_alloc(
    kind: u32,
    bytes: u64,
    alignment: u64,
    out: *mut ObjectId,
) -> i32 {
    if out.is_null() {
        return -22;
    }
    let o = match owner() {
        Ok(o) => o,
        Err(e) => return e,
    };
    let kind = match kind {
        0 => Kind::Tensor,
        1 => Kind::KvBlock,
        2 => Kind::Expert,
        3 => Kind::Gradient,
        4 => Kind::Program,
        _ => return -22,
    };
    match o.tables.allocate(memory(), kind, bytes, alignment) {
        Ok(id) => {
            out.write(id);
            0
        }
        Err(e) => code(e),
    }
}

/// Allocate an owner-held host object, including coherent native GPU outputs.
/// # Safety
/// Serialize all accesses with the Instance owner. `out` must be writable;
/// retain the object and any GPU mapping until every using Op is fenced.
#[no_mangle]
pub unsafe extern "C" fn mos_role_ram_alloc(
    kind: u32,
    bytes: u64,
    alignment: u64,
    out: *mut ObjectId,
) -> i32 {
    if out.is_null() {
        return -22;
    }
    let kind = match kind {
        0 => Kind::Tensor,
        1 => Kind::KvBlock,
        2 => Kind::Expert,
        3 => Kind::Gradient,
        4 => Kind::Program,
        _ => return -22,
    };
    match memory().allocate(kind, Tier::Ram, bytes, alignment) {
        Ok(id) => {
            out.write(id);
            0
        }
        Err(e) => code(e),
    }
}

#[no_mangle]
pub unsafe extern "C" fn mos_role_object_free(id: ObjectId) -> i32 {
    match memory().free(id) {
        Ok(()) => 0,
        Err(e) => code(e),
    }
}

/// The caller must fence every Op using this VA before post, and must not
/// reuse it until poll returns 1. A successful post returns an opaque ticket.
#[no_mangle]
pub unsafe extern "C" fn mos_role_gpu_map(id: ObjectId, va: u64, ticket: *mut u64) -> i32 {
    if ticket.is_null() {
        return -22;
    }
    let o = match owner() {
        Ok(o) => o,
        Err(e) => return e,
    };
    let Some(index) = o.slots.iter().position(|s| matches!(s.state, State::Empty)) else {
        return -28;
    };
    let Some(next) = o.next.checked_add(1) else {
        return -28;
    };
    let bytes = match memory().get(id) {
        Ok(object) => object.bytes,
        Err(e) => return code(e),
    };
    if !image_or_primary(o,Range {address:va,bytes}) { return -22; }
    match o
        .tables
        .map(memory(), &mut o.hw, id, va, &Quiescent::after_work_fence())
    {
        Ok(pending) => {
            o.next = next;
            o.slots[index] = Slot {
                ticket: next,
                range: Range { address: va, bytes },
                alias: None,
                state: State::Mapping(pending),
            };
            ticket.write(next);
            0
        }
        Err(e) => code(e),
    }
}

unsafe fn mapping_view(ticket:u64)->Result<modelos_core::gpu::device::mapping::MappingView,i32> {
    let o=owner()?;
    let slot=o.slots.iter().find(|s|s.ticket==ticket&&!matches!(s.state,State::Empty)).ok_or(-116)?;
    let mapping=match &slot.state {State::Live(mapping)=>mapping,_=>return Err(-11)};
    let object=memory().get(mapping.object()).map_err(code)?;
    if object.bytes!=mapping.bytes()||slot.range.address!=mapping.virtual_address()||slot.range.bytes!=mapping.bytes(){return Err(-116);}
    Ok(modelos_core::gpu::device::mapping::MappingView{object:mapping.object(),va:mapping.virtual_address(),
        bytes:mapping.bytes(),granule:mapping.granule_bytes(),ticket})
}
/// Actual generation-bearing Object and VA extent of this retained mapping.
/// Pending/uncertain/rebound tickets never publish a nominal Image alias.
/// # Safety
/// Serialized owner, stable output disjoint from its internal metadata; hold
/// the exact mapping ticket through all users of the returned identity.
#[no_mangle]
pub unsafe extern "C" fn mos_role_gpu_mapping_view(ticket:u64,out:*mut modelos_core::gpu::device::mapping::MappingView)->i32 {
    if out.is_null(){return -22;}
    match mapping_view(ticket){Ok(view)=>{out.write(view);0},Err(rc)=>rc}
}
/// Hardware granule for a fenced live mapping; same identity check as view.
#[no_mangle]
pub unsafe extern "C" fn mos_role_gpu_mapping_granule(ticket:u64)->i32 {
    match mapping_view(ticket){Ok(view)=>view.granule as i32,Err(rc)=>rc}
}

/// Exactly as map: the owner proves the virtual interval is quiescent.
#[no_mangle]
pub unsafe extern "C" fn mos_role_gpu_unmap(ticket: u64) -> i32 {
    let o = match owner() {
        Ok(o) => o,
        Err(e) => return e,
    };
    let Some(s) = o
        .slots
        .iter_mut()
        .find(|s| s.ticket == ticket && !matches!(s.state, State::Empty))
    else {
        return -116;
    };
    let mapping = match core::mem::replace(&mut s.state, State::Empty) {
        State::Live(mapping) => mapping,
        state => {
            s.state = state;
            return -11;
        }
    };
    match o
        .tables
        .unmap(memory(), &mut o.hw, mapping, &Quiescent::after_work_fence())
    {
        Ok(pending) => {
            s.state = State::Unmapping(pending);
            0
        }
        Err((e, mapping)) => {
            s.state = State::Live(mapping);
            code(e)
        }
    }
}

/// Fence all work using this mapping before beginning. Only the producer's
/// reserved VA interval can hold the temporary copy destination. A fresh move
/// ticket replaces the mapping ticket, preventing late completions from a
/// preceding relocation from publishing this one.
#[no_mangle]
pub unsafe extern "C" fn mos_role_gpu_move_post(
    ticket: u64,
    tier: u32,
    copy_va: u64,
    next_ticket: *mut u64,
) -> i32 {
    if next_ticket.is_null() {
        return -22;
    }
    let tier = match tier {
        0 => Tier::Ram,
        1 => Tier::Vram,
        _ => return -22,
    };
    let o = match owner() {
        Ok(o) => o,
        Err(e) => return e,
    };
    let Some(next) = o.next.checked_add(1) else {
        return -28;
    };
    let bytes=match o.slots.iter().find(|s|s.ticket==ticket && !matches!(s.state,State::Empty)) {
        Some(s)=>s.range.bytes,None=>return -116
    };
    if !image_or_primary(o,Range {address:copy_va,bytes}) {return -22;}
    let Some(slot) = o
        .slots
        .iter_mut()
        .find(|s| s.ticket == ticket && !matches!(s.state, State::Empty))
    else {
        return -116;
    };
    let mapping = match core::mem::replace(&mut slot.state, State::Empty) {
        State::Live(mapping) => mapping,
        state => {
            slot.state = state;
            return -11;
        }
    };
    let quiet = Quiescent::after_work_fence();
    let movement = match o.tables.begin_relocation(memory(), mapping, tier, &quiet) {
        Ok(movement) => movement,
        Err((error, mapping)) => {
            slot.state = State::Live(mapping);
            return code(error);
        }
    };
    slot.alias = Some(Range {
        address: copy_va,
        bytes: slot.range.bytes,
    });
    match movement.map_copy_destination(memory(), &mut o.tables, &mut o.hw, copy_va, &quiet) {
        Ok(pending) => {
            slot.state = State::CopyMapping(pending);
            slot.ticket = next;
            o.next = next;
            next_ticket.write(next);
            0
        }
        Err((error, movement)) => {
            // Capacity/bounds failures before publication restore the original
            // live mapping. An uncertain alias can never release its backing.
            slot.state = match movement.cancel(memory(), &o.tables, &quiet) {
                Ok(mapping) => {
                    slot.alias = None;
                    State::Live(mapping)
                }
                Err((_, movement)) => State::MoveHeld(movement),
            };
            code(error)
        }
    }
}

/// Available only after the temporary alias's MMU completion. No memory is
/// released here. The caller posts an actual copy of every returned byte.
#[no_mangle]
pub unsafe extern "C" fn mos_role_gpu_move_copy(
    ticket: u64,
    source: *mut u64,
    destination: *mut u64,
    bytes: *mut u64,
) -> i32 {
    if source.is_null() || destination.is_null() || bytes.is_null() {
        return -22;
    }
    let o = match owner() {
        Ok(o) => o,
        Err(e) => return e,
    };
    let Some(slot) = o
        .slots
        .iter()
        .find(|s| s.ticket == ticket && !matches!(s.state, State::Empty))
    else {
        return -116;
    };
    let State::CopyReady(movement) = &slot.state else {
        return -11;
    };
    let Some(alias) = movement.copy_destination() else {
        return -5;
    };
    source.write(movement.virtual_address());
    destination.write(alias);
    bytes.write(movement.object().bytes);
    0
}

/// # Safety
/// The actual copy-engine semaphore for this ticket's entire byte range must
/// be complete, with no remaining users of either VA. The PTE replacement and
/// alias removal then share one MMU fence; poll before using the stable VA or
/// querying the new object location. Never call this after merely posting DMA.
#[no_mangle]
pub unsafe extern "C" fn mos_role_gpu_move_commit(ticket: u64) -> i32 {
    let o = match owner() {
        Ok(o) => o,
        Err(e) => return e,
    };
    let Some(slot) = o
        .slots
        .iter_mut()
        .find(|s| s.ticket == ticket && !matches!(s.state, State::Empty))
    else {
        return -116;
    };
    let completed = match core::mem::replace(&mut slot.state, State::Empty) {
        State::CopyReady(movement) => movement.after_copy_fence(),
        state => {
            slot.state = state;
            return -11;
        }
    };
    match completed.publish(
        memory(),
        &mut o.tables,
        &mut o.hw,
        &Quiescent::after_work_fence(),
    ) {
        Ok(pending) => {
            slot.state = State::Rebinding(pending);
            0
        }
        Err((error, completed)) => {
            slot.state = State::CopyHeld(completed);
            code(error)
        }
    }
}

/// 0 pending, 1 complete, negative errno. Errors retain fences and leases;
/// freeing a still-mapped object fails through the core ownership contract.
#[no_mangle]
pub unsafe extern "C" fn mos_role_gpu_poll(ticket: u64) -> i32 {
    let o = match owner() {
        Ok(o) => o,
        Err(e) => return e,
    };
    let Some(s) = o
        .slots
        .iter_mut()
        .find(|s| s.ticket == ticket && !matches!(s.state, State::Empty))
    else {
        return -116;
    };
    let result = match core::mem::replace(&mut s.state, State::Empty) {
        State::Mapping(p) => match p.finish(&mut o.tables, &mut o.hw) {
            Ok(mapping) => {
                s.state = State::Live(mapping);
                return 1;
            }
            Err((e, p)) => {
                s.state = State::Mapping(p);
                e
            }
        },
        State::Unmapping(p) => match p.finish(memory(), &mut o.tables, &mut o.hw) {
            Ok(()) => return 1,
            Err((e, p)) => {
                s.state = State::Unmapping(p);
                e
            }
        },
        State::CopyMapping(p) => match p.finish(memory(), &mut o.tables, &mut o.hw) {
            Ok(movement) => {
                s.state = State::CopyReady(movement);
                return 1;
            }
            Err((e, p)) => {
                s.state = State::CopyMapping(p);
                e
            }
        },
        State::Rebinding(p) => match p.finish(memory(), &mut o.tables, &mut o.hw) {
            Ok(mapping) => {
                s.alias = None;
                s.state = State::Live(mapping);
                return 1;
            }
            Err((e, p)) => {
                s.state = State::Rebinding(p);
                e
            }
        },
        State::MoveHeld(movement) => {
            s.state = State::MoveHeld(movement);
            Error::Uncertain
        }
        State::CopyHeld(completed) => {
            s.state = State::CopyHeld(completed);
            Error::Uncertain
        }
        state => {
            s.state = state;
            return 1;
        }
    };
    if result == Error::Busy {
        0
    } else {
        code(result)
    }
}

/// Hardware mapping geometry; no reservation or policy is implied.
#[no_mangle]
pub unsafe extern "C" fn mos_role_gpu_backing_geometry(
    out:*mut modelos_gpu_memory::BackingGeometry
)->i32 {
    if out.is_null(){return -22;}
    out.write(modelos_gpu_memory::backing_geometry());0
}
