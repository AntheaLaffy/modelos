// SPDX-License-Identifier: MIT
//! Exact-token checkpoint metadata. Storage, writer leases and actual CE/NVMe
//! fences belong to the provider; these functions never perform a byte move.
//! Keys describe every state dependency, independently of main consumed position.
use super::{Tier, TIERS};
#[derive(Clone, Copy, Debug)]
#[repr(u32)]
pub enum PrefixOp {
    Reserve,
    Publish,
    Restore,
    Release,
}
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct PrefixStats {
    pub hits: u64,
    pub publishes: u64,
    pub skipped_tokens: u64,
}
/// A receipt is valid only after ALL running/KV/fixup/mapping fences.
pub use super::Tier as PrefixSource;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixReceipt {
    /// Main consumed INPUT position, independent of dependency key length.
    pub consumed: u32,
    pub source: PrefixSource,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixRestore {
    Miss,
    Pending(u64),
    Restored(PrefixReceipt),
}
/// The producing Step and its state stay borrowed through Pending's exact
/// nonzero ticket. Published follows all snapshot data/mapping fences.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixPublish {
    Skipped,
    Pending(u64),
    Published,
}
use core::{
    ffi::c_void,
    mem::{align_of, size_of},
    ptr,
    sync::atomic::{fence, Ordering},
};
const INVALID: i32 = -22;
const BUSY: i32 = -16;
const SPACE: i32 = -28;
const OVERFLOW: i32 = -75;
const STALE: i32 = -116;
const RAM: usize = Tier::Ram as usize;
const EMPTY: u32 = 0;
const SAVING: u32 = 1;
pub(super) const READY: u32 = 2;
const MOVING: u32 = 3;
const INVALIDATED: u32 = 4;
fn storage<T>(p: *const T, n: u64) -> bool {
    let a = p as usize as u64;
    let Some(bytes) = n.checked_mul(size_of::<T>() as u64) else {
        return false;
    };
    n == 0
        || (a != 0
            && a % align_of::<T>() as u64 == 0
            && bytes <= isize::MAX as u64
            && a.checked_add(bytes).is_some())
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Node {
    pub key: *const u32,
    pub length: u64,
    pub value: *mut c_void,
    pub parent: *mut Node,
    pub child: *mut Node,
    pub next: *mut Node,
}
impl Node {
    const fn empty() -> Self {
        Self {
            key: ptr::null(),
            length: 0,
            value: ptr::null_mut(),
            parent: ptr::null_mut(),
            child: ptr::null_mut(),
            next: ptr::null_mut(),
        }
    }
}
#[repr(C)]
pub struct Index {
    pub root: Node,
    pub free: *mut Node,
}
unsafe fn take(t: *mut Index) -> *mut Node {
    let n = (*t).free;
    if !n.is_null() {
        (*t).free = (*n).next;
        ptr::write(n, Node::empty())
    }
    n
}
unsafe fn give(t: *mut Index, n: *mut Node) {
    ptr::write(
        n,
        Node {
            next: (*t).free,
            ..Node::empty()
        },
    );
    (*t).free = n;
}
unsafe fn edge(n: *mut Node, token: u32) -> *mut *mut Node {
    let mut p = ptr::addr_of_mut!((*n).child);
    while !(*p).is_null() && ptr::read((**p).key.add((*n).length as usize)) != token {
        p = ptr::addr_of_mut!((**p).next)
    }
    p
}
/// # Safety
/// Stable exclusive index/arena storage, disjoint from all live keys/payloads.
pub unsafe fn mos_prefix_index_init(t: *mut Index, nodes: *mut Node, count: u32) {
    if !storage(t, 1) || !storage(nodes, count as u64) {
        return;
    }
    ptr::write(
        t,
        Index {
            root: Node::empty(),
            free: ptr::null_mut(),
        },
    );
    for i in 0..count {
        give(t, nodes.add(i as usize))
    }
}
/// # Safety
/// Single owner; immutable keys, payload and arena remain live through remove.
pub unsafe fn mos_prefix_index_insert(
    t: *mut Index,
    key: *const u32,
    length: u64,
    value: *mut c_void,
) -> i32 {
    if !storage(t, 1) || !storage(key, length) || length == 0 || value.is_null() {
        return INVALID;
    }
    let mut parent = ptr::addr_of_mut!((*t).root);
    loop {
        let link = edge(parent, ptr::read(key.add((*parent).length as usize)));
        let old = *link;
        if old.is_null() {
            let n = take(t);
            if n.is_null() {
                return SPACE;
            }
            ptr::write(
                n,
                Node {
                    key,
                    length,
                    value,
                    parent,
                    ..Node::empty()
                },
            );
            *link = n;
            return 0;
        }
        let mut common = (*parent).length;
        while common < length
            && common < (*old).length
            && ptr::read(key.add(common as usize)) == ptr::read((*old).key.add(common as usize))
        {
            common += 1
        }
        if common == (*old).length {
            if common < length {
                parent = old;
                continue;
            }
            if !(*old).value.is_null() {
                return -17;
            }
            (*old).value = value;
            (*old).key = key;
            return 0;
        }
        let branch = take(t);
        if branch.is_null() {
            return SPACE;
        }
        let leaf = if common < length {
            let n = take(t);
            if n.is_null() {
                give(t, branch);
                return SPACE;
            }
            ptr::write(
                n,
                Node {
                    key,
                    length,
                    value,
                    parent: branch,
                    ..Node::empty()
                },
            );
            n
        } else {
            ptr::null_mut()
        };
        ptr::write(
            branch,
            Node {
                key,
                length: common,
                value: if leaf.is_null() {
                    value
                } else {
                    ptr::null_mut()
                },
                parent,
                child: old,
                next: (*old).next,
            },
        );
        (*old).next = leaf;
        (*old).parent = branch;
        *link = branch;
        return 0;
    }
}
/// # Safety
/// key has limit immutable token IDs. Result borrows the index until mutation.
pub unsafe fn mos_prefix_index_longest(
    t: *const Index,
    key: *const u32,
    limit: u64,
) -> *const Node {
    if !storage(t, 1) || !storage(key, limit) || limit == 0 {
        return ptr::null();
    }
    let mut parent = ptr::addr_of!((*t).root);
    let mut best = ptr::null();
    while (*parent).length < limit {
        let mut n = (*parent).child;
        while !n.is_null()
            && ptr::read((*n).key.add((*parent).length as usize))
                != ptr::read(key.add((*parent).length as usize))
        {
            n = (*n).next
        }
        if n.is_null() || (*n).length > limit {
            break;
        }
        let mut i = (*parent).length;
        while i < (*n).length
            && ptr::read(key.add(i as usize)) == ptr::read((*n).key.add(i as usize))
        {
            i += 1
        }
        if i < (*n).length {
            break;
        }
        if !(*n).value.is_null() {
            best = n
        }
        parent = n;
    }
    best
}
/// # Safety
/// Same owner/key lifetime contract. Representative pointers are repaired first.
pub unsafe fn mos_prefix_index_remove(t: *mut Index, key: *const u32, length: u64) -> *mut c_void {
    let found = mos_prefix_index_longest(t, key, length);
    if found.is_null() || (*found).length != length {
        return ptr::null_mut();
    }
    let mut n = found as *mut Node;
    let value = (*n).value;
    (*n).value = ptr::null_mut();
    let root = ptr::addr_of_mut!((*t).root);
    while n != root {
        let parent = (*n).parent;
        if (*n).value.is_null() && ((*n).child.is_null() || (*(*n).child).next.is_null()) {
            let mut link = ptr::addr_of_mut!((*parent).child);
            while *link != n {
                link = ptr::addr_of_mut!((**link).next)
            }
            let child = (*n).child;
            if !child.is_null() {
                (*child).parent = parent;
                (*child).next = (*n).next;
                *link = child
            } else {
                *link = (*n).next
            }
            give(t, n);
        } else if (*n).value.is_null() {
            (*n).key = (*(*n).child).key
        }
        n = parent;
    }
    value
}
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Identity {
    pub image: u64,
    pub model_generation: u64,
    pub storage_owner: u64,
    pub storage_generation: u64,
    pub layout: u64,
    pub tokenizer: u64,
    pub adapter: u64,
    pub scope: u64,
}
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Backing {
    pub handle: u64,
    pub bytes: u64,
    pub tier: u32,
}
#[repr(C)]
pub struct Entry {
    pub cache: *mut Cache,
    pub next: *mut Entry,
    pub tokens: *const u32,
    pub length: u64,
    pub consumed: u64,
    pub metadata_bytes: u64,
    pub payload_bytes: u64,
    pub epoch: u64,
    pub next_epoch: u64,
    pub last_used: u64,
    pub backing: Backing,
    pub target: Backing,
    pub readers: u32,
    pub phase: u32,
}
#[repr(C)]
pub struct Cache {
    pub index: Index,
    pub identity: Identity,
    pub entries: *mut Entry,
    pub capacity: [u64; TIERS],
    pub used: [u64; TIERS],
    pub epoch: u64,
    pub clock: u64,
}
#[repr(C)]
pub struct Lease {
    pub entry: *mut Entry,
    pub epoch: u64,
}
/// The complete scope, model, layout and storage identity of a valid prefix.
pub type StateValidity = Identity;

/// A reader of one published radix entry. The stable entry and its actual
/// state backing stay held until an explicit release.
#[must_use]
pub struct PrefixLease {
    raw: Lease,
}

impl PrefixLease {
    pub(crate) fn entry(&self) -> *mut Entry {
        self.raw.entry
    }

    pub fn epoch(&self) -> u64 {
        self.raw.epoch
    }

    pub(crate) fn into_raw(self) -> Lease {
        self.raw
    }

    /// # Safety
    /// The disk Move returned the exact reader transferred into it.
    pub(crate) unsafe fn from_raw(raw: Lease) -> Self {
        Self { raw }
    }

    /// # Safety
    /// The cache arena is live. All users of this prefix have fenced or were
    /// never posted. Releasing too early permits eviction of their state.
    pub unsafe fn release_after_fence(&mut self) -> super::Result<()> {
        if mos_prefix_release(&mut self.raw) == 0 {
            Ok(())
        } else {
            Err(super::Error::Stale)
        }
    }
}

/// Acquire the existing longest valid radix prefix for this state identity.
/// # Safety
/// The caller owns and serializes this cache. Its nodes, entries, keys and
/// backing storage stay live through every outstanding PrefixLease.
pub unsafe fn acquire_prefix(
    cache: *mut Cache,
    tokens: &[u32],
    validity: StateValidity,
) -> super::Result<Option<PrefixLease>> {
    let mut raw = Lease {
        entry: ptr::null_mut(),
        epoch: 0,
    };
    match mos_prefix_acquire(cache, &validity, tokens.as_ptr(), tokens.len() as u64, &mut raw) {
        0 => Ok(None),
        1 => Ok(Some(PrefixLease { raw })),
        STALE => Err(super::Error::Stale),
        OVERFLOW => Err(super::Error::Capacity),
        _ => Err(super::Error::Invalid),
    }
}
fn fits(c: &Cache, tier: usize, bytes: u64) -> bool {
    tier < TIERS
        && c.capacity[tier]
            .checked_sub(c.used[tier])
            .is_some_and(|n| bytes <= n)
}
fn backing_ok(b: Backing, bytes: u64) -> bool {
    (b.tier as usize) < TIERS && b.handle != 0 && b.bytes >= bytes
}
unsafe fn identity(c: *const Cache, id: *const Identity) -> bool {
    storage(id, 1) && (*c).identity == ptr::read(id)
}
/// # Safety
/// All metadata/arena are stable disjoint caller storage; capacities are real budgets.
pub unsafe fn mos_prefix_cache_init(
    c: *mut Cache,
    nodes: *mut Node,
    count: u32,
    id: *const Identity,
    capacity: *const u64,
) -> i32 {
    if !storage(c, 1)
        || !storage(id, 1)
        || !storage(capacity, TIERS as u64)
        || !storage(nodes, count as u64)
    {
        return INVALID;
    }
    let ram = size_of::<Cache>() as u64 + count as u64 * size_of::<Node>() as u64;
    let capacities = [*capacity, *capacity.add(1), *capacity.add(2)];
    if ram > capacities[RAM] {
        return SPACE;
    }
    ptr::write(
        c,
        Cache {
            index: Index {
                root: Node::empty(),
                free: ptr::null_mut(),
            },
            identity: ptr::read(id),
            entries: ptr::null_mut(),
            capacity: capacities,
            used: {
                let mut used = [0; TIERS];
                used[RAM] = ram;
                used
            },
            epoch: 0,
            clock: 0,
        },
    );
    mos_prefix_index_init(ptr::addr_of_mut!((*c).index), nodes, count);
    0
}
/// Add fresh caller-owned nodes to this SAME radix. The allocation remains
/// charged to its original owner; existing links and live leases never move.
/// # Safety
/// The arena is fresh, stable and disjoint from every node/key/entry. The
/// owner retains it through removal of every branch that may borrow it.
pub(crate) unsafe fn extend_nodes(
    c: *mut Cache,
    nodes: *mut Node,
    count: u32,
) -> super::Result<()> {
    if !storage(c, 1) || !storage(nodes, u64::from(count)) || count == 0 {
        return Err(super::Error::Invalid);
    }
    let bytes = u64::from(count)
        .checked_mul(size_of::<Node>() as u64)
        .ok_or(super::Error::Invalid)?;
    if !fits(&*c, RAM, bytes) {
        return Err(super::Error::NoSpace);
    }
    for i in 0..count {
        give(ptr::addr_of_mut!((*c).index), nodes.add(i as usize));
    }
    (*c).used[RAM] += bytes;
    Ok(())
}
/// # Safety
/// key length covers ALL state dependencies; consumed is the independently
/// proved main input position. Provider retains actual writer/storage leases
/// until terminal save_finish, and owns every byte counted here.
pub unsafe fn mos_prefix_save_begin(
    c: *mut Cache,
    e: *mut Entry,
    id: *const Identity,
    tokens: *const u32,
    length: u64,
    key_bytes: u64,
    consumed: u64,
    payload: u64,
    b: Backing,
) -> i32 {
    if !storage(c, 1)
        || !storage(e, 1)
        || !storage(tokens, length)
        || length == 0
        || consumed == 0
        || consumed > length
        || payload == 0
        || !backing_ok(b, payload)
    {
        return INVALID;
    }
    if !identity(c, id) {
        return STALE;
    }
    if !(*e).cache.is_null() || (*e).phase != EMPTY {
        return BUSY;
    }
    let Some(min_key) = length.checked_mul(4) else {
        return OVERFLOW;
    };
    let Some(metadata) = key_bytes.checked_add(size_of::<Entry>() as u64) else {
        return OVERFLOW;
    };
    if key_bytes < min_key {
        return OVERFLOW;
    }
    let Some(ram) = metadata.checked_add(if b.tier as usize == RAM { b.bytes } else { 0 }) else {
        return OVERFLOW;
    };
    if !fits(&*c, RAM, ram) || (b.tier as usize != RAM && !fits(&*c, b.tier as usize, b.bytes)) {
        return SPACE;
    }
    if (*c).epoch == u64::MAX || (*c).clock == u64::MAX {
        return OVERFLOW;
    }
    let rc = mos_prefix_index_insert(ptr::addr_of_mut!((*c).index), tokens, length, e.cast());
    if rc != 0 {
        return rc;
    }
    (*c).epoch += 1;
    (*c).clock += 1;
    ptr::write(
        e,
        Entry {
            cache: c,
            next: (*c).entries,
            tokens,
            length,
            consumed,
            metadata_bytes: metadata,
            payload_bytes: payload,
            epoch: (*c).epoch,
            next_epoch: 0,
            last_used: (*c).clock,
            backing: b,
            target: Backing::default(),
            readers: 0,
            phase: SAVING,
        },
    );
    (*c).entries = e;
    (*c).used[RAM] += metadata;
    (*c).used[b.tier as usize] += b.bytes;
    0
}
unsafe fn erase(e: *mut Entry) {
    let c = (*e).cache;
    mos_prefix_index_remove(ptr::addr_of_mut!((*c).index), (*e).tokens, (*e).length);
    let mut p = ptr::addr_of_mut!((*c).entries);
    while *p != e {
        p = ptr::addr_of_mut!((**p).next)
    }
    *p = (*e).next;
    (*c).used[RAM] -= (*e).metadata_bytes;
    (*c).used[(*e).backing.tier as usize] -= (*e).backing.bytes;
    ptr::write_bytes(e, 0, 1);
}
/// # Safety
/// result is a terminal real save fence, never an uncertain transfer result.
pub unsafe fn mos_prefix_save_finish(e: *mut Entry, result: i32) -> i32 {
    if !storage(e, 1) || (*e).cache.is_null() || (*e).phase != SAVING || result > 0 {
        return INVALID;
    }
    if result != 0 {
        erase(e);
        return result;
    }
    (*e).phase = READY;
    0
}
/// # Safety
/// Single owner; immutable prompt through call, stable lease through all restore fences.
pub unsafe fn mos_prefix_acquire(
    c: *mut Cache,
    id: *const Identity,
    tokens: *const u32,
    length: u64,
    lease: *mut Lease,
) -> i32 {
    if !storage(c, 1) || !storage(lease, 1) || !storage(tokens, length) {
        return INVALID;
    }
    if !(*lease).entry.is_null() {
        return BUSY;
    }
    if !identity(c, id) {
        return STALE;
    }
    if length < 2 {
        return 0;
    }
    let mut n = mos_prefix_index_longest(ptr::addr_of!((*c).index), tokens, length);
    let mut best: *mut Entry = ptr::null_mut();
    while !n.is_null() {
        if !(*n).value.is_null() {
            let e = (*n).value.cast::<Entry>();
            if (*e).phase == READY
                && (*e).consumed > 0
                && (*e).consumed < length
                && (best.is_null() || (*e).consumed > (*best).consumed)
            {
                best = e;
            }
        }
        n = (*n).parent;
    }
    if !best.is_null() {
        if (*best).readers == u32::MAX || (*c).clock == u64::MAX {
            return OVERFLOW;
        }
        (*best).readers += 1;
        (*c).clock += 1;
        (*best).last_used = (*c).clock;
        ptr::write(
            lease,
            Lease {
                entry: best,
                epoch: (*best).epoch,
            },
        );
        return 1;
    }
    0
}
/// # Safety
/// Exact stable lease returned by acquire; no copying or timeout retirement.
pub unsafe fn mos_prefix_release(lease: *mut Lease) -> i32 {
    if !storage(lease, 1) || (*lease).entry.is_null() {
        return INVALID;
    }
    let e = (*lease).entry;
    if (*e).cache.is_null() || (*e).epoch != (*lease).epoch || (*e).readers == 0 {
        return STALE;
    }
    (*e).readers -= 1;
    ptr::write(
        lease,
        Lease {
            entry: ptr::null_mut(),
            epoch: 0,
        },
    );
    0
}
/// Hide a completed key from new lookup without discarding existing leases
/// or reusing its radix value. Removal remains illegal until its last reader.
/// # Safety
/// One owner, same stable Entry and backing; no Move or SAVE is in flight.
pub(crate) unsafe fn invalidate_entry(e: *mut Entry) -> super::Result<()> {
    if !storage(e, 1) || (*e).cache.is_null() {
        return Err(super::Error::Stale);
    }
    if (*e).phase != READY && (*e).phase != INVALIDATED {
        return Err(super::Error::Busy);
    }
    (*e).phase = INVALIDATED;
    Ok(())
}
/// # Safety
/// No readers/savers/Move may borrow this entry or its actual backing.
pub unsafe fn mos_prefix_remove(e: *mut Entry) -> i32 {
    if !storage(e, 1) || (*e).cache.is_null() {
        return INVALID;
    }
    if !matches!((*e).phase, READY | INVALIDATED) || (*e).readers != 0 {
        return BUSY;
    }
    erase(e);
    0
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoveItem {
    pub entry: *mut Entry,
    pub target: Backing,
}
#[repr(C)]
pub struct MoveOp {
    pub items: *const MoveItem,
    pub count: u64,
    pub active: u32,
    pub result: i32,
}
impl MoveOp {
    /// Unpublished metadata in the caller's charged, stationary storage.
    pub const fn new() -> Self {
        Self {
            items: ptr::null(),
            count: 0,
            active: 0,
            result: 0,
        }
    }
    /// Borrow the original entries and hide them from new readers. This calls
    /// the sole radix movement implementation and submits no physical work.
    /// # Safety
    /// Items, entries and backings are disjoint stationary owner storage and
    /// remain retained through finish or recovery from uncertainty.
    pub unsafe fn begin(&mut self, items: &[MoveItem]) -> super::Result<()> {
        match mos_prefix_move_begin(self, items.as_ptr(), items.len() as u64) {
            0 => Ok(()),
            BUSY => Err(super::Error::Busy),
            SPACE => Err(super::Error::NoSpace),
            OVERFLOW => Err(super::Error::Capacity),
            STALE => Err(super::Error::Stale),
            _ => Err(super::Error::Invalid),
        }
    }
    /// Publish destination accounting only at the actual complete fence;
    /// fenced cancellation/failure instead retains the original backing.
    /// # Safety
    /// Every accepted item has actually drained. Unknown ownership is never
    /// passed here; both backings and this active metadata remain retained.
    pub unsafe fn finish(&mut self, committed: bool) -> super::Result<()> {
        let result = if committed { 0 } else { -125 };
        if mos_prefix_move_finish(self, result) == result {
            Ok(())
        } else {
            Err(super::Error::Stale)
        }
    }
}
/// # Safety
/// The complete immutable batch and all actual source/target backings stay
/// leased through the shared data+mapping fence. No physical I/O is submitted.
pub unsafe fn mos_prefix_move_begin(op: *mut MoveOp, items: *const MoveItem, count: u64) -> i32 {
    if !storage(op, 1) || !storage(items, count) || count == 0 {
        return INVALID;
    }
    if (*op).active != 0 {
        return BUSY;
    }
    for i in 0..count {
        let item = ptr::read(items.add(i as usize));
        let e = item.entry;
        if !storage(e, 1) || (*e).cache.is_null() || !backing_ok(item.target, (*e).payload_bytes) {
            return INVALID;
        }
        if (*e).phase != READY || (*e).readers != 0 {
            return BUSY;
        }
        if item.target.tier == (*e).backing.tier || item.target.handle == (*e).backing.handle {
            return INVALID;
        }
        let c = (*e).cache;
        let mut reserve = 0u64;
        let mut epochs = 0u64;
        for k in 0..count {
            let other = ptr::read(items.add(k as usize));
            if !storage(other.entry, 1) || (*other.entry).cache.is_null() {
                return INVALID;
            }
            if k < i && other.entry == e {
                return INVALID;
            }
            if k != i
                && (other.target.handle == item.target.handle
                    || (*other.entry).backing.handle == item.target.handle)
            {
                return INVALID;
            }
            if (*other.entry).cache == c {
                epochs = match epochs.checked_add(1) {
                    Some(n) => n,
                    None => return OVERFLOW,
                };
                if other.target.tier == item.target.tier {
                    reserve = match reserve.checked_add(other.target.bytes) {
                        Some(n) => n,
                        None => return OVERFLOW,
                    };
                }
            }
        }
        if !fits(&*c, item.target.tier as usize, reserve) {
            return SPACE;
        }
        if (*c).epoch.checked_add(epochs).is_none() {
            return OVERFLOW;
        }
    }
    for i in 0..count {
        let item = ptr::read(items.add(i as usize));
        let e = item.entry;
        let c = (*e).cache;
        (*c).epoch += 1;
        (*e).target = item.target;
        (*e).next_epoch = (*c).epoch;
        (*e).phase = MOVING;
        (*c).used[item.target.tier as usize] += item.target.bytes;
    }
    ptr::write(
        op,
        MoveOp {
            items,
            count,
            active: 1,
            result: 0,
        },
    );
    0
}
/// # Safety
/// One terminal fence covers ALL items. Unknown completion retains active Op
/// and both backings; it must not call finish. No per-entry early publication.
pub unsafe fn mos_prefix_move_finish(op: *mut MoveOp, result: i32) -> i32 {
    if !storage(op, 1) || (*op).active == 0 || result > 0 {
        return INVALID;
    }
    if (*op).count == 0 || !storage((*op).items, (*op).count) {
        return INVALID;
    }
    for i in 0..(*op).count {
        let item = ptr::read((*op).items.add(i as usize));
        let e = item.entry;
        if !storage(e, 1)
            || (*e).cache.is_null()
            || (*e).phase != MOVING
            || (*e).target != item.target
        {
            return STALE;
        }
    }
    for i in 0..(*op).count {
        let e = (*(*op).items.add(i as usize)).entry;
        let c = (*e).cache;
        if result != 0 {
            (*c).used[(*e).target.tier as usize] -= (*e).target.bytes
        } else {
            (*c).used[(*e).backing.tier as usize] -= (*e).backing.bytes;
            (*e).backing = (*e).target;
            (*e).epoch = (*e).next_epoch;
        }
        (*e).target = Backing::default();
        (*e).next_epoch = 0;
        (*e).phase = READY;
    }
    fence(Ordering::Release);
    (*op).active = 0;
    (*op).result = result;
    result
}

pub mod snapshot;

/// Instance accounting/configuration for the provider's original prefix owner.
/// No token key, lookup, backing or cache lifetime is stored here.
pub struct Reservation {
    pub enabled: bool,
    pub tokens: u32,
    pub max_prompt: u32,
    pub host: u64,
    pub device: u64,
    pub publishes: u64,
}
