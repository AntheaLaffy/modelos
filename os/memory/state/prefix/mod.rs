// SPDX-License-Identifier: MIT
//! Exact-token checkpoint metadata. Storage, writer leases and actual CE/NVMe
//! fences belong to the provider; these functions never perform a byte move.
//! Keys describe every state dependency, independently of main consumed position.
use crate::memory::{Error, Result, Tier, TIERS};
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixReceipt {
    /// Main consumed INPUT position, independent of dependency key length.
    pub consumed: u32,
    pub source: Tier,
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
pub(in crate::memory) const READY: u32 = 2;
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
/// A reader of one published radix entry. Its stable entry and state backing
/// stay held until the last use has fenced.
#[must_use]
pub struct PrefixLease {
    pub(in crate::memory) entry: *mut Entry,
    pub(in crate::memory) epoch: u64,
}

impl PrefixLease {
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// # Safety
    /// The cache arena is live. All users of this prefix have fenced or were
    /// never posted. Releasing too early permits eviction of their state.
    pub unsafe fn release_after_fence(&mut self) -> Result<()> {
        let entry = self.entry;
        if entry.is_null()
            || (*entry).cache.is_null()
            || (*entry).epoch != self.epoch
            || (*entry).readers == 0
        {
            return Err(Error::Stale);
        }
        (*entry).readers -= 1;
        self.entry = ptr::null_mut();
        self.epoch = 0;
        Ok(())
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
) -> Result<()> {
    if !storage(c, 1) || !storage(nodes, u64::from(count)) || count == 0 {
        return Err(Error::Invalid);
    }
    let bytes = u64::from(count)
        .checked_mul(size_of::<Node>() as u64)
        .ok_or(Error::Invalid)?;
    if !fits(&*c, RAM, bytes) {
        return Err(Error::NoSpace);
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
/// All accepted users have fenced. A refused preparation may be erased only
/// before the original frame is visible to a device.
pub unsafe fn finish_save(e: *mut Entry, published: bool) -> Result<()> {
    if !storage(e, 1) || (*e).cache.is_null() || (*e).phase != SAVING {
        return Err(Error::Invalid);
    }
    if published {
        (*e).phase = READY;
    } else {
        erase(e);
    }
    Ok(())
}
/// Acquire the existing longest valid radix prefix for this state identity.
/// # Safety
/// The caller owns and serializes this cache. Its nodes, entries, keys and
/// backing storage stay live through every outstanding PrefixLease.
pub unsafe fn acquire_prefix(
    c: *mut Cache,
    tokens: &[u32],
    validity: Identity,
) -> Result<Option<PrefixLease>> {
    if !storage(c, 1) {
        return Err(Error::Invalid);
    }
    if (*c).identity != validity {
        return Err(Error::Stale);
    }
    let length = tokens.len() as u64;
    if length < 2 {
        return Ok(None);
    }
    let mut n = mos_prefix_index_longest(ptr::addr_of!((*c).index), tokens.as_ptr(), length);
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
    if best.is_null() {
        return Ok(None);
    }
    if (*best).readers == u32::MAX || (*c).clock == u64::MAX {
        return Err(Error::Capacity);
    }
    (*best).readers += 1;
    (*c).clock += 1;
    (*best).last_used = (*c).clock;
    Ok(Some(PrefixLease {
        entry: best,
        epoch: (*best).epoch,
    }))
}
/// Hide a completed key from new lookup without discarding existing leases
/// or reusing its radix value. Removal remains illegal until its last reader.
/// # Safety
/// One owner, same stable Entry and backing; no Move or SAVE is in flight.
pub(crate) unsafe fn invalidate_entry(e: *mut Entry) -> Result<()> {
    if !storage(e, 1) || (*e).cache.is_null() {
        return Err(Error::Stale);
    }
    if (*e).phase != READY && (*e).phase != INVALIDATED {
        return Err(Error::Busy);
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
/// Charged radix metadata for the frame currently moving on the disk queue.
pub(in crate::memory) struct MoveOp {
    entry: *mut Entry,
    target: Backing,
}

impl MoveOp {
    /// Hide this frame from new readers and charge its destination.
    /// # Safety
    /// The entry and both backings stay live through the data and flush fence.
    pub(in crate::memory) unsafe fn begin(entry: *mut Entry, target: Backing) -> Result<Self> {
        if !storage(entry, 1)
            || (*entry).cache.is_null()
            || !backing_ok(target, (*entry).payload_bytes)
        {
            return Err(Error::Invalid);
        }
        if (*entry).phase != READY || (*entry).readers != 0 {
            return Err(Error::Busy);
        }
        if target.tier == (*entry).backing.tier || target.handle == (*entry).backing.handle {
            return Err(Error::Invalid);
        }
        let cache = (*entry).cache;
        let tier = target.tier as usize;
        if !fits(&*cache, tier, target.bytes) {
            return Err(Error::NoSpace);
        }
        let epoch = (*cache).epoch.checked_add(1).ok_or(Error::Capacity)?;
        (*cache).epoch = epoch;
        (*cache).used[tier] += target.bytes;
        (*entry).next_epoch = epoch;
        (*entry).target = target;
        (*entry).phase = MOVING;
        Ok(Self { entry, target })
    }

    /// Publish the new backing at its fence or restore the previous ledger
    /// after a refusal or fenced cancellation.
    /// # Safety
    /// Every accepted operation has drained. All affected storage stays live.
    pub(in crate::memory) unsafe fn finish(&self, committed: bool) -> Result<()> {
        let entry = self.entry;
        let cache = (*entry).cache;
        if cache.is_null() || (*entry).phase != MOVING || (*entry).target != self.target {
            return Err(Error::Stale);
        }
        if committed {
            let source = (*entry).backing;
            (*cache).used[source.tier as usize] -= source.bytes;
            (*entry).backing = self.target;
            (*entry).epoch = (*entry).next_epoch;
        } else {
            (*cache).used[self.target.tier as usize] -= self.target.bytes;
        }
        (*entry).target = Backing::default();
        (*entry).next_epoch = 0;
        (*entry).phase = READY;
        fence(Ordering::Release);
        Ok(())
    }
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
