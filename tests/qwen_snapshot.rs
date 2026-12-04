// SPDX-License-Identifier: MIT
//! Original KV leases and canonical Commits with CPU-emulated Step fences.
use modelos_core::{
    memory::{state::{kv::{KvBacking, KvPool}, KvDemand}, Error, Tier},
    resources::Handle,
};
#[path = "support/gpu_program.rs"]
mod support;

#[test]
fn committed_dense_ranges_survive_source_release_and_keep_append_writers_private() {
    let mut owner = support::Owner::new();
    let backing = KvBacking::reserve(&mut owner.memory, Tier::Vram, 16384, 4096, 512, 1).unwrap();
    let mut pool = KvPool::<16>::from_backing(backing).unwrap();
    let demand = |request, tokens| KvDemand { request, tokens };
    let source = pool.reserve(&mut owner.memory, Handle { slot: 0 }, demand(11, 144)).unwrap();
    let target = pool.reserve(&mut owner.memory, Handle { slot: 1 }, demand(12, 144)).unwrap();
    unsafe { source.initialize_after_fence(); target.initialize_after_fence(); }
    support::publish_kv(&source, 0, &[7; 128], 128);
    let prefix = source.prefix(127, &[7; 128]);
    assert_eq!((prefix.version.position, prefix.version.history), (127, [7, 7]));
    assert_eq!(source.version().position, 128);
    let private = target.slot(127);
    unsafe { target.borrow_prefix(prefix.clone()); }
    for p in 0..127 { assert_eq!(target.slot(p), source.slot(p)); }
    assert_eq!(target.slot(127), private);
    assert_ne!(target.slot(127), source.slot(127));
    let shared = target.slot(0);
    pool.release(&mut owner.memory, source);
    let sibling = pool.reserve(&mut owner.memory, Handle { slot: 2 }, demand(13, 144)).unwrap();
    assert_ne!(sibling.slot(0), shared, "radix and Request readers still hold the original range");
    let id = pool.object();
    assert_eq!(owner.memory.free(id), Err(Error::Busy));
    // The same canonical append Commit writes only the fresh private suffix.
    support::publish_kv(&target, 127, &[8, 9], 2);
    assert_eq!((target.version().position, target.version().history), (129, [8, 9]));
    assert_eq!(prefix.version.position, 127);
    assert_eq!(target.slot(0), shared);
    drop(prefix); // Radix eviction cannot release the Request's reader.
    let extended = target.prefix(129, &[7; 129]);
    let short = target.prefix(63, &[7; 129]);
    let next = pool.reserve(&mut owner.memory, Handle { slot: 3 }, demand(14, 80)).unwrap();
    unsafe { next.initialize_after_fence(); next.borrow_prefix(short.clone()); }
    assert_eq!(next.version().position, 63);
    for p in 0..63 { assert_eq!(next.slot(p), target.slot(p)); }
    assert_ne!(next.slot(63), target.slot(63));
    drop(short);
    pool.release(&mut owner.memory, next);
    pool.release(&mut owner.memory, sibling);
    pool.release(&mut owner.memory, target);
    // Only the extended radix entry holds both source and target ranges now.
    let (error, mut pool) = pool.retire(&mut owner.memory).err().unwrap();
    assert_eq!(error, Error::Busy);
    let next = pool.reserve(&mut owner.memory, Handle { slot: 4 }, demand(15, 144)).unwrap();
    unsafe { next.initialize_after_fence(); next.borrow_prefix(extended.clone()); }
    for p in 0..127 { assert_eq!(next.slot(p), shared + p); }
    assert_eq!(next.slot(127), private);
    assert_eq!(next.slot(128), private + 1);
    drop(extended);
    pool.release(&mut owner.memory, next);
    let whole = pool.reserve(&mut owner.memory, Handle { slot: 5 }, demand(16, 512)).unwrap();
    assert_eq!(whole.slot(511), 512, "all borrowed ranges return after the last reader drains");
    pool.release(&mut owner.memory, whole);
    pool.retire(&mut owner.memory).ok().unwrap();
}
