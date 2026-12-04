// SPDX-License-Identifier: MIT
use super::*;
use alloc::{boxed::Box, vec, vec::Vec};
use core::mem::MaybeUninit;

const BIG: [u64; TIERS] = [1 << 20, 1 << 20, 1 << 20];

struct Fixture {
    cache: Box<MaybeUninit<Cache>>,
    nodes: Vec<Node>,
}

impl Fixture {
    fn new(nodes: usize, capacity: [u64; TIERS]) -> Self {
        let mut f = Self {
            cache: Box::new(MaybeUninit::uninit()),
            nodes: vec![Node::empty(); nodes],
        };
        unsafe { initialize(f.cache.as_mut_ptr(), &mut f.nodes, 7, capacity) }.unwrap();
        f
    }
    fn cache(&mut self) -> *mut Cache {
        self.cache.as_mut_ptr()
    }
    fn used(&self) -> [u64; TIERS] {
        unsafe { (*self.cache.as_ptr()).used }
    }
}

fn entry() -> Box<Entry> {
    Box::new(unsafe { core::mem::zeroed() })
}

fn ram(bytes: u64) -> Backing {
    Backing {
        bytes,
        tier: Tier::Ram as u32,
    }
}

fn save(f: &mut Fixture, e: &mut Entry, key: &[u32], consumed: u64, b: Backing) -> Result<()> {
    unsafe { begin_save(f.cache(), e, key, consumed, b) }
}

fn publish(f: &mut Fixture, e: &mut Entry, key: &[u32], consumed: u64) {
    save(f, e, key, consumed, ram(0)).unwrap();
    unsafe { finish_save(e, true) };
}

fn hit(f: &mut Fixture, prompt: &[u32]) -> Option<*mut Entry> {
    let lease = unsafe { acquire_prefix(f.cache(), prompt) }.unwrap()?;
    let found = lease.entry;
    unsafe { lease.release_after_fence() };
    Some(found)
}

#[test]
fn initialize_charges_the_cache_and_arena_against_ram() {
    let f = Fixture::new(4, BIG);
    let charged = (size_of::<Cache>() + 4 * size_of::<Node>()) as u64;
    assert_eq!(f.used(), [charged, 0, 0]);
    let mut cache = Box::new(MaybeUninit::<Cache>::uninit());
    let mut nodes = vec![Node::empty(); 4];
    let small = [charged - 1, 0, 0];
    let r = unsafe { initialize(cache.as_mut_ptr(), &mut nodes, 7, small) };
    assert_eq!(r, Err(Error::NoSpace));
}

#[test]
fn a_saving_entry_is_hidden_until_published_and_erased_when_refused() {
    let mut f = Fixture::new(4, BIG);
    let base = f.used();
    let key = [1, 2, 3];
    let mut e = entry();
    save(&mut f, &mut e, &key, 2, ram(100)).unwrap();
    let metadata = (3 * 4 + size_of::<Entry>()) as u64;
    assert_eq!(f.used()[RAM], base[RAM] + metadata + 100);
    assert_eq!(e.phase, SAVING);
    assert!(unsafe { contains(&*f.cache(), &key) });
    assert!(hit(&mut f, &[1, 2, 3, 4]).is_none());
    unsafe { finish_save(&mut *e, false) };
    assert_eq!(f.used(), base);
    assert!(!unsafe { contains(&*f.cache(), &key) });
    assert_eq!(e.phase, EMPTY);
    // The key and the entry can be saved again after the refusal.
    publish(&mut f, &mut e, &key, 2);
    assert!(hit(&mut f, &[1, 2, 3, 4]).is_some());
    unsafe { invalidate_entry(&mut *e) };
    save(&mut f, &mut e, &key, 2, ram(100)).unwrap();
    unsafe { invalidate_entry(&mut *e); finish_save(&mut *e, true) };
    assert_eq!(e.phase, EMPTY);
}

#[test]
fn begin_save_rejects_a_used_entry_a_duplicate_key_and_a_full_tier() {
    let mut f = Fixture::new(8, BIG);
    let mut a = entry();
    publish(&mut f, &mut a, &[1, 2, 3], 2);
    assert_eq!(save(&mut f, &mut a, &[4, 5, 6], 2, ram(0)), Err(Error::Busy));
    let mut b = entry();
    assert_eq!(save(&mut f, &mut b, &[1, 2, 3], 2, ram(0)), Err(Error::Busy));
    assert_eq!(b.phase, EMPTY);
    let free = BIG[RAM] - f.used()[RAM];
    let metadata = (3 * 4 + size_of::<Entry>()) as u64;
    assert_eq!(
        save(&mut f, &mut b, &[7, 8, 9], 2, ram(free - metadata + 1)),
        Err(Error::NoSpace)
    );
    let disk = Backing {
        bytes: BIG[Tier::Disk as usize] + 1,
        tier: Tier::Disk as u32,
    };
    assert_eq!(save(&mut f, &mut b, &[7, 8, 9], 2, disk), Err(Error::NoSpace));
    assert_eq!(f.used()[Tier::Disk as usize], 0);
    assert!(!unsafe { contains(&*f.cache(), &[7, 8, 9]) });
}

#[test]
fn lookup_returns_the_longest_published_prefix_that_leaves_a_token_to_compute() {
    let mut f = Fixture::new(16, BIG);
    let (short, long) = ([1, 2, 3], [1, 2, 3, 4, 5]);
    let (mut a, mut b) = (entry(), entry());
    publish(&mut f, &mut a, &short, 3);
    publish(&mut f, &mut b, &long, 5);
    assert_eq!(hit(&mut f, &[1, 2, 3, 4, 5, 6]), Some(&mut *b as *mut Entry));
    // A prompt equal to the longer key must leave one token, so the shorter wins.
    assert_eq!(hit(&mut f, &long), Some(&mut *a as *mut Entry));
    assert_eq!(hit(&mut f, &short), None);
    assert_eq!(hit(&mut f, &[1]), None);
    assert_eq!(hit(&mut f, &[]), None);
    assert_eq!(hit(&mut f, &[9, 9, 9]), None);
    // Diverging after the shorter key still finds the shorter one.
    assert_eq!(hit(&mut f, &[1, 2, 3, 9, 9]), Some(&mut *a as *mut Entry));
}

#[test]
fn consumed_position_not_key_length_decides_the_hit() {
    let mut f = Fixture::new(8, BIG);
    let (mut a, mut b) = (entry(), entry());
    // Key [1,2,3,4] depends on more state than the two inputs it consumed.
    publish(&mut f, &mut a, &[1, 2], 2);
    publish(&mut f, &mut b, &[1, 2, 3, 4], 2);
    // Equal consumed: the shorter entry found first by the walk is kept.
    let got = hit(&mut f, &[1, 2, 3, 4, 5]).unwrap();
    assert_eq!(unsafe { (*got).consumed }, 2);
    // Consumed at or past the prompt length is not a hit.
    let mut c = entry();
    publish(&mut f, &mut c, &[8, 9, 10], 3);
    assert_eq!(hit(&mut f, &[8, 9, 10, 11]), Some(&mut *c as *mut Entry));
    let mut d = entry();
    publish(&mut f, &mut d, &[6, 7, 8], 5);
    assert_eq!(hit(&mut f, &[6, 7, 8, 9]), None);
}

#[test]
fn sibling_keys_split_and_rejoin_the_radix() {
    let mut f = Fixture::new(8, BIG);
    let (ka, kb, kc) = ([1, 2, 3, 4], [1, 2, 5, 6], [1, 2]);
    let (mut a, mut b, mut c) = (entry(), entry(), entry());
    publish(&mut f, &mut a, &ka, 3);
    publish(&mut f, &mut b, &kb, 3);
    assert_eq!(hit(&mut f, &[1, 2, 3, 4, 0]), Some(&mut *a as *mut Entry));
    assert_eq!(hit(&mut f, &[1, 2, 5, 6, 0]), Some(&mut *b as *mut Entry));
    assert_eq!(hit(&mut f, &[1, 2, 7, 7, 0]), None);
    // A key ending at the branch point takes the interior node.
    publish(&mut f, &mut c, &kc, 1);
    assert_eq!(hit(&mut f, &[1, 2, 7, 7, 0]), Some(&mut *c as *mut Entry));
    for k in [&ka[..], &kb[..], &kc[..]] {
        assert!(unsafe { contains(&*f.cache(), k) });
    }
    assert!(!unsafe { contains(&*f.cache(), &[1, 2, 3]) });
    // Removing every entry returns every node to the free list.
    for e in [&mut a, &mut b, &mut c] {
        unsafe { remove(&mut **e) }.unwrap();
    }
    let base = f.used();
    let mut many: Vec<_> = (0..8).map(|_| entry()).collect();
    let keys: Vec<[u32; 2]> = (0..8).map(|i| [100 + i, 0]).collect();
    for (e, k) in many.iter_mut().zip(&keys) {
        publish(&mut f, e, k, 1);
    }
    assert!(f.used()[RAM] > base[RAM]);
}

#[test]
fn an_exhausted_arena_refuses_and_extend_nodes_adds_capacity() {
    let mut f = Fixture::new(1, BIG);
    let (mut a, mut b) = (entry(), entry());
    publish(&mut f, &mut a, &[1, 2, 3], 2);
    let before = f.used();
    assert_eq!(save(&mut f, &mut b, &[4, 5, 6], 2, ram(0)), Err(Error::NoSpace));
    assert_eq!(f.used(), before);
    assert_eq!(b.phase, EMPTY);
    let mut more = vec![Node::empty(); 3];
    unsafe { extend_nodes(f.cache(), more.as_mut_ptr(), 3) }.unwrap();
    assert_eq!(f.used()[RAM], before[RAM] + 3 * size_of::<Node>() as u64);
    // Splitting [1,2,3] with [1,2,9] needs a branch and a leaf: both fit now.
    publish(&mut f, &mut b, &[1, 2, 9], 2);
    assert!(hit(&mut f, &[1, 2, 3, 0]).is_some());
    assert!(hit(&mut f, &[1, 2, 9, 0]).is_some());
    let free = BIG[RAM] - f.used()[RAM];
    let n = free / size_of::<Node>() as u64 + 1;
    assert_eq!(
        unsafe { extend_nodes(f.cache(), more.as_mut_ptr(), n as u32) },
        Err(Error::NoSpace)
    );
    assert_eq!(unsafe { extend_nodes(f.cache(), more.as_mut_ptr(), u32::MAX) }.is_err(), true);
}

#[test]
fn a_failed_split_returns_the_branch_node_it_took() {
    let mut f = Fixture::new(2, BIG);
    let (mut a, mut b, mut c) = (entry(), entry(), entry());
    publish(&mut f, &mut a, &[1, 2, 3], 2);
    // The split needs a branch and a leaf but only one node is left.
    assert_eq!(save(&mut f, &mut b, &[1, 2, 9], 2, ram(0)), Err(Error::NoSpace));
    // A key that ends at the split point needs only the branch.
    publish(&mut f, &mut c, &[1, 2], 1);
    assert!(hit(&mut f, &[1, 2, 3, 0]).is_some());
}

#[test]
fn leases_count_readers_and_clock_orders_use() {
    let mut f = Fixture::new(4, BIG);
    let mut a = entry();
    publish(&mut f, &mut a, &[1, 2, 3], 2);
    let saved = a.last_used;
    let first = unsafe { acquire_prefix(f.cache(), &[1, 2, 3, 4]) }.unwrap().unwrap();
    let second = unsafe { acquire_prefix(f.cache(), &[1, 2, 3, 4]) }.unwrap().unwrap();
    assert_eq!(a.readers, 2);
    assert_eq!(a.last_used, saved + 2);
    unsafe { first.release_after_fence() };
    assert_eq!(a.readers, 1);
    unsafe { second.release_after_fence() };
    assert_eq!(a.readers, 0);
    a.readers = u32::MAX;
    assert_eq!(
        unsafe { acquire_prefix(f.cache(), &[1, 2, 3, 4]) }.err(),
        Some(Error::Capacity)
    );
    a.readers = 0;
    unsafe { (*f.cache()).clock = u64::MAX };
    assert_eq!(
        unsafe { acquire_prefix(f.cache(), &[1, 2, 3, 4]) }.err(),
        Some(Error::Capacity)
    );
    let mut b = entry();
    assert_eq!(save(&mut f, &mut b, &[5, 6, 7], 2, ram(0)), Err(Error::Capacity));
}

#[test]
fn remove_and_invalidate_wait_for_readers_and_refund_the_ledger() {
    let mut f = Fixture::new(4, BIG);
    let base = f.used();
    let (mut a, mut b) = (entry(), entry());
    save(&mut f, &mut a, &[1, 2, 3], 2, ram(64)).unwrap();
    // Removal cannot touch a frame that is still being saved.
    assert_eq!(unsafe { remove(&mut *a) }, Err(Error::Busy));
    unsafe { finish_save(&mut *a, true) };
    let lease = unsafe { acquire_prefix(f.cache(), &[1, 2, 3, 4]) }.unwrap().unwrap();
    assert_eq!(unsafe { remove(&mut *a) }, Err(Error::Busy));
    unsafe { invalidate_entry(&mut *a) };
    assert_eq!(a.phase, INVALIDATED);
    assert!(hit(&mut f, &[1, 2, 3, 4]).is_none());
    assert_eq!(unsafe { remove(&mut *a) }, Err(Error::Busy));
    unsafe { lease.release_after_fence() };
    unsafe { remove(&mut *a) }.unwrap();
    assert_eq!(f.used(), base);
    assert!(!unsafe { contains(&*f.cache(), &[1, 2, 3]) });
    // Without readers the entry is erased at once.
    publish(&mut f, &mut b, &[1, 2, 3], 2);
    unsafe { invalidate_entry(&mut *b) };
    assert_eq!(f.used(), base);
    assert_eq!(b.phase, EMPTY);
}

#[test]
fn a_move_charges_the_target_then_commits_or_restores_the_ledger() {
    let mut f = Fixture::new(4, BIG);
    let mut e = entry();
    save(&mut f, &mut e, &[1, 2, 3], 2, ram(50)).unwrap();
    let disk = |bytes| Backing {
        bytes,
        tier: Tier::Disk as u32,
    };
    // Only a published entry can move.
    assert!(unsafe { MoveOp::begin(&mut *e, disk(10), None) }.is_err());
    unsafe { finish_save(&mut *e, true) };
    let ram_used = f.used()[RAM];
    let op = unsafe { MoveOp::begin(&mut *e, disk(10), None) }.unwrap();
    assert_eq!(e.phase, MOVING);
    assert_eq!(f.used()[Tier::Disk as usize], 10);
    assert!(hit(&mut f, &[1, 2, 3, 4]).is_none());
    unsafe { op.finish(false) };
    assert_eq!((e.phase, f.used()[Tier::Disk as usize]), (READY, 0));
    assert!(e.backing == ram(50));
    let op = unsafe { MoveOp::begin(&mut *e, disk(10), None) }.unwrap();
    unsafe { op.finish(true) };
    assert!(e.backing == disk(10));
    assert_eq!(f.used()[RAM], ram_used - 50);
    assert_eq!(f.used()[Tier::Disk as usize], 10);
    // The target tier must have room, and an unlisted reader blocks the move.
    let too_big = disk(BIG[Tier::Disk as usize]);
    assert_eq!(unsafe { MoveOp::begin(&mut *e, too_big, None) }.err(), Some(Error::NoSpace));
    let lease = unsafe { acquire_prefix(f.cache(), &[1, 2, 3, 4]) }.unwrap().unwrap();
    assert!(unsafe { MoveOp::begin(&mut *e, ram(5), None) }.is_err());
    // Readback passes its own lease as the sole reader.
    let op = unsafe { MoveOp::begin(&mut *e, ram(5), Some(&lease)) }.unwrap();
    unsafe { invalidate_entry(&mut *e); invalidate_entry(&mut *e) };
    unsafe { op.finish(true) };
    assert!(e.backing == ram(5) && e.readers == 1 && e.phase == INVALIDATED);
    assert!(hit(&mut f, &[1, 2, 3, 4]).is_none());
    unsafe { lease.release_after_fence() };
}
