// SPDX-License-Identifier: MIT
//! Fill the profile's RAM complement through the original weight reader.
//! The caller supplies ranked keys after excluding the actually filled GPU
//! cache. A blob becomes kept only after all three original parts land.
//! How many stay kept is the placement table's share
//! (`policy::abi::Placement::ram_keep`) through one rule, `budget`: the cursor
//! reads it at its start and at a later table (`Seed::limit`), and a smaller
//! share gives its surplus back to the clock (`return_surplus`).
use super::{resident::SlotReads, AtomicU32, Ordering, RamTier, CLASS, KEPT};
use crate::{image::FileRange, memory::{CoherentRam, MemoryRegion}, model::CachePart, Error, Result};

impl SlotReads for crate::disk::weights::WeightReader {
    unsafe fn landed(&mut self) -> Result<Option<u32>> {
        self.poll()
    }
    fn free(&self) -> bool {
        self.free()
    }
    fn busy(&self) -> bool {
        self.busy()
    }
    unsafe fn read(&mut self, source: FileRange, to: &MemoryRegion<CoherentRam>, offset: u64, tag: u32) -> Result<bool> {
        self.read(source, to, offset, tag)
    }
}

/// A keep share's denominator: `Placement::ram_keep` is in 256ths of the
/// pool's usable slots, as `pcie_num` is of a layer's misses.
pub const WHOLE: u16 = 256;

/// The allowed and currently kept blobs: `share` 256ths of the pool's
/// usable slots (the last chunk can contain an invalid suffix), and at most
/// all of them less the Image's maximum miss set, which a Step's cold reads
/// take from the clock (the rule before the share, `WHOLE` now). The one
/// budget rule counts both in one scan for the cursor's start (`Seed::new`),
/// a later table (`Seed::limit`) and its surplus (`return_surplus`).
pub fn budget(tier: &RamTier, share: u16) -> (usize, usize) {
    let Some((_, _, clock)) = tier.tier() else {
        return (0, 0);
    };
    let (valid, kept) = clock[..tier.slots() as usize].iter().fold((0, 0), |(valid, kept), &state| {
        (valid + usize::from(state & CLASS != 3), kept + usize::from(state & KEPT != 0))
    });
    let budget = (valid * usize::from(share.min(WHOLE)) / usize::from(WHOLE))
        .min(valid.saturating_sub(tier.sizing.get().minimum_slots as usize));
    (budget, kept)
}

/// Give a smaller share's surplus back to the clock: kept blobs past
/// `budget(share)` lose the kept bit and become released slots (class 1),
/// holding their blob until the clock takes the slot for another key. The
/// coldest go first by `rank` (a key's rank, lower is hotter; the
/// profile's for Flash). A slot a request pins (class 2) keeps its bit, so
/// fewer return when only pinned ones are left. Returns how many returned.
/// Owner core between Steps: no assignment or reader runs alongside. Pass
/// the same `budget` snapshot used to limit the cursor before pool changes.
pub fn return_surplus(tier: &RamTier, (budget, kept): (usize, usize), rank: impl Fn(usize) -> u32) -> u32 {
    let surplus = kept.saturating_sub(budget);
    let Some((_, keys, clock)) = tier.tier() else {
        return 0;
    };
    if surplus == 0 {
        return 0;
    }
    let slots = tier.slots() as usize;
    let released = |state: u8| (state & (KEPT | CLASS)) == (KEPT | 1);
    let rank_of = |slot: usize| rank(keys[slot].saturating_sub(1));
    // The rank to return from: the lowest `from` with at most `surplus`
    // released kept blobs colder than it. Those return, then blobs of rank
    // `from` until the surplus is met.
    let colder = |clock: &[u8], from: u32| {
        (0..slots)
            .filter(|&slot| released(clock[slot]) && rank_of(slot) > from)
            .count()
    };
    let mut low = 0u32;
    let mut high = (0..slots)
        .filter(|&slot| released(clock[slot]))
        .map(|slot| rank_of(slot))
        .max()
        .unwrap_or(0);
    while low < high {
        let middle = low + (high - low) / 2;
        if colder(&*clock, middle) <= surplus {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    let mut returned = 0;
    for ties in [false, true] {
        for slot in 0..slots {
            if returned == surplus {
                break;
            }
            if !released(clock[slot]) {
                continue;
            }
            let rank = rank_of(slot);
            if (ties && rank == low) || (!ties && rank > low) {
                clock[slot] = 1;
                tier.publish_source(keys[slot], false);
                returned += 1;
            }
        }
    }
    returned as u32
}

#[derive(Clone, Copy)]
struct Pending {
    slot: u32,
    parts: [CachePart; 3],
    posted: u8,
    landed: u8,
}

/// One activation's ranked complement, borrowing its charged key metadata.
///
/// The reader retains every accepted disk Step and target pin. Keep this
/// cursor, the tier and the keys until success or cancellation
/// has drained. No serving assignment or pool resize runs alongside seeding.
pub struct Seed<'a> {
    keys: &'a [u32],
    next: usize,
    remaining: usize,
    pending: Option<Pending>,
    kept: u32,
    failed: Option<Error>,
    done: bool,
}
impl<'a> Seed<'a> {
    /// A cursor over `keys` that keeps what the table's `share` allows
    /// (`budget`), the blobs kept already counted. There is no additional
    /// reserve or pool.
    pub fn new(tier: &RamTier, keys: &'a [u32], share: u16) -> Result<Self> {
        if !tier.ready() || tier.experts() == 0 || tier.tier().is_none() {
            return Err(Error::State);
        }
        let (budget, kept) = budget(tier, share);
        let remaining = budget.saturating_sub(kept);
        Ok(Self {
            keys,
            next: 0,
            remaining,
            pending: None,
            kept: 0,
            failed: None,
            done: remaining == 0 || keys.is_empty(),
        })
    }
    /// Blobs newly kept by this cursor, not a device-work completion count.
    pub fn kept(&self) -> u32 {
        self.kept
    }
    /// Take the share a later placement table writes (`budget`, the blobs
    /// kept already counted). A smaller one stops the cursor: no further
    /// key starts, the blob being read posts no further part, and once its
    /// accepted parts drain `poll` gives its slot back to the clock unkept.
    /// Blobs kept already stay until `return_surplus`.
    pub fn limit(&mut self, (budget, kept): (usize, usize)) {
        self.remaining = budget.saturating_sub(kept);
        if self.remaining == 0 && self.pending.is_none() {
            self.done = true;
        }
    }
    unsafe fn landed(&mut self, reader: &mut impl SlotReads) -> Result<()> {
        while let Some(tag) = reader.landed()? {
            let pending = self.pending.as_mut().unwrap();
            pending.landed |= 1 << tag;
        }
        Ok(())
    }
    fn finish(&mut self, tier: &RamTier) -> Result<()> {
        let pending = self.pending.unwrap();
        tier.release(&[AtomicU32::new(pending.slot)], &[], false);
        tier.keep(pending.slot);
        self.pending = None;
        self.next += 1;
        self.remaining -= 1;
        self.kept += 1;
        self.done = self.remaining == 0 || self.next == self.keys.len();
        Ok(())
    }
    /// Advance the original reader once; at most one ranked blob finishes.
    /// `parts` is the Image's existing three-part blob recipe.
    ///
    /// # Safety
    /// Exclusive activation owner. The reader is idle at the first call and
    /// is used only by this seed until completion/cancellation drains. Keep
    /// the tier and keys through every accepted read, including
    /// an error; `cancel` releases a partial slot only after actual drainage.
    /// Pass the same tier and reader on every call. `parts`
    /// supplies the Image's validated recipe within one pool slot.
    pub unsafe fn poll(
        &mut self,
        tier: &RamTier,
        reader: &mut impl SlotReads,
        mut parts: impl FnMut(u32, u32) -> Result<[CachePart; 3]>,
    ) -> Result<bool> {
        if let Some(error) = self.failed {
            return Err(error);
        }
        if self.done {
            return Ok(true);
        }
        let result = (|| {
            self.landed(reader)?;
            if self.remaining == 0 {
                // `limit` stopped the cursor while this blob was read: no
                // further part posts, and once the accepted ones drain its
                // slot goes back to the clock, holding the blob only when
                // all three parts landed.
                if reader.busy() {
                    return Ok(false);
                }
                if let Some(pending) = self.pending.take() {
                    tier.release(&[AtomicU32::new(pending.slot)], &[0], pending.landed != 7);
                }
                self.done = true;
                return Ok(true);
            }
            if self.pending.is_none() {
                while let Some(&key) = self.keys.get(self.next) {
                    let layer = key / tier.experts();
                    let expert = key % tier.experts();
                    if tier
                        .slot_of(layer, expert)
                        .is_some_and(|slot| tier.kept(slot))
                    {
                        self.next += 1;
                        continue;
                    }
                    let parts = parts(layer, expert)?;
                    let slots = [AtomicU32::new(0)];
                    let mut need = [0];
                    let needed = tier.assign(layer, [expert].into_iter(), &slots, &mut need)?;
                    self.pending = Some(Pending {
                        slot: slots[0].load(Ordering::Relaxed),
                        parts,
                        posted: 0,
                        landed: 0,
                    });
                    // Cache hits finish here; only a newly assigned target
                    // can remain pending across owner passes.
                    if needed == 0 {
                        self.finish(tier)?;
                        return Ok(self.done);
                    }
                    break;
                }
                if self.pending.is_none() {
                    self.done = true;
                    return Ok(true);
                }
            }
            let pending = self.pending.as_mut().unwrap();
            while pending.posted < 3 && reader.free() {
                let tag = pending.posted;
                let part = pending.parts[usize::from(tag)];
                let (to, offset) = tier.slot_buffer(pending.slot).unwrap();
                if !reader.read(
                    FileRange {
                        offset: part.logical,
                        bytes: part.bytes,
                    },
                    to, offset + part.destination,
                    u32::from(tag),
                )? {
                    break;
                }
                pending.posted += 1;
            }
            if pending.posted == 3 && pending.landed == 7 && !reader.busy() {
                self.finish(tier)?;
            }
            Ok(self.done)
        })();
        if let Err(error) = result {
            self.failed = Some(error);
        }
        result
    }
    /// Stop issuing reads and drain accepted ones before discarding the
    /// partial slot. Already kept blobs remain in the original pool.
    /// # Safety
    /// Same retained owners as `poll`; the source must actually drain (or
    /// recover) before its pending target can be released.
    pub unsafe fn cancel(&mut self, tier: &RamTier, reader: &mut impl SlotReads) -> Result<bool> {
        self.failed = Some(Error::State);
        self.landed(reader)?;
        if reader.busy() {
            return Ok(false);
        }
        if let Some(pending) = self.pending.take() {
            tier.release(&[AtomicU32::new(pending.slot)], &[0], true);
        }
        self.done = true;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::{
        platform::objects,
    };
    use std::{collections::VecDeque, vec::Vec};

    fn pool(slots: u32, minimum: u32, run: impl FnOnce(&RamTier)) {
        let _pool = objects::HostPool::new(
            super::super::POOL_RESERVE as usize + slots as usize * 8192,
        );
        let free = unsafe { objects::free_bytes() };
        let tier = RamTier::new();
        unsafe {
            let grant = crate::model::experts::ExpertRequirements::new(0, &super::super::Sizing {
                blobs: [4096; crate::memory::tier::MAX_LAYERS], layers: 1, experts: 512, minimum_slots: minimum,
            }, slots as u64 * 8192, None).unwrap();
            let mut pins: Vec<_> = grant.backings().iter().map(|b|
                Some(crate::memory::MemoryRegion::allocate(crate::memory::Kind::Expert, b.bytes, b.alignment).unwrap())).collect();
            tier.adopt(&grant, &mut pins).unwrap();
        }
        run(&tier);
        unsafe {
            tier.retire().unwrap();
        }
        assert_eq!(unsafe { objects::free_bytes() }, free);
    }

    struct Reads {
        payload: Vec<u8>,
        pending: VecDeque<(FileRange, *mut u8, u32)>,
        ready: bool,
        accepted: usize,
        fail_at: Option<usize>,
    }
    impl Reads {
        fn new() -> Self {
            Self {
                payload: (0..512 * 64).map(|i| ((i / 64) % 251) as u8).collect(),
                pending: VecDeque::new(),
                ready: false,
                accepted: 0,
                fail_at: None,
            }
        }
    }
    impl SlotReads for Reads {
        unsafe fn landed(&mut self) -> Result<Option<u32>> {
            if !self.ready {
                return Ok(None);
            }
            // Two lanes finish in the opposite order from posting. Payload
            // bytes become visible only with their own completed tag.
            let Some((source, target, tag)) = self.pending.pop_back() else {
                return Ok(None);
            };
            core::ptr::copy_nonoverlapping(
                self.payload.as_ptr().add(source.offset as usize),
                target,
                source.bytes as usize,
            );
            Ok(Some(tag))
        }
        fn free(&self) -> bool {
            self.pending.len() < 2
        }
        fn busy(&self) -> bool {
            !self.pending.is_empty()
        }
        unsafe fn read(&mut self, source: FileRange, to: &MemoryRegion<CoherentRam>, offset: u64, tag: u32) -> Result<bool> {
            if self.fail_at == Some(self.accepted) {
                return Err(Error::Engine);
            }
            if !self.free() {
                return Ok(false);
            }
            self.payload
                .get(source.offset as usize..(source.offset + source.bytes) as usize)
                .ok_or(Error::Invalid)?;
            self.pending.push_back((source, to.pointer().add(offset as usize), tag));
            self.accepted += 1;
            Ok(true)
        }
    }
    fn parts(layer: u32, expert: u32) -> Result<[CachePart; 3]> {
        assert_eq!(layer, 0);
        Ok(core::array::from_fn(|i| CachePart {
            logical: u64::from(expert) * 64 + i as u64 * 16,
            bytes: 16,
            destination: i as u64 * 16,
        }))
    }

    #[test]
    fn ranked_seeding_waits_for_payload_fences_and_leaves_the_whole_miss_set() {
        pool(512, 509, |tier| unsafe {
            let keys = [5, 5, 100, 511, 60];
            let mut seed = Seed::new(tier, &keys, WHOLE).unwrap();
            let mut reader = Reads::new();
            assert_eq!(seed.poll(tier, &mut reader, parts), Ok(false));
            assert_eq!(reader.accepted, 2);
            let first = tier.slot_of(0, 5).unwrap();
            assert_eq!(seed.kept(), 0);
            assert_eq!(seed.poll(tier, &mut reader, parts), Ok(false));
            assert_eq!(reader.accepted, 2, "busy lanes must not be replayed");
            reader.ready = true;
            assert_eq!(seed.poll(tier, &mut reader, parts), Ok(false));
            assert!(!tier.kept(first), "the third part has not landed");
            assert_eq!(reader.accepted, 3);
            assert!(!seed.poll(tier, &mut reader, parts).unwrap());
            assert!(tier.kept(first));
            assert!((0..32).any(|_| seed.poll(tier, &mut reader, parts).unwrap()));
            assert_eq!(seed.kept(), 3);
            assert_eq!(
                reader.accepted, 9,
                "duplicate and beyond-budget keys start no reads"
            );
            for key in [5, 100, 511] {
                let slot = tier.slot_of(0, key).unwrap();
                assert!(tier.kept(slot));
                assert_eq!(
                    core::slice::from_raw_parts(tier.slot_address(slot).unwrap(), 48),
                    &[(key % 251) as u8; 48]
                );
            }
            assert_eq!(tier.slot_of(0, 60), None);

        });
    }

    #[test]
    fn cancellation_and_a_later_read_refusal_retain_the_accepted_target_until_drainage() {
        for fail_at in [None, Some(1)] {
            pool(512, 509, |tier| unsafe {
                let mut seed = Seed::new(tier, &[3, 4], WHOLE).unwrap();
                let mut reader = Reads::new();
                reader.fail_at = fail_at;
                let result = seed.poll(tier, &mut reader, parts);
                assert_eq!(
                    result,
                    if fail_at.is_some() {
                        Err(Error::Engine)
                    } else {
                        Ok(false)
                    }
                );
                let accepted = reader.accepted;
                assert!(accepted > 0);
                assert_eq!(tier.retire(), Err(Error::State));
                assert_eq!(seed.cancel(tier, &mut reader), Ok(false));
                assert_eq!(tier.retire(), Err(Error::State));
                reader.ready = true;
                assert_eq!(seed.cancel(tier, &mut reader), Ok(true));
                assert_eq!(reader.accepted, accepted, "cancel starts no new disk read");
                assert_eq!(tier.slot_of(0, 3), None);
                assert_eq!(seed.kept(), 0);
                assert_eq!(
                    seed.poll(tier, &mut reader, parts),
                    Err(Error::State)
                );
            });
        }
    }

    #[test]
    fn a_later_smaller_share_returns_the_coldest_surplus_and_never_a_pinned_slot() {
        pool(512, 3, |tier| {
            let rank = |key: usize| key as u32;
            let slot = |key: u32| tier.slot_of(0, key).unwrap() as usize;
            let state = |key: u32| tier.tier().unwrap().2[slot(key)];
            let keys: Vec<u32> = (0..512).collect();
            let mut seed = Seed::new(tier, &keys, 128).unwrap();
            let mut reader = Reads::new();
            reader.ready = true;
            assert!((0..4096).any(|_| unsafe {
                seed.poll(tier, &mut reader, parts)
            }.unwrap()));
            assert_eq!(budget(tier, WHOLE), (509, 256));
            // A request pins the coldest kept blob, key 255, as a fill does
            // while the walk reads it.
            let (pinned, mut need) = ([AtomicU32::new(0)], [0]);
            assert_eq!(tier.assign(0, [255].into_iter(), &pinned, &mut need), Ok(0));
            assert_eq!(state(255), KEPT | 2);
            // A later table halves the share: 128 stay kept. The pinned blob
            // stays, so the 128 coldest released ones, 127 to 254, go back.
            assert_eq!(return_surplus(tier, budget(tier, 64), rank), 128);
            assert_eq!(state(255), KEPT | 2);
            for key in 0..=126 {
                assert!(tier.kept(slot(key) as u32));
            }
            for key in 127..=254 {
                assert_eq!(state(key), 1, "released on the clock, its blob in place");
            }
            assert_eq!(budget(tier, 64), (128, 128));
            // A returned blob is an ordinary hit until the clock takes it.
            let (hit, mut none) = ([AtomicU32::new(0)], [0]);
            assert_eq!(tier.assign(0, [200].into_iter(), &hit, &mut none), Ok(0));
            tier.release(&hit, &[], false);
            assert_eq!(state(200), 1);
            // The same share again returns nothing; a share of 0 returns
            // every released kept blob, the pinned one still excepted.
            assert_eq!(return_surplus(tier, budget(tier, 64), rank), 0);
            assert_eq!(return_surplus(tier, budget(tier, 0), rank), 127);
            assert_eq!(state(255), KEPT | 2);
            tier.release(&pinned, &[], false);
            assert_eq!(state(255), KEPT | 1);
            assert_eq!(return_surplus(tier, budget(tier, 0), rank), 1);
            assert_eq!(budget(tier, 0), (0, 0));
        });
    }

    #[test]
    fn a_smaller_share_stops_the_cursor_and_drains_the_blob_in_flight() {
        pool(512, 3, |tier| unsafe {
            let keys: Vec<u32> = (0..512).collect();
            let mut seed = Seed::new(tier, &keys, WHOLE).unwrap();
            let mut reader = Reads::new();
            reader.ready = true;
            while seed.kept() < 2 {
                assert_eq!(seed.poll(tier, &mut reader, parts), Ok(false));
            }
            reader.ready = false;
            assert_eq!(seed.poll(tier, &mut reader, parts), Ok(false));
            assert_eq!(reader.accepted, 8, "two parts of key 2 in flight");
            // The table's share drops to nothing while key 2 is read.
            seed.limit(budget(tier, 0));
            assert_eq!(seed.poll(tier, &mut reader, parts), Ok(false));
            reader.ready = true;
            assert_eq!(seed.poll(tier, &mut reader, parts), Ok(true));
            assert_eq!(reader.accepted, 8, "its third part and key 3 start no read");
            assert_eq!(
                tier.slot_of(0, 2),
                None,
                "a partial blob leaves its slot empty"
            );
            assert_eq!((seed.kept(), budget(tier, WHOLE).1), (2, 2));
            // The blobs kept before stay until the surplus goes back.
            assert_eq!(return_surplus(tier, budget(tier, 0), |key| key as u32), 2);
            assert_eq!(seed.poll(tier, &mut reader, parts), Ok(true));
        });
    }
}
