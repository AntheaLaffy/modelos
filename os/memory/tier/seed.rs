// SPDX-License-Identifier: MIT
//! Fill the profile's RAM complement through the original weight reader.
//! The caller supplies ranked keys after excluding the actually filled GPU
//! cache. A blob becomes kept only after all three original parts land.
use super::{resident::SlotReads, ChunkAddresses, RamTier, CLASS, KEPT};
use crate::{image::FileRange, model::CachePart, Error, Result};

#[cfg(feature = "kernel")]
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
    unsafe fn read(&mut self, source: FileRange, to: *mut u8, tag: u32) -> Result<bool> {
        self.read(source, to, tag)
    }
}

#[derive(Clone, Copy)]
struct Pending {
    slot: u32,
    parts: [CachePart; 3],
    needed: bool,
    posted: u8,
    landed: u8,
}

/// One activation's ranked complement, borrowing its charged key metadata.
///
/// The reader retains every accepted disk Step and target pin. Keep this
/// cursor, the tier, its addresses and the keys until success or cancellation
/// has drained. No serving assignment or pool resize runs alongside seeding.
pub struct Seed<'a> {
    keys: &'a [u32],
    next: usize,
    remaining: usize,
    pending: Option<Pending>,
    kept: u32,
    failed: Option<Error>,
    cancelled: bool,
    done: bool,
}
impl<'a> Seed<'a> {
    pub fn new(tier: &RamTier, keys: &'a [u32]) -> Result<Self> {
        if !tier.ready() || tier.experts() == 0 {
            return Err(Error::State);
        }
        let (_, _, clock) = tier.tier().ok_or(Error::State)?;
        // The last chunk can contain an invalid suffix. Count actual usable
        // slots, then leave the Image's existing maximum miss set available
        // for ordinary cold reads. There is no additional reserve or pool.
        let clock = &clock[..tier.slots() as usize];
        let valid = clock.iter().filter(|state| **state & CLASS != 3).count();
        let kept = clock.iter().filter(|state| **state & KEPT != 0).count();
        let remaining = valid
            .saturating_sub(tier.minimum_slots.get())
            .saturating_sub(kept);
        Ok(Self {
            keys,
            next: 0,
            remaining,
            pending: None,
            kept: 0,
            failed: None,
            cancelled: false,
            done: remaining == 0 || keys.is_empty(),
        })
    }
    /// Blobs newly kept by this cursor, not a device-work completion count.
    pub fn kept(&self) -> u32 {
        self.kept
    }
    unsafe fn landed(&mut self, reader: &mut impl SlotReads) -> Result<()> {
        while let Some(tag) = reader.landed()? {
            let pending = self.pending.as_mut().ok_or(Error::Stale)?;
            if tag >= u32::from(pending.posted) || pending.landed & (1 << tag) != 0 {
                return Err(Error::Stale);
            }
            pending.landed |= 1 << tag;
        }
        Ok(())
    }
    fn finish(&mut self, tier: &RamTier) -> Result<()> {
        let pending = self.pending.ok_or(Error::State)?;
        let need: &[usize] = if pending.needed { &[0] } else { &[] };
        tier.release(&[pending.slot], need, false);
        tier.keep(pending.slot)?;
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
    /// the tier, keys and addresses through every accepted read, including
    /// an error; `cancel` releases a partial slot only after actual drainage.
    /// Pass the same tier, addresses and reader on every call.
    pub unsafe fn poll(
        &mut self,
        tier: &RamTier,
        addresses: &ChunkAddresses<'_>,
        reader: &mut impl SlotReads,
        mut parts: impl FnMut(u32, u32) -> Result<[CachePart; 3]>,
    ) -> Result<bool> {
        if self.cancelled {
            return Err(Error::State);
        }
        if let Some(error) = self.failed {
            return Err(error);
        }
        if self.done {
            return Ok(true);
        }
        let result = (|| {
            self.landed(reader)?;
            if self.pending.is_none() {
                if reader.busy() {
                    return Err(Error::State);
                }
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
                    if parts.iter().any(|part| {
                        part.bytes == 0
                            || part
                                .destination
                                .checked_add(part.bytes)
                                .is_none_or(|end| end > tier.stride())
                    }) {
                        return Err(Error::Invalid);
                    }
                    let mut slots = [0];
                    let mut need = [0];
                    let needed = tier.assign(layer, &[expert], &mut slots, &mut need)?;
                    self.pending = Some(Pending {
                        slot: slots[0],
                        parts,
                        needed: needed != 0,
                        posted: 0,
                        landed: 0,
                    });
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
            let pending = self.pending.as_mut().ok_or(Error::State)?;
            while pending.posted < 3 && reader.free() {
                let tag = pending.posted;
                let part = pending.parts[usize::from(tag)];
                let to = tier
                    .slot_address(pending.slot, addresses)
                    .ok_or(Error::State)?
                    .add(usize::try_from(part.destination).map_err(|_| Error::Capacity)?);
                if !reader.read(
                    FileRange {
                        offset: part.logical,
                        bytes: part.bytes,
                    },
                    to,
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
        self.cancelled = true;
        self.landed(reader)?;
        if reader.busy() {
            return Ok(false);
        }
        if let Some(pending) = self.pending.take() {
            let need: &[usize] = if pending.needed { &[0] } else { &[] };
            tier.release(&[pending.slot], need, true);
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
        memory::{ObjectMemory, Range},
        platform::objects,
    };
    use core::sync::atomic::AtomicU64;
    use std::{collections::VecDeque, vec, vec::Vec};

    fn pool(slots: u32, minimum: u32, run: impl FnOnce(&RamTier, &ChunkAddresses<'_>)) {
        let _serial = objects::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        // The reserve is real zero-backed virtual RAM; only the small pool
        // and tables are touched. No fake physical destination is admitted.
        let mut backing =
            vec![0u64; (super::super::POOL_RESERVE as usize + slots as usize * 4096) / 8]
                .into_boxed_slice();
        struct Restore(Option<ObjectMemory<{ objects::OBJECTS }, { objects::RANGES }>>);
        impl Drop for Restore {
            fn drop(&mut self) {
                unsafe { objects::with_memory(|m| *m = self.0.take().unwrap()) };
            }
        }
        let _restore = Restore(Some(unsafe {
            objects::with_memory(|m| core::mem::replace(m, ObjectMemory::new(objects::NAMESPACE)))
        }));
        unsafe {
            objects::add_ram(Range {
                address: backing.as_mut_ptr() as u64,
                bytes: (backing.len() * 8) as u64,
            })
            .unwrap();
        }
        let free = unsafe { objects::free_bytes() };
        let cpu = core::array::from_fn(|_| AtomicU64::new(0));
        let gpu = core::array::from_fn(|_| AtomicU64::new(0));
        let addresses = ChunkAddresses {
            cpu: &cpu,
            gpu: &gpu,
        };
        let tier = RamTier::new();
        unsafe {
            tier.adopt(
                super::super::Sizing {
                    stride: 4096,
                    layers: 1,
                    experts: 512,
                    minimum_slots: minimum,
                },
                &addresses,
            )
            .unwrap();
        }
        run(&tier, &addresses);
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
        unsafe fn read(&mut self, source: FileRange, to: *mut u8, tag: u32) -> Result<bool> {
            if self.fail_at == Some(self.accepted) {
                return Err(Error::Engine);
            }
            if !self.free() {
                return Ok(false);
            }
            self.payload
                .get(source.offset as usize..(source.offset + source.bytes) as usize)
                .ok_or(Error::Invalid)?;
            self.pending.push_back((source, to, tag));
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
        pool(512, 509, |tier, addresses| unsafe {
            let keys = [5, 5, 100, 511, 60];
            let mut seed = Seed::new(tier, &keys).unwrap();
            let mut reader = Reads::new();
            assert_eq!(seed.poll(tier, addresses, &mut reader, parts), Ok(false));
            assert_eq!(reader.accepted, 2);
            let first = tier.slot_of(0, 5).unwrap();
            assert_eq!(tier.keep(first), Err(Error::State));
            assert_eq!(seed.kept(), 0);
            assert_eq!(seed.poll(tier, addresses, &mut reader, parts), Ok(false));
            assert_eq!(reader.accepted, 2, "busy lanes must not be replayed");
            reader.ready = true;
            assert_eq!(seed.poll(tier, addresses, &mut reader, parts), Ok(false));
            assert!(!tier.kept(first), "the third part has not landed");
            assert_eq!(reader.accepted, 3);
            assert!(!seed.poll(tier, addresses, &mut reader, parts).unwrap());
            assert!(tier.kept(first));
            assert!((0..32).any(|_| seed.poll(tier, addresses, &mut reader, parts).unwrap()));
            assert_eq!(seed.kept(), 3);
            assert_eq!(
                reader.accepted, 9,
                "duplicate and beyond-budget keys start no reads"
            );
            for key in [5, 100, 511] {
                let slot = tier.slot_of(0, key).unwrap();
                assert!(tier.kept(slot));
                assert_eq!(
                    core::slice::from_raw_parts(tier.slot_address(slot, addresses).unwrap(), 48),
                    &[(key % 251) as u8; 48]
                );
            }
            assert_eq!(tier.slot_of(0, 60), None);
            let cold: Vec<u32> = (0..512)
                .filter(|key| ![5, 100, 511].contains(key))
                .collect();
            let mut slots = vec![0; cold.len()];
            let mut need = vec![0; cold.len()];
            assert_eq!(tier.assign(0, &cold, &mut slots, &mut need), Ok(509));
            for key in [5, 100, 511] {
                assert!(tier.kept(tier.slot_of(0, key).unwrap()));
            }
            tier.release(&slots, &need, false);
            let mut again = Seed::new(tier, &keys).unwrap();
            assert_eq!(again.poll(tier, addresses, &mut reader, parts), Ok(true));
            assert_eq!(again.kept(), 0);
            assert_eq!(reader.accepted, 9);
        });
    }

    #[test]
    fn cancellation_and_a_later_read_refusal_retain_the_accepted_target_until_drainage() {
        for fail_at in [None, Some(1)] {
            pool(512, 509, |tier, addresses| unsafe {
                let mut seed = Seed::new(tier, &[3, 4]).unwrap();
                let mut reader = Reads::new();
                reader.fail_at = fail_at;
                let result = seed.poll(tier, addresses, &mut reader, parts);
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
                    seed.poll(tier, addresses, &mut reader, parts),
                    Err(Error::State)
                );
            });
        }
    }

    #[test]
    fn the_invalid_chunk_tail_is_not_a_seed_budget_and_bad_parts_do_not_pin_a_slot() {
        pool(17, 17, |tier, addresses| unsafe {
            assert_eq!(tier.slots(), super::super::POOL_CHUNK as u32);
            let mut seed = Seed::new(tier, &[3]).unwrap();
            let mut reader = Reads::new();
            assert_eq!(seed.poll(tier, addresses, &mut reader, parts), Ok(true));
            assert_eq!(seed.kept(), 0);
            assert_eq!(reader.accepted, 0);
        });
        pool(512, 509, |tier, addresses| unsafe {
            let mut seed = Seed::new(tier, &[3]).unwrap();
            let mut reader = Reads::new();
            assert_eq!(
                seed.poll(tier, addresses, &mut reader, |l, e| {
                    let mut p = parts(l, e)?;
                    p[2].destination = tier.stride();
                    Ok(p)
                }),
                Err(Error::Invalid)
            );
            assert_eq!(reader.accepted, 0);
            assert_eq!(tier.slot_of(0, 3), None);
            assert_eq!(seed.cancel(tier, &mut reader), Ok(true));
        });
    }
}
