// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::{image::FileRange, memory::tier::resident::CachePart};
#[test]
fn pending_expert_reads_keep_assignments_until_success_or_failure_drains() {
    struct Reader {
        pending: std::vec::Vec<u32>, posted: std::vec::Vec<FileRange>,
        ready: bool, fail_at: Option<usize>,
    }
    impl SlotReads for Reader {
        unsafe fn landed(&mut self) -> Result<Option<u32>> { Ok(if self.ready { self.pending.pop() } else { None }) }
        fn busy(&self) -> bool { !self.pending.is_empty() }
        unsafe fn read(&mut self, source: FileRange, _: &MemoryRegion<CoherentRam>, _: u64, tag: u32) -> Result<bool> {
            if self.pending.len() == 2 { return Ok(false); }
            if self.fail_at == Some(self.posted.len()) { return Err(Error::Engine); }
            self.posted.push(source); self.pending.push(tag); Ok(true)
        }
    }
    let _memory = crate::platform::objects::HostPool::new(8 << 20);
    let source = Source::new();
    unsafe { let grant = crate::model::experts::ExpertRequirements::new(0, &crate::memory::tier::Sizing {
        blobs: [4096; crate::memory::tier::MAX_LAYERS], layers: 2, experts: 8, minimum_slots: 16,
    }, 0, None).unwrap(); let mut pins = grant.backings().iter().map(|b| Some(MemoryRegion::allocate(crate::memory::Kind::Expert, b.bytes, b.alignment).unwrap())).collect::<std::vec::Vec<_>>();
    source.tier.adopt(&grant, &mut pins).unwrap(); }
    let resolutions = core::cell::Cell::new(0);
    let parts = |layer: u32, expert: u32| { assert_eq!(layer, 1); resolutions.set(resolutions.get() + 1); Ok(core::array::from_fn(|i| CachePart {
        logical: u64::from(expert) * 48 + i as u64 * 16, bytes: 16, destination: i as u64 * 16,
    })) };
    let poll = |reader: &mut Reader| unsafe { source.poll_reads(reader, parts, |_| Ok(()), |_| Ok(false)) };
    let mut reader = Reader { pending: std::vec![], posted: std::vec![], ready: false, fail_at: None };
    let (count, request) = source.begin(1, &[2, 1]).unwrap();
    let slots = [2, 1].map(|expert| source.tier.slot_of(1, expert).unwrap());
    poll(&mut reader).unwrap(); assert_eq!((reader.posted.len(), resolutions.get()), (2, 1));
    assert_ne!(source.filled.load(Ordering::Acquire), request);
    poll(&mut reader).unwrap();
    assert_eq!((reader.posted.len(), source.cursor.get(), count), (2, 2, 2));
    assert_eq!([2, 1].map(|expert| source.tier.slot_of(1, expert).unwrap()), slots);
    assert_eq!([0, 1].map(|k| source.ready[k].load(Ordering::Acquire)), [0, 0]);
    reader.ready = true;
    for _ in 0..2 { poll(&mut reader).unwrap(); }
    assert_eq!([0, 1].map(|k| source.ready[k].load(Ordering::Acquire)), [3, 1]);
    source.ready[0].fetch_or(8 << 2, Ordering::AcqRel);
    assert_ne!(source.filled.load(Ordering::Acquire), request);
    poll(&mut reader).unwrap();
    assert_eq!(source.filled.load(Ordering::Acquire), request);
    let expected: std::vec::Vec<_> = [2, 1].into_iter().flat_map(|expert|
        parts(1, expert).unwrap().map(|part| (part.logical, part.bytes))).collect();
    assert_eq!(reader.posted.iter().map(|r| (r.offset, r.bytes)).collect::<std::vec::Vec<_>>(), expected);
    assert_eq!(source.quiet.load(Ordering::Acquire), request);
    let (_, next) = source.begin(1, &[2, 1]).unwrap();
    poll(&mut reader).unwrap();
    assert_eq!((source.filled.load(Ordering::Acquire), reader.posted.len(), [0, 1].map(|k| source.ready[k].load(Ordering::Acquire))), (next, 6, [3, 3]));
    // A later refusal publishes failure, retaining the accepted target until its disk fence.
    reader.ready = false; reader.fail_at = Some(reader.posted.len() + 3);
    let (_, failed) = source.begin(1, &[3, 4]).unwrap();
    poll(&mut reader).unwrap();
    reader.ready = true;
    assert_eq!(poll(&mut reader), Err(Error::Engine));
    source.ready[0].fetch_or(8 << 2, Ordering::AcqRel);
    assert_eq!(source.filled.load(Ordering::Acquire), failed);
    assert_ne!(source.quiet.load(Ordering::Acquire), failed);
    assert_eq!(unsafe { source.tier.retire() }, Err(Error::State));
    poll(&mut reader).unwrap();
    assert_eq!(source.quiet.load(Ordering::Acquire), failed);
    assert!(source.tier.slot_of(1, 3).is_some(), "all parts landed while the claimed failure drained");
    assert_eq!(source.tier.slot_of(1, 4), None);
    source.start().unwrap();
    // Cancellation before the owner accepts reads releases prepublished claims too.
    let (_, cancelled) = source.begin(1, &[5, 6]).unwrap();
    assert_eq!(unsafe { source.drain_reads(&mut reader) }, Ok(true));
    assert_eq!(source.quiet.load(Ordering::Acquire), cancelled); assert_eq!(source.tier.slot_of(1, 5), None);
    unsafe { source.tier.retire().unwrap(); }
}
