// SPDX-License-Identifier: MIT
//! Read-only model-object extents on one admitted backing device. Logical
//! object addresses may span several physical extents; no filesystem, heap,
//! allocation or second Move implementation lives in this transport adapter.
use super::BlockQueue;
use crate::{
    memory::{Location, Tier},
    step::Posted,
    Error, Result,
};

pub use crate::resources::SourceExtent as Extent;
struct Read {
    source: u64,
    destination: u64,
    tier: Tier,
    remaining: u32,
    flight: u32,
    error: Option<Error>,
}
pub struct ExtentQueue<'a, Q> {
    queue: Q,
    extents: &'a [Extent],
    active: Option<Read>,
    quarantined: bool,
    /// Which check quarantined this queue, for the device above it to
    /// report: a device can only say "the queue refused", and the queue is
    /// where the reason is known.
    site: u8,
}
impl<'a, Q: BlockQueue> ExtentQueue<'a, Q> {
    /// The Image owns the immutable extent table through all reads. Capacity
    /// comes from the actual selected device, not a guessed pack/filesystem
    /// size. Physical overlap is valid for immutable shared source bytes;
    /// logical intervals must be ordered and disjoint. Gaps remain invalid.
    pub fn new(queue: Q, extents: &'a [Extent], capacity: u64) -> Result<Self> {
        Self::try_new(queue, extents, capacity).map_err(|(error, _)| error)
    }
    /// Preserve the original actual transport on failed metadata admission.
    /// No I/O or ownership transfer is accepted before this succeeds.
    pub fn try_new(
        queue: Q,
        extents: &'a [Extent],
        capacity: u64,
    ) -> core::result::Result<Self, (Error, Q)> {
        let admit = (|| {
            if extents.is_empty() || capacity == 0 {
                return Err(Error::Invalid);
            }
            let mut end = 0;
            for extent in extents {
                if extent.bytes == 0 || extent.logical < end {
                    return Err(Error::Invalid);
                }
                end = extent
                    .logical
                    .checked_add(extent.bytes)
                    .ok_or(Error::Invalid)?;
                if extent
                    .physical
                    .checked_add(extent.bytes)
                    .is_none_or(|end| end > capacity)
                {
                    return Err(Error::Invalid);
                }
            }
            Ok(())
        })();
        if let Err(error) = admit {
            return Err((error, queue));
        }
        Ok(Self {
            queue,
            extents,
            active: None,
            quarantined: false,
            site: 0,
        })
    }
    /// One device command's physical source, its length, and how far the
    /// command's start lies before the requested byte.
    ///
    /// The Image's logical offsets are not sector-aligned in 22 of its 4,410
    /// extents, and its physical offsets are, so a sector-aligned logical
    /// address is an unaligned physical one. This layer is where the mapping
    /// is known, so it is where the covering sectors are computed: the device
    /// sees a block-aligned command, and the caller places it `shift` bytes
    /// before the destination it asked for.
    fn slice(&self, source: u64, bytes: u32) -> Result<(u64, u32, u32)> {
        let index = self
            .extents
            .partition_point(|extent| extent.logical <= source);
        let extent = self
            .extents
            .get(index.checked_sub(1).ok_or(Error::Invalid)?)
            .ok_or(Error::Invalid)?;
        let offset = source - extent.logical;
        if offset >= extent.bytes {
            return Err(Error::Invalid);
        }
        // The request ends inside this extent; a command may not cross it.
        let end = (offset + bytes as u64).min(extent.bytes);
        let physical = extent.physical + offset;
        // The sectors covering this request start at the sector boundary at
        // or below the PHYSICAL address, because that is the address the
        // device is handed. Both halves matter: an extent may map a
        // sector-aligned logical offset onto a sector-aligned physical one
        // (this Image's weight pack does) and still be asked for a
        // destination offset 12 bytes into it, which is unaligned on both
        // sides. Deriving the shift from the mapping alone
        // (`(physical - logical) & 511` = 0 there) posted an unaligned
        // source and the transport admitted no bytes — measured:
        // graph-image-r3, `detail` queue site 6, span 0x00f0b213a91f680c.
        let want = (physical & 511) as u32;
        // The covering sectors begin before the request, but never before
        // this extent: the bytes in front of it belong to a neighbour, whose
        // mapping is that extent's business. In range (a sector is 512 B and
        // an extent is much larger) this is the full `want`.
        let room = physical - extent.physical;
        let shift = want.min(u32::try_from(room).unwrap_or(u32::MAX));
        let start = physical - u64::from(shift);
        // The command's end is a sector boundary, and it may pass the
        // extent's own end: two of the shipped pack's 4,410 extents end
        // mid-sector (measured: 60,767,424 B and 235,852 B, i.e. 192 and 332
        // mod 512), and neither is the disk's last byte, so the rest of that
        // sector is on the medium. Truncating to the extent's end instead
        // produced a command whose length was not a whole number of sectors,
        // which the transport refused with no bytes admitted (measured:
        // graph-image-r6, queue site 6, span 0x06eb8213780046c0).
        let stop = (extent.physical + end + 511) & !511;
        Ok((start, (stop.max(physical + 1) - start) as u32, shift))
    }
    fn post_slice(&mut self) -> Result<Posted> {
        let read = self.active.as_ref().ok_or(Error::Invalid)?;
        // Each refusal names its own check, so a quarantined device says
        // which of them refused rather than only "a slice was not taken".
        let (source, bytes, shift) = self.slice(read.source, read.remaining).map_err(|e| {
            if !self.quarantined {
                self.quarantined = true;
                self.site = 5;
            }
            e
        })?;
        // The command starts `shift` bytes before the requested destination,
        // so the requested byte still lands at `read.destination`.
        let destination = read
            .destination
            .checked_sub(u64::from(shift))
            .ok_or(Error::Invalid)?;
        let bytes = bytes.min(self.queue.max_bytes_to(
            source,
            Location {
                tier: read.tier,
                address: destination,
            },
            bytes,
        ));
        if bytes == 0 {
            // The transport took none of the slice: its own admission
            // refused the destination or the source span.
            if !self.quarantined {
                self.quarantined = true;
                self.site = 6;
            }
            return Err(Error::Invalid);
        }
        match self.queue.post_to(
            source,
            Location {
                tier: read.tier,
                address: destination,
            },
            bytes,
        ) {
            Ok(Posted::Accepted) => {
                let read = self.active.as_mut().unwrap();
                // The command was rounded up to a sector at its end too, so
                // only the bytes the caller asked for advance the transfer.
                // A transport that takes fewer bytes than `shift` posted
                // nothing of the request itself, and the next command would
                // start where this one did: that is a device whose slice is
                // smaller than one extent's misalignment, not progress.
                let covered = bytes.saturating_sub(shift);
                if covered == 0 {
                    if !self.quarantined {
                        self.quarantined = true;
                        self.site = 4;
                    }
                    return Err(Error::Quarantined);
                }
                let advance = covered.min(read.remaining);
                read.source += advance as u64;
                read.destination += advance as u64;
                read.remaining -= advance;
                read.flight += 1;
                Ok(Posted::Accepted)
            }
            Ok(Posted::Busy) => Ok(Posted::Busy),
            Err(_) => {
                // A failed post is not a completed read. Keep the descriptor
                // and the caller's Move reservation until reset recovery.
                if !self.quarantined {
                    self.quarantined = true;
                    self.site = 1;
                }
                Err(Error::Quarantined)
            }
        }
    }
}
impl<Q: BlockQueue> BlockQueue for ExtentQueue<'_, Q> {
    fn site(&self) -> u8 {
        self.site
    }
    fn validate(&self, source: u64, bytes: u64) -> Result<()> {
        if self.quarantined {
            return Err(Error::Quarantined);
        }
        if bytes == 0 {
            return Err(Error::Invalid);
        }
        source.checked_add(bytes).ok_or(Error::Invalid)?;
        let (mut at, mut remaining) = (source, bytes);
        while remaining != 0 {
            let (_, count, shift) = self.slice(at, remaining.min(u32::MAX as u64) as u32)?;
            // The command covers the sectors around the request, so only the
            // requested bytes advance: a rounded command would otherwise
            // consume more than the caller asked for.
            let advance = u64::from(count - shift).min(remaining);
            if advance == 0 {
                return Err(Error::Invalid);
            }
            at += advance;
            remaining -= advance;
        }
        Ok(())
    }
    fn validate_memory(&self, location: Location, bytes: u64, device_writes: bool) -> Result<()> {
        if !device_writes {
            return Err(Error::Invalid);
        }
        self.queue.validate_memory(location, bytes, true)
    }
    fn max_bytes_to(&self, _source: u64, destination: Location, bytes: u32) -> u32 {
        if self.quarantined
            || self
                .queue
                .validate_memory(destination, bytes as u64, true)
                .is_err()
        {
            0
        } else {
            bytes
        }
    }
    fn post(&mut self, source: u64, destination: u64, bytes: u32) -> Result<Posted> {
        self.post_to(
            source,
            Location {
                tier: Tier::Ram,
                address: destination,
            },
            bytes,
        )
    }
    fn post_to(&mut self, source: u64, destination: Location, bytes: u32) -> Result<Posted> {
        if self.quarantined {
            return Err(Error::Quarantined);
        }
        if self.active.is_some() {
            return Ok(Posted::Busy);
        }
        if bytes == 0 || destination.address.checked_add(bytes as u64).is_none() {
            return Err(Error::Invalid);
        }
        // Validate the entire logical interval before the first DMA. A gap
        // cannot turn into a partially executed successful object read.
        self.validate(source, bytes as u64)?;
        self.validate_memory(destination, bytes as u64, true)?;
        self.active = Some(Read {
            source,
            destination: destination.address,
            tier: destination.tier,
            remaining: bytes,
            flight: 0,
            error: None,
        });
        match self.post_slice() {
            Ok(Posted::Busy) => {
                self.active = None;
                Ok(Posted::Busy)
            }
            result => result,
        }
    }
    fn poll(&mut self) -> Result<Option<Result<()>>> {
        if self.quarantined {
            return Err(Error::Quarantined);
        }
        let Some(read) = self.active.as_ref() else {
            return Ok(None);
        };
        if read.flight != 0 {
            loop {
                match self.queue.poll() {
                    Ok(None) => break,
                    Ok(Some(result)) => {
                        let read = self.active.as_mut().unwrap();
                        read.flight -= 1;
                        if let Err(error) = result {
                            read.error = Some(error);
                        }
                        if read.flight == 0 {
                            break;
                        }
                    }
                    Err(_) => {
                        if !self.quarantined {
                            self.quarantined = true;
                            self.site = 2;
                        }
                        return Err(Error::Quarantined);
                    }
                }
            }
        }
        // Keep the entire Move reserved on error until every accepted DMA
        // has fenced, including completions that arrive out of order.
        while self
            .active
            .as_ref()
            .is_some_and(|r| r.remaining != 0 && r.error.is_none())
        {
            // A slice that cannot be posted leaves the device's state
            // uncertain, exactly as a failed post in `post` does; it must not
            // surface as a validation error that names no resource.
            match self.post_slice() {
                Ok(Posted::Busy) => break,
                Ok(Posted::Accepted) => {}
                Err(Error::Quarantined) => return Err(Error::Quarantined),
                Err(_) => {
                    // A slice the transport would not take. `post_slice`
                    // already named its own check when it set the flag.
                    if !self.quarantined {
                        self.quarantined = true;
                        self.site = 3;
                    }
                    return Err(Error::Quarantined);
                }
            }
        }
        let read = self.active.as_ref().unwrap();
        if read.flight == 0 && (read.remaining == 0 || read.error.is_some()) {
            let result = read.error.map_or(Ok(()), Err);
            self.active = None;
            return Ok(Some(result));
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::{
        disk::DiskDevice,
        memory::{Kind, ObjectMemory, Range, Tier},
        step::{Device, Op, Ticket},
    };
    struct Queue {
        posts: [(u64, u64, u32); 4],
        count: usize,
        ready: bool,
        busy: bool,
        pending: bool,
        post_error: bool,
        poll_error: bool,
        failed_read: bool,
    }
    impl Queue {
        fn new() -> Self {
            Self {
                posts: [(0, 0, 0); 4],
                count: 0,
                ready: false,
                busy: false,
                pending: false,
                post_error: false,
                poll_error: false,
                failed_read: false,
            }
        }
    }
    impl BlockQueue for Queue {
        fn post(&mut self, source: u64, destination: u64, bytes: u32) -> Result<Posted> {
            if self.pending {
                return Ok(Posted::Busy);
            }
            if self.post_error {
                return Err(Error::Engine);
            }
            if self.busy {
                return Ok(Posted::Busy);
            }
            self.posts[self.count] = (source, destination, bytes);
            self.count += 1;
            self.pending = true;
            Ok(Posted::Accepted)
        }
        fn poll(&mut self) -> Result<Option<Result<()>>> {
            assert!(self.pending);
            if self.poll_error {
                return Err(Error::Engine);
            }
            if !self.ready {
                return Ok(None);
            }
            self.pending = false;
            self.ready = false;
            Ok(Some(if self.failed_read {
                Err(Error::Engine)
            } else {
                Ok(())
            }))
        }
    }
    struct Pipelined {
        posts: std::vec::Vec<(u64, u64, u32)>,
        inflight: usize,
        ready: usize,
        fail: bool,
    }
    impl Pipelined {
        fn new() -> Self {
            Self {
                posts: std::vec::Vec::new(),
                inflight: 0,
                ready: 0,
                fail: false,
            }
        }
    }
    impl BlockQueue for Pipelined {
        // Whole sectors: this layer posts a sector-aligned command, so a
        // transport whose slice is smaller than one sector can never cover
        // the byte after a sector boundary (it would advance by zero).
        fn max_bytes(&self, _: u64, _: u64, _: u32) -> u32 {
            512
        }
        fn post(&mut self, source: u64, destination: u64, bytes: u32) -> Result<Posted> {
            if self.inflight == 3 {
                return Ok(Posted::Busy);
            }
            self.posts.push((source, destination, bytes));
            self.inflight += 1;
            Ok(Posted::Accepted)
        }
        fn poll(&mut self) -> Result<Option<Result<()>>> {
            if self.ready == 0 {
                return Ok(None);
            }
            self.ready -= 1;
            self.inflight -= 1;
            let fail = core::mem::take(&mut self.fail);
            Ok(Some(if fail { Err(Error::Engine) } else { Ok(()) }))
        }
    }
    #[test]
    fn extent_pipeline_fills_queue_and_drains_every_dma_before_failure() {
        let mut q = ExtentQueue::new(Pipelined::new(), &EXTENTS, 16384).unwrap();
        assert_eq!(q.post(BASE, 4096, 1536), Ok(Posted::Accepted));
        assert_eq!(q.poll(), Ok(None));
        // Both extents are sector-aligned at both ends, so each command
        // covers exactly the bytes it was given.
        assert_eq!(
            q.queue.posts,
            [(8192, 4096, 512), (2048, 4608, 512), (2560, 5120, 512)]
        );
        assert_eq!(q.queue.inflight, 3);
        q.queue.fail = true;
        q.queue.ready = 1;
        assert_eq!(q.poll(), Ok(None));
        assert_eq!(q.queue.posts.len(), 3);
        assert!(q.active.is_some());
        q.queue.ready = 2;
        assert_eq!(q.poll(), Ok(Some(Err(Error::Engine))));
        assert!(q.active.is_none());
        assert_eq!(q.queue.inflight, 0);
        let mut q = ExtentQueue::new(Pipelined::new(), &EXTENTS, 16384).unwrap();
        assert_eq!(q.post(BASE, 4096, 1024), Ok(Posted::Accepted));
        assert_eq!(q.poll(), Ok(None));
        assert_eq!(q.queue.posts.len(), 2);
        q.queue.ready = 2;
        assert_eq!(q.poll(), Ok(Some(Ok(()))));
        assert_eq!(q.queue.posts[1], (2048, 4608, 512));
    }
    #[test]
    fn an_unaligned_mapping_reads_its_covering_sectors() {
        // One extent whose physical start is 320 bytes past a sector
        // boundary: every logical address in it maps 320 bytes into a
        // sector, so a request must be posted at the sector before it and the
        // caller's destination moves back by the same amount. This is the
        // shape 22 of the shipped Image's 4,410 extents have.
        const MAP: [Extent; 1] = [Extent {
            logical: BASE,
            physical: 1024 + 320,
            bytes: 4096,
        }];
        // A request in the extent's first sector may not start before the
        // extent, so it posts from the extent's own first byte.
        let mut first = ExtentQueue::new(Queue::new(), &MAP, 16384).unwrap();
        assert_eq!(first.post(BASE, 8192, 128), Ok(Posted::Accepted));
        assert!(
            first.queue.posts[0].0 >= 1024 + 320,
            "a command must not read before its extent: {:?}",
            first.queue.posts[0]
        );
        let mut q = ExtentQueue::new(Queue::new(), &MAP, 16384).unwrap();
        assert_eq!(q.post(BASE + 512, 4096, 512), Ok(Posted::Accepted));
        // The command starts at the sector boundary 320 bytes before the
        // requested byte, its destination follows it down by the same 320,
        // and its length is the requested 512 plus that shift, rounded up to
        // whole sectors (1024).
        assert_eq!(q.queue.posts[0], (1536, 4096 - 320, 1024));
    }
    /// A sector-aligned mapping asked for an unaligned destination offset:
    /// the physical address is unaligned even though the mapping is not, so
    /// the shift comes from the physical address and not from
    /// `(physical - logical) & 511`, which is zero here.
    ///
    /// This is the shipped weight pack's shape (graph-image-r3): extent
    /// logical 0xa9000000 -> physical 47513075712, both sector-aligned, and
    /// a plan asking for offset +2,058,252 (= 12 mod 512). The unaligned
    /// post had no bytes admitted and quarantined the queue.
    #[test]
    fn an_aligned_mapping_with_an_unaligned_offset_posts_the_sector_before_it() {
        const MAP: [Extent; 1] = [Extent {
            logical: BASE,
            physical: 0,
            bytes: 8192,
        }];
        let mut q = ExtentQueue::new(Queue::new(), &MAP, 16384).unwrap();
        assert_eq!(q.post(BASE + 12, 4096, 512), Ok(Posted::Accepted));
        // From the sector boundary at or below the physical address 12.
        assert_eq!(q.queue.posts[0], (0, 4096 - 12, 1024));
    }
    /// The shipped weight pack's own extent table, replayed through
    /// `slice`. Every load the graph plan names is posted from here, so a
    /// table the host can read is the whole of the mapping's input.
    ///
    /// The pack is 100 GiB of raw spans; if it or its catalogue part is not
    /// present this is a no-op, because the fixture's value is that it uses
    /// the real table, not a synthetic one.
    #[test]
    fn the_shipped_weight_table_posts_only_sector_aligned_sources() {
        use std::{fs, vec::Vec};
        // The catalogue part is the build's own output; the table is the
        // `MOSCAT02` record inside it.
        // The caller selects the catalogue from its Image inputs; a moved
        // artifact has no fixed Workspace pathname in this transport test.
        let Some(part) = std::env::var_os("MODELOS_GRAPH_PARTS") else {
            return;
        };
        let Ok(bytes) = fs::read(part) else {
            return;
        };
        let Some(at) = bytes.windows(8).position(|w| w == b"MOSCAT02") else {
            return;
        };
        let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
        let count = u32_at(at + 40) as usize;
        let table = u64_at(at + 48) as usize;
        assert!(count > 0, "the catalogue names no extents");
        let mut extents: Vec<Extent> = Vec::with_capacity(count);
        for index in 0..count {
            let base = at + table + index * 24;
            extents.push(Extent {
                logical: u64_at(base),
                physical: u64_at(base + 8),
                bytes: u64_at(base + 16),
            });
        }
        let capacity = u64_at(at + 24);
        let mut queue = ExtentQueue::new(Queue::new(), &extents, capacity).unwrap();
        // Every extent at its first byte, its 12th, its middle, and its
        // last: two of the shipped extents end mid-sector, so a read that
        // reaches the end is where a command's length stops being whole.
        for extent in &extents {
            for offset in [0, 12, extent.bytes / 2, extent.bytes - 1] {
                let source = extent.logical + offset;
                let (start, bytes, shift) = queue
                    .slice(source, 4096)
                    .unwrap_or_else(|_| panic!("no extent covers {source:#x}"));
                assert_eq!(
                    start % 512,
                    0,
                    "an unaligned post at extent {:#x} offset {offset}: {start}",
                    extent.logical
                );
                assert!(
                    bytes as u64 > u64::from(shift),
                    "no progress at {source:#x}"
                );
                assert!(u64::from(shift) <= start, "posts before its extent");
                assert_eq!(
                    bytes % 512,
                    0,
                    "a command of {bytes} bytes at {source:#x} is not whole sectors"
                );
            }
        }
    }
    /// A transport that will take fewer bytes than the mapping's shift has
    /// posted none of the request. Reposting would start where this command
    /// did, forever; the queue must say so instead.
    struct Tiny;
    impl BlockQueue for Tiny {
        fn post(&mut self, _: u64, _: u64, _: u32) -> Result<Posted> {
            Ok(Posted::Accepted)
        }
        fn max_bytes(&self, _: u64, _: u64, _: u32) -> u32 {
            128
        }
        fn post_to(&mut self, _: u64, _: Location, _: u32) -> Result<Posted> {
            Ok(Posted::Accepted)
        }
        fn poll(&mut self) -> Result<Option<Result<()>>> {
            Ok(Some(Ok(())))
        }
        fn max_in_flight(&self) -> usize {
            1
        }
    }
    #[test]
    fn a_slice_smaller_than_the_shift_is_refused_not_reposted() {
        const MAP: [Extent; 1] = [Extent {
            logical: BASE,
            physical: 1024 + 320,
            bytes: 4096,
        }];
        let mut q = ExtentQueue::new(Tiny, &MAP, 16384).unwrap();
        // 128 bytes is the transport's slice; the shift is 320.
        assert_eq!(q.post(BASE + 512, 4096, 512), Err(Error::Quarantined));
        assert_eq!(q.site(), 4);
    }
    const BASE: u64 = 1 << 48;
    const EXTENTS: [Extent; 2] = [
        Extent {
            logical: BASE,
            physical: 8192,
            bytes: 512,
        },
        Extent {
            logical: BASE + 512,
            physical: 2048,
            bytes: 1024,
        },
    ];
    #[test]
    fn one_object_step_splits_noncontiguous_extents_and_commits_after_all_fences() {
        let mut memory = ObjectMemory::<4, 4>::new(31);
        memory
            .add_range(
                Tier::Disk,
                Range {
                    address: BASE,
                    bytes: 1536,
                },
            )
            .unwrap();
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 4096,
                    bytes: 1536,
                },
            )
            .unwrap();
        let id = memory.allocate(Kind::Expert, Tier::Disk, 1536, 1).unwrap();
        let movement = memory.begin_move(id, Tier::Ram, 1).unwrap();
        let foreign = [Extent {
            logical: 0,
            physical: 0,
            bytes: 1536,
        }];
        let queue = ExtentQueue::new(Queue::new(), &foreign, 16384).unwrap();
        let mut wrong_device = DiskDevice::new(queue, 1536).unwrap();
        assert_eq!(
            wrong_device.post(
                Ticket { step: 1, op: 0 },
                &Op::Move { plan: &movement },
                &[]
            ),
            Err(Error::Invalid)
        );
        assert!(wrong_device.active.is_none());
        assert!(!wrong_device.queue.quarantined);
        assert_eq!(wrong_device.queue.queue.count, 0);
        let queue = ExtentQueue::new(Queue::new(), &EXTENTS, 16384).unwrap();
        let mut device = DiskDevice::new(queue, 1536).unwrap();
        let ticket = Ticket { step: 1, op: 0 };
        assert_eq!(
            device.post(ticket, &Op::Move { plan: &movement }, &[]),
            Ok(Posted::Accepted)
        );
        assert!(device.poll().unwrap().is_none());
        assert_eq!(device.queue.queue.posts[0], (8192, 4096, 512));
        assert!(device.poll().unwrap().is_none());
        device.queue.queue.ready = true;
        device.queue.queue.busy = true;
        assert!(device.poll().unwrap().is_none());
        assert_eq!(device.queue.queue.count, 1);
        assert_eq!(memory.get(id).unwrap().location.tier, Tier::Disk);
        device.queue.queue.busy = false;
        assert!(device.poll().unwrap().is_none());
        assert_eq!(device.queue.queue.posts[1], (2048, 4608, 1024));
        device.queue.queue.ready = true;
        let result = device.poll().unwrap().unwrap();
        assert_eq!(result.ticket, ticket);
        assert_eq!(result.result, Ok(()));
        assert_eq!(memory.free(id), Err(crate::memory::Error::Busy));
        memory.commit_move(movement).unwrap();
        assert_eq!(memory.get(id).unwrap().location.tier, Tier::Ram);
    }
    #[test]
    fn rejected_metadata_returns_original_transport_with_accepted_state_untouched() {
        let mut original = Queue::new();
        original.posts[0] = (8192, 4096, 512);
        original.count = 1;
        original.pending = true;
        original.ready = false;
        let (error, mut original) = match ExtentQueue::try_new(original, &EXTENTS, 8500) {
            Err(failure) => failure,
            Ok(_) => panic!("invalid physical extent admitted"),
        };
        assert_eq!(error, Error::Invalid);
        assert_eq!(original.count, 1);
        assert_eq!(original.posts[0], (8192, 4096, 512));
        assert!(original.pending);
        assert!(!original.ready);
        // Metadata refusal neither polls nor resets an accepted command. The
        // original provider must supply its actual completion before retry.
        assert_eq!(original.poll(), Ok(None));
        original.ready = true;
        assert_eq!(original.poll(), Ok(Some(Ok(()))));
        let queue = ExtentQueue::try_new(original, &EXTENTS, 16384)
            .ok()
            .unwrap();
        assert_eq!(queue.queue.count, 1);
        assert!(!queue.queue.pending);
        assert!(queue.active.is_none());
    }
    #[test]
    fn bounds_and_missing_extent_reject_before_any_dma() {
        let overlap = [
            EXTENTS[0],
            Extent {
                logical: BASE + 256,
                ..EXTENTS[1]
            },
        ];
        assert!(ExtentQueue::new(Queue::new(), &overlap, 16384).is_err());
        assert!(ExtentQueue::new(Queue::new(), &EXTENTS, 8500).is_err());
        let gap = [
            EXTENTS[0],
            Extent {
                logical: BASE + 1024,
                ..EXTENTS[1]
            },
        ];
        let mut queue = ExtentQueue::new(Queue::new(), &gap, 16384).unwrap();
        for (source, bytes) in [
            (BASE - 1, 2),
            (BASE + 400, 200),
            (BASE + 1900, 200),
            (u64::MAX, 2),
        ] {
            assert_eq!(queue.post(source, 4096, bytes), Err(Error::Invalid));
            assert_eq!(queue.queue.count, 0);
        }
        assert_eq!(queue.post(BASE, u64::MAX, 2), Err(Error::Invalid));
        assert_eq!(queue.queue.count, 0);
    }
    #[test]
    fn uncertain_transport_retains_state_but_a_fenced_read_error_is_distinct() {
        let mut queue = ExtentQueue::new(Queue::new(), &EXTENTS, 16384).unwrap();
        assert_eq!(queue.post(BASE, 4096, 512), Ok(Posted::Accepted));
        queue.queue.poll_error = true;
        assert_eq!(queue.poll(), Err(Error::Quarantined));
        assert!(queue.active.is_some());
        assert_eq!(queue.post(BASE, 4096, 512), Err(Error::Quarantined));
        let mut queue = ExtentQueue::new(Queue::new(), &EXTENTS, 16384).unwrap();
        queue.queue.post_error = true;
        assert_eq!(queue.post(BASE, 4096, 512), Err(Error::Quarantined));
        assert!(queue.active.is_some());
        let mut queue = ExtentQueue::new(Queue::new(), &EXTENTS, 16384).unwrap();
        assert_eq!(queue.post(BASE, 4096, 512), Ok(Posted::Accepted));
        queue.queue.ready = true;
        queue.queue.failed_read = true;
        assert_eq!(queue.poll(), Ok(Some(Err(Error::Engine))));
        assert!(queue.active.is_none());
    }
}
