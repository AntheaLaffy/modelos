// SPDX-License-Identifier: MIT
//! Exclusive handoff of an initialized compute channel; post/poll never sleeps.
use crate::{
    gpu::{Error, Result},
    memory::ObjectId,
};
pub use crate::resources::table::Table;
use core::{
    ptr::{read_volatile, write_volatile},
    sync::atomic::{fence, Ordering},
};

/// Exclusive word limit of a GPFIFO entry.
pub const PUSH_WORD_LIMIT: u32 = 1 << 21;

/// Actual inherited engine capability; it is not a scheduling priority.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Engine {
    /// Compute context with its original attached copy object.
    Compute,
    /// Independent copy context, which cannot accept compute Programs.
    Copy,
}
/// CPU aliases of owner-held FIFO, USERD and doorbell objects, inherited from
/// bring-up. These are mappings, not physical addresses or allocator hints.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Aliases {
    pub fifo: *mut u64,
    pub entries: u32,
    pub userd: *mut u32,
    pub userd_bytes: usize,
    pub doorbell: *mut u32,
    pub doorbell_bytes: usize,
    pub token: u32,
}
/// One posted Op that has not yet released. `ticket==0` marks a free slot.
/// `push`/`words` are kept so a later post cannot be admitted over a region
/// the GPU has not fetched yet: a released Op proves the GPU finished, not
/// that it read the words before the CPU rewrote them.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Pending {
    pub ticket: u64,
    pub release: *mut u32,
    pub value: u32,
    pub push: u64,
    pub words: u32,
}
impl Pending {
    pub const FREE: Self = Self {
        ticket: 0,
        release: core::ptr::null_mut(),
        value: 0,
        push: 0,
        words: 0,
    };
}
/// FIFO bookkeeping lives in an exact charged Object supplied by the owner.
/// Its capacity follows the actual hardware ring, with no fixed model bound.
/// One hardware channel's record that every view of it shares: the Ops all
/// views have in flight on its FIFO, and how many views there are. Instances
/// share a compute context through views of one channel (the design's owner
/// device list); each view keeps its own pending table and release words.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Share {
    pub outstanding: u32,
    pub views: u32,
}
#[repr(C)]
pub struct Channel<'a> {
    aliases: Aliases,
    engine: Engine,
    put: u32,
    next: u64,
    pending: Table<Pending>,
    /// The channel's share record, or null for a channel no view shares.
    share: *mut Share,
    binding_objects: Option<(ObjectId, ObjectId)>,
    _resources: core::marker::PhantomData<&'a ()>,
}
impl<'a> Channel<'a> {
    /// # Safety
    /// Bring-up and every previously submitted Op have completed through actual
    /// GPU completion/release fences. The caller holds an exclusive owner lease
    /// and these correctly attributed mappings for this Channel's lifetime.
    /// Reading a producer/consumer cursor is not proof of this precondition.
    /// Blackwell does not publish GPGet at USERD+0x88. The owner must not submit
    /// elsewhere until this channel's last release completes and it is returned.
    /// The charged pending table is initialized, disjoint from every operand,
    /// and retained until the empty Channel is handed back after its last fence.
    /// It is the second argument alone: the table carries its own address and
    /// length, so `Aliases` does not repeat them.
    pub unsafe fn inherit_fenced(a: Aliases, pending: Table<Pending>) -> Result<Self> {
        Self::inherit_engine(a, pending, Engine::Compute)
    }
    /// The typed bootstrap is the other caller; it has decoded the actual role.
    pub(crate) unsafe fn inherit_engine(
        a: Aliases,
        mut pending: Table<Pending>,
        engine: Engine,
    ) -> Result<Self> {
        if a.fifo.is_null()
            || a.userd.is_null()
            || a.doorbell.is_null()
            || a.entries < 2
            || pending.len() != a.entries as usize - 1
            || a.token == 0
            || a.userd_bytes < 0x90
            || a.doorbell_bytes < 0x94
            || a.fifo as usize & 7 != 0
            || a.userd as usize & 3 != 0
            || a.doorbell as usize & 3 != 0
        {
            return Err(Error::Invalid);
        }
        let put = unsafe { read_volatile(a.userd.add(0x8c / 4)) };
        if put >= a.entries {
            return Err(Error::Invalid);
        }
        fence(Ordering::Acquire);
        pending.fill(Pending::FREE);
        Ok(Self {
            aliases: a,
            engine,
            put,
            next: 1,
            pending,
            share: core::ptr::null_mut(),
            binding_objects: None,
            _resources: core::marker::PhantomData,
        })
    }
    /// The hardware aliases a further view of this channel is built on.
    pub(crate) fn aliases(&self) -> Aliases {
        self.aliases
    }
    /// Join the channel's share record: its FIFO credit and producer index
    /// are then the channel's, not this view's.
    ///
    /// # Safety
    /// `share` lives as long as every view, and only the owner core posts.
    /// When supplied, `binding_objects` names the retained Context and this
    /// view's own pending table. Their owner keeps them live through drainage.
    pub(crate) unsafe fn attach(
        &mut self,
        share: *mut Share,
        binding_objects: Option<(ObjectId, ObjectId)>,
    ) {
        self.share = share;
        self.binding_objects = binding_objects;
    }

    /// The retained Context and this view's pending-table Object identities.
    /// Compatibility constructors without these retained owners report `None`.
    pub fn binding_objects(&self) -> Option<(ObjectId, ObjectId)> {
        self.binding_objects
    }
    /// How many views post to this channel (1 for an unshared one). A view's
    /// Program re-establishes the context state (local memory, windows)
    /// while another view may have changed it since.
    pub fn views(&self) -> u32 {
        if self.share.is_null() {
            1
        } else {
            unsafe { (*self.share).views }
        }
    }
    /// Actual engine capability supplied at the retained bootstrap handoff.
    pub fn engine(&self) -> Engine {
        self.engine
    }
    /// The producer must adopt this index if the channel is handed back after
    /// its last release. Its old pre-handoff cached producer index is stale.
    pub fn put(&self) -> u32 {
        self.put
    }
    /// Any posted Op still owns its release word and FIFO credit.
    #[inline]
    pub fn in_flight(&self) -> bool {
        self.count() != 0
    }
    #[inline]
    pub fn count(&self) -> usize {
        self.pending.iter().filter(|p| p.ticket != 0).count()
    }
    /// Posting `n` Ops before any completes needs `n+1` FIFO entries: the
    /// producer index may not pass an entry the GPU has not consumed. Credit
    /// is returned by the whole-FIFO release proof, which is each Op's own
    /// release word, so `entries-1` is the depth both this and the device allow.
    #[inline]
    pub fn depth(&self) -> usize {
        self.pending.len()
    }
    #[inline]
    fn slot(&self, ticket: u64) -> Option<usize> {
        self.pending.iter().position(|p| p.ticket == ticket)
    }
    /// # Safety
    /// Program, QMD, constant, pushbuffer and output objects are mapped and
    /// initialized. The pushbuffer's final GPU release writes `value` to the
    /// GPU alias of `release`, which is CPU-readable coherent/uncached memory.
    /// Retain every object/mapping until poll succeeds or device-reset recovery.
    /// A timeout alone does not release these leases. Several Ops may be in
    /// flight, in FIFO order, so a caller can overlap chains; each keeps its
    /// own release word and is retired by its own `poll`.
    pub unsafe fn post(
        &mut self,
        push: u64,
        words: u32,
        release: *mut u32,
        value: u32,
    ) -> Result<u64> {
        let slot = match self.pending.iter().position(|p| p.ticket == 0) {
            Some(slot) if slot < self.depth() => slot,
            _ => return Err(Error::Busy),
        };
        // A shared channel's credit is every view's: the Ops in flight on its
        // FIFO stay below its depth. Its producer index is the last one any
        // view published, which USERD holds.
        if !self.share.is_null() {
            if unsafe { (*self.share).outstanding } as usize >= self.depth() {
                return Err(Error::Busy);
            }
            self.put = unsafe { read_volatile(self.aliases.userd.add(0x8c / 4)) };
            if self.put >= self.aliases.entries {
                return Err(Error::Invalid);
            }
        }
        if push & 3 != 0
            || push >= 1 << 40
            || words == 0
            || words >= PUSH_WORD_LIMIT
            || release.is_null()
            || release as usize & 3 != 0
        {
            return Err(Error::Invalid);
        }
        // A release word claimed by an Op that has not retired would make a
        // second wait ambiguous: refuse it rather than pick an owner.
        if self
            .pending
            .iter()
            .any(|p| p.ticket != 0 && p.release == release)
        {
            return Err(Error::Busy);
        }
        // The GPU fetches a pushbuffer when the Op reaches the front of the
        // FIFO, not when it is posted, and a release only proves that Op
        // finished. Rewriting words of a region an outstanding Op has not yet
        // fetched would run the next Op on a mix of both. Overlap is for
        // distinct regions; a shared region keeps the old one-at-a-time order.
        let end = push.saturating_add(words as u64 * 4);
        if self
            .pending
            .iter()
            .any(|p| p.ticket != 0 && push < p.push + p.words as u64 * 4 && p.push < end)
        {
            return Err(Error::Busy);
        }
        let put = if self.put + 1 == self.aliases.entries {
            0
        } else {
            self.put + 1
        };
        // Inheritance proves all earlier entries consumed; thereafter each
        // in-flight Op's real GPU release is its proof of consumption, and
        // `depth()` keeps the producer from passing an unconsumed entry.
        let ticket = self.next;
        self.next = self.next.checked_add(1).ok_or(Error::Bounds)?;
        // A reused release word must not already look complete.
        unsafe {
            write_volatile(release, !value);
        }
        let entry = push | ((words as u64) << 42) | (1 << 41);
        unsafe {
            write_volatile(self.aliases.fifo.add(self.put as usize), entry);
        }
        // SeqCst is an x86 hardware fence, also ordering prior WC Program/QMD
        // stores before GPPut, then GPPut before the doorbell write.
        fence(Ordering::SeqCst);
        unsafe {
            write_volatile(self.aliases.userd.add(0x8c / 4), put);
        }
        fence(Ordering::SeqCst);
        self.put = put;
        self.pending[slot] = Pending {
            ticket,
            release,
            value,
            push,
            words,
        };
        if !self.share.is_null() {
            unsafe { (*self.share).outstanding += 1 };
        }
        unsafe {
            write_volatile(self.aliases.doorbell.add(0x90 / 4), self.aliases.token);
        }
        Ok(ticket)
    }
    /// The word the GPU writes when this channel's `ticket` release completes,
    /// and the value it writes. An owner waiting for completion can then wait
    /// ON THE ADDRESS (UMWAIT) instead of polling this Channel, which is the
    /// mechanism `story.md` 3.4 lists in place of busy waits. The earliest
    /// outstanding Op is the one a caller should wait on. Null when nothing is
    /// pending, because there is nothing to wait on yet.
    pub fn release_word(&self) -> (*mut u32, u32) {
        match self
            .pending
            .iter()
            .filter(|p| p.ticket != 0)
            .min_by_key(|p| p.ticket)
        {
            Some(p) => (p.release, p.value),
            None => (core::ptr::null_mut(), 0),
        }
    }
    /// Return the release decision and the exact value read from the retained word.
    pub fn poll(&mut self, ticket: u64) -> Result<(bool, u32)> {
        let at = self.slot(ticket).ok_or(Error::Invalid)?;
        let pending = self.pending[at];
        let observed = unsafe { read_volatile(pending.release) };
        if observed != pending.value {
            return Ok((false, observed));
        }
        // A GPU release with SYS membar, rather than GPGet, makes results
        // visible. Acquire orders subsequent CPU reads of the completed output.
        fence(Ordering::Acquire);
        self.pending[at] = Pending::FREE;
        if !self.share.is_null() {
            unsafe { (*self.share).outstanding = (*self.share).outstanding.saturating_sub(1) };
        }
        Ok((true, observed))
    }
}
#[cfg(test)]
mod overlap_tests {
    extern crate std;
    use super::*;
    /// Minimal owner memory: a FIFO, a USERD and a doorbell the encoder writes.
    struct Device {
        fifo: [u64; 8],
        userd: [u32; 0x90 / 4],
        doorbell: [u32; 0x94 / 4],
        pending: [Pending; 7],
    }
    impl Device {
        fn new() -> Self {
            Self {
                fifo: [0; 8],
                userd: [0; 0x90 / 4],
                doorbell: [0; 0x94 / 4],
                pending: [Pending::FREE; 7],
            }
        }
        unsafe fn channel(&mut self) -> Channel<'_> {
            Channel::inherit_fenced(
                Aliases {
                    fifo: self.fifo.as_mut_ptr(),
                    entries: 8,
                    userd: self.userd.as_mut_ptr(),
                    userd_bytes: 0x90,
                    doorbell: self.doorbell.as_mut_ptr(),
                    doorbell_bytes: 0x94,
                    token: 7,
                },
                Table::from_raw_parts(self.pending.as_mut_ptr(), self.pending.len()),
            )
            .unwrap()
        }
    }
    #[test]
    fn several_ops_overlap_and_each_retires_on_its_own_release() {
        let mut device = Device::new();
        let mut channel = unsafe { device.channel() };
        assert_eq!(channel.depth(), 7); // actual entries minus one
        let mut a = 0u32;
        let mut b = 0u32;
        let first = unsafe { channel.post(0x1000, 4, &mut a, 1) }.unwrap();
        // A second post to a DISJOINT region is accepted while the first is
        // outstanding: this is what lets two layers' chains overlap.
        let second = unsafe { channel.post(0x2000, 4, &mut b, 1) }.unwrap();
        // The same region must wait: the GPU may not have fetched the first
        // Op's words yet, so a second encode there would mix both.
        let mut c = 0u32;
        assert!(unsafe { channel.post(0x1000, 4, &mut c, 1) }.is_err());
        assert!(unsafe { channel.post(0x1004, 4, &mut c, 1) }.is_err());
        // Immediately after the first region ends is free.
        let third = unsafe { channel.post(0x1010, 4, &mut c, 1) }.unwrap();
        assert_ne!(first, second);
        assert_eq!(channel.count(), 3);
        // The same release word twice would make the wait ambiguous.
        assert!(unsafe { channel.post(0x3000, 4, &mut a, 1) }.is_err());
        // Retiring the later Op first leaves the earlier one outstanding.
        b = 1;
        assert!(channel.poll(second).unwrap().0);
        assert_eq!(channel.count(), 2);
        assert_eq!(channel.poll(first).unwrap(), (false, !1u32));
        a = 1;
        assert_eq!(channel.poll(first).unwrap(), (true, 1));
        assert!(channel.in_flight()); // the last Op is still outstanding
        c = 1;
        assert!(channel.poll(third).unwrap().0);
        assert!(!channel.in_flight());
        // A retired ticket is not reusable as an identity.
        assert!(channel.poll(first).is_err());
    }
    #[test]
    fn views_of_one_channel_take_turns_on_its_fifo_and_share_its_credit() {
        let mut device = Device::new();
        let fifo = device.fifo.as_ptr();
        let userd = device.userd.as_ptr();
        let mut share = Share {
            outstanding: 0,
            views: 2,
        };
        let mut other = [Pending::FREE; 7];
        let mut first = unsafe { device.channel() };
        let mut second = unsafe {
            Channel::inherit_engine(
                first.aliases(),
                Table::from_raw_parts(other.as_mut_ptr(), 7),
                Engine::Compute,
            )
        }
        .unwrap();
        unsafe {
            first.attach(&mut share, None);
            second.attach(&mut share, None);
        }
        assert_eq!((first.views(), second.views()), (2, 2));
        assert_eq!(first.binding_objects(), None);
        assert_eq!(second.binding_objects(), None);
        let (mut a, mut b) = (0u32, 0u32);
        let ta = unsafe { first.post(0x1000, 4, &mut a, 1) }.unwrap();
        // The second view appends after the first view's entry, from the
        // producer index USERD holds, rather than over it.
        let tb = unsafe { second.post(0x2000, 4, &mut b, 1) }.unwrap();
        let entry = |i: usize| unsafe { fifo.add(i).read() } & ((1 << 40) - 1);
        assert_eq!((entry(0), entry(1)), (0x1000, 0x2000));
        assert_eq!(unsafe { userd.add(0x8c / 4).read() }, 2);
        assert_eq!(share.outstanding, 2);
        // Each view retires its own Op; the channel's credit comes back.
        b = 1;
        assert!(second.poll(tb).unwrap().0);
        a = 1;
        assert!(first.poll(ta).unwrap().0);
        assert_eq!(share.outstanding, 0);
        // The views together never pass the FIFO's depth.
        let mut words = [0u32; 8];
        for n in 0..7 {
            let view = if n % 2 == 0 { &mut first } else { &mut second };
            unsafe { view.post(0x4000 + n as u64 * 0x100, 4, &mut words[n], 1) }.unwrap();
        }
        assert!(unsafe { first.post(0x9000, 4, &mut words[7], 1) }.is_err());
        assert!(unsafe { second.post(0x9100, 4, &mut words[7], 1) }.is_err());
    }
    #[test]
    fn posting_stops_one_short_of_the_fifo_entries() {
        let mut device = Device::new();
        let mut channel = unsafe { device.channel() };
        let mut words = [0u32; 7];
        let mut tickets = [0u64; 7];
        for n in 0..7 {
            let push = 0x1000 + n as u64 * 0x100;
            tickets[n] = unsafe { channel.post(push, 4, &mut words[n], 1) }.unwrap();
        }
        // The next post has no FIFO credit left even in a fresh region.
        assert!(unsafe { channel.post(0x9000, 4, &mut words[0], 1) }.is_err());
        // Retiring an older Op returns its credit for the next post.
        words[0] = 1;
        assert!(channel.poll(tickets[0]).unwrap().0);
        assert!(unsafe { channel.post(0x9100, 4, &mut words[0], 1) }.is_ok());
    }
    #[test]
    fn the_earliest_outstanding_op_is_the_one_to_wait_on() {
        let mut device = Device::new();
        let mut channel = unsafe { device.channel() };
        let mut a = 0u32;
        let mut b = 0u32;
        unsafe { channel.post(0x1000, 4, &mut a, 5) }.unwrap();
        unsafe { channel.post(0x2000, 4, &mut b, 9) }.unwrap();
        let (word, value) = channel.release_word();
        assert_eq!((word, value), (&mut a as *mut u32, 5));
    }
    #[test]
    fn recycled_slot_does_not_hide_an_older_outstanding_release() {
        let mut device = Device::new();
        let mut c = unsafe { device.channel() };
        let (mut a, mut b, mut d) = (0, 0, 0);
        let first = unsafe { c.post(0x1000, 4, &mut a, 1) }.unwrap();
        unsafe { c.post(0x2000, 4, &mut b, 2) }.unwrap();
        a = 1;
        std::hint::black_box(&mut a);
        assert!(c.poll(first).unwrap().0);
        unsafe { c.post(0x3000, 4, &mut d, 3) }.unwrap();
        assert_eq!(c.release_word(), (&mut b as *mut u32, 2));
    }
}
