// SPDX-License-Identifier: MIT
//! Exclusive handoff of an initialized compute channel; post/poll never sleeps.
use crate::{
    gpu::{Error, Result},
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
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Pending {
    pub ticket: u64,
    pub release: *mut u32,
    pub value: u32,
}
impl Pending {
    pub const FREE: Self = Self {
        ticket: 0,
        release: core::ptr::null_mut(),
        value: 0,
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
    _resources: core::marker::PhantomData<&'a ()>,
}
impl<'a> Channel<'a> {
    /// # Safety
    /// engine is the channel's actual capability. Bring-up and prior Ops have
    /// completed through GPU completion/release fences. The caller holds an
    /// exclusive owner lease and these mappings for this Channel's lifetime.
    /// Reading a producer/consumer cursor is not proof of this precondition.
    /// Blackwell does not publish GPGet at USERD+0x88. The owner must not submit
    /// elsewhere until this channel's last release completes and it is returned.
    /// The charged pending table is initialized, disjoint from every operand,
    /// and retained until the empty Channel is handed back after its last fence.
    /// It is the second argument alone: the table carries its own address and
    /// length, so `Aliases` does not repeat them.
    pub unsafe fn inherit_engine(
        a: Aliases,
        mut pending: Table<Pending>,
        engine: Engine,
    ) -> Result<Self> {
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
    pub(crate) unsafe fn attach(&mut self, share: *mut Share) {
        self.share = share;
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
    /// own release word and is retired by its own `poll`. The owner keeps
    /// command and release storage exclusive for every outstanding Op.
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
        // Multiple views share FIFO credit and read the last published cursor.
        // A sole view already holds that cursor and its own pending credit.
        if self.views() > 1 {
            if unsafe { (*self.share).outstanding } as usize >= self.depth() {
                return Err(Error::Busy);
            }
            self.put = unsafe { read_volatile(self.aliases.userd.add(0x8c / 4)) };
            if self.put >= self.aliases.entries {
                return Err(Error::Invalid);
            }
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
        self.next += 1;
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
        };
        if !self.share.is_null() {
            unsafe { (*self.share).outstanding += 1 };
        }
        unsafe {
            write_volatile(self.aliases.doorbell.add(0x90 / 4), self.aliases.token);
        }
        Ok(ticket)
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
            Channel::inherit_engine(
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
                crate::gpu::channel::Engine::Compute,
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
        let mut c = 0u32;
        let third = unsafe { channel.post(0x1010, 4, &mut c, 1) }.unwrap();
        assert_ne!(first, second);
        assert_eq!(channel.count(), 3);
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
    fn one_view_retains_its_producer_until_another_view_joins() {
        let mut device = Device::new();
        device.userd[0x8c / 4] = 6;
        let fifo = device.fifo.as_ptr();
        let userd = device.userd.as_mut_ptr();
        let mut share = Share { outstanding: 0, views: 1 };
        let mut first = unsafe { device.channel() };
        unsafe { first.attach(&mut share) };
        let mut releases = [0u32; 8];
        let mut tickets = [0u64; 7];
        for n in 0..7 {
            // The sole producer already owns its cursor: supply a different
            // readback to distinguish using it from reading USERD again.
            unsafe { userd.add(0x8c / 4).write_volatile(u32::MAX) };
            tickets[n] = unsafe {
                first.post(0x1000 + n as u64 * 0x100, 4, &mut releases[n], 1)
            }.unwrap();
            assert_eq!(first.put(), (7 + n as u32) % 8);
        }
        assert_eq!(share.outstanding, 7);
        assert!(unsafe { first.post(0x9000, 4, &mut releases[7], 1) }.is_err());
        releases[0] = 1;
        assert!(first.poll(tickets[0]).unwrap().0);
        assert_eq!(share.outstanding, 6);

        // A second view can join while the first still owns real releases.
        // Both now append from the same published producer, including wrap.
        let mut pending = [Pending::FREE; 7];
        let mut second = unsafe {
            Channel::inherit_engine(first.aliases(),
                Table::from_raw_parts(pending.as_mut_ptr(), pending.len()), Engine::Compute)
        }.unwrap();
        share.views = 2;
        unsafe { second.attach(&mut share) };
        let next = unsafe { second.post(0xa000, 4, &mut releases[0], 2) }.unwrap();
        assert_eq!(second.put(), 6);
        assert_eq!(unsafe { fifo.add(5).read() } & ((1 << 40) - 1), 0xa000);
        assert_eq!(share.outstanding, 7);
        assert!(unsafe { first.post(0xb000, 4, &mut releases[7], 1) }.is_err());
        releases[0] = 2;
        assert!(second.poll(next).unwrap().0);
        let last = unsafe { first.post(0xb000, 4, &mut releases[7], 1) }.unwrap();
        assert_eq!(first.put(), 7);
        assert_eq!(unsafe { fifo.add(6).read() } & ((1 << 40) - 1), 0xb000);
        for n in 1..7 {
            releases[n] = 1;
            assert!(first.poll(tickets[n]).unwrap().0);
        }
        releases[7] = 1;
        assert!(first.poll(last).unwrap().0);
        assert_eq!(share.outstanding, 0);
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
            first.attach(&mut share);
            second.attach(&mut share);
        }
        assert_eq!((first.views(), second.views()), (2, 2));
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
}
