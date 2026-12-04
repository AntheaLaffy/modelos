// SPDX-License-Identifier: MIT
//! Exclusive handoff of an initialized compute channel; post/poll never sleeps.
use crate::{
    gpu::{Error, Result},
};
use crate::resources::Ticket;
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
/// One posted Op that has not yet released, in the Channel's live prefix.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Pending {
    pub ticket: Ticket,
    pub release: *mut u32,
    pub value: u32,
}
impl Pending {
    pub const FREE: Self = Self {
        ticket: Ticket { step: 0, op: 0 },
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
    /// Fastest completed RAM-to-VRAM COPY rate, bytes/s; zero until measured.
    pub(super) link: u64,
    aliases: Aliases,
    engine: Engine,
    put: u32,
    pending: &'a mut [Pending],
    pending_len: usize,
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
        pending: &'a mut [Pending],
        engine: Engine,
    ) -> Result<Self> {
        let put = unsafe { read_volatile(a.userd.add(0x8c / 4)) };
        if put >= a.entries {
            return Err(Error::Invalid);
        }
        fence(Ordering::Acquire);
        Ok(Self {
            link: 0,
            aliases: a,
            engine,
            put,
            pending,
            pending_len: 0,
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
    pub fn link(&self) -> u64 {
        self.link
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
        self.pending_len
    }
    /// Posting `n` Ops before any completes needs `n+1` FIFO entries: the
    /// producer index may not pass an entry the GPU has not consumed. Credit
    /// is returned by the whole-FIFO release proof, which is each Op's own
    /// release word, so `entries-1` is the depth both this and the device allow.
    #[inline]
    pub fn depth(&self) -> usize {
        self.pending.len()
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
    /// `ticket` is the owner's nonzero Step identity for this Op.
    pub unsafe fn post(
        &mut self,
        ticket: Ticket,
        push: u64,
        words: u32,
        release: *mut u32,
        value: u32,
    ) -> Result<()> {
        if self.pending_len == self.depth() { return Err(Error::Busy); }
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
        self.pending[self.pending_len] = Pending {
            ticket,
            release,
            value,
        };
        self.pending_len += 1;
        if !self.share.is_null() {
            unsafe { (*self.share).outstanding += 1 };
        }
        unsafe {
            write_volatile(self.aliases.doorbell.add(0x90 / 4), self.aliases.token);
        }
        Ok(())
    }
    /// Collect one original Step ticket only after its own SYS release.
    pub fn poll(&mut self) -> Option<Ticket> {
        for at in 0..self.pending_len {
            let pending = self.pending[at];
            if unsafe { read_volatile(pending.release) } != pending.value { continue; }
            // The GPU's SYS release makes outputs visible before collection.
            fence(Ordering::Acquire);
            self.pending_len -= 1;
            self.pending[at] = self.pending[self.pending_len];
            if !self.share.is_null() {
                unsafe { (*self.share).outstanding = (*self.share).outstanding.saturating_sub(1) };
            }
            return Some(pending.ticket);
        }
        None
    }
}
#[cfg(test)]
mod overlap_tests {
    extern crate std;
    use super::*;
    // Each fixture push has a distinct owner-issued ticket.
    unsafe fn post(channel: &mut Channel<'_>, push: u64, words: u32,
                release: *mut u32, value: u32) -> Result<Ticket> {
        let ticket = Ticket { step: 7, op: (push / 16) as u16 };
        channel.post(ticket, push, words, release, value).map(|()| ticket)
    }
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
                core::slice::from_raw_parts_mut(self.pending.as_mut_ptr(), self.pending.len()),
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
        let first = unsafe { post(&mut channel, 0x1000, 4, &mut a, 1) }.unwrap();
        // A second post to a DISJOINT region is accepted while the first is
        // outstanding: this is what lets two layers' chains overlap.
        let second = unsafe { post(&mut channel, 0x2000, 4, &mut b, 1) }.unwrap();
        let mut c = 0u32;
        let third = unsafe { post(&mut channel, 0x1010, 4, &mut c, 1) }.unwrap();
        assert_eq!(first.step, second.step);
        assert_ne!(first.op, second.op);
        assert_eq!(channel.count(), 3);
        // Retiring the later Op first leaves the earlier one outstanding.
        b = 1;
        assert_eq!(channel.poll(), Some(second));
        assert_eq!(channel.count(), 2);
        assert_eq!(channel.poll(), None);
        assert_eq!(a, !1u32);
        a = 1;
        assert_eq!(channel.poll(), Some(first));
        assert!(channel.in_flight()); // the last Op is still outstanding
        c = 1;
        assert_eq!(channel.poll(), Some(third));
        assert!(!channel.in_flight());
        // A collected release never produces a duplicate completion.
        assert_eq!(channel.poll(), None);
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
        let mut tickets = [Ticket { step: 0, op: 0 }; 7];
        for n in 0..7 {
            // The sole producer already owns its cursor: supply a different
            // readback to distinguish using it from reading USERD again.
            unsafe { userd.add(0x8c / 4).write_volatile(u32::MAX) };
            tickets[n] = unsafe {
                post(&mut first, 0x1000 + n as u64 * 0x100, 4, &mut releases[n], 1)
            }.unwrap();
            assert_eq!(first.put(), (7 + n as u32) % 8);
        }
        assert_eq!(share.outstanding, 7);
        assert!(unsafe { post(&mut first, 0x9000, 4, &mut releases[7], 1) }.is_err());
        releases[0] = 1;
        assert_eq!(first.poll(), Some(tickets[0]));
        assert_eq!(share.outstanding, 6);

        // A second view can join while the first still owns real releases.
        // Both now append from the same published producer, including wrap.
        let mut pending = [Pending::FREE; 7];
        let mut second = unsafe {
            Channel::inherit_engine(first.aliases(),
                core::slice::from_raw_parts_mut(pending.as_mut_ptr(), pending.len()), Engine::Compute)
        }.unwrap();
        share.views = 2;
        unsafe { second.attach(&mut share) };
        let next = unsafe { post(&mut second, 0xa000, 4, &mut releases[0], 2) }.unwrap();
        assert_eq!(second.put(), 6);
        assert_eq!(unsafe { fifo.add(5).read() } & ((1 << 40) - 1), 0xa000);
        assert_eq!(share.outstanding, 7);
        assert!(unsafe { post(&mut first, 0xb000, 4, &mut releases[7], 1) }.is_err());
        releases[0] = 2;
        assert_eq!(second.poll(), Some(next));
        let last = unsafe { post(&mut first, 0xb000, 4, &mut releases[7], 1) }.unwrap();
        assert_eq!(first.put(), 7);
        assert_eq!(unsafe { fifo.add(6).read() } & ((1 << 40) - 1), 0xb000);
        for n in 1..7 {
            releases[n] = 1;
            assert_eq!(first.poll(), Some(tickets[n]));
        }
        releases[7] = 1;
        assert_eq!(first.poll(), Some(last));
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
                core::slice::from_raw_parts_mut(other.as_mut_ptr(), 7),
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
        let ta = unsafe { post(&mut first, 0x1000, 4, &mut a, 1) }.unwrap();
        // The second view appends after the first view's entry, from the
        // producer index USERD holds, rather than over it.
        let tb = unsafe { post(&mut second, 0x2000, 4, &mut b, 1) }.unwrap();
        let entry = |i: usize| unsafe { fifo.add(i).read() } & ((1 << 40) - 1);
        assert_eq!((entry(0), entry(1)), (0x1000, 0x2000));
        assert_eq!(unsafe { userd.add(0x8c / 4).read() }, 2);
        assert_eq!(share.outstanding, 2);
        // Each view retires its own Op; the channel's credit comes back.
        b = 1;
        assert_eq!(second.poll(), Some(tb));
        a = 1;
        assert_eq!(first.poll(), Some(ta));
        assert_eq!(share.outstanding, 0);
        // The views together never pass the FIFO's depth.
        let mut words = [0u32; 8];
        for n in 0..7 {
            let view = if n % 2 == 0 { &mut first } else { &mut second };
            unsafe { post(view, 0x4000 + n as u64 * 0x100, 4, &mut words[n], 1) }.unwrap();
        }
        assert!(unsafe { post(&mut first, 0x9000, 4, &mut words[7], 1) }.is_err());
        assert!(unsafe { post(&mut second, 0x9100, 4, &mut words[7], 1) }.is_err());
    }
    #[test]
    fn posting_stops_one_short_of_the_fifo_entries() {
        let mut device = Device::new();
        let mut channel = unsafe { device.channel() };
        let mut words = [0u32; 7];
        let mut tickets = [Ticket { step: 0, op: 0 }; 7];
        for n in 0..7 {
            let push = 0x1000 + n as u64 * 0x100;
            tickets[n] = unsafe { post(&mut channel, push, 4, &mut words[n], 1) }.unwrap();
        }
        // The next post has no FIFO credit left even in a fresh region.
        assert!(unsafe { post(&mut channel, 0x9000, 4, &mut words[0], 1) }.is_err());
        // Retiring an older Op returns its credit for the next post.
        words[0] = 1;
        assert_eq!(channel.poll(), Some(tickets[0]));
        assert!(unsafe { post(&mut channel, 0x9100, 4, &mut words[0], 1) }.is_ok());
    }

    #[test]
    fn a_hardware_sized_channel_reuses_credit_after_out_of_order_releases() {
        const DEPTH: usize = 1023;
        let mut fifo = std::vec![0u64; DEPTH + 1];
        let mut userd = [0u32; 0x90 / 4];
        let mut doorbell = [0u32; 0x94 / 4];
        let mut pending = std::vec![Pending::FREE; DEPTH];
        let mut releases = std::vec![0u32; DEPTH];
        let mut channel = unsafe { Channel::inherit_engine(
            Aliases {
                fifo: fifo.as_mut_ptr(), entries: (DEPTH + 1) as u32,
                userd: userd.as_mut_ptr(), userd_bytes: 0x90,
                doorbell: doorbell.as_mut_ptr(), doorbell_bytes: 0x94, token: 7,
            },
            core::slice::from_raw_parts_mut(pending.as_mut_ptr(), DEPTH), Engine::Compute,
        ) }.unwrap();
        for cycle in 0..3 {
            for at in 0..DEPTH {
                unsafe { channel.post(Ticket { step: cycle + 1, op: at as u16 },
                    0x1000, 4, &mut releases[at], 1) }.unwrap();
            }
            let put = channel.put();
            let mut refused = 99;
            assert_eq!(unsafe { channel.post(Ticket { step: 9, op: 0 },
                0x1000, 4, &mut refused, 1) }, Err(Error::Busy));
            assert_eq!((channel.count(), channel.put(), refused), (DEPTH, put, 99));
            assert_eq!(channel.poll(), None);
            for parity in [1, 0] {
                for at in (parity..DEPTH).step_by(2) { releases[at] = 1; }
                let mut completed: std::vec::Vec<_> = (parity..DEPTH).step_by(2).map(|_| channel.poll().unwrap()).collect();
                completed.sort_unstable_by_key(|ticket| ticket.op);
                assert!(completed.into_iter().eq((parity..DEPTH).step_by(2).map(|at| Ticket { step: cycle + 1, op: at as u16 })));
                assert_eq!(channel.count(), if parity == 1 { DEPTH / 2 + 1 } else { 0 });
                assert_eq!(channel.poll(), None);
            }
            assert!(!channel.in_flight());
        }
    }
}
