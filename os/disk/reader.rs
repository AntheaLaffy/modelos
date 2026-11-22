// SPDX-License-Identifier: MIT
//! Read-only ports over one admitted source. Whole-source ports retain the
//! original exclusive completion stream; a lane port lends exactly one
//! negotiated physical queue, with its own accepted-command owner. No ring
//! reset or inferred completion ordering is introduced.
use super::BlockQueue;
use crate::{
    memory::{Location, Tier},
    step::Posted,
    Error, Result,
};
use alloc::{rc::Rc, vec::Vec};
use core::cell::RefCell;

#[derive(Clone, Copy)]
struct Lane {
    owner: u64,
    accepted: usize,
}
struct Shared<Q> {
    queue: Q,
    next: u64,
    owner: u64,
    accepted: usize,
    lanes: Vec<Lane>,
    quarantined: bool,
}

/// Retain the original queue and every accepted read through its exact fence.
/// Rc keeps this single-owner, non-Send and non-Sync.
#[must_use = "Retain the source port through its accepted reads and recovery"]
pub struct Reader<Q> {
    shared: Rc<RefCell<Shared<Q>>>,
    id: u64,
    lane: Option<usize>,
}

pub(crate) struct Sources<Q> {
    roots: alloc::vec::Vec<(u16, Reader<Q>)>,
}
impl<Q: BlockQueue> Sources<Q> {
    pub const fn new() -> Self {
        Self {
            roots: alloc::vec::Vec::new(),
        }
    }
    pub fn root(&mut self, key: u16, open: impl FnOnce() -> Result<Q>) -> Result<&Reader<Q>> {
        let index = match self.roots.iter().position(|(id, _)| *id == key) {
            Some(index) => index,
            None => {
                self.roots.try_reserve(1).map_err(|_| Error::Capacity)?;
                self.roots.push((key, Reader::new(open()?)));
                self.roots.len() - 1
            }
        };
        Ok(&self.roots[index].1)
    }
}
impl<Q: BlockQueue> Reader<Q> {
    pub(crate) fn facts<T>(&self, read: impl FnOnce(&mut Q) -> Result<T>) -> Result<T> {
        read(&mut self.shared.borrow_mut().queue)
    }
    pub fn new(queue: Q) -> Self {
        let lanes = alloc::vec![Lane{owner:0,accepted:0};queue.read_lanes()];
        Self {
            shared: Rc::new(RefCell::new(Shared {
                queue,
                next: 2,
                owner: 0,
                accepted: 0,
                lanes,
                quarantined: false,
            })),
            id: 1,
            lane: None,
        }
    }
    /// Lend the same completion domain; a lane grant cannot widen itself.
    pub fn fork(&self) -> Result<Self> {
        self.fork_port(self.lane)
    }
    pub fn fork_lane(&self, lane: usize) -> Result<Self> {
        if self.lane.is_some_and(|held| held != lane) {
            return Err(Error::Invalid);
        }
        self.fork_port(Some(lane))
    }
    fn fork_port(&self, lane: Option<usize>) -> Result<Self> {
        let mut shared = self.shared.borrow_mut();
        if shared.quarantined {
            return Err(Error::Quarantined);
        }
        if lane.is_some_and(|lane| {
            lane >= shared.lanes.len() || shared.queue.read_lane_capacity(lane) == 0
        }) {
            return Err(Error::Invalid);
        }
        let id = shared.next;
        shared.next = id.checked_add(1).ok_or(Error::Capacity)?;
        Ok(Self {
            shared: self.shared.clone(),
            id,
            lane,
        })
    }
    fn post_read(&mut self, source: u64, destination: Location, bytes: u32) -> Result<Posted> {
        let mut shared = self.shared.borrow_mut();
        if shared.quarantined {
            return Err(Error::Quarantined);
        }
        if let Some(lane) = self.lane {
            if shared.owner != 0
                || (shared.lanes[lane].owner != 0 && shared.lanes[lane].owner != self.id)
            {
                return Ok(Posted::Busy);
            }
            shared.lanes[lane].owner = self.id;
        } else {
            if shared.lanes.iter().any(|lane| lane.owner != 0)
                || (shared.owner != 0 && shared.owner != self.id)
            {
                return Ok(Posted::Busy);
            }
            shared.owner = self.id;
        }
        let result = match self.lane {
            Some(lane) => shared
                .queue
                .post_read_lane(lane, source, destination, bytes),
            None => shared.queue.post_to(source, destination, bytes),
        };
        match result {
            Ok(Posted::Accepted) => {
                let accepted = match self.lane {
                    Some(lane) => &mut shared.lanes[lane].accepted,
                    None => &mut shared.accepted,
                };
                *accepted = accepted.checked_add(1).ok_or(Error::Capacity)?;
                Ok(Posted::Accepted)
            }
            Ok(Posted::Busy) => {
                if let Some(lane) = self.lane {
                    if shared.lanes[lane].accepted == 0 {
                        shared.lanes[lane].owner = 0;
                    }
                } else if shared.accepted == 0 {
                    shared.owner = 0;
                }
                Ok(Posted::Busy)
            }
            Err(error) => {
                shared.quarantined = true;
                Err(error)
            }
        }
    }
}
impl<Q: BlockQueue> BlockQueue for Reader<Q> {
    fn max_in_flight(&self) -> usize {
        let shared = self.shared.borrow();
        self.lane.map_or_else(
            || shared.queue.max_in_flight(),
            |lane| shared.queue.read_lane_capacity(lane),
        )
    }
    fn site(&self) -> u8 {
        let shared = self.shared.borrow();
        if shared.quarantined {
            1
        } else {
            shared.queue.site()
        }
    }
    fn validate(&self, s: u64, n: u64) -> Result<()> {
        self.shared.borrow().queue.validate(s, n)
    }
    fn max_bytes(&self, s: u64, d: u64, n: u32) -> u32 {
        self.shared.borrow().queue.max_bytes(s, d, n)
    }
    fn validate_memory(&self, l: Location, n: u64, w: bool) -> Result<()> {
        self.shared.borrow().queue.validate_memory(l, n, w)
    }
    fn max_bytes_to(&self, s: u64, d: Location, n: u32) -> u32 {
        self.shared.borrow().queue.max_bytes_to(s, d, n)
    }
    fn post(&mut self, s: u64, d: u64, n: u32) -> Result<Posted> {
        self.post_read(
            s,
            Location {
                tier: Tier::Ram,
                address: d,
            },
            n,
        )
    }
    fn post_to(&mut self, s: u64, d: Location, n: u32) -> Result<Posted> {
        self.post_read(s, d, n)
    }
    // Read-only ports inherit no write or flush authority.
    fn poll(&mut self) -> Result<Option<Result<()>>> {
        let mut shared = self.shared.borrow_mut();
        let (owner, accepted) = match self.lane {
            Some(lane) => (shared.lanes[lane].owner, shared.lanes[lane].accepted),
            None => (shared.owner, shared.accepted),
        };
        if owner != self.id || accepted == 0 {
            return Ok(None);
        }
        let result = match self.lane {
            Some(lane) => shared.queue.poll_read_lane(lane),
            None => shared.queue.poll(),
        };
        match result {
            Ok(Some(result)) => {
                if let Some(lane) = self.lane {
                    shared.lanes[lane].accepted -= 1;
                    if shared.lanes[lane].accepted == 0 && !shared.quarantined {
                        shared.lanes[lane].owner = 0;
                    }
                } else {
                    shared.accepted -= 1;
                    if shared.accepted == 0 && !shared.quarantined {
                        shared.owner = 0;
                    }
                }
                Ok(Some(result))
            }
            Ok(None) => Ok(None),
            Err(error) => {
                shared.quarantined = true;
                Err(error)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::collections::VecDeque;
    struct Queue {
        pending: VecDeque<(u64, u64, u32)>,
        ready: bool,
        uncertain: bool,
        posts: usize,
        polls: usize,
    }
    impl BlockQueue for Queue {
        fn max_in_flight(&self) -> usize {
            2
        }
        fn post(&mut self, s: u64, d: u64, n: u32) -> Result<Posted> {
            if self.pending.len() == 2 {
                return Ok(Posted::Busy);
            }
            self.pending.push_back((s, d, n));
            self.posts += 1;
            Ok(Posted::Accepted)
        }
        fn poll(&mut self) -> Result<Option<Result<()>>> {
            self.polls += 1;
            if self.uncertain {
                return Err(Error::Engine);
            }
            if !self.ready {
                return Ok(None);
            }
            let (s, d, n) = self.pending.pop_front().unwrap();
            unsafe {
                core::ptr::copy_nonoverlapping(s as *const u8, d as *mut u8, n as usize);
            }
            Ok(Some(Ok(())))
        }
        fn validate_write(&self, _: u64, _: u64) -> Result<()> {
            Ok(())
        }
        fn post_write(&mut self, s: u64, d: u64, n: u32) -> Result<Posted> {
            self.post(s, d, n)
        }
    }
    fn source() -> Reader<Queue> {
        Reader::new(Queue {
            pending: VecDeque::new(),
            ready: false,
            uncertain: false,
            posts: 0,
            polls: 0,
        })
    }
    #[test]
    fn forked_reader_keeps_the_original_queue_and_completion_owner() {
        let mut first = source();
        let mut copy = first.fork().unwrap();
        let bytes = [3u8, 5, 7, 9];
        let mut out = [0u8; 4];
        let mut other = [0u8; 4];
        let s = bytes.as_ptr() as u64;
        assert_eq!(
            first.post(s, out.as_mut_ptr() as u64, 2),
            Ok(Posted::Accepted)
        );
        assert_eq!(
            first.post(s + 2, out.as_mut_ptr() as u64 + 2, 2),
            Ok(Posted::Accepted)
        );
        assert_eq!(copy.post(s, other.as_mut_ptr() as u64, 4), Ok(Posted::Busy));
        assert_eq!(copy.poll(), Ok(None));
        assert_eq!(first.shared.borrow().queue.polls, 0);
        assert_eq!(first.poll(), Ok(None));
        first.shared.borrow_mut().queue.ready = true;
        assert_eq!(first.poll(), Ok(Some(Ok(()))));
        assert_eq!(copy.post(s, other.as_mut_ptr() as u64, 4), Ok(Posted::Busy));
        assert_eq!(first.poll(), Ok(Some(Ok(()))));
        assert_eq!(out, bytes);
        assert_eq!(
            copy.post(s, other.as_mut_ptr() as u64, 4),
            Ok(Posted::Accepted)
        );
        assert_eq!(first.poll(), Ok(None));
        assert_eq!(copy.poll(), Ok(Some(Ok(()))));
        assert_eq!(other, bytes);
        assert_eq!(first.shared.borrow().queue.posts, 3);
        assert_eq!(first.max_in_flight(), 2);
        assert_eq!(copy.validate_write(0, 4), Err(Error::Invalid));
        assert_eq!(
            copy.post_write(s, out.as_mut_ptr() as u64, 4),
            Err(Error::Invalid)
        );
    }
    #[test]
    fn copies_reuse_the_physical_source_without_reopening_or_stealing_completions() {
        let mut roots = Sources::new();
        let mut opens = 0;
        let mut a = roots
            .root(3, || {
                opens += 1;
                Ok(Queue {
                    pending: VecDeque::new(),
                    ready: true,
                    uncertain: false,
                    posts: 0,
                    polls: 0,
                })
            })
            .unwrap()
            .fork()
            .unwrap();
        let mut b = roots
            .root(3, || panic!("a copy must not reset the physical device"))
            .unwrap()
            .fork()
            .unwrap();
        let input = [11u8; 4];
        let mut out = [0u8; 4];
        let mut other = [0u8; 4];
        assert_eq!(
            a.post(input.as_ptr() as u64, out.as_mut_ptr() as u64, 4),
            Ok(Posted::Accepted)
        );
        assert_eq!(
            b.post(input.as_ptr() as u64, other.as_mut_ptr() as u64, 4),
            Ok(Posted::Busy)
        );
        assert_eq!(b.poll(), Ok(None));
        assert_eq!(a.poll(), Ok(Some(Ok(()))));
        assert_eq!(
            b.post(input.as_ptr() as u64, other.as_mut_ptr() as u64, 4),
            Ok(Posted::Accepted)
        );
        assert_eq!(b.poll(), Ok(Some(Ok(()))));
        assert_eq!(out, other);
        assert_eq!(opens, 1);
    }
    #[test]
    fn uncertain_read_keeps_its_source_and_blocks_other_ports() {
        let mut first = source();
        let mut copy = first.fork().unwrap();
        assert_eq!(first.post(0, 0, 4), Ok(Posted::Accepted));
        first.shared.borrow_mut().queue.uncertain = true;
        assert_eq!(first.poll(), Err(Error::Engine));
        assert_eq!(first.shared.borrow().accepted, 1);
        assert_eq!(copy.post(0, 0, 4), Err(Error::Quarantined));
        assert!(matches!(copy.fork(), Err(Error::Quarantined)));
        assert_eq!(copy.poll(), Ok(None));
    }
}
