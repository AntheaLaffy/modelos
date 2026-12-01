// SPDX-License-Identifier: MIT
//! Shared cache/TLB request bookkeeping. Processor executes real local cache/
//! TLB maintenance BEFORE acknowledging. Metadata alone is never a fence.
use crate::resources::{Error, Result};
use core::sync::atomic::{AtomicU32, Ordering};
/// One serialized owner and one acknowledger per actual online core.
/// No reset, thread creation, owner loop or inferred hardware completion.
pub(crate) struct Rendezvous<const C: usize> {
    request: AtomicU32,
    online: AtomicU32,
    ack: [AtomicU32; C],
}
impl<const C: usize> Rendezvous<C> {
    pub(crate) const fn new() -> Self {
        assert!(C > 0 && C <= u32::MAX as usize);
        Self {
            request: AtomicU32::new(0),
            online: AtomicU32::new(0),
            ack: [const { AtomicU32::new(0) }; C],
        }
    }
    /// Match every real core's acknowledgement; never a cursor/time shortcut.
    pub(crate) fn ready(&self, online: usize) -> bool {
        let request = self.request.load(Ordering::Acquire);
        online > 0
            && online <= C
            && (request == 0 || self.online.load(Ordering::Relaxed) as usize == online)
            && (0..online).all(|i| self.ack[i].load(Ordering::Acquire) == request)
    }
    /// # Safety
    /// Exactly one owner serializes begins; topology stays fixed throughout a
    /// request. Every old request must drain. No guessed/remapped core IDs.
    pub(crate) unsafe fn begin(&self, online: usize) -> Result<u32> {
        if online == 0 || online > C {
            return Err(Error::Invalid);
        }
        if !self.ready(online) {
            return Err(Error::Busy);
        }
        let next = self
            .request
            .load(Ordering::Relaxed)
            .checked_add(1)
            .ok_or(Error::Capacity)?;
        self.online.store(online as u32, Ordering::Relaxed);
        self.request.store(next, Ordering::Release);
        Ok(next)
    }
    /// Recheck before idle as well as on wake, closing the missed-IPI window.
    pub(crate) fn pending(&self, core: usize) -> Result<Option<u32>> {
        if core >= C {
            return Err(Error::Invalid);
        }
        let request = self.request.load(Ordering::Acquire);
        Ok((self.ack[core].load(Ordering::Relaxed) != request).then_some(request))
    }
    /// # Safety
    /// Only this actual core acknowledges its slot, AFTER executing the actual
    /// cache writeback/invalidation AND TLB maintenance for this exact request.
    /// Tests explicitly simulate that hardware boundary, not qualify it.
    pub(crate) unsafe fn acknowledge(&self, core: usize, request: u32) -> Result<()> {
        if core >= self.online.load(Ordering::Acquire) as usize || core >= C {
            return Err(Error::Invalid);
        }
        if request == 0 || request != self.request.load(Ordering::Acquire) {
            return Err(Error::Missing);
        }
        self.ack[core].store(request, Ordering::Release);
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_core_must_ack_the_current_request_and_stale_ack_cannot_advance() {
        let epoch = Rendezvous::<4>::new();
        assert!(epoch.ready(4));
        assert!(!epoch.ready(0));
        assert_eq!(unsafe { epoch.acknowledge(0, 0) }, Err(Error::Invalid));
        let first = unsafe { epoch.begin(4) }.unwrap();
        assert_eq!(unsafe { epoch.begin(4) }, Err(Error::Busy));
        for core in [2, 0, 3] {
            assert_eq!(epoch.pending(core), Ok(Some(first)));
            unsafe { epoch.acknowledge(core, first) }.unwrap();
            assert!(!epoch.ready(4));
        }
        unsafe { epoch.acknowledge(1, first) }.unwrap();
        assert!(epoch.ready(4));
        let second = unsafe { epoch.begin(4) }.unwrap();
        assert_eq!(unsafe { epoch.acknowledge(0, first) }, Err(Error::Missing));
        assert_eq!(epoch.pending(0), Ok(Some(second)));
        assert_eq!(unsafe { epoch.acknowledge(4, second) }, Err(Error::Invalid));
        assert!(!epoch.ready(3));
    }
    #[test]
    fn nonwrap_and_topology_failure_leave_the_previous_generation_intact() {
        let epoch = Rendezvous::<2>::new();
        assert_eq!(unsafe { epoch.begin(3) }, Err(Error::Invalid));
        epoch.online.store(2, Ordering::Relaxed);
        epoch.request.store(u32::MAX, Ordering::Relaxed);
        for ack in &epoch.ack {
            ack.store(u32::MAX, Ordering::Relaxed);
        }
        assert!(epoch.ready(2));
        assert_eq!(unsafe { epoch.begin(2) }, Err(Error::Capacity));
        assert!(epoch.ready(2));
        assert_eq!(epoch.pending(1), Ok(None));
    }
    #[test]
    fn actual_atomic_wake_and_idle_recheck_observe_remote_publication() {
        extern crate std;
        use std::sync::{
            atomic::{AtomicBool, Ordering as O},
            Arc,
        };
        let epoch = Arc::new(Rendezvous::<2>::new());
        let idle = Arc::new(AtomicBool::new(false));
        let seen = Arc::new(AtomicBool::new(false));
        let (e, i, s) = (epoch.clone(), idle.clone(), seen.clone());
        let worker = std::thread::spawn(move || {
            assert_eq!(e.pending(1), Ok(None));
            i.store(true, O::Release);
            while !s.load(O::Acquire) {
                std::hint::spin_loop();
            }
            let request = e.pending(1).unwrap().unwrap();
            unsafe { e.acknowledge(1, request) }.unwrap();
        });
        while !idle.load(O::Acquire) {
            std::hint::spin_loop();
        }
        let request = unsafe { epoch.begin(2) }.unwrap();
        unsafe { epoch.acknowledge(0, request) }.unwrap();
        assert!(!epoch.ready(2));
        seen.store(true, O::Release);
        worker.join().unwrap();
        assert!(epoch.ready(2));
    }
}
