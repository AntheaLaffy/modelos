// SPDX-License-Identifier: MIT
//! Shared cache/TLB request bookkeeping. Processor executes real local cache/
//! TLB maintenance BEFORE acknowledging. Metadata alone is never a fence.
use core::sync::atomic::{AtomicU32, Ordering};
/// One serialized owner and one acknowledger per actual online core.
/// No reset, thread creation, owner loop or inferred hardware completion.
pub(crate) struct Rendezvous<const C: usize> {
    pub(crate) request: AtomicU32,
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
    /// Exactly one owner serializes begins, after `ready(online)`; topology
    /// stays fixed throughout a request. Every old request has drained.
    pub(crate) unsafe fn begin(&self, online: usize) -> u32 {
        let next = self.request.load(Ordering::Relaxed) + 1;
        self.online.store(online as u32, Ordering::Relaxed);
        self.request.store(next, Ordering::Release);
        next
    }
    /// Recheck before idle as well as on wake, closing the missed-IPI window.
    pub(crate) fn pending(&self, core: usize) -> Option<u32> {
        let request = self.request.load(Ordering::Acquire);
        (self.ack[core].load(Ordering::Relaxed) != request).then_some(request)
    }
    /// # Safety
    /// Only this actual core acknowledges its slot, AFTER executing the actual
    /// cache writeback/invalidation AND TLB maintenance for the `pending`
    /// request it read.
    /// Tests explicitly simulate that hardware boundary, not qualify it.
    pub(crate) unsafe fn acknowledge(&self, core: usize, request: u32) {
        self.ack[core].store(request, Ordering::Release);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_core_must_ack_the_current_request() {
        let epoch = Rendezvous::<4>::new();
        assert!(epoch.ready(4));
        assert!(!epoch.ready(0));
        let first = unsafe { epoch.begin(4) };
        assert!(!epoch.ready(4));
        for core in [2, 0, 3] {
            assert_eq!(epoch.pending(core), Some(first));
            unsafe { epoch.acknowledge(core, first) };
            assert!(!epoch.ready(4));
        }
        unsafe { epoch.acknowledge(1, first) };
        assert!(epoch.ready(4));
        let second = unsafe { epoch.begin(4) };
        assert_eq!(epoch.pending(0), Some(second));
        assert!(!epoch.ready(3));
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
            assert_eq!(e.pending(1), None);
            i.store(true, O::Release);
            while !s.load(O::Acquire) {
                std::hint::spin_loop();
            }
            let request = e.pending(1).unwrap();
            unsafe { e.acknowledge(1, request) };
        });
        while !idle.load(O::Acquire) {
            std::hint::spin_loop();
        }
        let request = unsafe { epoch.begin(2) };
        unsafe { epoch.acknowledge(0, request) };
        assert!(!epoch.ready(2));
        seen.store(true, O::Release);
        worker.join().unwrap();
        assert!(epoch.ready(2));
    }
}
