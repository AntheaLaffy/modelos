// SPDX-License-Identifier: MIT
//! Bind the loop's traits to the runtime's own Instances.
//!
//! `os/engine/turn.rs` and `os/server/cycle.rs` are written against traits so
//! they can be driven without a device. This is the adapter that makes them
//! drive the real ones: one `Adopted` per registry Instance, and one
//! `EngineCycle` over the whole registry.
//!
//! Nothing here decides anything. Each method is one call the C owner made,
//! named the same way, so a difference from the old loop is visible as a
//! missing or reordered call rather than as behaviour.

use crate::engine::turn::Ready;
use crate::engine::owner::registry;
use crate::engine::owner::RoleGpu as Gpu;
use crate::objects::{Event, Instance, ReadyWork, StepBudget};
use crate::{Error, Result};

/// Event slots the owner reads per Instance per cycle. An Instance cannot
/// publish more than its own batch of rows, and the owner's batch is 16.
pub const OWNER_EVENTS: usize = 32;

/// One registry Instance, seen as the loop's `Instance`.
pub struct Adopted {
    id: u64,
    /// The Image's prompt-batching deadline, in nanoseconds.
    window: u64,
}

impl Adopted {
    pub const fn new(id: u64, window: u64) -> Self {
        Self { id, window }
    }
    pub const fn id(&self) -> u64 {
        self.id
    }
    fn instance(&mut self) -> Result<&'static mut Instance<Gpu>> {
        // Safety: the registry owns each Instance for its lifetime, and the
        // owner holds the lease while it drives one.
        unsafe { registry::get(self.id) }
    }
}

impl crate::engine::turn::Instance for Adopted {
    fn in_flight(&self) -> bool {
        // Safety: see `instance`.
        match unsafe { registry::get(self.id) } {
            Ok(instance) => instance.step_in_flight(),
            Err(_) => false,
        }
    }
    fn ready(&self) -> Result<Ready> {
        let ready = match unsafe { registry::get(self.id) } {
            Ok(instance) => instance.ready_work(),
            Err(error) => return Err(error),
        };
        Ok(Ready {
            prefill: ready.prefill,
            decode: ready.decode,
        })
    }
    fn gather(&mut self, ready: Ready, now: u64) -> bool {
        let work = ReadyWork {
            prefill: ready.prefill,
            decode: ready.decode,
        };
        // The window is the Image's batching deadline, which the engine
        // supplies; an Instance that cannot name it does not hold a prompt.
        match self.instance() {
            Ok(instance) => instance.gather_ready(work, self.window, now),
            Err(_) => true,
        }
    }
    fn budget(&mut self, tokens: u32, prefill: u32, decode: u32) -> Result<()> {
        self.instance()?.configure_step_budget(StepBudget {
            prefill_tokens: tokens,
            prefill_batch: prefill as usize,
            decode_batch: decode as usize,
        })
    }
    fn submit(&mut self) -> Result<bool> {
        self.instance()?.submit_step()
    }
    fn poll(&mut self, events: &mut [Option<Event>]) -> Result<Option<usize>> {
        let instance = self.instance()?;
        let (storage, capacity) = instance.event_storage();
        // The storage is the Instance's own and is disjoint from metadata and
        // Request/Work/Task intervals, which is what makes this sound.
        let slots = unsafe { core::slice::from_raw_parts_mut(storage, capacity) };
        let count = instance.poll_step(slots)?;
        match count {
            Some(count) => {
                let count = count.min(events.len()).min(capacity);
                events[..count].copy_from_slice(&slots[..count]);
                Ok(Some(count))
            }
            None => Ok(None),
        }
    }
    fn ack(&mut self, event: &Event, now: u64) -> Result<()> {
        self.instance()?
            .acknowledge(event.session, event.handle, now)
    }
}

/// The whole registry, seen as the owner cycle's parts.
pub struct EngineCycle {
    /// The Instance driving this cycle, when the caller serves one at a time.
    pub current: Option<u64>,
    /// The Image's prompt-batching deadline, in nanoseconds.
    pub window: u64,
    /// The events the last poll observed, in the order the Instance
    /// published them. The caller detokenizes these in `drain`.
    pub events: [Option<Event>; OWNER_EVENTS],
    last_polled: usize,
}

impl EngineCycle {
    pub const fn new(window: u64) -> Self {
        Self {
            current: None,
            window,
            events: [None; OWNER_EVENTS],
            last_polled: 0,
        }
    }
    fn adopted(&self) -> Option<Adopted> {
        self.current.map(|id| Adopted::new(id, self.window))
    }
}

impl Default for EngineCycle {
    fn default() -> Self {
        Self::new(0)
    }
}

impl crate::server::cycle::CycleParts for EngineCycle {
    fn poll_steps(&mut self, now: u64) -> Result<usize> {
        let total = match self.adopted().as_mut() {
            Some(adopted) => crate::engine::turn::poll(adopted, &mut self.events, now)?,
            None => 0,
        };
        self.last_polled = total;
        Ok(total)
    }
    fn poll_text(&mut self, _: u64) -> bool {
        // The text component owns its own crate and ABI; it is polled through
        // its connection in `os/server/text`. Nothing to advance here.
        false
    }
    fn poll_control(&mut self, _: u64) {}
    fn net_poll(&mut self, _: u64) -> Result<usize> {
        // The transport is the kernel's, reached through `os/net`; the cycle
        // reports what that poll found, and the caller owns the socket set.
        Ok(0)
    }
    fn accept(&mut self, _: usize, _: u64) -> Result<usize> {
        Ok(0)
    }
    fn receive(&mut self, _: u64) -> usize {
        0
    }
    fn admit(&mut self, _: u64) -> Result<usize> {
        Ok(0)
    }
    fn post_steps(&mut self, now: u64) -> Result<usize> {
        match self.adopted().as_mut() {
            Some(instance) => crate::engine::turn::post(instance, now),
            None => Ok(0),
        }
    }
    fn drain(&mut self, _: u64) -> Result<usize> {
        // The events are in `self.events` and the caller detokenizes them.
        Ok(self.last_polled)
    }
    fn flush(&mut self, _: u64) -> Result<()> {
        Ok(())
    }
}

/// An acknowledgement the adapter could not make means the Request it named
/// is gone, which the owner treats as a fault rather than a retry: a retried
/// ack would acknowledge a Request that already moved on.
pub const ACK_LOST: Error = Error::Stale;

#[cfg(test)]
#[path = "adopt_tests.rs"]
mod tests;