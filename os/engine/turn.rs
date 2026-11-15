// SPDX-License-Identifier: MIT
//! One turn of the owner: gather a Step's work, bound it, submit it, poll it.
//!
//! This is the per-Instance body of the C owner's loop, without the loop's
//! walking or its timers. `os/engine/drive.rs` decides *which* Instance may
//! post; this decides what one Instance's post and poll actually do.
//!
//! Three rules the C carried and this keeps:
//!
//! - **A prompt waits its own window.** Prompts that arrive together are read
//!   together, so a ready prompt is held until its Instance's window passes.
//!   An idle Instance resets only its timer.
//! - **An old Image may refuse a whole-prefill frame.** An unsupported
//!   metadata plan accepts no GPU Op, so one decode Request is retried with its
//!   available frame. A submitted Op whose result is uncertain stays in flight
//!   and is never retried - retrying it would post a second Step over a device
//!   state the first one may already have moved.
//! - **A failed post posts nothing.** The caller stops the pass rather than
//!   posting past it.

use crate::engine::objects::Event;
use crate::{Error, Result};

/// What one Instance reports about its ready work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ready {
    pub prefill: u32,
    pub decode: u32,
}

impl Ready {
    /// No prompt or decode work is ready.
    pub fn idle(&self) -> bool {
        self.prefill == 0 && self.decode == 0
    }
}

/// The Instance operations the loop drives, named as the runtime's own.
/// `os/engine/registry` supplies the real one; a test supplies a plain one.
pub trait Instance {
    fn in_flight(&self) -> bool;
    fn ready(&self) -> Result<Ready>;
    /// Whether the Instance's gather window has passed for this `ready` set.
    fn gather(&mut self, ready: Ready, now: u64) -> bool;
    /// Set the Step's row bounds. `Err` means the Image cannot serve them.
    fn budget(&mut self, tokens: u32, prefill: u32, decode: u32) -> Result<()>;
    fn submit(&mut self) -> Result<bool>;
    /// Observe once; events appear only after the fence.
    fn poll(&mut self, events: &mut [Option<Event>]) -> Result<Option<usize>>;
    fn ack(&mut self, event: &Event, now: u64) -> Result<()>;
    /// Record what the owner measured of this Instance's last Step, so its own
    /// cost table can route with it.
    ///
    /// Default: nothing, for an Instance that does not route by cost.
    fn observe(&mut self, _seen: &crate::engine::policy::Observation) {}
    /// The tier this Instance would route to, if it routes by measured cost.
    fn route(&self) -> Option<usize> { None }
}

/// The Step bounds the owner asks for: no token ceiling, the owner's row batch.
pub const OWNER_BATCH: u32 = 16;
/// The one-row bounds an old Image's retry asks for.
pub const RETRY_BATCH: u32 = 1;

/// Post one Step for this Instance, if it has work and none is in flight.
///
/// Returns how many Steps were posted, which is 0 or 1: an Instance has at
/// most one Step posted at a time, and a Step with a fence outstanding blocks
/// the next.
pub fn post<I: Instance + ?Sized>(instance: &mut I, now: u64) -> Result<usize> {
    if instance.in_flight() {
        return Ok(0);
    }
    let ready = instance.ready()?;
    if !instance.gather(ready, now) || ready.idle() {
        return Ok(0);
    }
    instance.budget(u32::MAX, OWNER_BATCH, OWNER_BATCH)?;
    match instance.submit() {
        Ok(true) => Ok(1),
        Ok(false) => Ok(0),
        // An old Image's whole-prefill frame was refused before any Op was
        // accepted. One decode Request fits its available frame.
        Err(Error::Invalid) if !instance.in_flight() && ready.decode > 0 => {
            instance.budget(u32::MAX, RETRY_BATCH, RETRY_BATCH)?;
            Ok(instance.submit()? as usize)
        }
        Err(error) => Err(error),
    }
}

/// Observe one Instance's Step and account every event it published.
///
/// `ack` runs for each event after its token is recorded, because the next
/// Step may not become eligible before this one is acknowledged. It returns
/// how many events were seen.
pub fn poll<I: Instance + ?Sized>(instance: &mut I, events: &mut [Option<Event>], now: u64) -> Result<usize> {
    let Some(count) = instance.poll(events)? else {
        return Ok(0);
    };
    for event in events[..count].iter().flatten() {
        instance.ack(event, now)?;
    }
    Ok(count)
}

/// One Instance's whole turn: poll what fenced, then post what may start.
///
/// In this order, because a Step that fenced frees the channel its next Step
/// needs; posting first would make every Instance wait one turn per token.
pub fn turn<I: Instance + ?Sized>(instance: &mut I, events: &mut [Option<Event>], now: u64) -> Result<Turn> {
    let polled = poll(instance, events, now)?;
    let posted = post(instance, now)?;
    Ok(Turn { polled, posted })
}

/// One turn's counts: events observed and Steps posted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Turn {
    pub polled: usize,
    pub posted: usize,
}

#[cfg(test)]
#[path = "turn_tests.rs"]
mod tests;
