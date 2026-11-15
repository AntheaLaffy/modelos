// SPDX-License-Identifier: MIT
//! One turn of the owner's loop, in the order the device requires.
//!
//! The C owner ran one cycle with a fixed stage order, and the order is not
//! arbitrary - each stage frees work the next needs:
//!
//! 1. **Poll** the Steps in flight. A fence both publishes tokens and frees
//!    the channel the next Step needs, so polling first is what lets the rest
//!    of the cycle post.
//! 2. **Text and control.** Detokenizing is component work; the control port
//!    is how a caller changes the loop's own behaviour.
//! 3. **Network.** Poll the NIC, accept new connections, read what arrived.
//! 4. **Admit.** Requests admitted this cycle may post in it.
//! 5. **Post** Steps for Instances whose channel is free.
//! 6. **Drain** output: detokenize and send, so a token produced by this
//!    cycle's fence leaves without waiting for the next.
//! 7. **Flush** if anything was received or written. A quiet cycle does not
//!    pay for a flush.
//!
//! The loop is idle when nothing is in flight, no placement is pending, and no
//! connection is mid-request; then it spins.

/// Which stage the loop is in, for a caller that reports or traces a cycle.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Stage {
    StepPoll,
    Text,
    Control,
    Network,
    Accept,
    Receive,
    Admit,
    StepPost,
    Drain,
    Flush,
}

impl Stage {
    pub const ALL: [Self; 10] = [
        Self::StepPoll,
        Self::Text,
        Self::Control,
        Self::Network,
        Self::Accept,
        Self::Receive,
        Self::Admit,
        Self::StepPost,
        Self::Drain,
        Self::Flush,
    ];
    pub const fn name(self) -> &'static str {
        match self {
            Self::StepPoll => "core_poll",
            Self::Text => "text_poll",
            Self::Control => "control_poll",
            Self::Network => "net_poll",
            Self::Accept => "accept",
            Self::Receive => "receive",
            Self::Admit => "admit",
            Self::StepPost => "core_post",
            Self::Drain => "drain",
            Self::Flush => "flush",
        }
    }
}

/// What one cycle did, so the caller decides whether to flush and whether to
/// report the cycle as active.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cycle {
    /// Steps whose fence this cycle observed.
    pub polled: usize,
    /// Steps this cycle posted.
    pub posted: usize,
    /// Connections that delivered bytes.
    pub received: usize,
    /// Requests admitted this cycle.
    pub admitted: usize,
    /// Events detokenized and sent.
    pub drained: usize,
    /// Whether anything at all happened.
    pub wrote: bool,
}

impl Cycle {
    /// Whether the cycle moved data, which is what makes a flush worth its
    /// cost. A cycle that changed nothing leaves the socket empty.
    pub fn flushable(&self) -> bool {
        self.received > 0 || self.wrote || self.drained > 0
    }
    /// Whether the owner did work this cycle, as opposed to spinning.
    pub fn active(&self) -> bool {
        self.polled > 0 || self.posted > 0 || self.flushable() || self.admitted > 0
    }
}

/// What the loop needs from the rest of the server to run one cycle. Every
/// method is one C stage, named the same way, so the port is checkable
/// against the old loop line by line.
pub trait CycleParts {
    /// Observe every Instance's in-flight Step. Returns the count.
    fn poll_steps(&mut self, now: u64) -> crate::Result<usize>;
    /// Advance the text component. Returns whether it published tokens.
    fn poll_text(&mut self, now: u64) -> bool;
    /// Read the control port.
    fn poll_control(&mut self, now: u64);
    /// Poll the NIC. Returns connections that delivered bytes.
    fn net_poll(&mut self, now: u64) -> crate::Result<usize>;
    /// Accept up to `budget` new connections. Returns how many.
    fn accept(&mut self, budget: usize, now: u64) -> crate::Result<usize>;
    /// Read what arrived on every connection. Returns connections served.
    fn receive(&mut self, now: u64) -> usize;
    /// Admit the Requests that became complete this cycle.
    fn admit(&mut self, now: u64) -> crate::Result<usize>;
    /// Post Steps where a channel is free.
    fn post_steps(&mut self, now: u64) -> crate::Result<usize>;
    /// Detokenize and send; returns events written.
    fn drain(&mut self, now: u64) -> crate::Result<usize>;
    /// Write buffered bytes out.
    fn flush(&mut self, now: u64) -> crate::Result<()>;
}

/// Connections one cycle accepts before returning to polling. Acceptance is
/// bounded so a connect storm cannot starve the Steps already in flight.
pub const ACCEPT_BUDGET: usize = 4;

/// Run one cycle. `Err` means a stage failed; the caller stops the loop,
/// because buffers the failed stage owned are in an unknown state.
pub fn cycle(parts: &mut impl CycleParts, now: u64) -> crate::Result<Cycle> {
    let mut done = Cycle::default();
    done.polled = parts.poll_steps(now)?;
    parts.poll_text(now);
    parts.poll_control(now);
    // A NIC poll that returns nothing does not stop acceptance: a connection
    // can be established with its first bytes still in flight.
    done.received = parts.net_poll(now)?;
    done.received += parts.accept(ACCEPT_BUDGET, now)?;
    done.received += parts.receive(now);
    done.admitted = parts.admit(now)?;
    done.posted = parts.post_steps(now)?;
    done.drained = parts.drain(now)?;
    done.wrote = done.received > 0 || done.drained > 0;
    if done.flushable() {
        parts.flush(now)?;
    }
    Ok(done)
}

#[cfg(test)]
#[path = "cycle_tests.rs"]
mod tests;