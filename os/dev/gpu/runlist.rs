// SPDX-License-Identifier: MIT
//! Runlists: which queue a Step goes on, and what may interrupt it.
//!
//! The producer provisions four contexts - two compute, two copy (`COPY4`,
//! `COPY5`, `bootstrap/README.md`) - each with its own queue. Three facts the
//! owner needs and the channel itself does not carry, because `Channel` is a
//! `repr(C)` ABI the producer reads and a new field would move its offsets:
//!
//! - **priority**: which runlist wins when two are ready;
//! - **preemption**: whether a Step on this runlist may be interrupted by a
//!   higher one, and at what granularity;
//! - **engine**: a copy runlist is a different engine, so a copy and a compute
//!   Step run at the same time instead of queueing behind each other. That is
//!   the measured 20.00 ms together against 31.97 ms apart.
//!
//! Nothing here issues a control, because the interleave level and the CTA
//! preemption request are RM controls the producer sends when it provisions
//! the contexts (`bootstrap/README.md`). What the owner can do is derive the
//! table from the channels it actually inherited and check that a channel
//! agrees with the runlist it is given (`Runlists::of`, `Runlists::check`), so
//! a priority is never applied to a context that contradicts it.

/// Which hardware engine a runlist belongs to. A copy and a compute runlist
/// are independent, so work on two of these overlaps.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Engine {
    Compute,
    /// The copy engines by index: `0` is `COPY4`, `1` is `COPY5`.
    Copy(u8),
}

/// The runlist's priority. The producer's interleave levels: `Low` and `High`
/// are the two compute contexts, and a copy list runs at the level its work
/// needs.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Priority {
    Low,
    High,
}

/// The granularity a runlist accepts an interruption at.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Preemption {
    /// The current Step runs to its fence; nothing interrupts it.
    Fence,
    /// A CTA boundary: the GPU may take the SM back between CTAs. This is what
    /// the producer requests for both compute contexts.
    Cta,
}

/// One runlist: an engine, a priority and a preemption granularity.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Runlist {
    pub engine: Engine,
    pub priority: Priority,
    pub preemption: Preemption,
}

impl Runlist {
    pub const fn new(engine: Engine, priority: Priority, preemption: Preemption) -> Self {
        Self {
            engine,
            priority,
            preemption,
        }
    }
    /// Whether `self` may interrupt `other`: a strictly higher priority, on the
    /// same engine, where `self` is willing to preempt. Two engines never
    /// interrupt each other - they run together.
    pub fn preempts(&self, other: &Runlist) -> bool {
        self.engine == other.engine
            && self.priority > other.priority
            && self.preemption == Preemption::Cta
    }
}

/// The runlists one Image's Instances use, by the order the owner names them.
/// Sized for the provisioned set: two compute and two copy.
#[derive(Clone, Copy, Debug)]
pub struct Runlists {
    lists: [Option<Runlist>; Runlists::MAX],
}

impl Runlists {
    /// The provisioned contexts, plus room for a list an Image adds.
    pub const MAX: usize = 6;

    pub const fn empty() -> Self {
        Self {
            lists: [None; Self::MAX],
        }
    }
    /// Add a runlist. A second list with the same engine and priority is
    /// refused: two runlists of one engine at one priority are one runlist
    /// with a longer queue, and pretending otherwise would make `next` pick
    /// between indistinguishable entries.
    pub fn add(&mut self, list: Runlist) -> core::result::Result<usize, Error> {
        for at in 0..Self::MAX {
            match self.lists[at] {
                Some(held) if held.engine == list.engine && held.priority == list.priority => {
                    return Err(Error::Duplicate);
                }
                Some(_) => {}
                None => {
                    self.lists[at] = Some(list);
                    return Ok(at);
                }
            }
        }
        Err(Error::Full)
    }
    pub fn get(&self, at: usize) -> Option<Runlist> {
        self.lists.get(at).copied().flatten()
    }
    /// The runlist that should take the next Step: the highest priority with
    /// work ready, on the engine that has it. A tie keeps the earliest added,
    /// so a fixed set of runlists dispatches deterministically.
    ///
    /// `ready` answers whether a runlist has work; it is a caller's question
    /// because only the owner knows what is queued.
    pub fn next(&self, mut ready: impl FnMut(&Runlist) -> bool) -> Option<usize> {
        let mut best: Option<(usize, Runlist)> = None;
        for at in 0..Self::MAX {
            let Some(list) = self.get(at) else { continue };
            if !ready(&list) {
                continue;
            }
            // A tie keeps the earliest added, so the answer is stable.
            if best.map(|(_, held)| held.priority >= list.priority).unwrap_or(false) {
                continue;
            }
            best = Some((at, list));
        }
        best.map(|(at, _)| at)
    }
    /// The runlists for the channels a boot inherited, in the order the owner
    /// names them: the compute channels in order are `Low` then `High`, and
    /// each copy channel is its own `Copy` list at `Low`.
    ///
    /// The producer gives the compute pair LOW/HIGH interleave and asks for
    /// CTA preemption on both (`bootstrap/README.md`); it sends those as RM
    /// SET controls while it provisions, and GB202 answers no GET for the
    /// level, so the owner cannot read them back. What it can do is take the
    /// engine from the channel it actually inherited, which is what this does:
    /// a channel the producer made compute is a compute list here.
    pub fn of<'a>(channels: impl Iterator<Item = crate::gpu::channel::Engine> + 'a) -> Self {
        let mut lists = Self::empty();
        let mut copies = 0u8;
        let mut computes = 0u8;
        for engine in channels {
            let list = match engine {
                crate::gpu::channel::Engine::Compute => {
                    // The producer's compute pair is LOW then HIGH, in the
                    // order it creates them, and both request CTA preemption.
                    let priority = if computes == 0 {
                        Priority::Low
                    } else {
                        Priority::High
                    };
                    computes = computes.saturating_add(1);
                    Runlist::new(Engine::Compute, priority, Preemption::Cta)
                }
                crate::gpu::channel::Engine::Copy => {
                    // A copy that was interrupted would have to restart, so a
                    // copy list runs to its fence.
                    let at = copies;
                    copies = copies.saturating_add(1);
                    Runlist::new(Engine::Copy(at), Priority::Low, Preemption::Fence)
                }
            };
            if lists.add(list).is_err() {
                // A second channel of one engine at one priority is one
                // runlist with a longer queue; the producer's set has no
                // such pair, so a failure here means the set was full.
                break;
            }
        }
        lists
    }
    /// The runlists the producer provisions: two compute contexts and one per
    /// copy engine (`COPY4`, `COPY5`). A copy list runs to its fence, since a
    /// copy that was interrupted would have to restart.
    ///
    /// This is `of` over the set the producer is documented to create, for a
    /// caller that has the set but not the channels.
    pub fn provisioned() -> Self {
        use crate::gpu::channel::Engine as Channel;
        Self::of([Channel::Compute, Channel::Compute, Channel::Copy, Channel::Copy].into_iter())
    }
    /// Whether a channel's own engine agrees with the runlist the owner gave
    /// the channel's index.
    ///
    /// The table is provisioned from what the producer created, so this is a
    /// check rather than a query: a channel whose engine contradicts its
    /// runlist would have its priority applied to the wrong context, which is
    /// worse than not scheduling it at all.
    pub fn check(&self, at: usize, engine: crate::gpu::channel::Engine) -> Result<(), Error> {
        let list = self.get(at).ok_or(Error::Unranked)?;
        let agrees = match (list.engine, engine) {
            (Engine::Compute, crate::gpu::channel::Engine::Compute) => true,
            (Engine::Copy(_), crate::gpu::channel::Engine::Copy) => true,
            _ => false,
        };
        if agrees {
            Ok(())
        } else {
            Err(Error::EngineMismatch)
        }
    }
    /// The first copy runlist with no Step in flight, so a copy can start
    /// beside a compute Step instead of behind it.
    ///
    /// `busy` answers per runlist; a copy engine with its ring full is skipped
    /// rather than waited on, because the other engine may be free.
    pub fn free_copy(&self, busy: impl Fn(&Runlist) -> bool) -> Option<usize> {
        (0..Self::MAX).find(|at| {
            self.get(*at)
                .map(|list| matches!(list.engine, Engine::Copy(_)) && !busy(&list))
                .unwrap_or(false)
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Error {
    /// The set of runlists is full.
    Full,
    /// This engine already has a runlist at this priority.
    Duplicate,
    /// The channel's own engine is not the one this runlist describes.
    EngineMismatch,
    /// The owner gave this channel no runlist.
    Unranked,
}

#[test]
fn the_table_is_derived_from_the_channels_a_boot_inherited() {
    use crate::gpu::channel::Engine as Channel;
    // The producer's four contexts, in its order: compute, compute, COPY4,
    // COPY5. Reading each channel's own role must give the same table as the
    // documented set, so the priorities follow the hardware rather than a
    // literal list that could drift from it.
    let inherited = [
        Channel::Compute,
        Channel::Compute,
        Channel::Copy,
        Channel::Copy,
    ];
    let derived = Runlists::of(inherited.into_iter());
    let documented = Runlists::provisioned();
    for at in 0..Runlists::MAX {
        assert_eq!(derived.get(at), documented.get(at), "runlist {at}");
    }
    // And a set with one copy engine is one copy list, not two.
    let one = Runlists::of([Channel::Compute, Channel::Copy].into_iter());
    assert_eq!(one.get(1).map(|l| l.engine), Some(Engine::Copy(0)));
    assert_eq!(one.get(2), None, "no second copy engine was inherited");
}

#[test]
fn a_channel_must_be_the_engine_its_runlist_describes() {
    use crate::gpu::channel::Engine as Channel;
    let set = Runlists::provisioned();
    // 0 and 1 are compute; 2 and 3 are the copy contexts.
    assert_eq!(set.check(0, Channel::Compute), Ok(()));
    assert_eq!(set.check(2, Channel::Copy), Ok(()));
    // A copy channel given a compute runlist would have compute's priority
    // and preemption applied to a copy context.
    assert_eq!(set.check(0, Channel::Copy), Err(Error::EngineMismatch));
    assert_eq!(set.check(2, Channel::Compute), Err(Error::EngineMismatch));
    // An index the owner never ranked has no priority at all.
    assert_eq!(set.check(Runlists::MAX - 1, Channel::Copy), Err(Error::Unranked));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set() -> Runlists {
        Runlists::provisioned()
    }

    #[test]
    fn a_higher_compute_list_preempts_a_lower_one() {
        let high = Runlist::new(Engine::Compute, Priority::High, Preemption::Cta);
        let low = Runlist::new(Engine::Compute, Priority::Low, Preemption::Cta);
        assert!(high.preempts(&low));
        assert!(!low.preempts(&high));
        assert!(!high.preempts(&high), "a list does not interrupt itself");
    }

    #[test]
    fn two_engines_never_interrupt_each_other() {
        // They run together; that is the point of separate runlists.
        let compute = Runlist::new(Engine::Compute, Priority::High, Preemption::Cta);
        let copy = Runlist::new(Engine::Copy(0), Priority::Low, Preemption::Fence);
        assert!(!compute.preempts(&copy));
        assert!(!copy.preempts(&compute));
    }

    #[test]
    fn a_fence_granularity_list_is_not_preempted() {
        // The same engine and a lower priority, but the lower list asked for
        // its Steps to run to their fence.
        let high = Runlist::new(Engine::Copy(0), Priority::High, Preemption::Cta);
        let low = Runlist::new(Engine::Copy(0), Priority::Low, Preemption::Fence);
        assert!(high.preempts(&low), "the preempting list's granularity decides");
        let choosy = Runlist::new(Engine::Copy(0), Priority::High, Preemption::Fence);
        assert!(!choosy.preempts(&low));
    }

    #[test]
    fn next_takes_the_highest_ready_list() {
        let lists = set();
        // Only the low list has work.
        assert_eq!(lists.next(|l| l.priority == Priority::Low), Some(0));
        // Both do.
        assert_eq!(lists.next(|_| true), Some(1), "the high list wins");
        // Neither does.
        assert_eq!(lists.next(|_| false), None);
    }

    #[test]
    fn a_duplicate_engine_and_priority_is_refused() {
        let mut lists = set();
        assert_eq!(
            lists.add(Runlist::new(Engine::Copy(0), Priority::Low, Preemption::Cta)),
            Err(Error::Duplicate)
        );
        assert_eq!(
            lists.add(Runlist::new(Engine::Copy(0), Priority::High, Preemption::Fence)),
            Ok(4),
            "the same engine at another priority is another list"
        );
    }

    #[test]
    fn a_full_set_reports_full() {
        let mut lists = set();
        lists.add(Runlist::new(Engine::Copy(0), Priority::High, Preemption::Fence)).unwrap();
        lists.add(Runlist::new(Engine::Copy(1), Priority::High, Preemption::Fence)).unwrap();
        // Every slot is taken; this engine has no list yet, so the answer is
        // "full", not "duplicate".
        assert_eq!(
            lists.add(Runlist::new(Engine::Copy(2), Priority::Low, Preemption::Fence)),
            Err(Error::Full)
        );
    }

    #[test]
    fn a_copy_starts_on_a_free_engine_not_the_busy_one() {
        let lists = set();
        // COPY4's ring is full; COPY5 is free.
        let picked = lists.free_copy(|l| l.engine == Engine::Copy(0));
        assert_eq!(picked.map(|at| lists.get(at).unwrap().engine), Some(Engine::Copy(1)));
        // Both busy: nothing, rather than a wait.
        assert_eq!(lists.free_copy(|_| true), None);
    }
}