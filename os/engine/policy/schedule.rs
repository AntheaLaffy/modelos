// SPDX-License-Identifier: MIT
//! Instance classes and the table consumed at binding and between Steps.
//! A table update never relabels or revokes an already bound/accepted channel.
use crate::engine::owner_loop::Candidate;
use crate::gpu::runlist::{Engine, Preemption, Priority, Runlists};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Class {
    /// Interactive serving is the default; model size is not a class signal.
    #[default]
    Latency,
    Batch,
}
impl Class {
    /// Registered management names; HTTP framing/ordinals use httparse/atoi.
    pub fn named(name: &str) -> Option<Self> {
        match name {
            "latency" => Some(Self::Latency),
            "batch" => Some(Self::Batch),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Latency => "latency",
            Self::Batch => "batch",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Table {
    /// New latency bindings use High; Batch uses Low. Disabled, both use Low.
    pub priority: bool,
    /// Initial GSP schedule requests CTA preemption, or WFI when disabled.
    /// Set before GPU bootstrap; actual modes come only from its live replies.
    pub preemption: bool,
}
impl Table {
    pub const DEFAULT: Self = Self {
        priority: true,
        preemption: true,
    };
    /// Initial build selection, consumed before the first GSP post/binding.
    /// DEFAULT remains the explicit enabled policy for callers and fixtures.
    pub const fn configured() -> Self {
        Self {
            priority: !cfg!(feature = "no-runlist-priority"),
            preemption: !cfg!(feature = "no-compute-preemption"),
        }
    }
    pub fn priority(self, class: Class) -> Priority {
        match (self.priority, class) {
            (true, Class::Latency) => Priority::High,
            _ => Priority::Low,
        }
    }
}

/// One policy publication: eligible Steps and any changed hardware schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Choice {
    pub dispatch: u64,
    pub runlists: Option<Runlists>,
}

impl Table {
    /// Active latency work holds High, on-time token deadlines then id first.
    /// A measured long Step yields to a shorter Step whose token it would
    /// delay, or whose work is on time while all of its own work is late.
    /// Unmeasured, equal-length and hardware-preemptible Steps run together.
    pub fn choose(self, candidates: &[Candidate], held: &Runlists, now: u64) -> Choice {
        let dispatch = candidates.iter().enumerate().fold(0, |mask, (at, mine)| {
            let held_back = mine.step_ns != 0
                && candidates.iter().any(|other| {
                    other.step_ns != 0
                        && other.step_ns < mine.step_ns
                        && !(self.priority && self.preemption
                            && held.get(other.channel as usize).zip(held.get(mine.channel as usize))
                                .is_some_and(|(short, long)| short.preempts(&long)))
                        && (other
                            .deadlines
                            .1
                            .is_some_and(|due| due < now.saturating_add(mine.step_ns))
                            || (mine.deadlines.1.is_none() && other.deadlines.1.is_some()))
                });
            mask | (u64::from(!held_back) << at)
        });
        let high = candidates
            .iter()
            .filter(|c| {
                self.priority
                    && c.class == Class::Latency
                    && (c.deadlines.0.is_some() || c.in_flight != 0)
                    && held.get(c.channel as usize).is_some_and(|l| l.engine == Engine::Compute)
            })
            .min_by_key(|c| (c.deadlines.1.is_none(), c.deadlines.1.or(c.deadlines.0).unwrap_or(u64::MAX), c.id));
        let runlists = high.and_then(|high| {
            let at = high.channel as usize;
            let compute = |i| held.get(i).is_some_and(|l| l.engine == Engine::Compute);
            if !(0..Runlists::MAX).any(|i| i != at && compute(i)) {
                return None;
            }
            let mode = if self.preemption {
                Preemption::Cta
            } else {
                Preemption::Fence
            };
            let plan = held
                .with_priority(|i| {
                    if i == at {
                        Priority::High
                    } else {
                        Priority::Low
                    }
                })
                .with_preemption(|_| Some(mode));
            (plan != *held).then(|| {
                crate::log::note(
                    b"ROLE_SCHEDULE high instance=",
                    &[
                        (b"", high.id),
                        (b" deadline=", high.deadlines.0.unwrap_or(0)),
                        (b" contenders=", candidates.len() as u64),
                        (b" now=", now),
                    ],
                );
                plan
            })
        });
        Choice { dispatch, runlists }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::channel::Engine as Channel;
    fn contender(id: u64, class: Class, channel: i32, deadline: Option<u64>) -> Candidate {
        Candidate { id, class, channel, deadlines: (deadline, deadline), in_flight: 1, ..Candidate::default() }
    }
    #[test]
    fn the_active_latency_instance_due_first_holds_the_high_runlist() {
        let held = Runlists::of([Channel::Compute; 4].into_iter());
        let batch = contender(1, Class::Batch, 0, Some(5));
        let chat = contender(2, Class::Latency, 1, None);
        let due = contender(3, Class::Latency, 2, Some(90));
        let later = contender(4, Class::Latency, 3, Some(120));
        let high = |all: &[Candidate]| {
            let lists = Table::DEFAULT.choose(all, &held, 0).runlists.unwrap_or(held);
            (0..Runlists::MAX).find(|&at| lists.get(at).unwrap().priority == Priority::High)
        };
        assert_eq!(Table::DEFAULT.choose(&[batch], &held, 0).runlists, None);
        assert_eq!(high(&[batch, chat]), Some(1));
        assert_eq!(high(&[batch, chat, later, due]), Some(2));
        assert_eq!(high(&[Candidate { deadlines: (Some(1), None), ..due }, later]), Some(3));
        let twin = Candidate { id: 9, channel: 3, ..due };
        assert_eq!(high(&[twin, due]), Some(2));
        assert_eq!(Table::DEFAULT.choose(&[Candidate { in_flight: 0, ..chat }], &held, 0).runlists, None);
        let off = Table { priority: false, ..Table::DEFAULT };
        assert_eq!(off.choose(&[chat, due], &held, 0).runlists, None);
        let wfi = Table { preemption: false, ..Table::DEFAULT };
        let fenced = wfi.choose(&[batch, chat], &held, 0).runlists.unwrap();
        for at in 0..2 { assert_eq!(fenced.get(at).unwrap().preemption, Preemption::Fence); }
    }
    #[test]
    fn the_holders_compute_list_becomes_high_and_the_other_low() {
        let held = Runlists::of([Channel::Compute, Channel::Compute, Channel::Copy, Channel::Copy].into_iter());
        let contender = contender(7, Class::Latency, 0, None);
        let moved = Table::DEFAULT.choose(&[contender], &held, 0).runlists.unwrap();
        assert_eq!(moved.get(0).unwrap().priority, Priority::High);
        assert_eq!(moved.get(1).unwrap().priority, Priority::Low);
        for at in 2..4 { assert_eq!(moved.get(at), held.get(at)); }
        assert_eq!(Table::DEFAULT.choose(&[contender], &moved, 0).runlists, None);
        let copy = Candidate { channel: 2, ..contender };
        assert_eq!(Table::DEFAULT.choose(&[copy], &held, 0).runlists, None);
        let lone = Runlists::of([Channel::Compute, Channel::Copy].into_iter());
        assert_eq!(Table::DEFAULT.choose(&[contender], &lone, 0).runlists, None);
    }
    #[test]
    fn explicit_classes_and_priority_ablation_produce_the_binding_table() {
        assert_eq!(Table::DEFAULT.priority(Class::Latency), Priority::High);
        assert_eq!(Table::DEFAULT.priority(Class::Batch), Priority::Low);
        let off = Table { priority: false, ..Table::DEFAULT };
        for class in [Class::Latency, Class::Batch] { assert_eq!(off.priority(class), Priority::Low); }
        let no_preemption = Table { preemption: false, ..Table::DEFAULT };
        assert_eq!(no_preemption.priority(Class::Latency), Priority::High);
    }
    #[test]
    fn pacing_and_runlist_selection_share_one_publication() {
        let now = 1_000;
        let held = Runlists::of([Channel::Compute; 2].into_iter());
        let short = Candidate { step_ns: 100, deadlines: (Some(now + 100), Some(now + 100)),
            ..contender(1, Class::Latency, 0, Some(1)) };
        let long = Candidate { step_ns: 500, deadlines: (None, Some(now)),
            ..contender(2, Class::Batch, 1, None) };
        let pick = |short, long| Table::DEFAULT.choose(&[short, long], &held, now).dispatch;
        assert_eq!(pick(short, long), 0b01);
        let choice = Table::DEFAULT.choose(&[short, long], &held, now);
        assert_eq!(choice.runlists.unwrap().get(0).unwrap().priority, Priority::High);
        let later = Candidate { deadlines: (Some(now + 600), Some(now + 600)), ..short };
        assert_eq!(pick(later, long), 0b11);
        assert_eq!(pick(Candidate { step_ns: 0, ..short }, long), 0b11);
        assert_eq!(pick(short, Candidate { step_ns: 0, ..long }), 0b11);
        assert_eq!(pick(short, Candidate { step_ns: 100, ..long }), 0b11);
        let on_time = Candidate { deadlines: (None, Some(now + 9_999)), ..short };
        let late = Candidate { deadlines: (None, None), ..long };
        assert_eq!(pick(on_time, late), 0b01);
        assert_eq!(pick(on_time, long), 0b11);
        assert_eq!(pick(Candidate { deadlines: (Some(now - 1), None), ..short }, long), 0b11);
        assert_eq!(pick(Candidate { deadlines: (None, None), ..short }, late), 0b11);
        let off = Table { priority: false, ..Table::DEFAULT };
        assert_eq!(off.choose(&[short, long], &held, now).dispatch, 0b01);
        let live = held.with_priority(|at| if at == 0 { Priority::High } else { Priority::Low });
        assert_eq!(Table::DEFAULT.choose(&[short, long], &live, now).dispatch, 0b11);
        assert_eq!(off.choose(&[short, long], &live, now).dispatch, 0b01);
        let off = Table { preemption: false, ..Table::DEFAULT };
        assert_eq!(off.choose(&[short, long], &live, now).dispatch, 0b01);
        let wfi = live.with_preemption(|_| Some(Preemption::Fence));
        assert_eq!(Table::DEFAULT.choose(&[short, long], &wfi, now).dispatch, 0b01);
        let shared = Candidate { channel: short.channel, ..long };
        assert_eq!(Table::DEFAULT.choose(&[short, shared], &live, now).dispatch, 0b01);
        let captured = Candidate { channel: -1, ..long };
        assert_eq!(Table::DEFAULT.choose(&[short, captured], &live, now).dispatch, 0b01);
    }
}
