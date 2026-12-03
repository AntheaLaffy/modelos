// SPDX-License-Identifier: MIT
//! Instance workload classes and the table consumed at channel activation.
//! A table update never relabels or revokes an already bound/accepted channel.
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

/// Facts gathered after polling, before choosing the next Steps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Contender {
    pub id: u64,
    pub class: Class,
    pub channel: i32,
    /// Wake-order deadline, distinct from producing Requests' token deadlines.
    pub waiting_deadline: Option<u64>,
    pub step_ns: u64,
    /// Earliest token deadline and earliest one still on time.
    pub deadlines: (Option<u64>, Option<u64>),
}

/// One policy publication: eligible Steps and any changed hardware schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Choice {
    pub dispatch: u64,
    pub runlists: Option<Runlists>,
}

impl Table {
    /// Latency holds High, earliest wake deadline then lowest id first.
    /// A measured long Step yields to a shorter Step whose token it would
    /// delay, or whose work is on time while all of its own work is late.
    /// Unmeasured and equal-length Steps never hold each other back.
    pub fn choose(self, contenders: &[Contender], held: &Runlists, now: u64) -> Choice {
        let dispatch = contenders.iter().enumerate().fold(0, |mask, (at, mine)| {
            let held_back = mine.step_ns != 0
                && contenders.iter().any(|other| {
                    other.step_ns != 0
                        && other.step_ns < mine.step_ns
                        && (other
                            .deadlines
                            .0
                            .is_some_and(|due| due < now.saturating_add(mine.step_ns))
                            || (mine.deadlines.1.is_none() && other.deadlines.1.is_some()))
                });
            mask | (u64::from(!held_back) << at)
        });
        let high = contenders
            .iter()
            .filter(|c| {
                self.priority
                    && c.class == Class::Latency
                    && usize::try_from(c.channel)
                        .ok()
                        .is_some_and(|at| held.get(at).is_some())
            })
            .min_by_key(|c| (c.waiting_deadline.unwrap_or(u64::MAX), c.id));
        let runlists = high.and_then(|high| {
            let at = high.channel as usize;
            let compute = |i| held.get(i).is_some_and(|l| l.engine == Engine::Compute);
            if !compute(at) || !(0..Runlists::MAX).any(|i| i != at && compute(i)) {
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
                        (b" deadline=", high.waiting_deadline.unwrap_or(0)),
                        (b" contenders=", contenders.len() as u64),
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
    fn contender(id: u64, class: Class, channel: i32, deadline: Option<u64>) -> Contender {
        Contender { id, class, channel, waiting_deadline: deadline, ..Contender::default() }
    }
    #[test]
    fn the_latency_instance_due_first_holds_the_high_runlist() {
        let held = Runlists::of([Channel::Compute; 4].into_iter());
        let batch = contender(1, Class::Batch, 0, Some(5));
        let chat = contender(2, Class::Latency, 1, None);
        let due = contender(3, Class::Latency, 2, Some(90));
        let later = contender(4, Class::Latency, 3, Some(120));
        let high = |all: &[Contender]| {
            let lists = Table::DEFAULT.choose(all, &held, 0).runlists.unwrap_or(held);
            (0..Runlists::MAX).find(|&at| lists.get(at).unwrap().priority == Priority::High)
        };
        assert_eq!(Table::DEFAULT.choose(&[batch], &held, 0).runlists, None);
        assert_eq!(high(&[batch, chat]), Some(1));
        assert_eq!(high(&[batch, chat, later, due]), Some(2));
        assert_eq!(high(&[chat, later]), Some(3));
        let twin = Contender { id: 9, channel: 3, ..due };
        assert_eq!(high(&[twin, due]), Some(2));
        assert_eq!(Table::DEFAULT.choose(&[], &held, 0).runlists, None);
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
        let copy = Contender { channel: 2, ..contender };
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
        let short = Contender { step_ns: 100, deadlines: (Some(now + 100), Some(now + 100)),
            ..contender(1, Class::Latency, 0, Some(1)) };
        let long = Contender { step_ns: 500, deadlines: (None, Some(now)),
            ..contender(2, Class::Batch, 1, None) };
        let pick = |short, long| Table::DEFAULT.choose(&[short, long], &held, now).dispatch;
        assert_eq!(pick(short, long), 0b01);
        let choice = Table::DEFAULT.choose(&[short, long], &held, now);
        assert_eq!(choice.runlists.unwrap().get(0).unwrap().priority, Priority::High);
        let later = Contender { deadlines: (Some(now + 600), Some(now + 600)), ..short };
        assert_eq!(pick(later, long), 0b11);
        assert_eq!(pick(Contender { step_ns: 0, ..short }, long), 0b11);
        assert_eq!(pick(short, Contender { step_ns: 0, ..long }), 0b11);
        assert_eq!(pick(short, Contender { step_ns: 100, ..long }), 0b11);
        let on_time = Contender { deadlines: (None, Some(now + 9_999)), ..short };
        let late = Contender { deadlines: (None, None), ..long };
        assert_eq!(pick(on_time, late), 0b01);
        assert_eq!(pick(on_time, long), 0b11);
        assert_eq!(pick(Contender { deadlines: (None, None), ..short }, late), 0b11);
        let off = Table { priority: false, ..Table::DEFAULT };
        assert_eq!(off.choose(&[short, long], &held, now).dispatch, 0b01);
    }
}
