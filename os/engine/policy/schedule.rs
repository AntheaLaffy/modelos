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

/// One Instance bound to a compute channel, as the priority policy reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Contender {
    pub id: u64,
    pub class: Class,
    /// The earliest deadline of a request waiting for it, on the owner clock
    /// (`Instance::waiting_deadline`), when one carries one.
    pub deadline: Option<u64>,
}

/// The policy's decision: the Instance whose channel's runlist is High, and
/// the compute preemption mode of the High and of the Low runlists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Choice {
    pub high: u64,
    pub high_preemption: Preemption,
    pub low_preemption: Preemption,
}

impl Table {
    /// Which contender holds the High runlist (experiments.md RQ3: a
    /// latency-bound model beside a batch one). Only a Latency Instance
    /// does; among several, the one whose waiting request is due first, one
    /// with no waiting deadline after every one that has one, then the lower
    /// id. Priority disabled, or no Latency contender: no choice, and the
    /// posted schedule stays.
    ///
    /// The modes are the two the controls encode (`Runlists::controls`).
    /// With compute preemption the Low runlist yields the SM to the holder's
    /// Step at a CTA boundary, and the High runlist keeps CTA as well, so a
    /// timeslice to the Low runlist never waits out a whole Step; without it
    /// both run to their fences (WFI), as the initial schedule then posts.
    pub fn choose(self, contenders: &[Contender]) -> Option<Choice> {
        if !self.priority {
            return None;
        }
        let high = contenders
            .iter()
            .filter(|c| c.class == Class::Latency)
            .min_by_key(|c| (c.deadline.unwrap_or(u64::MAX), c.id))?;
        let mode = if self.preemption {
            Preemption::Cta
        } else {
            Preemption::Fence
        };
        Some(Choice {
            high: high.id,
            high_preemption: mode,
            low_preemption: mode,
        })
    }
}

/// The schedule a choice makes of the held runlists when the holder's
/// channel is on the compute list `at`: that list High, every other compute
/// list Low, each with its mode; copy lists keep theirs. None when `at` is no
/// compute list, or no other compute list exists to rank it against.
pub fn plan(choice: Choice, at: usize, held: &Runlists) -> Option<Runlists> {
    let compute = |i: usize| held.get(i).is_some_and(|l| l.engine == Engine::Compute);
    if !compute(at) || !(0..Runlists::MAX).any(|i| i != at && compute(i)) {
        return None;
    }
    let lists = held.with_priority(|i| {
        if i == at {
            Priority::High
        } else {
            Priority::Low
        }
    });
    Some(lists.with_preemption(|i| {
        Some(if i == at {
            choice.high_preemption
        } else {
            choice.low_preemption
        })
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_latency_instance_due_first_holds_the_high_runlist() {
        let batch = Contender {
            id: 1,
            class: Class::Batch,
            deadline: Some(5),
        };
        let chat = Contender {
            id: 2,
            class: Class::Latency,
            deadline: None,
        };
        let due = Contender {
            id: 3,
            class: Class::Latency,
            deadline: Some(90),
        };
        let later = Contender {
            id: 4,
            class: Class::Latency,
            deadline: Some(120),
        };
        let cta = |high| {
            Some(Choice {
                high,
                high_preemption: Preemption::Cta,
                low_preemption: Preemption::Cta,
            })
        };
        // A Batch Instance never holds High, even with the earliest deadline.
        assert_eq!(Table::DEFAULT.choose(&[batch]), None);
        assert_eq!(Table::DEFAULT.choose(&[batch, chat]), cta(2));
        // The waiting request due first wins; no deadline sorts after one.
        assert_eq!(Table::DEFAULT.choose(&[batch, chat, later, due]), cta(3));
        assert_eq!(Table::DEFAULT.choose(&[chat, later]), cta(4));
        // Equal deadlines: the lower id.
        let twin = Contender { id: 9, ..due };
        assert_eq!(Table::DEFAULT.choose(&[twin, due]), cta(3));
        assert_eq!(Table::DEFAULT.choose(&[]), None);
        let off = Table {
            priority: false,
            ..Table::DEFAULT
        };
        assert_eq!(off.choose(&[chat, due]), None, "no-runlist-priority");
        let wfi = Table {
            preemption: false,
            ..Table::DEFAULT
        };
        assert_eq!(
            wfi.choose(&[batch, chat]),
            Some(Choice {
                high: 2,
                high_preemption: Preemption::Fence,
                low_preemption: Preemption::Fence,
            }),
            "no-compute-preemption"
        );
    }
    #[test]
    fn the_holders_compute_list_becomes_high_and_the_other_low() {
        use crate::gpu::channel::Engine as Channel;
        // The order's lists: compute 0 Low, compute 1 High, two copy lists.
        let held = Runlists::of(
            [
                Channel::Compute,
                Channel::Compute,
                Channel::Copy,
                Channel::Copy,
            ]
            .into_iter(),
        );
        let choice = Choice {
            high: 7,
            high_preemption: Preemption::Cta,
            low_preemption: Preemption::Cta,
        };
        let moved = plan(choice, 0, &held).unwrap();
        assert_eq!(moved.get(0).unwrap().priority, Priority::High);
        assert_eq!(moved.get(1).unwrap().priority, Priority::Low);
        for at in 2..4 {
            assert_eq!(moved.get(at), held.get(at), "copy lists keep theirs");
        }
        // Already High with the same modes: the plan is the held schedule.
        assert_eq!(plan(choice, 1, &held), Some(held));
        let wfi = Choice {
            high_preemption: Preemption::Fence,
            low_preemption: Preemption::Fence,
            ..choice
        };
        let fenced = plan(wfi, 1, &held).unwrap();
        assert_eq!(fenced.get(0).unwrap().preemption, Preemption::Fence);
        assert_eq!(fenced.get(1).unwrap().preemption, Preemption::Fence);
        assert_ne!(fenced, held);
        // A copy list, or a lone compute list, has nothing to rank against.
        assert_eq!(plan(choice, 2, &held), None);
        let lone = Runlists::of([Channel::Compute, Channel::Copy].into_iter());
        assert_eq!(plan(choice, 0, &lone), None);
    }
    #[test]
    fn explicit_classes_and_priority_ablation_produce_the_binding_table() {
        assert_eq!(Table::DEFAULT.priority(Class::Latency), Priority::High);
        assert_eq!(Table::DEFAULT.priority(Class::Batch), Priority::Low);
        let off = Table {
            priority: false,
            ..Table::DEFAULT
        };
        for class in [Class::Latency, Class::Batch] {
            assert_eq!(off.priority(class), Priority::Low);
        }
        let no_preemption = Table {
            preemption: false,
            ..Table::DEFAULT
        };
        assert_eq!(no_preemption.priority(Class::Latency), Priority::High);
    }
}
