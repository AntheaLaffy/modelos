// SPDX-License-Identifier: MIT
//! Instance workload classes and the table consumed at channel activation.
//! A table update never relabels or revokes an already bound/accepted channel.
use crate::gpu::runlist::Priority;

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

#[cfg(test)]
mod tests {
    use super::*;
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
