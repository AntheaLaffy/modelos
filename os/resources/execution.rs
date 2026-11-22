// SPDX-License-Identifier: MIT
//! Shared device work and completion values. No allocator, owner loop, graph
//! scheduler or model admission lives here. A post borrows its retained plan.
use super::{Handle, Move, ObjectId};

/// Failure class of a core call; the control port maps each to an errno.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Error {
    /// An argument, field or admission failed validation.
    Invalid,
    /// The Handle names no current Request of that session.
    Stale,
    /// The declared envelope has no room for the reservation.
    Capacity,
    /// The Instance or Request is not in a lifecycle state that allows the call.
    State,
    /// The engine adapter reported failure.
    Engine,
    /// A fence outcome is uncertain; the reservation is retained until retried.
    Quarantined,
}
impl Error {
    /// A stable number for a serial log line. The class is what a reader
    /// matches; the number is the class's own order, never an errno.
    pub const fn code(self) -> u64 {
        self as u64
    }
}
/// A core call's result: `Error` on the failure classes above.
pub type Result<T> = core::result::Result<T, Error>;
/// Lifecycle of a Step. `Ready`, `Running` and `Draining` still own memory and
/// leases; `Complete`, `Cancelled` and `Failed` are drained; `Quarantined`
/// keeps every reservation until device recovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ready,
    Running,
    Draining,
    Complete,
    Cancelled,
    Failed(Error),
    Quarantined,
}

/// One Request's row in a Step: the slot it owns, the next token to emit and
/// the prompt span. `position < count` marks a prefill row, otherwise decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Work {
    pub handle: Handle,
    pub request: u32,
    pub position: u32,
    pub token: u32,
    pub count: u32,
}
/// A half-open interval of batch rows: `first` plus `count` rows, as a Cpu Op
/// indexes the batch. The sum must not overflow; append rejects it when it does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rows {
    pub first: u32,
    pub count: u32,
}
/// One same-Program cross-device dependency, carried by the Op that waits.
/// The private address is the producer flag's actual CPU alias in SYS memory; the consumer runs only
/// after that word reaches `value` with acquire ordering. The producer's side
/// is the existing external acquire packet (`launch::acquire_external_pushbuffer`),
/// so both directions of the rendezvous have one definition. `NONE` is the
/// no-dependency case, and is the only valid one with a zero address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Producer {
    pub(crate) address: u64,
    pub(crate) value: u32,
}
/// The other half of the rendezvous: what a CPU Op publishes when its output
/// is visible. A GPU consumer in the same Program acquires this word with
/// `launch::acquire_external_pushbuffer`, which is why the flag must stay
/// below 2^31 through the fenced window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Release {
    pub(crate) address: u64,
    pub(crate) value: u32,
}
impl Release {
    /// Build the publish flag for `value` from the word the Op will store to.
    /// Rejects a zero value, a misaligned or out-of-range address, and a word
    /// already at or past `value`.
    /// # Safety
    /// word is the ACTUAL CPU atomic alias of retained coherent storage, not
    /// its GPU VA. Retain it, its mapping and every cooperating data producer
    /// through drainage of all accepted Ops/Steps, including cancel/failure.
    /// Values stay in 0..2^31 with no reset/reuse through that fenced window.
    /// A Release has exactly one producer; its store publishes completion and
    /// cannot replace the Op's separately collected success/failure result.
    pub unsafe fn after_prepare(word: &core::sync::atomic::AtomicU32, value: u32) -> Result<Self> {
        let flag = Self {
            address: word.as_ptr() as u64,
            value,
        };
        flag.validate()?;
        let current = word.load(core::sync::atomic::Ordering::Acquire);
        if current >= value {
            return Err(Error::Invalid);
        }
        Ok(flag)
    }

    /// The no-publish flag: zero address and value, which `is_none` recognizes
    /// and `validate` accepts.
    pub const NONE: Self = Self {
        address: 0,
        value: 0,
    };
    /// True when this is the zero `NONE` value, the only valid flag with a zero
    /// address.
    pub fn is_none(&self) -> bool {
        self.address == 0 && self.value == 0
    }
    /// Same shape the acquire packet requires: aligned, in SYS memory,
    /// non-zero and below 2^31.
    pub fn validate(&self) -> Result<()> {
        if self.is_none() {
            return Ok(());
        }
        // The address is the word's CPU alias: canonical, which in the guest
        // is the kernel's direct map in the upper half (0xffff_8880_...).
        if self.address == 0
            || self.address & 3 != 0
            || !matches!(self.address >> 47, 0 | 0x1_ffff)
            || self.value == 0
            || self.value >= 1 << 31
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }
}
impl Producer {
    /// Build the wait flag for `value` from the word the producer will store
    /// to. Rejects a zero value, a misaligned or out-of-range address, and a
    /// word already at or past 2^31.
    /// # Safety
    /// word is the ACTUAL CPU atomic alias of retained coherent storage, not
    /// its GPU VA. Retain it, its mapping and every cooperating data producer
    /// through drainage of all accepted Ops/Steps, including cancel/failure.
    /// Values stay in 0..2^31 with no reset/reuse through that fenced window.
    /// A Release has exactly one producer; its store publishes completion and
    /// cannot replace the Op's separately collected success/failure result.
    pub unsafe fn after_prepare(word: &core::sync::atomic::AtomicU32, value: u32) -> Result<Self> {
        let flag = Self {
            address: word.as_ptr() as u64,
            value,
        };
        flag.validate()?;
        let current = word.load(core::sync::atomic::Ordering::Acquire);
        if current >= 1 << 31 {
            return Err(Error::Invalid);
        }
        Ok(flag)
    }

    /// The no-dependency flag: zero address and value, which `is_none`
    /// recognizes and `validate` accepts.
    pub const NONE: Self = Self {
        address: 0,
        value: 0,
    };
    /// True when this is the zero `NONE` value, the only valid flag with a zero
    /// address.
    pub fn is_none(&self) -> bool {
        self.address == 0 && self.value == 0
    }
    /// A flag a waiting Op can actually observe: four-byte aligned, below the
    /// SYS-memory limit, and non-zero - the acquire packet's circular GEQ
    /// compares against a consumed value, so zero means "no publish".
    pub fn validate(&self) -> Result<()> {
        if self.is_none() {
            return Ok(());
        }
        // The address is the word's CPU alias: canonical, which in the guest
        // is the kernel's direct map in the upper half (0xffff_8880_...).
        if self.address == 0
            || self.address & 3 != 0
            || !matches!(self.address >> 47, 0 | 0x1_ffff)
            || self.value == 0
            || self.value >= 1 << 31
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }
}
/// One network frame: the address the selected device queue reads or writes,
/// and its byte length.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub address: u64,
    pub bytes: u32,
}
/// The owner resolves programs, bindings and memory from current Instance
/// state and leases, never from a fixed Image layout or by this graph engine. Network frames may describe transmit or receive work as
/// defined by the selected device queue.
#[derive(Clone, Copy, Debug)]
pub enum Op<'a> {
    /// A recorded Program segment on a GPU device. The owner resolved
    /// `program` and `bindings` from current Instance state; their targets stay
    /// valid until the Op's fence.
    Gpu {
        program: u64,
        segment: u32,
        bindings: u64,
    },
    /// A kernel call on a CPU device, covering `rows` of the current batch.
    Cpu {
        kernel: u64,
        args: u64,
        rows: Rows,
        /// The GPU producer this CPU Op consumes, in the same recorded
        /// Program: a flag address and the value that means "the producer's
        /// output is visible". `Producer::NONE` means no cross-device
        /// dependency. The worker waits on the word before running, so the
        /// owner polls nothing in between.
        producer: Producer,
        /// The flag this Op publishes after its output is visible, so a GPU
        /// consumer in the same Program can acquire it. Zero means this Op
        /// publishes nothing. `release.value` is what the consumer waits for;
        /// the worker stores exactly that, with release ordering, after
        /// `kernels.run` returns.
        release: Release,
    },
    /// A relocation reserves both placements with ObjectMemory::begin_move;
    /// initialization uses copy_range with both existing object leases held.
    /// Keep the plan/leases through every copy, mapping and TLB fence. Drop
    /// the Step before committing a relocation or returning copy leases.
    Move { plan: &'a Move },
    /// Remove one drained object's translations. The mapping device retains
    /// the original pin until PTE publication and its actual MMU fence finish.
    Unmap {
        object: ObjectId,
        virtual_address: u64,
        bytes: u64,
    },
    /// Transmit or receive work, as the selected device queue defines it.
    Network { frames: &'a [Frame] },
}
/// Nonzero owner-issued Step ID, never reused while an old completion can arrive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ticket {
    pub step: u64,
    pub op: u16,
}
/// Outcome of a post: `Accepted` owes exactly one completion, `Busy` took
/// nothing and may be retried.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Posted {
    Accepted,
    Busy,
}
/// A finished Op, as the owner routes it from the device's ring. The ticket
/// must name a posted Op of this Step on that device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Completion {
    pub ticket: Ticket,
    /// Even a failed completion fences this Op and releases device ownership.
    pub result: Result<()>,
    /// Nanoseconds the device reports it was busy with this Op, or 0 when it
    /// reports none. Zero means "unknown", never "idle": a device that has no
    /// clock leaves it 0, and so does one that published no timestamp.
    pub busy_ns: u64,
}
/// All calls return promptly. Busy must accept nothing. A post/poll error can
/// leave ownership uncertain: the owner quarantines the affected Step(s).
/// post copies metadata into its queue; referenced buffers live until fenced.
pub trait Device {
    fn post(&mut self, ticket: Ticket, op: &Op<'_>, batch: &[Work]) -> Result<Posted>;
    fn poll(&mut self) -> Result<Option<Completion>>;
}

#[cfg(test)]
mod flag_address_tests {
    use super::*;
    #[test]
    fn flags_accept_canonical_cpu_aliases_in_either_half() {
        // A host test's words are low-half addresses; the guest's are the
        // kernel direct map in the upper half. Both are canonical.
        for (address, ok) in [
            (0x1000u64, true),
            (0xffff_8880_0010_0000, true),
            (0x0000_8000_0000_0000, false),
            (0xff00_0000_0000_0000, false),
            (0x1002, false),
        ] {
            let producer = Producer { address, value: 1 };
            let release = Release { address, value: 1 };
            assert_eq!(producer.validate().is_ok(), ok, "{address:#x}");
            assert_eq!(release.validate().is_ok(), ok, "{address:#x}");
        }
    }
}
