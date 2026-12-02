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
    /// The declared envelope has no room for the reservation.
    Capacity,
    /// The Instance or Request is not in a lifecycle state that allows the call.
    State,
    /// The engine adapter reported failure.
    Engine,
}
impl Error {
    /// A stable number for a serial log line. The class is what a reader
    /// matches; the number is the class's own order, never an errno.
    pub const fn code(self) -> u64 {
        self as u64
    }
}
/// The one conversion from a memory failure to a core-call failure.
impl From<super::Error> for Error {
    fn from(error: super::Error) -> Self {
        match error {
            super::Error::Invalid | super::Error::Missing => Self::Invalid,
            super::Error::Capacity | super::Error::NoSpace => Self::Capacity,
            super::Error::Busy => Self::State,
            super::Error::Uncertain => Self::Engine,
        }
    }
}
impl From<crate::gpu::Error> for Error {
    fn from(_: crate::gpu::Error) -> Self {
        Self::Invalid
    }
}
impl From<core::num::TryFromIntError> for Error {
    fn from(_: core::num::TryFromIntError) -> Self {
        Self::Capacity
    }
}
impl From<alloc::collections::TryReserveError> for Error {
    fn from(_: alloc::collections::TryReserveError) -> Self {
        Self::Capacity
    }
}
/// A core call's result: `Error` on the failure classes above.
pub type Result<T> = core::result::Result<T, Error>;
/// Lifecycle of a Step. `Ready`, `Running` and `Draining` still own memory and
/// leases; `Complete`, `Cancelled` and `Failed` are drained. A failure whose
/// accepted Ops never returned stays `Draining`, keeping every reservation
/// until the Instance is reset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ready,
    Running,
    Draining,
    Complete,
    Cancelled,
    Failed(Error),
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
/// A retained coherent CPU dependency word. A `Producer` wait may already be
/// satisfied; a `Release` must still be pending when its sole producer binds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Flag<const PUBLISHES: bool> {
    pub(crate) address: u64,
    pub(crate) value: u32,
}
pub type Producer = Flag<false>;
pub type Release = Flag<true>;
impl<const PUBLISHES: bool> Flag<PUBLISHES> {
    /// # Safety
    /// `word` is the actual aligned CPU atomic alias of retained coherent
    /// storage. Retain it and all producers/consumers through Step drainage.
    /// Values stay in 0..2^31 without reset or reuse until then. A release
    /// has one producer and never replaces the Op's collected result.
    pub unsafe fn after_prepare(word: &core::sync::atomic::AtomicU32, value: u32) -> Result<Self> {
        let flag = Self { address: word.as_ptr() as u64, value };
        let limit = if PUBLISHES { value } else { 1 << 31 };
        if word.load(core::sync::atomic::Ordering::Acquire) >= limit {
            return Err(Error::Invalid);
        }
        Ok(flag)
    }
    pub const NONE: Self = Self { address: 0, value: 0 };
    pub fn is_none(&self) -> bool {
        self.address == 0 && self.value == 0
    }
}
impl Producer {
    /// Whether the word has reached this value. The test is `>=`: a flag is
    /// monotonic and may pass the consumed value before anyone looks, the
    /// same circular GEQ a GPU acquire performs. `NONE` is always reached.
    pub(crate) fn reached(&self) -> bool {
        // Safety: `after_prepare` established a real atomic CPU alias that
        // stays retained through Step drainage.
        self.is_none() || unsafe {
            let value = (*(self.address as *const core::sync::atomic::AtomicU32))
                .load(core::sync::atomic::Ordering::Acquire);
            value < 1 << 31 && value >= self.value
        }
    }
}
impl Release {
    /// Store this value with release ordering, after the Op's output is
    /// visible, matching the acquire its consumer performs.
    pub(crate) fn publish(&self) {
        if self.is_none() {
            return;
        }
        // Safety: as `Producer::reached`.
        unsafe {
            (*(self.address as *const core::sync::atomic::AtomicU32))
                .store(self.value, core::sync::atomic::Ordering::Release);
        }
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
        /// dependency. The owner posts the Op only once the word reached it.
        producer: Producer,
        /// The flag this Op publishes after its output is visible, so a GPU
        /// consumer in the same Program can acquire it. Zero means this Op
        /// publishes nothing. `release.value` is what the consumer waits for;
        /// the owner stores it when the Op completes.
        release: Release,
    },
    /// A relocation reserves both placements with ObjectMemory::begin_move;
    /// initialization uses copy_range with both existing object leases held.
    /// Keep the plan/leases through every copy, mapping and TLB fence. Drop
    /// the Step before committing a relocation or returning copy leases. The
    /// plan's flags gate the copy on its producer and publish its release.
    Move { plan: &'a Move },
    /// Transmit or receive work, as the selected device queue defines it.
    Network { frames: &'a [Frame] },
    /// Map the batch's slots in the GPU MMU. It completes once every map's
    /// MMU fence has; nothing uses a slot's VA before that.
    Map { batch: SlotBatch },
    /// Unmap the batch's slots and release their VA and backing, last slot
    /// first. It completes once every unmap's MMU fence has.
    Unmap { batch: SlotBatch },
}
/// The Image slots of one array a Map names: an optional first slot, then the
/// run `start..end`. The owner keeps the array stationary and untouched until
/// the Op's completion.
#[derive(Clone, Copy, Debug)]
pub struct SlotBatch {
    slots: *mut crate::image::activation::retirement::Allocation,
    head: Option<usize>,
    start: usize,
    end: usize,
    /// Further slots below 64, one bit each.
    mask: u64,
}
impl SlotBatch {
    /// # Safety
    /// `slots` has an element at every index of `start..end`, each a distinct
    /// live slot nothing else touches until the Op completes.
    pub(crate) unsafe fn new(
        slots: *mut crate::image::activation::retirement::Allocation,
        start: usize,
        end: usize,
    ) -> Self {
        Self { slots, head: None, start, end, mask: 0 }
    }
    /// The same batch with slot `head` before its run, under the same contract.
    pub(crate) fn headed(mut self, head: usize) -> Self {
        self.head = Some(head);
        self
    }
    /// The slots at `indices` (each below 64) as one batch, under the same contract.
    pub(crate) unsafe fn of(
        slots: *mut crate::image::activation::retirement::Allocation,
        indices: impl Iterator<Item = usize>,
    ) -> Self {
        Self { slots, head: None, start: 0, end: 0, mask: indices.fold(0, |m, i| m | 1 << i) }
    }
    pub(crate) fn parts(
        &self,
    ) -> (
        *mut crate::image::activation::retirement::Allocation,
        impl DoubleEndedIterator<Item = usize> + Clone,
    ) {
        let mask = self.mask;
        (
            self.slots,
            self.head
                .into_iter()
                .chain(self.start..self.end)
                .chain((0..64).filter(move |i| mask >> i & 1 == 1)),
        )
    }
}
impl Op<'_> {
    /// The flag this Op waits for before the owner posts it, and the flag
    /// the owner publishes once it completes, failed or not.
    pub(crate) fn flags(&self) -> (Producer, Release) {
        match *self {
            Op::Cpu { producer, release, .. } => (producer, release),
            Op::Move { plan } => plan.flags(),
            _ => (Producer::NONE, Release::NONE),
        }
    }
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
/// leave ownership uncertain: the owner resets the Instance.
/// post copies metadata into its queue; referenced buffers live until fenced.
pub trait Device {
    fn post(&mut self, ticket: Ticket, op: &Op<'_>, batch: &[Work]) -> Result<Posted>;
    fn poll(&mut self) -> Result<Option<Completion>>;
}

#[cfg(test)]
mod conversion_tests {
    use super::Error as Call;
    use crate::memory::Error as Memory;
    #[test]
    fn a_failure_crosses_the_boundary_as_its_class() {
        for (memory, call) in [
            (Memory::Invalid, Call::Invalid),
            (Memory::Missing, Call::Invalid),
            (Memory::Capacity, Call::Capacity),
            (Memory::NoSpace, Call::Capacity),
            (Memory::Busy, Call::State),
            (Memory::Uncertain, Call::Engine),
        ] {
            assert_eq!(Call::from(memory), call, "{memory:?}");
        }
        assert_eq!(Call::from(crate::gpu::Error::Bounds), Call::Invalid);
        assert_eq!(Call::from(u8::try_from(300u32).unwrap_err()), Call::Capacity);
        let mut huge = alloc::vec::Vec::<u64>::new();
        assert_eq!(Call::from(huge.try_reserve(usize::MAX).unwrap_err()), Call::Capacity);
    }
    #[test]
    fn question_mark_converts_a_memory_failure_into_a_core_call_failure() {
        fn call(memory: crate::memory::Result<()>) -> super::Result<()> {
            memory?;
            Ok(())
        }
        assert_eq!(call(Err(Memory::Busy)), Err(Call::State));
        assert_eq!(call(Ok(())), Ok(()));
    }
}
