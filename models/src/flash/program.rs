// SPDX-License-Identifier: MIT
//! Original kernel arguments and bindings for the shared device recorder.
//! Graph lowering writes into the caller's OS Sequence; sealing, installation,
//! submission and slot ownership belong to the common Program path.
use super::Model;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::gpu::{self, program::{Step, Sequence}};

/// The one registry the activation built: `image::modules`'s entries and
/// functions over this Image's uploaded modules, in published program order.
pub use modelos_core::image::modules::{Entry, Registry};

/// Original entry and binding annotations carried by the common OS Step.
pub(super) type Command<'a> = Step<'a, (
    &'a Entry<'a>, Option<gpu::launch::Cluster>,
    &'a [(&'a modelos_core::image::BankBinding<'a>, u32, u32, &'a [usize])],
    &'a [RowPatch],
)>;
/// Values read from the owner's current contiguous row groups at binding.
#[derive(Clone, Copy)]
pub(super) enum RowValue { First, Local, ActiveRows, PairRows, Active }
#[derive(Clone, Copy)]
pub(super) struct RowPatch {
    pub offset: usize,
    pub row: u32,
    pub value: RowValue,
    pub scale: u64,
}
pub(super) fn copy_range<'a>(
    source: MappedRange<'a>,
    destination: MappedRange<'a>,
    sequence: &mut Sequence<'_>,
    patch: Option<usize>,
) -> gpu::Result<gpu::program::CopySlot> {
    sequence.copy(
        source.address(),
        destination.address(),
        source.bytes() as u32,
        None, patch,
    )
}

impl Model<'_> {
    /// Resolve a prompt role through its published Registry ordinal.
    pub(super) fn entry<'a>(&self, registry: Registry<'a>, index: u32) -> gpu::Result<&'a Entry<'a>> {
        registry.entries.get(self.prompt.program_ordinal(index) as usize).ok_or(gpu::Error::Missing)
    }
}
