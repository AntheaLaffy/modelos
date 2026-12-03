// SPDX-License-Identifier: MIT
//! Original kernel arguments and bindings for the shared device recorder.
//! Graph lowering writes into the caller's OS Sequence; sealing, installation,
//! submission and slot ownership belong to the common Program path.
use super::Model;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::gpu::{self, program::{Launch, Sequence}};
type Result<T> = gpu::Result<T>;

/// The one registry the activation built: `image::modules`'s entries and
/// functions over this Image's uploaded modules. A Flash kernel's entry is the
/// one whose source is `Model::kernel_binding`'s record for it.
pub use modelos_core::image::modules::{Entry, Function, Registry};

/// One already-qualified original invocation, consumed immediately by the
/// sole device recorder. Architecture modules construct it; it is not an
/// alternate generic request graph or a device implementation.
pub(super) struct Call<'a> {
    pub entry: &'a Entry<'a>,
    pub parameters: &'a [u8],
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
    pub cluster: Option<gpu::launch::Cluster>,
    /// Explicit state-pointer parameters in the original kernel ABI.
    pub state: &'a [(&'a modelos_core::image::BankBinding<'a>, u32, &'a [usize])],
    pub patches: &'a [RowPatch],
}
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
impl<'a> Call<'a> {
    pub(super) fn patch(mut self, patches: &'a [RowPatch]) -> Self { self.patches = patches; self }
    pub(super) fn state(mut self, state: &'a [(&'a modelos_core::image::BankBinding<'a>, u32, &'a [usize])]) -> Self {
        self.state = state;
        self
    }
    pub(super) fn new<const N: usize>(frame: &'a Launch<N>, entry: &'a Entry<'a>, grid: [u32; 3]) -> Self {
        Self::with(frame, entry, grid, [256, 1, 1], 0)
    }
    pub(super) fn with<const N: usize>(
        frame: &'a Launch<N>, entry: &'a Entry<'a>,
        grid: [u32; 3], block: [u32; 3], shared: u32,
    ) -> Self {
        Self { entry, grid, block, shared, cluster: None, state: &[], patches: &[], parameters: frame.bytes() }
    }
}

pub(super) fn copy_range<'a>(
    source: MappedRange<'a>,
    destination: MappedRange<'a>,
    sequence: &mut Sequence<'_>,
) -> gpu::Result<gpu::program::CopySlot> {
    sequence.copy(
        source.address(),
        destination.address(),
        u32::try_from(source.bytes()).map_err(|_| gpu::Error::Bounds)?,
        None,
    )
}

impl Model<'_> {
    /// Bind an Image table's ordinal before a Call enters the recorder.
    pub(super) fn entry<'a>(&self, registry: Registry<'a>, index: u32) -> Result<&'a Entry<'a>> {
        let source = self.kernel_binding(index).map_err(|_| gpu::Error::Invalid)?.ok_or(gpu::Error::Missing)?;
        registry.find(|s| s == source)
    }
}
