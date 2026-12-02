// SPDX-License-Identifier: MIT
//! Original kernel arguments and bindings for the shared device recorder.
//! Graph lowering writes into the caller's OS Sequence; sealing, installation,
//! submission and slot ownership belong to the common Program path.
use super::Model;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::gpu::{self, program::Sequence};
type Result<T> = gpu::Result<T>;

/// The one registry the activation built: `image::modules`'s entries and
/// functions over this Image's uploaded modules. A Flash kernel's entry is the
/// one whose source is `Model::kernel_binding`'s record for it.
pub use modelos_core::image::modules::{Entry, Function, Registry};

/// One already-qualified original invocation, consumed immediately by the
/// sole device recorder. Architecture modules construct it; it is not an
/// alternate generic request graph or a device implementation.
pub(super) struct Call<'a> {
    pub index: u32,
    pub parameters: &'a [u8],
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
    pub cluster: Option<gpu::launch::Cluster>,
    /// Explicit state-pointer parameters in the original kernel ABI.
    pub state: Option<(&'a modelos_core::image::BankBinding<'a>, &'a [usize])>,
}
impl<'a> Call<'a> {
    pub(super) fn state(mut self, bank: &'a modelos_core::image::BankBinding<'a>, parameters: &'a [usize]) -> Self {
        self.state = Some((bank, parameters));
        self
    }
}
pub(super) type Arguments = ArgumentBytes<256>;
/// Encoded original CUDA arguments, including scalar alignment and padding.
pub struct ArgumentBytes<const N: usize = 256> {
    bytes: [u8; N],
    used: usize,
}
impl<const N: usize> ArgumentBytes<N> {
    pub fn bytes(&self) -> &[u8] {
        &self.bytes[..self.used]
    }
    pub(super) fn new() -> Self {
        Self {
            bytes: [0; N],
            used: 0,
        }
    }
    pub(super) fn wide(&mut self, v: u64) {
        self.used = (self.used + 7) & !7;
        self.bytes[self.used..self.used + 8].copy_from_slice(&v.to_le_bytes());
        self.used += 8;
    }
    pub(super) fn byte(&mut self, v: u8) {
        self.bytes[self.used] = v;
        self.used += 1;
    }
    pub(super) fn word(&mut self, v: u32) {
        self.used = (self.used + 3) & !3;
        self.bytes[self.used..self.used + 4].copy_from_slice(&v.to_le_bytes());
        self.used += 4;
    }
    pub(super) fn call(&self, index: u32, grid: [u32; 3]) -> Call<'_> {
        self.call_with(index, grid, [256, 1, 1], 0)
    }
    pub(super) fn call_with(
        &self,
        index: u32,
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
    ) -> Call<'_> {
        Call {
            index,
            grid,
            block,
            shared,
            cluster: None,
            state: None,
            parameters: &self.bytes[..self.used],
        }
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

impl<'image> Model<'image> {
    /// One invocation of prompt kernel `call.index`: the entry is the one
    /// whose source is that kernel's own binding record. Vocabulary aliases
    /// can share an identical admitted code mapping and constant template.
    pub(super) fn record_call(
        &self,
        registry: Registry<'_>,
        sequence: &mut Sequence<'_>,
        call: Call<'_>,
    ) -> Result<()> {
        let source = self
            .kernel_binding(call.index)
            .map_err(|_| gpu::Error::Invalid)?
            .ok_or(gpu::Error::Missing)?;
        registry
            .find(|s| s == source)?
            .launch(sequence, call.parameters, call.grid, call.block, call.shared, call.cluster)
    }

}
