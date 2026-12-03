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
    pub entry: &'a Entry<'a>,
    pub parameters: &'a [u8],
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
    pub cluster: Option<gpu::launch::Cluster>,
    /// Explicit state-pointer parameters in the original kernel ABI.
    pub state: Option<(&'a modelos_core::image::BankBinding<'a>, &'a [usize])>,
    pub row: Option<u32>,
    pub patches: &'a [RowPatch],
}
/// Values read from the owner's current contiguous row groups at binding.
#[derive(Clone, Copy)]
pub(super) enum RowValue { First, Local, ActiveRows, PairRows, Active, State }
#[derive(Clone, Copy)]
pub(super) struct RowPatch {
    pub offset: usize,
    pub row: u32,
    pub value: RowValue,
    pub scale: u64,
}
impl<'a> Call<'a> {
    pub(super) fn record(self, sequence: &mut Sequence<'_>) -> Result<()> {
        self.entry.launch(sequence, self.parameters, self.grid, self.block, self.shared, self.cluster)
    }
    pub(super) fn row(mut self, row: u32) -> Self { self.row = Some(row); self }
    pub(super) fn patch(mut self, patches: &'a [RowPatch]) -> Self { self.patches = patches; self }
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
    pub(super) fn call<'a>(&'a self, entry: &'a Entry<'a>, grid: [u32; 3]) -> Call<'a> {
        self.call_with(entry, grid, [256, 1, 1], 0)
    }
    pub(super) fn call_with<'a>(
        &'a self,
        entry: &'a Entry<'a>,
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
    ) -> Call<'a> {
        Call {
            entry,
            grid, block, shared,
            cluster: None, state: None, row: None, patches: &[],
            parameters: self.bytes(),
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

impl Model<'_> {
    pub(super) fn entry_role<'a>(&self, registry: Registry<'a>, symbol: &str) -> Result<&'a Entry<'a>> {
        for index in 0..self.prompt().kernels() {
            if let Some(kernel) = self.prompt().kernel(index).map_err(|_| gpu::Error::Invalid)? {
                if kernel.name.contains(symbol) {
                    let source = self.graph_program(kernel.module, false, kernel.name.as_bytes()).map_err(|_| gpu::Error::Invalid)?;
                    return registry.find(|s| s == source);
                }
            }
        }
        Err(gpu::Error::Missing)
    }
    /// Bind an Image table's ordinal before a Call enters the recorder.
    pub(super) fn entry<'a>(&self, registry: Registry<'a>, index: u32) -> Result<&'a Entry<'a>> {
        let source = self.kernel_binding(index).map_err(|_| gpu::Error::Invalid)?.ok_or(gpu::Error::Missing)?;
        registry.find(|s| s == source)
    }
}
