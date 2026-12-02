// SPDX-License-Identifier: MIT
//! Original kernel arguments and bindings for the shared device recorder.
//! The graph compiler returns OS Recording and Storage values; installation,
//! submission and slot ownership belong to the OS Program binder.
use super::Model;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{
        self,
        page_tables::Mapping,
        program::{CoherentFlag, Sequence},
    },
};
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
}
/// Encoded original CUDA arguments, including scalar alignment and padding.
pub struct Parameters<const N: usize = 256>(pub(super) ArgumentBytes<N>);
impl<const N: usize> Parameters<N> {
    pub fn bytes(&self) -> &[u8] {
        &self.0.bytes[..self.0.used]
    }
    pub(super) fn call_with(
        &self,
        role: u32,
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
    ) -> Call<'_> {
        self.0.call_with(role, grid, block, shared)
    }
}

pub(super) type Arguments = ArgumentBytes<256>;
pub(super) struct ArgumentBytes<const N: usize> {
    bytes: [u8; N],
    used: usize,
}
impl<const N: usize> ArgumentBytes<N> {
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
            parameters: &self.bytes[..self.used],
        }
    }
}

pub(super) fn locate<'a>(
    maps: &[&'a Mapping],
    address: u64,
    bytes: u64,
) -> Result<MappedRange<'a>> {
    let mut found = None;
    for &m in maps {
        if address >= m.virtual_address() {
            let off = address - m.virtual_address();
            if off < m.bytes() && bytes <= m.bytes() - off {
                if found.is_some() {
                    return Err(gpu::Error::Invalid);
                }
                found = Some(MappedRange::new(m, off, bytes));
            }
        }
    }
    found.ok_or(gpu::Error::Missing)
}
pub(super) fn copy_range<'a>(
    source: MappedRange<'a>,
    destination: MappedRange<'a>,
    sequence: &mut Sequence<'_>,
) -> gpu::Result<()> {
    let destination = destination.head(source.bytes())?;

    sequence.copy(
        source.address(),
        destination.address(),
        u32::try_from(source.bytes()).map_err(|_| gpu::Error::Bounds)?,
        None,
    ).map(|_| ())
}

impl<'image> Model<'image> {
    /// Borrow the selected bank through its original mapped owner.
    pub(super) fn bank_operand<'a>(
        &self,
        bank: &'a modelos_core::image::BankBinding<'a>,
        canonical: u64,
        bytes: u64,
    ) -> Result<MappedRange<'a>> {
        bank.range(canonical, bytes)
            .map_err(|_| gpu::Error::Invalid)
    }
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

/// A device semaphore over a Live flag in this Program's operands: the GPU
/// acquires `value` there, which the walk writes after its step's rows.
pub(super) fn flag_of<'m>(operands: &[&'m Mapping], va: u64, value: u32) -> gpu::Result<CoherentFlag<'m>> {
    let mapping = operands
        .iter()
        .copied()
        .find(|m| va >= m.virtual_address() && va - m.virtual_address() + 4 <= m.bytes())
        .ok_or(gpu::Error::Invalid)?;
    let range = MappedRange::new(mapping, va - mapping.virtual_address(), 4);
    let cpu = super::runtime::ram_view(operands, va, 4).map_err(|_| gpu::Error::Invalid)?;
    // Safety: the Live flag is SYS-coherent RAM in this Program's operands,
    // which the slot keeps mapped through every round; the walk is its one
    // producer and writes it after its rows.
    unsafe { CoherentFlag::after_prepare(range, &*cpu.cast::<core::sync::atomic::AtomicU32>(), value) }
}
