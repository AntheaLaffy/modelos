// SPDX-License-Identifier: MIT
//! Original Flash invocations -> same retained device Program and Engine Op.
//! Architecture stages share this recorder; the composed path completes a
//! whole forward through it (`runtime/prompt.rs`). No owner loop, allocator,
//! transport, GPU arithmetic or Commit.
use super::Model;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    engine::Op,
    gpu::{
        self,
        execution::{Key, Submission},
        page_tables::Mapping,
        program::{CoherentFlag, CopyOperands, CopySlot, Recording, Sequence, Storage},
    },
    Work,
};
type Result<T> = gpu::Result<T>;

/// The one registry the activation built: `image::modules`'s entries and
/// functions over this Image's uploaded modules. A Flash kernel's entry is the
/// one whose source is `Model::kernel_binding`'s record for it.
pub use modelos_core::image::modules::{Entry, Function, Registry};

pub struct Program<'a, 'image> {
    _model: &'a Model<'image>,
    pub(super) exchange: Option<[&'a Mapping; 2]>,
    registry: Registry<'a>,
    pub(super) storage: Storage<'a>,
    recording: Recording,
    key: Key,
    operands: &'a [&'a Mapping],
    /// Token and raw-residual COPY ports emitted by the original MTP lowering.
    pub(super) mtp_inputs: [Option<(CopySlot, MappedRange<'a>)>; 2],
}
impl<'a, 'image> Program<'a, 'image> {
    pub fn release(&self) -> u64 {
        self.storage.signal.address()
    }
    pub fn recording(&self) -> Recording {
        self.recording
    }
    pub fn descriptor_bytes(&self) -> &[u8] {
        &self.storage.descriptor_bytes[..self.recording.bytes]
    }
    pub fn push_words(&self) -> &[u32] {
        &self.storage.push_words[..self.recording.words]
    }
    /// The enclosing model round may append this Op to its SAME open Step after
    /// the actual input producers. This does not create a host post/wait loop.
    pub fn op(&self) -> Op<'static> {
        Op::Gpu {
            program: self.key.program,
            segment: self.key.segment,
            bindings: self.key.bindings,
        }
    }
    /// Rebind the recorded MTP inputs without lowering any kernels again.
    ///
    /// # Safety
    /// Every prior reader of this Program completed. The actual token and
    /// residual producers completed or are ordered before their readers by
    /// this same Step. Retain their Mapping/source leases through drainage;
    /// exclude unrelated command writers and preserve this bank and context.
    /// Every other recorded kernel argument remains valid for this input row.
    pub(crate) unsafe fn rebind_mtp_inputs(
        &mut self,
        token: MappedRange<'a>,
        residual: MappedRange<'a>,
    ) -> Result<()> {
        let [(token_port, token_destination), (residual_port, residual_destination)] = [
            self.mtp_inputs[0].ok_or(gpu::Error::Invalid)?,
            self.mtp_inputs[1].ok_or(gpu::Error::Invalid)?,
        ];
        let sources = [
            token.head(token_destination.bytes())?,
            residual.head(residual_destination.bytes())?,
        ];
        let destinations = [token_destination, residual_destination];

        // Validate both source leases and all physical aliases before touching
        // either COPY. The immutable destinations were checked at recording.

        let patch = |port, source: MappedRange<'_>, destination: MappedRange<'_>| {
            Ok::<_, gpu::Error>((
                port,
                CopyOperands {
                    source: source.address(),
                    destination: destination.address(),
                    bytes: u32::try_from(destination.bytes()).map_err(|_| gpu::Error::Bounds)?,
                },
            ))
        };
        let patches = [
            patch(token_port, sources[0], destinations[0])?,
            patch(residual_port, sources[1], destinations[1])?,
        ];
        CopySlot::patch(&patches, self.storage.push_words)?;
        Ok(())
    }
    /// Keep only these recorded commands; the rest of the same charged arena
    /// can record another shape without overwriting any retained reader.
    /// # Safety
    /// This is an unposted recording in a coherent command pool. signal_cpu
    /// aliases the whole signal span; the spare suffix has no prior readers.
    pub(super) unsafe fn retain_commands(mut self) -> (Self, Option<Storage<'a>>) {
        let descriptor_end = self.recording.bytes.next_multiple_of(256)
            .min(self.storage.descriptor_bytes.len());
        let push_end = self.recording.words.next_multiple_of(4)
            .min(self.storage.push_words.len());
        if descriptor_end == self.storage.descriptor_bytes.len()
            || push_end == self.storage.push_words.len() || self.storage.signal.bytes() < 8
        {
            return (self, None);
        }
        let (descriptors, spare_descriptors) = core::mem::take(&mut self.storage.descriptor_bytes)
            .split_at_mut(descriptor_end);
        let (push, spare_push) = core::mem::take(&mut self.storage.push_words).split_at_mut(push_end);
        let signal = self.storage.signal;
        let spare = Storage {
            descriptors: self.storage.descriptors.sub(descriptor_end as u64, spare_descriptors.len() as u64).unwrap(),
            descriptor_source: None,
            descriptor_bytes: spare_descriptors,
            push: self.storage.push.sub(push_end as u64 * 4, spare_push.len() as u64 * 4).unwrap(),
            push_words: spare_push,
            signal: signal.sub(4, signal.bytes() - 4).unwrap(),
            signal_cpu: unsafe { &*(self.storage.signal_cpu as *const core::cell::UnsafeCell<u32>).add(1) },
            value: self.storage.value,
            windows: gpu::entry::DriverWindows { shared: self.storage.windows.shared, local: self.storage.windows.local },
            local: self.storage.local,
            timing: None,
            initialize_context: self.storage.initialize_context,
        };
        self.storage.descriptors = self.storage.descriptors.head(descriptor_end as u64).unwrap();
        self.storage.descriptor_bytes = descriptors;
        self.storage.push = self.storage.push.head(push_end as u64 * 4).unwrap();
        self.storage.push_words = push;
        self.storage.signal = signal.head(4).unwrap();
        (self, Some(spare))
    }
    /// The staging this Program was recorded into, for the next round.
    pub fn into_storage(self) -> Storage<'a> {
        self.storage
    }
    /// # Safety
    /// Publish the complete staged bytes through real coherent aliases or a
    /// completed upload. signal_cpu is the exact coherent signal alias. All
    /// inputs are initialized before their first reader. With an exchange,
    /// the SAME Step contains the cooperating CPU producer Op, whose H-gated
    /// writes are system-visible before X and whose success result is separately
    /// collected. X supplies ordering only, never CPU success or Op completion.
    /// Exclude unrelated writers; retain every producer/consumer and mapping
    /// until that whole Step drains, even after cancellation or failure. An
    /// owner that keeps this Program until its Step drains borrows only the
    /// retained mappings and the staging's own coherent signal, never this
    /// value.
    pub unsafe fn submission<'b>(
        &self,
        mappings: &'b [&'b Mapping],
    ) -> modelos_core::Result<Submission<'b>>
    where
        'a: 'b,
    {
        for required in [
            self.storage.descriptors.mapping(),
            self.storage.push.mapping(),
            self.storage.signal.mapping(),
        ]
        .into_iter()
        .chain(self.registry.code_mappings())
        .chain(self.operands.iter().copied())
        {
            if !mappings.iter().any(|m| core::ptr::eq(*m, required)) {
                return Err(modelos_core::Error::Invalid);
            }
        }
        if let Some(flags) = self.exchange {
            for mapping in flags {
                if !mappings.iter().any(|m| core::ptr::eq(*m, mapping)) {
                    return Err(modelos_core::Error::Invalid);
                }
            }
        }
        // Passed-through packets may contain compute without contributing to
        // the composed kernel count. Only an entirely copy-only recording can
        // use an inherited copy context; mixed Programs keep the compute role.
        let publish = if self.recording.kernels == 0
            && self.recording.roots == 0
            && self.recording.packets == 0
        {
            Submission::copy
        } else {
            Submission::new
        };
        let submission = publish(
            self.key,
            self.storage
                .push
                .commands(0, self.recording.words)
                .map_err(|_| modelos_core::Error::Invalid)?,
            self.storage.signal_cpu,
            self.storage.value,
            mappings,
        );
        // The recording carries the CAB5 reports, so the device's busy time
        // reaches the round profile.
        Ok(match self.storage.timing {
            Some(timing) => unsafe { submission.with_timing(timing) },
            None => submission,
        })
    }
}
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
) -> gpu::Result<CopySlot> {
    let destination = destination.head(source.bytes())?;

    sequence.copy(
        source.address(),
        destination.address(),
        u32::try_from(source.bytes()).map_err(|_| gpu::Error::Bounds)?,
        None,
    )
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
    /// All architecture stages and ordered copies share this recorder and
    /// retained Program. There is no separate streaming graph or submit loop.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_sequence<'a>(
        &'a self,
        registry: Registry<'a>,
        storage: &mut Option<Storage<'a>>,
        key: Key,
        batch: &[Work],
        operands: &'a [&'a Mapping],
        encode: impl FnOnce(&mut Sequence<'_>) -> Result<()>,
    ) -> Result<Program<'a, 'image>> {
        // The functions are exactly this Image's three import providers, each
        // once, as `Model::import_binding` names them.
        let (a, b) = self.prompt().symbol_modules();
        for (module, name) in [
            (a, "vprintf"),
            (a, "__assertfail"),
            (b, "__cuda_syscall_asmFuncs"),
        ] {
            let source = self
                .import_binding(module, name)
                .map_err(|_| gpu::Error::Invalid)?;
            if registry
                .functions
                .iter()
                .filter(|f| f.source() == source)
                .count()
                != 1
            {
                return Err(gpu::Error::Missing);
            }
        }
        if registry.functions.len() != 3 {
            return Err(gpu::Error::Invalid);
        }
        // These bindings currently retain coherent staging only. A descriptor
        // source needs to enter every operand/exchange exclusion first.
        let held = storage.as_mut().ok_or(gpu::Error::Invalid)?;
        if held.descriptor_source.is_some() {
            return Err(gpu::Error::Unsupported);
        }
        let mut sequence = held.record(None, &[])?;
        encode(&mut sequence)?;
        let recording = sequence.finish()?;
        Ok(Program {
            _model: self,
            exchange: None,
            registry,
            storage: storage.take().unwrap(),
            recording,
            key,
            operands,
            mtp_inputs: [None; 2],
        })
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
