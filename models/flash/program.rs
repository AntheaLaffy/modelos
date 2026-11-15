// SPDX-License-Identifier: MIT
//! Original Flash invocations -> same retained device Program and Engine Op.
//! Architecture stages share this recorder; full forward composition remains
//! unfinished. No owner loop, allocator, transport, GPU arithmetic or Commit.
use super::{
    decision::{self, ChoiceInput, ChoiceOp, RowsInput},
    Model, Prompt,
};
use crate::{
    engine::{Node, Op, Step},
    gpu::{
        self,
        checkpoint::MappedRange,
        entry::{self, DriverWindows, Prepared},
        execution::{Key, Submission},
        page_tables::Mapping,
        program::{overlap, CoherentFlag, Recording, Sequence, Storage},
    },
    Work,
};
type Result<T> = gpu::Result<T>;
/// Original MOSPRM01/v5 registered operator ABI: count, scan, map, patch,
/// gather<uint4>, strided copy, mapped i32 copy, and guarded placement.
/// These are source interface identifiers, not model dimensions or policy.
pub const CHOICE_ROLES: [u32; 7] = [64, 66, 67, 68, 69, 70, 71];
pub const PLACE_ROLE: u32 = 65;

/// Exact original entry from this model's admitted Prompt, with its actual
/// full-module upload and constant template. The Prompt borrow prevents a
/// different Image with equal symbol/index metadata replacing its source.
pub struct Entry<'a> {
    prompt: &'a Prompt<'a>,
    index: u32,
    code: &'a Mapping,
    prepared: Prepared,
    template: &'a [u8],
}
impl<'a> Entry<'a> {
    /// # Safety
    /// The owner loaded the exact full Prompt module with the sole Cubin loader,
    /// completed its upload to `code`, and retains code/windows/template owners.
    pub unsafe fn after_module_upload(
        prompt: &'a Prompt<'a>,
        index: u32,
        code: &'a Mapping,
        template: &'a mut [u8],
        template_va: u64,
        windows: &DriverWindows,
    ) -> Result<Self> {
        let source = prompt
            .kernel(index)
            .map_err(|_| gpu::Error::Invalid)?
            .ok_or(gpu::Error::Missing)?;
        let module = gpu::Cubin::parse(
            prompt
                .module(source.module)
                .map_err(|_| gpu::Error::Invalid)?,
        )?;
        if module.image_bytes()? as u64 > code.bytes() {
            return Err(gpu::Error::Bounds);
        }
        let prepared = entry::template(
            module,
            source.name,
            code.virtual_address(),
            template_va,
            template,
            windows,
        )?;
        let template = &template[..prepared.constant0_bytes];
        Ok(Self {
            prompt,
            index,
            code,
            prepared,
            template,
        })
    }
    pub fn index(&self) -> u32 {
        self.index
    }
    pub fn code(&self) -> &'a Mapping {
        self.code
    }
    pub fn resources(&self) -> Prepared {
        self.prepared
    }
}
/// External device-call dependencies, never dispatched as kernels.
pub struct Function<'a> {
    prompt: &'a Prompt<'a>,
    module: u32,
    code: &'a Mapping,
    address: u64,
    name: &'static str,
}
impl<'a> Function<'a> {
    /// # Safety
    /// This exact full module is uploaded/fenced and remains retained through
    /// all linked entries. Names are the original runtime's callable symbols.
    pub unsafe fn after_module_upload(
        prompt: &'a Prompt<'a>,
        module: u32,
        name: &'static str,
        code: &'a Mapping,
    ) -> Result<Self> {
        let (a, b) = prompt.symbol_modules();
        if !((module == a && matches!(name, "vprintf" | "__assertfail"))
            || (module == b && name == "__cuda_syscall_asmFuncs"))
        {
            return Err(gpu::Error::Invalid);
        }
        let cubin = gpu::Cubin::parse(prompt.module(module).map_err(|_| gpu::Error::Invalid)?)?;
        if cubin.image_bytes()? as u64 > code.bytes() {
            return Err(gpu::Error::Bounds);
        }
        let address = code
            .virtual_address()
            .checked_add(cubin.function_offset(name)? as u64)
            .ok_or(gpu::Error::Bounds)?;
        Ok(Self {
            prompt,
            module,
            code,
            address,
            name,
        })
    }
    pub fn address(&self) -> u64 {
        self.address
    }
    pub fn name(&self) -> &'static str {
        self.name
    }
    pub fn code(&self) -> &'a Mapping {
        self.code
    }
}
#[derive(Clone, Copy)]
pub struct Registry<'a> {
    pub entries: &'a [Entry<'a>],
    pub functions: &'a [Function<'a>],
}

pub struct Program<'a, 'image> {
    _model: &'a Model<'image>,
    _bank: Option<&'a crate::image::BankBinding<'a>>,
    _metadata: Option<&'a [i32]>,
    exchange: Option<(&'a CoherentFlag<'a>, &'a CoherentFlag<'a>)>,
    registry: Registry<'a>,
    storage: Storage<'a>,
    recording: Recording,
    key: Key,
    batch: &'a [Work],
    operands: &'a [&'a Mapping],
}
impl<'a, 'image> Program<'a, 'image> {
    pub(super) fn with_exchange(
        mut self,
        h: &'a CoherentFlag<'a>,
        x: &'a CoherentFlag<'a>,
    ) -> Self {
        self.exchange = Some((h, x));
        self
    }
    pub(super) fn with_metadata(mut self, rows: &'a [i32]) -> Self {
        self._metadata = Some(rows);
        self
    }
    pub(super) fn with_bank(mut self, bank: &'a crate::image::BankBinding<'a>) -> Self {
        self._bank = Some(bank);
        self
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
    /// A standalone segment Step, also useful for its device first use.
    pub fn step(&self, id: u64, device: usize) -> crate::Result<Step<'a, 1>> {
        // An exchange requires the cooperating CPU Op in the SAME Step.
        // A GPU-only convenience Step cannot establish that ownership.
        if self.exchange.is_some() {
            return Err(crate::Error::Invalid);
        }
        Step::new(
            id,
            &[Node {
                device,
                op: self.op(),
                after: &[],
            }],
            self.batch,
        )
    }
    /// # Safety
    /// Publish the complete staged bytes through real coherent aliases or a
    /// completed upload. signal_cpu is the exact coherent signal alias. All
    /// inputs are initialized before their first reader. With an exchange,
    /// the SAME Step contains the cooperating CPU producer Op, whose H-gated
    /// writes are system-visible before X and whose success result is separately
    /// collected. X supplies ordering only, never CPU success or Op completion.
    /// Exclude unrelated writers; retain every producer/consumer and mapping
    /// until that whole Step drains, even after cancel/error/quarantine/timeout.
    pub unsafe fn submission<'b>(
        &'b self,
        mappings: &'b [&'b Mapping],
    ) -> crate::Result<Submission<'b>> {
        for required in [
            self.storage.descriptors.mapping(),
            self.storage.push.mapping(),
            self.storage.signal.mapping(),
        ]
        .into_iter()
        .chain(self.registry.entries.iter().map(|e| e.code))
        .chain(self.registry.functions.iter().map(|f| f.code))
        .chain(self.operands.iter().copied())
        {
            if !mappings.iter().any(|m| core::ptr::eq(*m, required)) {
                return Err(crate::Error::Invalid);
            }
        }
        if let Some((h, x)) = self.exchange {
            for flag in [h, x] {
                if !mappings
                    .iter()
                    .any(|m| core::ptr::eq(*m, flag.range().mapping()))
                {
                    return Err(crate::Error::Invalid);
                }
            }
        }
        Submission::new(
            self.key,
            self.storage.push.address(),
            self.recording.words as u32,
            self.storage.signal_cpu,
            self.storage.value,
            mappings,
        )
    }
}
/// Device route outputs, not CPU-ready data or committed model state.
pub struct Route<'a, 'image> {
    program: Program<'a, 'image>,
    pub order: u64,
    pub flags: u64,
    pub bounds: u64,
    pub slot: u64,
    pub source_rows: u64,
}
impl<'a, 'image> core::ops::Deref for Route<'a, 'image> {
    type Target = Program<'a, 'image>;
    fn deref(&self) -> &Self::Target {
        &self.program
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
}
/// Small scalar/pointer argument lists for original entry ABIs. All stages
/// use the same natural CUDA argument alignment before sole Entry validation.
pub(super) struct Arguments {
    bytes: [u8; 256],
    used: usize,
}
impl Arguments {
    pub(super) fn new() -> Self {
        Self {
            bytes: [0; 256],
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
                found = Some(MappedRange::new(m, off, bytes)?);
            }
        }
    }
    found.ok_or(gpu::Error::Missing)
}
impl<'image> Model<'image> {
    /// Exact selected Image bank range plus retained Object/generation proof.
    pub(super) fn bank_operand<'a>(
        &self,
        bank: &'a crate::image::BankBinding<'a>,
        canonical: u64,
        bytes: u64,
    ) -> Result<MappedRange<'a>> {
        let bound = bank
            .range(canonical, bytes)
            .map_err(|_| gpu::Error::Invalid)?;
        let schema = self
            .slot_schema(bank.selected())
            .map_err(|_| gpu::Error::Invalid)?;
        for i in 0..schema.ranges() {
            let r = schema.range(i).map_err(|_| gpu::Error::Invalid)?;
            if canonical >= r.canonical
                && canonical - r.canonical < r.bytes
                && bytes <= r.bytes - (canonical - r.canonical)
            {
                if bound.address() != r.selected + (canonical - r.canonical) {
                    return Err(gpu::Error::Invalid);
                }
                return MappedRange::new(bound.mapping(), bound.offset(), bytes);
            }
        }
        Err(gpu::Error::Invalid)
    }
    /// Complete original device choice (when enabled), then stable Rows/order,
    /// guarded placement and bounds, in ONE GPU Program with ONE tail release.
    /// Policy values remain owner-written input data; this compiler chooses none.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_route<'a>(
        &'a self,
        input: &ChoiceInput,
        rows: &RowsInput,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Route<'a, 'image>> {
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| gpu::Error::Invalid)?;
        let capacity = self
            .prompt()
            .chunk()
            .checked_mul(g.top_k)
            .ok_or(gpu::Error::Bounds)?;
        if input.roles != CHOICE_ROLES
            || rows.place_role != PLACE_ROLE
            || input.cpu_patches > g.experts
            || input.gpu_patches > g.experts
        {
            return Err(gpu::Error::Invalid);
        }
        if input.experts != g.experts
            || rows.top_k != g.top_k
            || rows.rows == 0
            || rows.rows > self.prompt().chunk()
            || input.entries > capacity
            || batch.is_empty()
        {
            return Err(gpu::Error::Invalid);
        }
        if self.validate_work(batch)? != rows.rows {
            return Err(gpu::Error::Invalid);
        }
        let layout =
            decision::rows_layout(input.experts, input.entries).map_err(|_| gpu::Error::Invalid)?;
        let choice = decision::choice_layout(input.experts, input.entries)
            .map_err(|_| gpu::Error::Invalid)?;
        let entries = u64::from(rows.rows)
            .checked_mul(u64::from(rows.top_k))
            .ok_or(gpu::Error::Bounds)?;
        let ranges = [
            locate(operands, input.host, layout.host_bytes)?,
            locate(operands, input.device, layout.device_bytes)?,
            locate(operands, input.counts, u64::from(input.experts) * 4)?,
            locate(operands, rows.ids, entries * 4)?,
            locate(operands, rows.slot, entries * 4)?,
            locate(operands, rows.src, entries * 4)?,
            locate(operands, rows.bounds, (u64::from(input.experts) + 1) * 4)?,
        ];
        storage.validate()?;
        for (i, &range) in ranges.iter().enumerate() {
            if ranges[..i].iter().any(|&old| overlap(old, range))
                || [storage.descriptors, storage.push, storage.signal]
                    .iter()
                    .any(|&private| overlap(private, range))
            {
                return Err(gpu::Error::Invalid);
            }
        }
        let mut failure = None;
        let program = self.record(registry, storage, key, batch, operands, |sink| {
            let mut emit = |op: &ChoiceOp| {
                sink(Call {
                    index: op.role,
                    parameters: &op.args[..op.used as usize],
                    grid: [op.grid, 1, 1],
                    block: [op.block, 1, 1],
                    shared: op.shared,
                })
                .map_err(|e| {
                    failure = Some(e);
                    -22
                })
            };
            let result = (|| {
                if rows.choice != 0 {
                    decision::compose_choice(input, &mut emit)?;
                }
                decision::compose_rows(input, rows, &mut emit)
            })();
            if let Some(error) = failure {
                return Err(error);
            }
            result.map_err(|_| gpu::Error::Invalid)
        })?;
        Ok(Route {
            program,
            order: input.device + layout.order,
            flags: input.device + choice.device_flags,
            bounds: rows.bounds,
            slot: rows.slot,
            source_rows: rows.src,
        })
    }
    pub(super) fn validate_work(&self, batch: &[Work]) -> Result<u32> {
        if batch.is_empty() {
            return Err(gpu::Error::Invalid);
        }
        let description = self.image().description();
        let mut rows = 0u32;
        for (i, w) in batch.iter().enumerate() {
            if w.count == 0
                || w.token >= description.vocab
                || u64::from(w.position) + u64::from(w.count) > description.context
                || batch[..i]
                    .iter()
                    .any(|old| old.handle == w.handle || old.request == w.request)
            {
                return Err(gpu::Error::Invalid);
            }
            rows = rows.checked_add(w.count).ok_or(gpu::Error::Bounds)?;
        }
        Ok(rows)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record<'a>(
        &'a self,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
        encode: impl FnOnce(&mut dyn FnMut(Call<'_>) -> Result<()>) -> Result<()>,
    ) -> Result<Program<'a, 'image>> {
        self.record_sequence(registry, storage, key, batch, operands, |sequence| {
            encode(&mut |call| Self::record_call(registry, sequence, call))
        })
    }
    pub(super) fn record_call(
        registry: Registry<'_>,
        sequence: &mut Sequence<'_>,
        call: Call<'_>,
    ) -> Result<()> {
        let mut found = registry.entries.iter().filter(|e| e.index == call.index);
        let e = found.next().ok_or(gpu::Error::Missing)?;
        if found.next().is_some() || call.parameters.len() != e.prepared.parameter_bytes as usize {
            return Err(gpu::Error::Arguments);
        }
        sequence.kernel(
            &e.prepared,
            e.template,
            call.parameters,
            call.grid,
            call.block,
            call.shared,
        )
    }
    /// All architecture stages and ordered copies share this recorder and
    /// retained Program. There is no separate streaming graph or submit loop.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_sequence<'a>(
        &'a self,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
        encode: impl FnOnce(&mut Sequence<'_>) -> Result<()>,
    ) -> Result<Program<'a, 'image>> {
        self.validate_work(batch)?;
        for entry in registry.entries {
            if !core::ptr::eq(entry.prompt, self.prompt()) {
                return Err(gpu::Error::Invalid);
            }
        }
        let (a, b) = self.prompt().symbol_modules();
        for (module, name) in [
            (a, "vprintf"),
            (a, "__assertfail"),
            (b, "__cuda_syscall_asmFuncs"),
        ] {
            if registry
                .functions
                .iter()
                .filter(|f| {
                    core::ptr::eq(f.prompt, self.prompt()) && f.module == module && f.name == name
                })
                .count()
                != 1
            {
                return Err(gpu::Error::Missing);
            }
        }
        if registry
            .functions
            .iter()
            .any(|f| !core::ptr::eq(f.prompt, self.prompt()))
        {
            return Err(gpu::Error::Invalid);
        }

        storage.validate()?;
        let mut sequence = Sequence::new(
            storage.descriptor_bytes,
            storage.descriptors.address(),
            storage.push_words,
            &storage.windows,
            &storage.local,
            storage.signal.address(),
            storage.value,
            storage.initialize_context,
        )?;
        encode(&mut sequence)?;
        let recording = sequence.finish()?;
        Ok(Program {
            _model: self,
            _bank: None,
            _metadata: None,
            exchange: None,
            registry,
            storage,
            recording,
            key,
            batch,
            operands,
        })
    }
}
