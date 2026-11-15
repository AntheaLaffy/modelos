// SPDX-License-Identifier: MIT
//! Original Qwen calls -> private CB/QMD chain -> one Engine GPU Op.
//! No allocator, device submission, alternate owner loop or new GPU arithmetic.
use super::{
    native::{self, vllm_output, vllm_stage::Call},
    Model,
};
use crate::{
    engine::{Node, Op, Step},
    gpu::{
        self,
        checkpoint::MappedRange,
        entry::{self, DriverWindows, Prepared},
        execution::{Key, Submission},
        launch::{self, LocalStorage},
        page_tables::Mapping,
        program::{self, Append, List},
    },
    image::{Program, ProgramPayload},
    Work,
};
use core::{cell::UnsafeCell, str};
mod native_program;
type Result<T> = gpu::Result<T>;

/// Actual Image symbol, original module template and retained uploaded code.
/// Several source roles may use the same admitted symbol; no entry-name-only
/// lookup can silently choose a different module with the same name.
pub struct Entry<'a> {
    source: Program<'a>,
    code: &'a Mapping,
    prepared: Prepared,
    template: &'a [u8],
}
impl<'a> Entry<'a> {
    /// # Safety
    /// The owner has loaded this exact full module with the one Cubin loader
    /// and fenced its upload to `code`. The original module, template Object,
    /// mapping and constant-window resources stay owned through all users.
    /// This CPU constructor neither initializes device bytes nor fences work.
    pub unsafe fn after_module_upload(
        source: Program<'a>,
        payload: ProgramPayload<'a>,
        code: &'a Mapping,
        template: &'a mut [u8],
        template_va: u64,
        windows: &DriverWindows,
    ) -> Result<Self> {
        if source.function_only {
            return Err(gpu::Error::Unsupported);
        }
        if source.origin.is_some_and(|s| s.is_empty()) {
            return Err(gpu::Error::Missing);
        }
        let bytes = payload.module(source).map_err(|_| gpu::Error::Invalid)?;
        let module = gpu::Cubin::parse(bytes)?;
        let name = str::from_utf8(source.entry).map_err(|_| gpu::Error::Invalid)?;
        if module.image_bytes()? as u64 > code.bytes() {
            return Err(gpu::Error::Bounds);
        }
        let prepared = entry::template(
            module,
            name,
            code.virtual_address(),
            template_va,
            template,
            windows,
        )?;
        let template = &template[..prepared.constant0_bytes];
        Ok(Self {
            source,
            code,
            prepared,
            template,
        })
    }
    pub fn source(&self) -> Program<'a> {
        self.source
    }
    pub fn code(&self) -> &'a Mapping {
        self.code
    }
    pub fn resources(&self) -> Prepared {
        self.prepared
    }
    fn matches(&self, call: &Call<'_>) -> bool {
        self.source.origin == Some(call.module_origin.as_bytes())
            && self.source.entry == call.entry.as_bytes()
    }
}
/// A callable device function is not a dispatchable kernel: it has no QMD
/// entry resources/constant0 requirement. Its full module and exact target are
/// retained alongside the kernels that the sole Cubin loader links to it.
pub struct Function<'a> {
    source: Program<'a>,
    code: &'a Mapping,
    address: u64,
}
impl<'a> Function<'a> {
    /// # Safety
    /// As for Entry::after_module_upload, the exact full module was loaded,
    /// relocated and uploaded with a completed fence to this retained mapping.
    pub unsafe fn after_module_upload(
        source: Program<'a>,
        payload: ProgramPayload<'a>,
        code: &'a Mapping,
    ) -> Result<Self> {
        if !source.function_only {
            return Err(gpu::Error::Unsupported);
        }
        if source.origin.is_some_and(|s| s.is_empty()) {
            return Err(gpu::Error::Missing);
        }
        let module = gpu::Cubin::parse(payload.module(source).map_err(|_| gpu::Error::Invalid)?)?;
        if module.image_bytes()? as u64 > code.bytes() {
            return Err(gpu::Error::Bounds);
        }
        let name = str::from_utf8(source.entry).map_err(|_| gpu::Error::Invalid)?;
        let offset = module.function_offset(name)? as u64;
        let address = code
            .virtual_address()
            .checked_add(offset)
            .ok_or(gpu::Error::Bounds)?;
        Ok(Self {
            source,
            code,
            address,
        })
    }
    pub fn source(&self) -> Program<'a> {
        self.source
    }
    pub fn code(&self) -> &'a Mapping {
        self.code
    }
    pub fn address(&self) -> u64 {
        self.address
    }
}
/// Owner-provided charged storage, borrowed without a second registry or
/// allocator. Both kernel modules and their external device functions remain
/// alive through every use of the compiled Program.
#[derive(Clone, Copy)]
pub struct Registry<'a> {
    pub entries: &'a [Entry<'a>],
    pub functions: &'a [Function<'a>],
}
/// All are slices of charged private storage supplied by the existing owner.
/// CPU aliases are unpublished while compiling. Stage/commands/signal cannot
/// alias even via a second VA of the same Object.
pub struct Storage<'a> {
    pub descriptors: MappedRange<'a>,
    pub descriptor_bytes: &'a mut [u8],
    pub push: MappedRange<'a>,
    pub push_words: &'a mut [u32],
    pub signal: MappedRange<'a>,
    pub signal_cpu: &'a UnsafeCell<u32>,
    pub value: u32,
    pub windows: DriverWindows,
    pub local: LocalStorage,
    /// Only when activating a quiescent inherited context. Other Steps retain
    /// that context's existing windows/local pool instead of rewriting it.
    pub initialize_context: bool,
}
fn overlap(a: MappedRange<'_>, b: MappedRange<'_>) -> bool {
    let va = a.address() < b.address() + b.bytes() && b.address() < a.address() + a.bytes();
    let same = a.mapping().object() == b.mapping().object();
    let ao = a.address() - a.mapping().virtual_address();
    let bo = b.address() - b.mapping().virtual_address();
    va || same && ao < bo + b.bytes() && bo < ao + a.bytes()
}
impl Storage<'_> {
    fn validate(&self) -> Result<usize> {
        if self.descriptor_bytes.len() as u64 > self.descriptors.bytes()
            || self.descriptors.address() & 255 != 0
            || self.descriptors.address() + self.descriptors.bytes() > 1 << 40
            || self.push_words.len() as u64 * 4 > self.push.bytes()
            || self.push.address() & 3 != 0
            || self.push.address() + self.push.bytes() > 1 << 40
            || self.signal.bytes() != 4
            || self.signal.address() & 3 != 0
            || self.value == 0
            || overlap(self.descriptors, self.push)
            || overlap(self.descriptors, self.signal)
            || overlap(self.push, self.signal)
        {
            return Err(gpu::Error::Invalid);
        }
        let words = if self.initialize_context { 21 } else { 8 };
        if self.push_words.len() < words {
            return Err(gpu::Error::Bounds);
        }
        Ok(words)
    }
}
/// A continuation chunk produces hidden state, while the final greedy plan
/// produces token addresses. Neither represents CPU readback or KV Commit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Product {
    Hidden(u64),
    Tokens(u64),
}
/// Retains the admitted Image, all code/template entries and staging borrows.
/// It describes a complete Program, not a chain of per-layer host submissions.
pub struct Compiled<'a, 'image> {
    _model: &'a Model<'image>,
    registry: Registry<'a>,
    storage: Storage<'a>,
    key: Key,
    root: u64,
    used: usize,
    words: usize,
    kernels: u32,
    product: Product,
    batch: &'a [Work],
    operands: &'a [&'a Mapping],
    roots: u32,
    copies: u32,
}
impl<'a, 'image> Compiled<'a, 'image> {
    pub fn root(&self) -> u64 {
        self.root
    }
    pub fn kernel_count(&self) -> u32 {
        self.kernels
    }
    pub fn product(&self) -> Product {
        self.product
    }
    pub fn root_count(&self) -> u32 {
        self.roots
    }
    pub fn copy_count(&self) -> u32 {
        self.copies
    }
    pub fn tokens_address(&self) -> Option<u64> {
        if let Product::Tokens(address) = self.product {
            Some(address)
        } else {
            None
        }
    }
    pub fn descriptor_bytes(&self) -> &[u8] {
        &self.storage.descriptor_bytes[..self.used]
    }
    pub fn push_words(&self) -> &[u32] {
        &self.storage.push_words[..self.words]
    }
    pub fn key(&self) -> Key {
        self.key
    }
    /// Program construction has completed. Engine still owns transfer-before-
    /// compute dependencies, cancellation, output readback and KV Commit.
    pub fn step(&self, id: u64, device: usize) -> crate::Result<Step<'a, 1>> {
        Step::new(
            id,
            &[Node {
                device,
                op: Op::Gpu {
                    program: self.key.program,
                    segment: self.key.segment,
                    bindings: self.key.bindings,
                },
                after: &[],
            }],
            self.batch,
        )
    }
    /// # Safety
    /// The owner has published descriptor/push bytes to these exact mappings,
    /// with a real upload fence or correctly attributed coherent CPU aliases.
    /// signal_cpu is this signal's actual coherent CPU alias. All input/output,
    /// local pool and metadata objects stay mapped/initialized through release.
    /// No writer or teardown may run until the owning Step drains or actual
    /// reset recovery proves ownership ended; a timeout supplies no fence.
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
        .chain(self.registry.entries.iter().map(|entry| entry.code))
        .chain(self.registry.functions.iter().map(|function| function.code))
        .chain(self.operands.iter().copied())
        {
            if !mappings.iter().any(|m| core::ptr::eq(*m, required)) {
                return Err(crate::Error::Invalid);
            }
        }
        Submission::new(
            self.key,
            self.storage.push.address(),
            self.words as u32,
            self.storage.signal_cpu,
            self.storage.value,
            mappings,
        )
    }
}
mod sealed {
    pub trait Plan {}
    impl Plan for super::vllm_output::Step<'_, '_> {}
    impl Plan for super::native::vllm_forward::Forward<'_> {}
    impl Plan for super::vllm_output::PackedStep<'_, '_> {}
}
/// Only the existing complete original-operator builders implement this
/// contract. A custom emitter cannot substitute an incomplete forward/tail.
pub trait Plan: sealed::Plan {
    fn forward(&self) -> &native::vllm_forward::Forward<'_>;
    fn output(&self) -> Option<&vllm_output::Greedy>;
    fn packed(&self) -> bool;
    fn emit(&self, sink: &mut dyn FnMut(Call<'_>) -> Result<()>) -> Result<Product>;
}
impl Plan for vllm_output::Step<'_, '_> {
    fn forward(&self) -> &native::vllm_forward::Forward<'_> {
        self.forward
    }
    fn output(&self) -> Option<&vllm_output::Greedy> {
        Some(self.output)
    }
    fn packed(&self) -> bool {
        false
    }
    fn emit(&self, sink: &mut dyn FnMut(Call<'_>) -> Result<()>) -> Result<Product> {
        self.build(sink).map(Product::Tokens)
    }
}
impl Plan for vllm_output::PackedStep<'_, '_> {
    fn forward(&self) -> &native::vllm_forward::Forward<'_> {
        self.forward
    }
    fn output(&self) -> Option<&vllm_output::Greedy> {
        Some(self.output)
    }
    fn packed(&self) -> bool {
        true
    }
    fn emit(&self, sink: &mut dyn FnMut(Call<'_>) -> Result<()>) -> Result<Product> {
        self.build(sink).map(Product::Tokens)
    }
}
impl Plan for native::vllm_forward::Forward<'_> {
    fn forward(&self) -> &native::vllm_forward::Forward<'_> {
        self
    }
    fn output(&self) -> Option<&vllm_output::Greedy> {
        None
    }
    fn packed(&self) -> bool {
        self.layers.first().is_some_and(|l| {
            matches!(
                l.attention.shape,
                native::vllm_attention::Shape::PackedPrefill { .. }
            )
        })
    }
    fn emit(&self, sink: &mut dyn FnMut(Call<'_>) -> Result<()>) -> Result<Product> {
        self.build(sink).map(Product::Hidden)
    }
}
/// Complete forward plus final selection, implemented only by the original
/// contiguous/packed greedy builders. Continuation chunks use compile_forward.
pub trait GreedyPlan: Plan {}
impl GreedyPlan for vllm_output::Step<'_, '_> {}
impl GreedyPlan for vllm_output::PackedStep<'_, '_> {}
impl<'image> Model<'image> {
    /// Whole semantic plan and actual Image bindings are validated before
    /// filling the private chain. Any error leaves no ready Step/Program; the
    /// owner discards partial unpublished staging and submits nothing.
    pub fn compile_greedy<'a>(
        &'a self,
        plan: &impl GreedyPlan,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
    ) -> Result<Compiled<'a, 'image>> {
        self.compile(plan, registry, storage, key, batch)
    }
    /// An intermediate prompt chunk executes the full forward without an
    /// unnecessary LM-head or generated token. Engine retains the prefix and
    /// supplies next chunk metadata after the same Step's real dependencies.
    pub fn compile_forward<'a>(
        &'a self,
        plan: &native::vllm_forward::Forward<'_>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
    ) -> Result<Compiled<'a, 'image>> {
        self.compile(plan, registry, storage, key, batch)
    }
    fn validate_registry(&self, registry: Registry<'_>) -> Result<()> {
        // An uploaded kernel can call any callable-only module admitted by
        // this Image. Retain the entire immutable function dependency set;
        // omitting one must not shorten the lifetime of linked call targets.
        for source in self.programs() {
            let source = source.map_err(|_| gpu::Error::Invalid)?;
            if source.function_only
                && registry
                    .functions
                    .iter()
                    .filter(|f| f.source == source)
                    .count()
                    != 1
            {
                return Err(gpu::Error::Missing);
            }
        }
        for function in registry.functions {
            if self
                .program(function.source.role)
                .map_err(|_| gpu::Error::Missing)?
                != function.source
            {
                return Err(gpu::Error::Invalid);
            }
            if registry.functions.iter().any(|other| {
                other.source.entry == function.source.entry && other.address != function.address
            }) {
                return Err(gpu::Error::Invalid);
            }
        }
        for entry in registry.entries {
            if self
                .program(entry.source.role)
                .map_err(|_| gpu::Error::Missing)?
                != entry.source
            {
                return Err(gpu::Error::Invalid);
            }
        }
        Ok(())
    }
    fn compile<'a>(
        &'a self,
        plan: &impl Plan,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
    ) -> Result<Compiled<'a, 'image>> {
        let facts = self.facts();
        let f = plan.forward();
        let output = plan.output();
        if facts.family != 1 {
            return Err(gpu::Error::Unsupported);
        }
        if f.dimensions != native::dimensions(self)?
            || f.layer_count != facts.layers
            || f.layers.len() != facts.layers as usize
            || batch.is_empty()
            || batch.len() > facts.batch as usize
        {
            return Err(gpu::Error::Invalid);
        }
        let mut rows = 0u32;
        for (i, work) in batch.iter().enumerate() {
            if work.count == 0
                || work.token >= facts.vocab
                || work
                    .position
                    .checked_add(work.count)
                    .is_none_or(|v| v > facts.sequence)
            {
                return Err(gpu::Error::Invalid);
            }
            if batch[..i]
                .iter()
                .any(|old| old.handle == work.handle || old.request == work.request)
            {
                return Err(gpu::Error::Invalid);
            }
            rows = rows.checked_add(work.count).ok_or(gpu::Error::Bounds)?;
        }
        if rows != f.embedding.rows
            || f.embedding.embedding_weight
                != self.embedding().map_err(|_| gpu::Error::Invalid)?.address
            || f.cos_sin != self.rotary().map_err(|_| gpu::Error::Invalid)?.address
            || f.final_norm != self.final_norm().map_err(|_| gpu::Error::Invalid)?.address
            || output.is_some_and(|output| {
                self.head()
                    .map_or(true, |head| output.head_weight != head.address)
            })
        {
            return Err(gpu::Error::Invalid);
        }
        use native::vllm_attention::Shape;
        let shape = f.layers[0].attention.shape;
        let shape_matches = match shape {
            Shape::Decode { sequences } => {
                !plan.packed()
                    && batch.len() == sequences as usize
                    && batch.iter().all(|w| w.count == 1)
            }
            Shape::Prefill { tokens } => {
                !plan.packed()
                    && batch.len() == 1
                    && batch[0].count == tokens
                    && batch[0].position == 0
            }
            Shape::ChunkedPrefill { tokens } => {
                !plan.packed() && batch.len() == 1 && batch[0].count == tokens
            }
            Shape::PackedPrefill {
                tokens_per_sequence,
            } => {
                plan.packed()
                    && batch.len() == 16
                    && batch
                        .iter()
                        .all(|w| w.count == tokens_per_sequence && w.position == 0)
            }
        };
        if !shape_matches || f.layers.iter().any(|l| l.attention.shape != shape) {
            return Err(gpu::Error::Invalid);
        }
        for (i, layer) in f.layers.iter().enumerate() {
            let actual = self.layer(i as u32).map_err(|_| gpu::Error::Invalid)?;
            let w = &layer.weights;
            if [
                w.input_norm,
                w.qkv,
                w.q_norm,
                w.k_norm,
                w.output,
                w.post_norm,
                w.gate_up,
                w.down,
            ] != [
                actual.input_norm.address,
                actual.qkv.address,
                actual.query_norm.address,
                actual.key_norm.address,
                actual.output.address,
                actual.output_norm.address,
                actual.gate_up.address,
                actual.down.address,
            ] {
                return Err(gpu::Error::Invalid);
            }
        }
        self.validate_registry(registry)?;
        let entries = registry.entries;
        let words = storage.validate()?;
        let mut list = List::default();
        let product = plan.emit(&mut |call| {
            let mut candidates = entries.iter().filter(|entry| entry.matches(&call));
            let admitted = candidates.next().ok_or(gpu::Error::Missing)?;
            if candidates.any(|e| !core::ptr::eq(e.code, admitted.code))
                || call.parameters.len() != admitted.prepared.parameter_bytes as usize
                || call.dynamic_shared > admitted.source.dynamic_shared
            {
                return Err(gpu::Error::Arguments);
            }
            program::append(
                &mut list,
                storage.descriptor_bytes,
                storage.descriptors.address(),
                &admitted.prepared,
                admitted.template,
                call.parameters,
                &Append {
                    parameter_used: call.parameters.len() as u32,
                    grid: call.grid,
                    block: call.block,
                    dynamic_shared: call.dynamic_shared,
                    windows: DriverWindows {
                        shared: storage.windows.shared,
                        local: storage.windows.local,
                    },
                    local: storage.local,
                    release_address: storage.signal.address(),
                    release_value: storage.value,
                    first_root: 1,
                },
            )
        })?;
        if list.count == 0 {
            return Err(gpu::Error::Invalid);
        }
        // The QMD tail owns completion. No commands follow the final root:
        // its release therefore also proves every push word was fetched.
        if storage.initialize_context {
            storage.push_words[..7].copy_from_slice(&launch::local_pushbuffer(&storage.local)?);
            storage.push_words[7..21].copy_from_slice(&launch::pushbuffer_with_windows(
                list.root,
                storage.windows.local,
                storage.windows.shared,
            )?);
        } else {
            storage.push_words[..8].copy_from_slice(&program::root(list.root, true)?);
        }
        Ok(Compiled {
            _model: self,
            registry,
            storage,
            key,
            root: list.root,
            used: list.used as usize,
            words,
            kernels: list.count,
            product,
            batch,
            operands: &[],
            roots: 1,
            copies: 0,
        })
    }
}
