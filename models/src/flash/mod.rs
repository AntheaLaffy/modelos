// SPDX-License-Identifier: MIT
//! Flash architecture metadata. Device modules are opaque original bytes.
use modelos_core::{Error, Result};
mod prompt;
/// Flash-owned state schema, live page maps and checkpoint Region planning.
pub mod state;
pub use prompt::{Prompt, PromptEntry, PromptMmq, PromptModule, PromptNativeMmvq};
/// Original accepted-prefix state Commit argument data.
pub mod native_commit;
/// Original verifier GDN argument data.
pub mod native_gdn;
/// Original fused decode hyper-connection argument data.
pub mod native_hc;
/// Original verifier/draft head sampling launch data.
pub mod native_head;
/// Original BF16-weight projection argument data.
pub mod native_mmvf;
/// Original native Q8_1 quantizer and quantized projection launch data.
pub mod native_mmvq;
/// Original native MoE routing and Expert launch data.
pub mod native_moe;
/// Original resident MTP S2 Expert argument data and scaled Q8_0 planes.
pub mod native_mtp_experts;
/// Drafter HC views over the original fused kernels and shared bindings.
pub mod native_mtp_hc;
/// Original MTP subset-head probability, ID mapping and chain selection.
pub mod native_mtp_head;
/// Original one-row drafter query and dense attention over its own KV pool.
pub mod native_mtp_qsa;
/// Original native PLE normalization, gate, convolution and history arguments.
pub mod native_ple;
/// Original native decode QSA argument layouts.
pub mod native_qsa;

pub mod runtime;
/// The two recurrence mechanisms selected by the Image's layer geometry.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Layer {
    Gdn = 2,
    Qsa = 3,
}

mod weights;
pub use weights::{
    Block as WeightBlock, Geometry as WeightGeometry, Rotary, StateOperands, Weight, WeightSource,
    Weights,
};

fn record<T: Copy>(data: &[u8], at: u64) -> Result<T> {
    let at = usize::try_from(at).map_err(|_| Error::Invalid)?;
    let end = at
        .checked_add(core::mem::size_of::<T>())
        .ok_or(Error::Invalid)?;
    let bytes = data.get(at..end).ok_or(Error::Invalid)?;
    Ok(unsafe { core::ptr::read_unaligned(bytes.as_ptr().cast()) })
}

mod live;
pub use live::{Draft, DraftAppend, DraftAppends, Live, Plan, Residency, Role};
mod experts_catalogue;
mod slots;
pub use experts_catalogue::{ExpertPart, Experts, Format, Initial};

/// Checked immutable architecture input, retained through Instance retirement.
/// Constructing it acquires no resources and publishes no initialized state.
pub struct Model<'a> {
    image: modelos_core::image::Directory<'a>,
    prompt: Prompt<'a>,
    live: Live,
    experts: Experts<'a>,
    slot_data: &'a [u8],
    sources: modelos_core::image::Sources<'a>,
    // The record itself is in the activation's charged metadata Object.
    // Erasing its pointer keeps the immutable Image borrow covariant; the
    // unsafe activation bind/retire contract retains the actual record.
    native_state: core::cell::Cell<*const ()>,
    // The effective ports record lives in the activation's argument Object.
    native_live: core::cell::Cell<*const Live>,
}
impl<'a> Model<'a> {
    /// Immutable geometry already admitted with the Image's weight records.
    pub(crate) fn geometry(&self) -> WeightGeometry {
        self.prompt
            .weights()
            .geometry()
            .expect("a parsed Flash Image has a geometry")
    }

    /// Physical storage shared by the logical prompt chunk and the original
    /// native HC window ABI. This does not select a round or raise its budget.
    pub(crate) fn execution_rows(&self) -> u32 {
        self.prompt.chunk().max(native_hc::MAX_ROWS as u32)
    }
    /// Prompt kernel `index` as the OS binds it: its module's own ELF body
    /// inside this Image's bytes and its original symbol, or `None` for a
    /// slot the prompt leaves empty. The activation's program list and the
    /// recorder's entry lookup both name a Flash kernel through this.
    pub fn kernel_binding(
        &self,
        index: u32,
    ) -> Result<Option<modelos_core::image::KernelBinding<'a>>> {
        let Some(kernel) = self.prompt.kernel(index).map_err(|_| Error::Invalid)? else {
            return Ok(None);
        };
        let module = self
            .prompt
            .module_source(kernel.module)
            .map_err(|_| Error::Invalid)?;
        Ok(Some(modelos_core::image::KernelBinding {
            bank: kernel.module,
            // The prompt part's own file origin in this Image, plus the
            // module's offset inside that part.
            offset: module
                .offset
                .checked_add(self.image.prompt_offset())
                .ok_or(Error::Invalid)?,
            bytes: module.bytes,
            function_only: false,
            symbol: kernel.name.as_bytes(),
        }))
    }
    /// One of the import providers the prompt header names (`vprintf` and
    /// `__assertfail` in its first module, `__cuda_syscall_asmFuncs` in its
    /// second), bound callable-only.
    pub fn import_binding(
        &self,
        module: u32,
        name: &'static str,
    ) -> Result<modelos_core::image::KernelBinding<'a>> {
        let (a, b) = self.prompt.symbol_modules();
        if !((module == a && matches!(name, "vprintf" | "__assertfail"))
            || (module == b && name == "__cuda_syscall_asmFuncs"))
        {
            return Err(Error::Invalid);
        }
        let source = self
            .prompt
            .module_source(module)
            .map_err(|_| Error::Invalid)?;
        Ok(modelos_core::image::KernelBinding {
            bank: module,
            offset: source
                .offset
                .checked_add(self.image.prompt_offset())
                .ok_or(Error::Invalid)?,
            bytes: source.bytes,
            function_only: true,
            symbol: name.as_bytes(),
        })
    }
    /// The Image bytes every binding's offset is relative to.
    pub fn payload(&self) -> Result<modelos_core::image::ProgramPayload<'a>> {
        let input = self.image.input();
        modelos_core::image::ProgramPayload::new(
            modelos_core::image::FileRange {
                offset: 0,
                bytes: input.len() as u64,
            },
            input,
        )
        .map_err(|_| Error::Invalid)
    }
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        use modelos_core::image::{Directory, Part};
        let image = Directory::parse(data).map_err(|_| Error::Invalid)?;
        let prompt = Prompt::parse(
            image
                .part(Part::Prompt)
                .map_err(|_| Error::Invalid)?
                .ok_or(Error::Invalid)?,
        )?;
        let slot_data = image
            .part(Part::Live)
            .map_err(|_| Error::Invalid)?
            .ok_or(Error::Invalid)?;
        let live = Live::parse(slot_data)?;
        if (live.is_declaration() || prompt.weights().is_relative()) && image.graphs.count() != 0 {
            return Err(Error::Invalid);
        }
        for site in live.draft_appends(slot_data)? {
            let site = site?;
            let template = image
                .graphs
                .get(site.template)
                .map_err(|_| Error::Invalid)?;
            let qmd = template.qmd(site.qmd).map_err(|_| Error::Invalid)?.words;
            if template.kind() != modelos_core::image::TEMPLATE_DRAFT_PROMPT
                || site.constants.len() != (qmd[43] >> 19) as usize * 16
            {
                return Err(Error::Invalid);
            }
            let pool = state::draft_pool(
                image
                    .part(Part::State)
                    .map_err(|_| Error::Invalid)?
                    .ok_or(Error::Invalid)?,
            )?;
            for (i, pointer) in [
                pool.key,
                pool.value,
                pool.key_scale,
                pool.value_scale,
                pool.page_table_va,
            ]
            .into_iter()
            .enumerate()
            {
                let at = site.parameters as usize + i * 8;
                if u64::from_le_bytes(site.constants[at..at + 8].try_into().unwrap()) != pointer {
                    return Err(Error::Invalid);
                }
            }
        }
        let experts = Experts::parse(
            image
                .part(Part::Experts)
                .map_err(|_| Error::Invalid)?
                .ok_or(Error::Invalid)?,
        )?;
        let g = prompt.weights().geometry()?;
        if g.layers != experts.layers()
            || g.layers != live.residency.layers
            || g.experts != experts.experts()
            || g.experts != live.residency.experts
            || g.top_k != live.top_k
        {
            return Err(Error::Invalid);
        }
        let sources = modelos_core::image::Sources::parse(
            image
                .part(Part::Catalogue)
                .map_err(|_| Error::Invalid)?
                .ok_or(Error::Invalid)?,
        )
        .map_err(|_| Error::Invalid)?;
        if sources.logical_bytes() != image.tensors.pack_bytes() {
            return Err(Error::Invalid);
        }
        for i in 0..sources.object_count() {
            let object = sources.object(i).map_err(|_| Error::Invalid)?;
            if object.kind == 1 {
                let block = (0..prompt.weights().blocks())
                    .map(|i| prompt.weights().block(i))
                    .find(|b| b.as_ref().is_ok_and(|b| b.kind == object.dtype))
                    .ok_or(Error::Invalid)??;
                object
                    .validate_tensor(block.elements, block.bytes)
                    .map_err(|_| Error::Invalid)?;
            }
        }
        Ok(Self {
            sources,
            image,
            prompt,
            live,
            experts,
            slot_data,
            native_state: core::cell::Cell::new(core::ptr::null()),
            native_live: core::cell::Cell::new(core::ptr::null()),
        })
    }
    /// The Image header this model's own bytes and Live port declare.
    ///
    /// Every field is read from the Image — its directory's key, vocabulary
    /// and context, its weights' geometry, and its Live port's token and slot
    /// counts — so a caller comparing an admitted `Image` against this is
    /// comparing it against the Image, not against a formula.
    /// The widest admitted round: the composed prompt chunk, any captured
    /// prefill template, and the Live declaration's window rows (kVerifyMaxT).
    fn widest_round(&self) -> u32 {
        let graphs = &self.image.graphs;
        let mut rows = self.live.max_tokens;
        // Native graphs charge the whole logical prompt chunk. Captured
        // v5 inputs also support it even with only narrow window templates.
        if self.image.graphs.count() == 0 || self.draft_input().ok().flatten().is_some() {
            rows = rows.max(self.prompt.chunk());
        }
        for index in 0..graphs.count() {
            if let Ok(template) = graphs.get(index) {
                if template.kind() == modelos_core::image::TEMPLATE_PREFILL {
                    rows = rows.max(template.rows());
                }
            }
        }
        rows
    }
    pub fn facts(&self) -> modelos_core::image::Header {
        let description = self.image.description();
        let g = self
            .prompt
            .weights()
            .geometry()
            .expect("a parsed Flash Image has a geometry");
        modelos_core::image::Header {
            magic: *b"MOSFLS01",
            version: 11,
            header_bytes: 0,
            bytes: description.context,
            key: description.key,
            // The graph family: neither of Qwen's two native backends, and
            // the value `Qwen::validate_native` refuses.
            family: 2,
            layers: g.layers,
            hidden: g.n,
            intermediate: g.ff,
            query_heads: g.heads,
            kv_heads: g.kv_heads,
            head_dim: g.head_dim,
            vocab: description.vocab,
            epsilon_bits: g.eps.to_bits(),
            // A Request's positions are the Image's context: the QSA K/V pools
            // hold 8,192 cells a layer (4 MiB of two 256-wide int8 heads). The
            // Live `max_tokens` is the window's rows (Strata's kVerifyMaxT),
            // not a sequence: as the sequence it capped a prompt at 7 tokens,
            // and the server retried the 128-token reference prompt forever
            // (`graph-native-route-r49`).
            sequence: u32::try_from(description.context).unwrap_or(u32::MAX),
            output: u32::try_from(description.context).unwrap_or(u32::MAX),
            // One Request a single-sequence round, one a state slot in a slot
            // window (`Live::slots`).
            batch: self.live.slots.count.max(1),
            // Charge the widest supported prompt graph/template or window.
            // The Instance bounds each Step's rows by this capacity; the
            // runtime offers its currently usable shape to the policy.
            rows: self.widest_round(),
            kv_slots: self.live.slots.count,
            attention_backend: g.attention_interval,
            attention_maximum: g.idx_top_k,
            name: 0,
            tensor_count: 0,
            program_count: 0,
            tensors: 0,
            programs: self.image.program_banks(),
            strings: 0,
        }
    }
    /// Whether these bytes are one admitted Flash graph Image.
    ///
    /// This is the check a factory makes before it selects this model: the
    /// directory parses as a graph Image (`Directory::parse`), and its parts
    /// agree on depth, expert count and ranking, and its catalogue covers its
    /// packed tensors. It publishes nothing and binds no device.
    pub fn validate(data: &'a [u8]) -> Result<()> {
        Self::parse(data).map(|_| ())
    }

    /// Consume this model's selected Graph source in the common Image
    /// activation planner. This binds no live device and publishes no Ready.
    pub fn loads<'b>(
        &'b self,
        source: modelos_core::image::ModelSource,
        metadata_capacity: u64,
        source_capacity: u64,
    ) -> Result<modelos_core::image::ImageLoads<'b, 'a>> {
        modelos_core::image::ImageLoads::new(
            source,
            &self.image,
            metadata_capacity,
            source_capacity,
        )
        .map_err(|_| Error::Invalid)
    }
    pub fn image(&self) -> &modelos_core::image::Directory<'a> {
        &self.image
    }
    pub fn prompt(&self) -> &Prompt<'a> {
        &self.prompt
    }
    pub fn live(&self) -> &Live {
        unsafe { self.native_live.get().as_ref() }.unwrap_or(&self.live)
    }
    pub(crate) fn has_native_live(&self) -> bool {
        !self.native_live.get().is_null()
    }
    /// # Safety
    /// Exclusive activation before any port reader. `live` is the stable
    /// charged argument record; retain its Object/mapping through retirement.
    pub(crate) unsafe fn bind_native_live(&self, live: &Live) -> Result<()> {
        if self.has_native_live()
            || self.image.graphs.count() != 0
            || live.max_tokens != self.live.max_tokens
            || live.top_k != self.live.top_k
            || live.slots.count != self.live.slots.count
        {
            return Err(Error::State);
        }
        self.native_live.set(live);
        Ok(())
    }
    /// # Safety
    /// All consumers, including the walk and cancelled Steps, drained.
    pub(crate) unsafe fn release_native_live(&self) {
        self.native_live.set(core::ptr::null());
    }
    pub(crate) fn composed_draft_declared(&self) -> Result<bool> {
        Ok(self.prompt.weights().draft_options().is_some()
            && if self.live.is_declaration() {
                self.live.draft.max_rows != 0
            } else {
                self.draft_input()?.is_some()
            })
    }
    pub(crate) fn draft_window_cells(&self) -> Result<u64> {
        self.live.window_cells(self.slot_data)
    }
    pub fn draft_input(&self) -> Result<Option<Role>> {
        self.live.draft_input(self.slot_data)
    }
    pub fn draft_appends(&self) -> Result<DraftAppends<'a>> {
        self.live.draft_appends(self.slot_data)
    }
    pub fn sources(&self) -> &modelos_core::image::Sources<'a> {
        &self.sources
    }
    pub fn experts(&self) -> &Experts<'a> {
        &self.experts
    }
    /// The pool this Image's Expert grid sizes: its largest blob sector
    /// rounded, at the Live plan's maximum miss set. `Filler::adopt` takes
    /// the same value, so a requirement published from it names the floor
    /// that adoption never goes below.
    pub fn pool_sizing(&self) -> Result<modelos_core::memory::tier::Sizing> {
        let live = self.live();
        let mut stride = 0u64;
        for layer in 0..live.residency.layers {
            stride = stride.max(self.experts.format(layer)?.bytes);
        }
        Ok(modelos_core::memory::tier::Sizing {
            stride,
            layers: live.residency.layers,
            experts: live.residency.experts,
            minimum_slots: live.plan.cap,
        })
    }
    /// Bind the selected state slot to the Engine's retained Object leases.
    /// Slot0 obeys the same complete-span/actual-generation checks as others.
    pub fn bind_slot<'b>(
        &'b self,
        slot: u32,
        objects: &'b [modelos_core::image::BankObject<'b>],
    ) -> Result<modelos_core::image::BankBinding<'b>> {
        modelos_core::image::BankBinding::new(self.slot_schema(slot)?, objects).map_err(|error| {
            if error == modelos_core::image::Error::Stale {
                Error::Stale
            } else {
                Error::Invalid
            }
        })
    }
    /// Metadata only, for the Engine to reserve/initialize the declared banks.
    pub fn slot_schema(&self, slot: u32) -> Result<modelos_core::memory::Bank<'_>> {
        if let Some(state) = self.native_state() {
            return state.bank(slot);
        }
        if self.live.is_declaration() {
            return Err(Error::State);
        }
        slots::bank(self.slot_data, &self.live, slot)
    }
    /// Effective state is owned by this activation, or the retained Image.
    pub(crate) fn state(&self) -> Result<&'a [u8]> {
        self.state_opt()?.ok_or(Error::Invalid)
    }
    pub(crate) fn state_opt(&self) -> Result<Option<&'a [u8]>> {
        if let Some(state) = self.native_state() {
            return Ok(Some(state.schema()));
        }
        Ok(self.image.part(modelos_core::image::Part::State)?)
    }
    pub(crate) fn native_state(&self) -> Option<state::allocation::StateFrame<'a>> {
        unsafe {
            self.native_state
                .get()
                .cast::<state::allocation::StateFrame<'a>>()
                .as_ref()
                .copied()
        }
    }
    pub(crate) fn running_space(&self) -> Result<(u32, u64)> {
        if self.image.graphs.count() == 0 {
            return state::allocation::StateLayout::for_model(self)?.running_space();
        }
        state::running_regions(self.state()?, 0, &mut [])
    }
    pub(crate) fn state_access_count(&self) -> Result<usize> {
        if self.image.graphs.count() == 0 {
            return state::allocation::StateLayout::for_model(self)?.access_count();
        }
        state::access_region_count(self.state()?)
    }
    /// # Safety
    /// Exclusive activation before any state/Program reader. Retain all of
    /// frame's original Objects through retirement; binding grants no Version.
    pub unsafe fn bind_native_state(&self, frame: state::allocation::StateFrame<'a>) -> Result<()> {
        if !self.native_state.get().is_null()
            || self.image.graphs.count() != 0
            || frame.layout().context as u64 != self.image.description().context
            || frame.layout().banks != self.live().slots.count
        {
            return Err(Error::State);
        }
        self.native_state.set(frame.record());
        Ok(())
    }
    /// # Safety
    /// Every old reader, including cancelled Steps and state transfers, drained.
    pub unsafe fn release_native_state(&self) {
        self.native_state.set(core::ptr::null());
    }
    /// Architecture facts before state binding need no nominal addresses.
    pub(crate) fn index_shape(&self, layer: u32) -> Result<(u32, u32, u32)> {
        if self.image.graphs.count() == 0 {
            let g = self.prompt.weights().geometry()?;
            if layer >= g.layers / g.attention_interval {
                return Err(Error::Invalid);
            }
            let block = u32::try_from(self.live().shape[6]).map_err(|_| Error::Capacity)?;
            if block < 2 {
                return Err(Error::Invalid);
            }
            let rows = u32::try_from(self.image.description().context / u64::from(block))
                .map_err(|_| Error::Capacity)?
                .checked_add(2)
                .ok_or(Error::Capacity)?;
            Ok((block, g.idx_dim, rows))
        } else {
            let q = state::qsa_layer(self.state()?, layer)?;
            Ok((q.index_block, q.index_width, q.running.pooled_rows))
        }
    }
    /// State extents of a selected slot. A solo Image has identity addresses
    /// and takes its extents from the same state declarations as access views.
    pub(crate) fn visit_state_ranges(
        &self,
        slot: u32,
        mut each: impl FnMut(u64, u64, u64) -> Result<()>,
    ) -> Result<()> {
        let schema = self.slot_schema(slot)?;
        if schema.ranges() != 0 {
            for index in 0..schema.ranges() {
                let (canonical, selected, bytes) =
                    schema.range(index).map_err(|_| Error::Invalid)?;
                each(canonical, selected, bytes)?;
            }
        } else {
            let raw = self.state()?;
            state::visit_access_regions(raw, |_, region| {
                each(region.address, region.address, region.bytes)
            })?;
        }
        Ok(())
    }
}

pub mod program;

pub mod linear;

pub mod qsa;

pub mod mmq;
/// Original E-9 draft K/V batch geometry and launch preparation.
pub mod mtp;

pub mod expert;

pub mod prelude;

pub mod decision;
pub mod hc;

pub mod gdn;

/// Flash's rounds as architecture graphs for the OS's one composer.
pub mod arch;
/// CPU selection and existing queue Ops over original fenced MoE routing data.
pub mod cpu_layer;
/// The window's PLE rows: n-gram row numbers and the IQ4_NL table rows.
pub mod ple;
/// Flash's operations as the composer's kernel vocabulary.
pub mod vocabulary;
pub mod walk;
