// SPDX-License-Identifier: MIT
//! Flash architecture metadata. Device modules are opaque original bytes.
use modelos_core::{Error, Result};
mod prompt;
/// Flash-owned state schema, live page maps and checkpoint Region planning.
pub mod state;
pub use prompt::{Prompt, PromptEntry, PromptMmq, PromptModule, PromptNativeMmvq};
/// Original accepted-prefix state Commit argument data.
pub mod native_commit;
/// One native FFN graph, with the route/Join/exchange split points.
/// The native decode layer graph assembled by the OS graph writer.
pub mod native_layer;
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

/// The byte size of a buffer: the product of its terms, refused on overflow.
fn product(parts: &[u64]) -> modelos_core::gpu::Result<u64> {
    parts
        .iter()
        .try_fold(1u64, |a, &b| a.checked_mul(b).ok_or(modelos_core::gpu::Error::Bounds))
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
    state: Option<state::Shape<'a>>,
    sources: modelos_core::image::Sources<'a>,
    // Parse results borrowed from the immutable E-9 Image declarations.
    draft_graphs: [Result<modelos_core::model::graph::Graph<'a>>; 4],
    native_mtp_graph: Result<modelos_core::model::graph::Graph<'a>>,
    // The record itself is in the activation's charged metadata Object.
    // Erasing its pointer keeps the immutable Image borrow covariant; the
    // unsafe activation bind/retire contract retains the actual record.
    native_state: core::cell::Cell<*const ()>,
    // The effective ports record lives in the activation's argument Object.
    native_live: core::cell::Cell<*const Live>,
}
impl<'a> Model<'a> {
    /// Immutable architecture data from this Image's directory.
    pub fn architecture(&self, index: u32) -> Result<&'a [u8]> {
        self.image.architecture(index).map_err(|_| Error::Invalid)
    }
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
    ) -> Result<Option<modelos_core::image::Program<'a>>> {
        let Some(kernel) = self.prompt.kernel(index).map_err(|_| Error::Invalid)? else {
            return Ok(None);
        };
        Ok(Some(self.graph_program(
            kernel.module,
            false,
            kernel.name.as_bytes(),
        )?))
    }
    /// One of the import providers the prompt header names (`vprintf` and
    /// `__assertfail` in its first module, `__cuda_syscall_asmFuncs` in its
    /// second), bound callable-only.
    pub fn import_binding(
        &self,
        module: u32,
        name: &'static str,
    ) -> Result<modelos_core::image::Program<'a>> {
        let (a, b) = self.prompt.symbol_modules();
        if !((module == a && matches!(name, "vprintf" | "__assertfail"))
            || (module == b && name == "__cuda_syscall_asmFuncs"))
        {
            return Err(Error::Invalid);
        }
        self.graph_program(module, true, name.as_bytes())
    }
    /// One module as the Program the loader uploads: its body sits at the
    /// prompt part's own file origin plus its offset inside that part.
    fn graph_program(
        &self,
        module: u32,
        function_only: bool,
        symbol: &'a [u8],
    ) -> Result<modelos_core::image::Program<'a>> {
        let source = self.prompt.module_source(module).map_err(|_| Error::Invalid)?;
        Ok(modelos_core::image::Program {
            role: b"graph",
            entry: symbol,
            offset: source
                .offset
                .checked_add(self.image.prompt_offset())
                .ok_or(Error::Invalid)?,
            bytes: source.bytes,
            max_sequences: 0,
            dynamic_shared: 0,
            function_only,
            origin: None,
        })
    }
    /// The Image bytes every binding's offset is relative to.
    pub fn payload(&self) -> Result<modelos_core::image::ProgramPayload<'a>> {
        self.image.program_payload().map_err(|_| Error::Invalid)
    }
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        Self::from_directory(modelos_core::image::Directory::parse(data).map_err(|_| Error::Invalid)?)
    }
    pub fn from_directory(image: modelos_core::image::Directory<'a>) -> Result<Self> {
        use modelos_core::image::Part;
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
        let experts = Experts::parse(
            image
                .part(Part::Experts)
                .map_err(|_| Error::Invalid)?
                .ok_or(Error::Invalid)?,
        )?;
        let sources = modelos_core::image::Sources::parse(
            image
                .part(Part::Catalogue)
                .map_err(|_| Error::Invalid)?
                .ok_or(Error::Invalid)?,
        )
        .map_err(|_| Error::Invalid)?;
        let draft_graphs = core::array::from_fn(|index| {
            modelos_core::model::graph::Graph::parse(
                image.architecture(index as u32 + 1).map_err(|_| Error::Invalid)?,
            )
        });
        let native_mtp_graph = image.architecture(13 + 2 * prompt.weights().geometry()?.layers)
            .map_err(|_| Error::Invalid).and_then(modelos_core::model::graph::Graph::parse);
        let state = image.part(Part::State)?.map(state::Shape::parse).transpose()?;
        Ok(Self {
            state,
            draft_graphs,
            native_mtp_graph,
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
    /// The prompt chunk and native window share one execution binding.
    fn widest_round(&self) -> u32 {
        self.live.max_tokens.max(self.prompt.chunk())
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
            program_count: self.image.program_banks(),
            tensors: 0,
            programs: 0,
            strings: 0,
        }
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
    /// # Safety
    /// Exclusive activation before any port reader. `live` is the stable
    /// charged argument record; retain its Object/mapping through retirement.
    pub(crate) unsafe fn bind_native_live(&self, live: &Live) {
        self.native_live.set(live);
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
    /// The pool this Image's Expert grid sizes: each layer's blob, at the
    /// Live plan's maximum miss set. `Filler::adopt` takes
    /// the same value, so a requirement published from it names the floor
    /// that adoption never goes below.
    pub fn pool_sizing(&self) -> Result<modelos_core::memory::tier::Sizing> {
        let live = self.live();
        let mut blobs = [0u32; modelos_core::memory::tier::MAX_LAYERS];
        for (layer, blob) in blobs.iter_mut().enumerate().take(live.residency.layers as usize) {
            *blob = u32::try_from(self.experts.format(layer as u32)?.bytes)
                .map_err(|_| Error::Invalid)?;
        }
        Ok(modelos_core::memory::tier::Sizing {
            blobs,
            layers: live.residency.layers,
            experts: live.residency.experts,
            minimum_slots: live.plan.cap,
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
    pub(crate) fn state(&self) -> Result<&state::Shape<'a>> {
        self.state_opt().ok_or(Error::Invalid)
    }
    pub(crate) fn state_opt(&self) -> Option<&state::Shape<'a>> {
        if let Some(state) = self.native_state() {
            return Some(state.shape());
        }
        self.state.as_ref()
    }
    pub(crate) fn native_state(&self) -> Option<&state::allocation::StateFrame<'a>> {
        unsafe {
            self.native_state
                .get()
                .cast::<state::allocation::StateFrame<'a>>()
                .as_ref()
        }
    }
    pub(crate) fn state_access_count(&self) -> Result<usize> {
        if self.image.graphs.count() == 0 {
            return state::allocation::StateLayout::for_model(self)?.access_count();
        }
        self.state()?.access_region_count()
    }
    /// # Safety
    /// Exclusive activation before any state/Program reader. Retain all of
    /// frame's original Objects through retirement; binding grants no Version.
    pub unsafe fn bind_native_state(&self, frame: state::allocation::StateFrame<'a>) {
        self.native_state.set(frame.record());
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
            let block = u32::try_from(self.live().shape[6]).map_err(|_| Error::Capacity)?;
            let rows = u32::try_from(self.image.description().context / u64::from(block))
                .map_err(|_| Error::Capacity)?
                .checked_add(2)
                .ok_or(Error::Capacity)?;
            Ok((block, g.idx_dim, rows))
        } else {
            Ok(self.state()?.index_shape(layer))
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
            raw.visit_access_regions(|_, region| {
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

#[cfg(test)]
#[path = "native_mtp_ffn_tests.rs"]
mod native_mtp_ffn_tests;
#[cfg(test)]
#[path = "native_mtp_front_tests.rs"]
mod native_mtp_front_tests;
#[cfg(test)]
#[path = "native_mtp_graph_tests.rs"]
mod native_mtp_graph_tests;
