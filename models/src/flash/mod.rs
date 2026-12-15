// SPDX-License-Identifier: MIT
//! Flash architecture metadata. Device modules are opaque original bytes.
extern crate alloc;
use modelos_core::{gpu::program::{zero_copies, Recipe}, model::graph::Graph, Error, Result};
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
#[cfg(test)]
#[path = "native_hc_tests.rs"]
mod native_hc_tests;
#[cfg(test)]
#[path = "native_hc_write_tests.rs"]
mod native_hc_write_tests;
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

mod live;
pub use live::{Draft, DraftAppend, Live, Plan, Residency, Role};
mod experts_catalogue;
mod slots;
pub use experts_catalogue::{Experts, Format, Initial};

/// Checked immutable architecture input, retained through Instance retirement.
/// Loading retains declarations; activation publishes initialized state.
pub struct Model<'a> {
    image: modelos_core::image::Directory<'a>,
    pub(crate) graph: Graph<'a>,
    prompt: Prompt<'a>,
    live: Live,
    experts: Experts<'a>,
    /// Zero means the full declared attention context.
    pub window_cells: u64,
    /// A zero VA declares unbound capacity; an empty role means no drafter.
    pub draft_input: Option<Role>,
    pub draft_appends: alloc::vec::Vec<DraftAppend<'a>>,
    pub(crate) state: alloc::boxed::Box<state::allocation::StateFrame<'a>>,
    initialization: alloc::vec::Vec<modelos_core::image::InitSpan>,
    access_count: usize,
    reset_count: usize,
    sources: modelos_core::image::Sources<'a>,
    // Parse results borrowed from the immutable E-9 Image declarations.
    draft_graphs: [Result<Graph<'a>>; 4],
    native_mtp_graph: Result<Graph<'a>>,
    programs: [Graph<'a>; 2],
    pub(crate) recipe: Recipe<'a>,
    // Image declarations and the charged activation record share StateFrame.
    // The erased pointer keeps the immutable Image borrow covariant; activation
    // retains its mapped record until every reader drains.
    // Bind exclusively before readers; clear only after all consumers drain.
    // Retain the original Objects through retirement; binding grants no Version.
    pub(crate) native_state: core::cell::Cell<*const ()>,
    // The effective ports record lives in the activation's argument Object.
    // Publish exclusively before readers; retain its Object/mapping until
    // the walk and cancelled Steps drain.
    pub(crate) native_live: core::cell::Cell<*const Live>,
}
impl<'a> Model<'a> {
    /// Bind an Image port to its retained RAM backing during activation.
    pub(crate) fn bind_host(&self, mappings: &[&modelos_core::gpu::page_tables::Mapping], role: Role) -> Result<*mut u8> {
        let first = mappings.len() - modelos_core::image::staged_banks(&self.image).count();
        let mut staged = mappings[first..].iter();
        for tensors in [&self.image.tensors, self.image.controls()] {
            for b in 0..tensors.banks() {
                let bank = tensors.bank(b);
                let staging = (bank.tier == 1 && bank.aliases != 0 && bank.keep_staging != 0)
                    .then(|| staged.next().copied()).flatten();
                for a in bank.alias..bank.alias + bank.aliases {
                    let alias = tensors.alias(a);
                    if role.va < alias.va || role.va - alias.va >= bank.bytes { continue; }
                    let (mapping, offset) = if bank.tier == 1 {
                        (staging.ok_or(Error::Invalid)?, modelos_core::image::BANK_ALIGN + role.va - alias.va)
                    } else {
                        let range = modelos_core::image::retained_range(mappings, role.va, role.bytes).map_err(|_| Error::Invalid)?;
                        (range.mapping(), role.va - range.mapping().virtual_address())
                    };
                    let offset = mapping.object_offset() + offset;
                    return Ok(unsafe { modelos_core::platform::objects::ram_cpu_address(mapping.object()).add(offset as usize) });
                }
            }
        }
        Err(Error::Invalid)
    }
    /// Immutable architecture data from this Image's directory.
    pub fn architecture(&self, index: u32) -> Result<&'a [u8]> {
        self.image.architecture(index).map_err(|_| Error::Invalid)
    }
    /// Physical storage shared by the logical prompt chunk and the original
    /// native HC window ABI. This does not select a round or raise its budget.
    pub(crate) fn execution_rows(&self) -> u32 {
        self.graph.shape_classes()
            .map(|shape| shape.passes().next().unwrap().rows)
            .max().unwrap_or(0)
    }
    /// One module as the Program the loader uploads: its body sits at the
    /// prompt part's own file origin plus its offset inside that part.
    pub(crate) fn graph_program(
        &self,
        module: u32,
        function_only: bool,
        symbol: &'a [u8],
    ) -> Result<modelos_core::image::Program<'a>> {
        let source = self.prompt.module_source(module);
        Ok(modelos_core::image::Program {
            role: if function_only { symbol } else {
                (0..self.prompt.kernels()).find_map(|index| {
                    self.prompt.kernel(index).filter(|entry| entry.module == module && entry.name.as_bytes() == symbol)
                        .map(|_| self.prompt.program_role(index))
                }).ok_or(Error::Invalid)?
            },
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
        let (live, window_cells, draft_input, draft_appends) = Live::parse(slot_data)?;
        if live.slots.count == 0 || live.slots.count as usize > runtime::MAX_REQUESTS {
            return Err(Error::Capacity);
        }
        let mut experts = Experts::parse(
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
        experts.bind_sources(&sources)?;
        let parse_graph = |index| image.architecture(index).map_err(|_| Error::Invalid).and_then(Graph::parse);
        let graph = parse_graph(0)?;
        let draft_graphs = core::array::from_fn(|index| parse_graph(index as u32 + 1));
        let native_mtp_graph = parse_graph(13 + 2 * prompt.weights().geometry().layers);
        let programs = [parse_graph(14 + 2 * experts.layers())?,
            parse_graph(15 + 2 * experts.layers())?];
        let recipe = Recipe::parse(image.architecture(16 + 2 * experts.layers())?).map_err(|_| Error::Invalid)?;
        let declaration = image.part(Part::State)?.ok_or(Error::Invalid)?;
        let mut shape = state::Shape::parse(declaration)?;
        shape.window_cells = window_cells;
        let geometry = prompt.weights().geometry();
        if geometry.attention_interval < 2 || geometry.head_dim == 0 || geometry.head_dim % 64 != 0
            || geometry.layers < geometry.attention_interval || geometry.conv == 0
        {
            return Err(Error::Invalid);
        }
        // Flash-Next (2560, 4, 10) uses the original fixed PLE, MTP HC and combine
        // binaries. Qwen4-35B (2048, 4, 8, no MTP) runs only on an Image that
        // carries its wide gate/up and top-8 combine kernels.
        let has = |needles: &[&str]| needles.iter().all(|n| (0..prompt.kernels()).any(|i|
            prompt.kernel(i).is_some_and(|e| e.name.contains(n))));
        let supported = match (geometry.n, geometry.hc, geometry.top_k) {
            (2560, 4, 10) => prompt.weights().draft_options().is_none() || geometry.lr == 320,
            (2048, 4, 8) => prompt.weights().draft_options().is_none() && geometry.lr == 256
                && has(&["native_gu_multi_kernelILi23ELb0ELb0E", "native_gu_multi_kernelILi23ELb0ELb1E", "combine_k8_vec4"]),
            _ => false,
        };
        if !supported || (0..experts.layers()).any(|layer| experts.format(layer).unwrap().tail != 0) {
            return Err(Error::Invalid);
        }
        let extra = &declaration[shape.raw.len()..];
        let storage: [u64; 2] = unsafe { modelos_core::image::record(extra, 0) }?;
        let bank = modelos_core::image::bank_binding::Bank::new(&extra[16..], live.slots.count, 0)?;
        let state = alloc::boxed::Box::new(state::allocation::StateFrame {
            shape, bank, banks: live.slots.count, resets: &[], record: core::ptr::null(), rotary: None, storage,
        });
        let mut model = Self {
            state,
            initialization: alloc::vec::Vec::new(),
            access_count: 0,
            reset_count: 0,
            draft_graphs,
            graph,
            native_mtp_graph,
            programs,
            recipe,
            sources,
            image,
            prompt,
            live,
            experts,
            window_cells,
            draft_input,
            draft_appends,
            native_state: core::cell::Cell::new(core::ptr::null()),
            native_live: core::cell::Cell::new(core::ptr::null()),
        };
        {
            let state = &model.state;
            model.native_state.set(core::ptr::from_ref(&**state).cast());
            use modelos_core::image::{InitSpan, Initialization};
            use state::allocation::ZERO_BYTES;
            let copies = &mut model.initialization;
            for region in state.shape.access_regions() {
                model.access_count += 1;
                if (5..=9).contains(&region.role) { continue; }
                let (canonical, bytes) = (region.address, region.bytes);
                copies.push(InitSpan { source: Initialization::Zero, offset: canonical, bytes });
                if region.role == 10 {
                    let pool = state.shape.positional_record(region.layer);
                    let prompt = model.image.part(Part::Prompt)?.ok_or(Error::Invalid)?;
                    let origin = model.image.prompt_offset().wrapping_add(
                        (pool.page_table as usize).wrapping_sub(prompt.as_ptr() as usize) as u64,
                    );
                    copies.push(InitSpan { source: Initialization::Payload(origin as u64), offset: canonical, bytes });
                    continue;
                }
                if state.storage[0] != 0 { continue; }
                let tensors = &model.image.tensors;
                for b in 0..tensors.banks() {
                    let bank = tensors.bank(b);
                    let base = tensors.alias(bank.alias).va;
                    for s in bank.first..bank.first + bank.count {
                        let span = tensors.initialization(s);
                        let Initialization::Payload(source) = span.source else { continue };
                        let lo = canonical.max(base + span.offset);
                        let hi = (canonical + bytes).min(base + span.offset + span.bytes);
                        if lo < hi {
                            let source = source + lo - base - span.offset;
                            source.checked_add(hi - lo).filter(|end| *end <= model.image.initializer_bytes()).ok_or(Error::Invalid)?;
                            u32::try_from(hi - lo).map_err(|_| Error::Capacity)?;
                            copies.push(InitSpan { source: Initialization::Payload(source),
                                offset: lo, bytes: hi - lo });
                        }
                    }
                }
            }
            model.reset_count = model.initialization.iter().map(|copy| match copy.source {
                Initialization::Zero => zero_copies(0, 0, copy.bytes, ZERO_BYTES as u64).count(),
                _ => 1,
            }).sum::<usize>() + usize::from(model.prompt.weights().rotary_table().is_some_and(|table| !table.is_empty()));
        }

        Ok(model)
    }
    /// The Image envelope its own bytes and Live port declare.
    ///
    /// Every field is read from the Image — its directory's key, vocabulary
    /// and context, its weights' geometry, and its Live port's token and slot
    /// counts — so a caller comparing an admitted `Image` against this is
    /// comparing it against the Image, not against a formula.
    pub fn facts(&self) -> modelos_core::image::Envelope {
        let description = self.image.description();
        let g = self.prompt.weights().geometry();
        modelos_core::image::Envelope {
            bytes: description.context,
            key: description.key,
            // The graph family: neither of Qwen's two native backends, and
            // the value `Qwen::validate_native` refuses.
            family: 2,
            layers: g.layers,
            hidden: g.n,
            kv_heads: g.kv_heads,
            vocab: description.vocab,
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
            // Admission and storage use the same declared pass capacity.
            rows: self.execution_rows(),
            programs: self.image.program_banks(),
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
    pub(crate) fn composed_draft_declared(&self) -> bool {
        self.prompt.weights().draft_options().is_some() && self.draft_input.is_some()
    }
    pub fn sources(&self) -> &modelos_core::image::Sources<'a> {
        &self.sources
    }
    pub fn experts(&self) -> &Experts<'a> {
        &self.experts
    }
    /// Metadata only, for the Engine to reserve/initialize the declared banks.
    pub fn slot_schema(&self, slot: u32) -> modelos_core::image::bank_binding::Bank<'_> {
        self.native_state().expect("state declarations or activation binding").bank.select(slot)
    }
    /// Activation relocates the declaration's addresses into its retained StateFrame.
    pub(crate) fn state(&self) -> &state::Shape<'a> {
        &self.native_state().expect("state declarations or activation binding").shape
    }
    pub(crate) fn native_state(&self) -> Option<&state::allocation::StateFrame<'a>> {
        unsafe {
            self.native_state
                .get()
                .cast::<state::allocation::StateFrame<'a>>()
                .as_ref()
        }
    }

}

pub mod program;

pub mod linear;

pub mod qsa;

pub mod mmq;
/// Original E-9 draft K/V batch geometry and launch preparation.
pub mod mtp;


#[cfg(test)]
#[path = "prelude_tests.rs"]
mod prelude_tests;

pub mod hc;

/// Flash's rounds as architecture graphs for the OS's one composer.
pub mod arch;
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
