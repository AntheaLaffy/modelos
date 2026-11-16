// SPDX-License-Identifier: MIT
//! Flash architecture metadata. Device modules are opaque original bytes.
use modelos_core::{Error, Result};
/// Flash-owned state schema, live page maps and checkpoint Region planning.
pub mod state;
pub mod decision;
mod prompt;
pub use prompt::{Prompt, PromptEntry, PromptMmq, PromptModule};
/// The layer kinds a prompt pass places, and one layer's identity.
pub mod forward;

pub mod runtime;
pub mod prompt_step;
pub use prompt_step::{Layer, Stage};

mod weights;
pub use weights::{
    Block as WeightBlock, Geometry as WeightGeometry, Rotary, StateOperands, Weight, WeightSource,
    Weights,
};

fn record<T: Copy>(data: &[u8], at: u64) -> Result<T> {
    let at = usize::try_from(at).map_err(|_| Error::Invalid)?;
    let end = at.checked_add(core::mem::size_of::<T>()).ok_or(Error::Invalid)?;
    let bytes = data.get(at..end).ok_or(Error::Invalid)?;
    Ok(unsafe { core::ptr::read_unaligned(bytes.as_ptr().cast()) })
}

mod live;
pub use live::{Draft, Live, Plan, Residency, Role};
mod slots;
mod tier;
pub use tier::{ExpertPart,Experts, Format, Initial};

/// Checked immutable architecture input, retained through Instance retirement.
/// Constructing it acquires no resources and publishes no initialized state.
pub struct Model<'a> {
    image: modelos_core::image::Directory<'a>,
    prompt: Prompt<'a>,
    live: Live,
    experts: Experts<'a>,
    slot_data: &'a [u8],
    sources: modelos_core::image::Sources<'a>,
}
impl<'a> Model<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        use modelos_core::image::{Directory, Part};
        let image = Directory::parse(data).map_err(|_| Error::Invalid)?;
        let prompt = Prompt::parse(image.part(Part::Prompt).map_err(|_| Error::Invalid)?.ok_or(Error::Invalid)?)?;
        let slot_data = image.part(Part::Live).map_err(|_| Error::Invalid)?.ok_or(Error::Invalid)?;
        let live = live::parse(slot_data)?;
        let experts = Experts::parse(image.part(Part::Experts).map_err(|_| Error::Invalid)?.ok_or(Error::Invalid)?)?;
        let g = prompt.weights().geometry()?;
        if g.layers != experts.layers()
            || g.layers != live.residency.layers
            || g.experts != experts.experts()
            || g.experts != live.residency.experts
            || g.top_k != live.top_k
        {
            return Err(Error::Invalid);
        }
        let sources=modelos_core::image::Sources::parse(image.part(Part::Catalogue).map_err(|_| Error::Invalid)?.ok_or(Error::Invalid)?).map_err(|_| Error::Invalid)?;
        if sources.logical_bytes()!=image.tensors.pack_bytes() {return Err(Error::Invalid);}
        for i in 0..sources.object_count() {
            let object=sources.object(i).map_err(|_| Error::Invalid)?;
            if object.kind==1 {
                let block=(0..prompt.weights().blocks()).map(|i|prompt.weights().block(i))
                    .find(|b|b.as_ref().is_ok_and(|b|b.kind==object.dtype)).ok_or(Error::Invalid)??;
                object.validate_tensor(block.elements,block.bytes).map_err(|_| Error::Invalid)?;
            }
        }
        Ok(Self {
            sources,
            image,
            prompt,
            live,
            experts,
            slot_data,
        })
    }
    /// The Image header this model's own bytes and Live port declare.
    ///
    /// Every field is read from the Image — its directory's key, vocabulary
    /// and context, its weights' geometry, and its Live port's token and slot
    /// counts — so a caller comparing an admitted `Image` against this is
    /// comparing it against the Image, not against a formula.
    pub fn facts(&self) -> modelos_core::image::Header {
        let description = self.image.description();
        let g = self.prompt.weights().geometry().expect("a parsed Flash Image has a geometry");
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
            sequence: self.live.max_tokens,
            output: self.live.max_tokens,
            batch: self.live.max_tokens,
            rows: self.live.max_tokens,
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
    pub fn loads<'b>(&'b self,source:modelos_core::image::ModelSource,
        metadata_capacity:u64,source_capacity:u64)->Result<modelos_core::image::GraphLoads<'b,'a>> {
        modelos_core::image::GraphLoads::new(source,&self.image,metadata_capacity,source_capacity).map_err(|_| Error::Invalid)
    }
    pub fn image(&self) -> &modelos_core::image::Directory<'a> {
        &self.image
    }
    pub fn prompt(&self) -> &Prompt<'a> {
        &self.prompt
    }
    pub fn live(&self) -> &Live {
        &self.live
    }
    pub fn sources(&self)->&modelos_core::image::Sources<'a> {&self.sources}
    pub fn experts(&self) -> &Experts<'a> {
        &self.experts
    }
    /// Bind the selected state slot to the Engine's retained Object leases.
    /// Slot0 obeys the same complete-span/actual-generation checks as others.
    pub fn bind_slot<'b>(
        &'b self,
        slot: u32,
        objects: &'b [modelos_core::image::BankObject<'b>],
    ) -> Result<modelos_core::image::BankBinding<'b>> {
        modelos_core::image::BankBinding::new(slots::bank(self.slot_data, &self.live, slot)?, objects)
            .map_err(|error| if error == modelos_core::image::Error::Stale { Error::Stale } else { Error::Invalid })
    }
    /// Metadata only, for the Engine to reserve/initialize the declared banks.
    pub fn slot_schema(&self, slot: u32) -> Result<modelos_core::memory::state::Bank<'_>> {
        slots::bank(self.slot_data, &self.live, slot)
    }
}

pub mod program;

pub mod linear;

pub mod hc;

pub mod gdn;

pub mod qsa;

pub mod mmq;

pub mod expert;

pub mod prelude;

/// CPU selection and existing queue Ops over original fenced MoE routing data.
pub mod cpu_layer;
