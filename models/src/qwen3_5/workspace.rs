// SPDX-License-Identifier: MIT
//! Geometry of one owner-charged decode/prompt scratch Mapping. No allocator.
use super::image::Schema;
use modelos_core::gpu::{Error, Result};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::model::graph::{Graph, MAX_BUFFERS};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Buffer {
    MtpTarget,
    Residual,
    Hidden,
    Packed,
    QuantFp8,
    GateBa,
    Qkv,
    Z,
    A,
    B,
    Value,
    Normalized,
    Rstd,
    Query,
    Key,
    Gate,
    KeyDiv,
    ValueDiv,
    KeyFp8,
    ValueFp8,
    Attention,
    GateUp,
    Activation,
    QuantFp4,
    Logits,
    LogitsFloat,
    ScaleFp4,
    Fp8Workspace,
    GateWorkspace,
    AttentionPartial,
    AttentionLse,
    SamplePartial,
    Semaphores,
    Tokens,
    Zeros,
    PromptQ,
    PromptK,
    PromptV,
    PromptQNorm,
    PromptKNorm,
    PromptG,
    PromptBeta,
    PromptCumulative,
    PromptA,
    PromptW,
    PromptU,
    PromptVNew,
    PromptH,
    HeadHidden,
    MtpConcat,
    MtpWorkspace,
}
pub const COUNT: usize = Buffer::MtpWorkspace as usize + 1;
/// Original available matrix shapes. Padded rows own no Request/state slot;
/// metadata supplies the source kernels' negative GDN index and KV sink0.
pub fn padded_rows(live: u32) -> Result<u32> {
    match live {
        1 => Ok(1),
        2..=16 => Ok(16),
        _ => Err(Error::Bounds),
    }
}
/// Largest original prompt matrix specialization. Logical Step rows may
/// span several fenced waves through the same charged scratch arena.
pub const PROMPT_WAVE_ROWS: u32 = 2048;
pub fn prompt_rows(tokens: u32) -> Result<u32> {
    match tokens {
        1..=128 => Ok(128),
        129..=2048 => Ok(2048),
        _ => Err(Error::Bounds),
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    key: u64,
    rows: u32,
    sample_rows: u32,
    requests: u32,
    chunks: u32,
    prompt: bool,
    bytes: u64,
    offsets: [u64; COUNT],
    sizes: [u64; COUNT],
    facts: [[u8; 4]; 7],
}


impl Layout {
    /// One owner reserves the maximum arena once. Row/chunk views for a
    /// particular drained round never create another Mapping or allocation.
    pub fn maximum(schema: &Schema<'_>, graph: &Graph<'_>) -> Result<Self> {
        let f = schema.facts();
        let chunk = schema.compiled().unique(super::Op::PrefillKkt)?.constants()[3];
        Self::for_shape(schema, graph, f.rows.min(PROMPT_WAVE_ROWS),
            Some((f.batch, f.rows.min(PROMPT_WAVE_ROWS).div_ceil(chunk) + f.batch - 1)))
    }
    /// Original matrix rows, with a prompt's live Requests and chunk count.
    pub fn for_shape(schema: &Schema<'_>, graph: &Graph<'_>, rows: u32, prompt: Option<(u32, u32)>) -> Result<Self> {
        let (requests, chunks) = prompt.unwrap_or((rows, 0));
        let prompt = prompt.is_some();
        let sample_rows = if prompt { padded_rows(requests)? } else { rows };
        let mut semaphores = u64::from(sample_rows) * 4;
        let mut workspace = 1;
        let mtp = schema.mtp();
        for weight in super::mtp::Weight::ALL {
            workspace = workspace.max(mtp.projection(weight, sample_rows)?.workspace_bytes(sample_rows)?);
            if prompt {
                let projection = mtp.projection(weight, rows)?;
                workspace = workspace.max(projection.workspace_bytes(rows)?);
                semaphores = semaphores.max(projection.semaphore_bytes(&schema.recipe, rows)?);
            }
        }
        // Only round data crosses into the Image's buffer declarations:
        // sample rows, chunks, prompt rows/head rows, attention splits, and
        // the original projection recipes' dynamic workspaces.
        let facts = [sample_rows, chunks, if prompt { rows } else { 0 },
            if prompt { sample_rows } else { 0 },
            if prompt { 1 } else { schema.facts().attention_maximum },
            semaphores as u32, workspace as u32].map(u32::to_le_bytes);
        let graph = graph.with_facts(&facts);
        let mut offsets = [0; MAX_BUFFERS];
        let bytes = graph.layout(rows, &mut offsets).map_err(Error::from)?;
        let mut sizes = [0; COUNT];
        for (i, bytes) in sizes.iter_mut().enumerate() {
            *bytes = graph.buffer_bytes(i as u32, rows).map_err(Error::from)?;
        }
        Ok(Self { key: schema.facts().key, rows, sample_rows, requests, chunks,
            prompt, bytes: (bytes + 255) & !255, sizes, facts,
            offsets: core::array::from_fn(|i| offsets[i]) })
    }
    pub fn offsets(&self) -> &[u64; COUNT] {
        &self.offsets
    }
    pub fn facts(&self) -> &[[u8; 4]; 7] {
        &self.facts
    }
    pub fn shape(&self) -> (u32, Option<(u32, u32)>) {
        (self.rows, self.prompt.then_some((self.requests, self.chunks)))
    }
    pub fn rows(&self) -> u32 {
        self.rows
    }
    pub fn sample_rows(&self) -> u32 {
        self.sample_rows
    }
    pub fn requests(&self) -> u32 {
        self.requests
    }
    pub fn chunks(&self) -> u32 {
        self.chunks
    }
    pub fn is_prompt(&self) -> bool {
        self.prompt
    }
    pub(super) fn sample_layout(&self) -> Self {
        let mut result = *self;
        result.rows = self.sample_rows;
        result.prompt = false;
        result
    }
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    pub fn view<'a>(&self, range: MappedRange<'a>, buffer: Buffer) -> MappedRange<'a> {
        let index = buffer as usize;
        range.sub(self.offsets[index], self.sizes[index])
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decode_rows_pad_to_the_original_matrix_shapes() {
        assert_eq!(padded_rows(1), Ok(1));
        assert_eq!(padded_rows(2), Ok(16));
        assert_eq!(padded_rows(16), Ok(16));
        assert_eq!(padded_rows(0), Err(Error::Bounds));
        assert_eq!(padded_rows(17), Err(Error::Bounds));
    }
    #[test]
    fn prompt_rows_pick_the_smaller_specialization_that_fits() {
        assert_eq!(prompt_rows(1), Ok(128));
        assert_eq!(prompt_rows(128), Ok(128));
        assert_eq!(prompt_rows(129), Ok(2048));
        assert_eq!(prompt_rows(PROMPT_WAVE_ROWS), Ok(2048));
        assert_eq!(prompt_rows(0), Err(Error::Bounds));
        assert_eq!(prompt_rows(PROMPT_WAVE_ROWS + 1), Err(Error::Bounds));
    }
}
