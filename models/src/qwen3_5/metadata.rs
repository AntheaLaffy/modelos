// SPDX-License-Identifier: MIT
//! Hybrid wave metadata from the same Qwen prompt arena/Memory reservations.
//! The existing common serializer validates prompt identity, Version and KV
//! write ownership; this module stages only the new architecture's operands.
use super::{forward, image::Schema, plan, prompt, prompt_tables, state, workspace};
use crate::qwen3::native::metadata as common;
use core::{mem::MaybeUninit, slice};
use modelos_core::gpu::{Error, Result};
use modelos_core::memory::state::transfer::MappedRange;
#[derive(Clone, Copy, Debug)]
#[repr(usize)]
enum Field {
    Ids,
    Store,
    Positions,
    Gdn,
    Initial,
    Expert,
    QueryIndptr,
    KvIndptr,
    Indices,
    LastPage,
    Requests,
    QueryTiles,
    KvTiles,
    OutputIndptr,
    MergeIndptr,
    Valid,
    Chunk,
    Total,
    Zeros,
    HasInitial,
    GdnIndptr,
    ChunkIndices,
    ChunkOffsets,
    SpecIndices,
    Accepted,
    StateRequests,
    DraftIds,
}
const FIELDS: usize = Field::DraftIds as usize + 1;
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Span {
    offset: u64,
    bytes: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    bytes: u64,
    base: u64,
    spans: [Span; FIELDS],
    rows: u32,
    prompt_rows: u32,
    gdn_chunk: u32,
    state_slots: u32,
    slot_bias: u32,
    tokens: u32,
    context: u32,
    vocab: u32,
    heads: u32,
    kv_heads: u32,
    splits: u32,
    state_bytes: u64,
    attention_tiles: [u32; 2],
    state: state::Layout,
}
impl Layout {
    pub fn for_model(schema: &Schema<'_>, tokens: u32) -> Result<Self> {
        let f = schema.facts();
        let rows = f.rows.min(workspace::PROMPT_WAVE_ROWS);
        let state = state::Layout::for_tokens(schema, tokens)?;
        let prefill = schema.compiled()?.prefill(schema)?.1;
        let attention_tiles = [
            schema.compiled()?.attention(false)?.1,
            schema.compiled()?.attention(true)?.1,
        ];
        if f.batch == 0
            || f.batch > 16
            || f.query_heads == 0
            || f.kv_heads == 0
            || f.query_heads % f.kv_heads != 0
            || f.attention_maximum == 0
        {
            return Err(Error::Unsupported);
        }
        let decode_blocks = (f.batch as u64)
            .checked_mul(f.attention_maximum as u64)
            .and_then(|n| {
                n.checked_mul((f.query_heads / f.kv_heads).div_ceil(attention_tiles[0]) as u64)
            })
            .ok_or(Error::Bounds)?;
        let prompt_blocks = (rows as u64)
            .checked_mul((f.query_heads / f.kv_heads) as u64)
            .ok_or(Error::Bounds)?
            .div_ceil(u64::from(attention_tiles[1]))
            .checked_add(f.batch as u64 - 1)
            .ok_or(Error::Bounds)?;
        let blocks = decode_blocks.max(prompt_blocks);
        let chunks = rows
            .div_ceil(prefill.chunk)
            .checked_add(f.batch - 1)
            .ok_or(Error::Bounds)?;
        if ![128, 2048].contains(&rows) || tokens >= i32::MAX as u32 || blocks > i32::MAX as u64 {
            return Err(Error::Bounds);
        }
        let mut result = Self {
            bytes: 0,
            base: 0,
            spans: [Span::default(); FIELDS],
            rows: f.batch,
            prompt_rows: rows,
            gdn_chunk: prefill.chunk,
            state_slots: prefill.state_slots,
            slot_bias: u32::from(state.has_mtp()),
            tokens,
            context: f.sequence,
            vocab: f.vocab,
            heads: f.query_heads,
            kv_heads: f.kv_heads,
            splits: f.attention_maximum,
            state_bytes: state.bytes(),
            attention_tiles,
            state,
        };
        for (field, count, width) in [
            (Field::Ids, rows as u64, 8),
            (Field::DraftIds, rows as u64, 4),
            (Field::Store, rows as u64, 8),
            (Field::Positions, rows as u64 * 3, 8),
            (Field::Gdn, f.batch as u64, 4),
            (Field::Initial, f.batch as u64, 4),
            (Field::Expert, 1, 4),
            (Field::QueryIndptr, f.batch as u64 + 1, 4),
            (Field::KvIndptr, f.batch as u64 + 1, 4),
            (Field::Indices, tokens as u64 + f.batch as u64 - 1, 4),
            (Field::LastPage, f.batch as u64, 4),
            (Field::Requests, blocks, 4),
            (Field::QueryTiles, blocks, 4),
            (Field::KvTiles, blocks, 4),
            (Field::OutputIndptr, f.batch as u64 + 1, 4),
            (Field::MergeIndptr, rows as u64 + 1, 4),
            (Field::Valid, blocks, 1),
            (Field::Chunk, 1, 4),
            (Field::Total, 1, 4),
            (Field::Zeros, 4096, 1),
            (Field::HasInitial, f.batch as u64, 1),
            (Field::GdnIndptr, f.batch as u64 + 1, 4),
            (Field::ChunkIndices, chunks as u64 * 2, 4),
            (Field::ChunkOffsets, f.batch as u64 + 1, 8),
            (
                Field::SpecIndices,
                f.batch as u64 * state.mtp_columns() as u64,
                4,
            ),
            (Field::Accepted, f.batch as u64, 4),
            (
                Field::StateRequests,
                f.batch as u64,
                core::mem::size_of::<forward::Request>() as u64,
            ),
        ] {
            let offset = result.bytes.checked_add(15).ok_or(Error::Bounds)? & !15;
            let bytes = count.checked_mul(width).ok_or(Error::Bounds)?;
            result.spans[field as usize] = Span { offset, bytes };
            result.bytes = offset.checked_add(bytes).ok_or(Error::Bounds)?;
        }
        result.base = result.bytes.checked_add(15).ok_or(Error::Bounds)? & !15;
        result.bytes = result
            .base
            .checked_add(common::Layout::capacity(rows, f.batch, tokens)?)
            .ok_or(Error::Bounds)?;
        Ok(result)
    }
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    fn view<'a>(&self, range: MappedRange<'a>, field: Field) -> Result<MappedRange<'a>> {
        let s = self.spans[field as usize];
        range.sub(s.offset, s.bytes)
    }
}
pub struct Round<'a> {
    pub common: common::Metadata<'a>,
    /// The KV's one range over every extent (`Model::initialize_metadata`).
    pub kv: MappedRange<'a>,
    /// None is direct attention; Some is the original split-KV chunk size.
    pub chunk: Option<u32>,
}
#[derive(Clone, Copy)]
pub struct Written {
    pub summary: plan::Summary,
    pub physical_rows: u32,
    pub prompt: Option<prompt_tables::Plan>,
    pub initial_count: u32,
    pub bytes: u64,
    verification: bool,
    requests: u32,
    causal: bool,
}
/// Actual input token followed by its drafts, packed in Work order. Previous
/// accepted counts include the mandatory input, as vLLM num_accepted_tokens.
pub struct Verification<'a> {
    pub tokens: &'a [u32],
    pub previous: &'a [Option<u32>],
}
pub struct Draft<'a> {
    /// Shifted next-token IDs, with the target's original positions/slots.
    pub tokens: &'a [u32],
    /// Same parent Step, whose preceding pass has fenced before staging.
    pub step: u64,
}
fn put(out: &mut [u8], span: Span, index: usize, value: u32) {
    let at = span.offset as usize + index * 4;
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
}
unsafe fn words<'a>(out: *mut u8, span: Span) -> &'a mut [u32] {
    slice::from_raw_parts_mut(
        out.add(span.offset as usize).cast(),
        span.bytes as usize / 4,
    )
}
impl Round<'_> {
    /// Every validation that can refuse precedes writes. No allocation, GPU
    /// publication, reservation, writer claim or Version change occurs here.
    pub fn write(&self, l: &Layout, out: &mut [u8]) -> Result<Written> {
        self.write_inner(l, out, None, None, None)
    }
    pub fn write_verification(
        &self,
        l: &Layout,
        out: &mut [u8],
        verification: Verification<'_>,
    ) -> Result<Written> {
        self.write_inner(l, out, Some(verification), None, None)
    }
    pub fn write_draft(&self, l: &Layout, out: &mut [u8], draft: Draft<'_>) -> Result<Written> {
        self.write_inner(l, out, None, Some(draft), None)
    }
    /// Original prompt operands, with the parent Step's retained KV writer.
    pub fn write_for_step(&self, l: &Layout, out: &mut [u8], step: u64) -> Result<Written> {
        self.write_inner(l, out, None, None, Some(step))
    }
    fn write_inner(
        &self,
        l: &Layout,
        out: &mut [u8],
        verification: Option<Verification<'_>>,
        draft: Option<Draft<'_>>,
        step: Option<u64>,
    ) -> Result<Written> {
        let b = &self.common;
        let live = b.work.len();
        // The retained input phase survives even when only one prompt token
        // remains. Count one does not turn extend arithmetic into decode.
        let verifying = verification.is_some();
        let drafting = draft.is_some();
        let parallel = !verifying && !drafting && (b.decode_rows as usize) < live;
        let logical = b
            .work
            .iter()
            .try_fold(0u32, |n, w| n.checked_add(w.count).ok_or(Error::Bounds))?;
        let rows = if parallel || (drafting && logical > 16) {
            workspace::prompt_rows(logical)?
        } else {
            workspace::padded_rows(if verifying || drafting {
                logical
            } else {
                u32::try_from(live).map_err(|_| Error::Bounds)?
            })?
        } as usize;
        let sequences = if parallel || verifying || drafting {
            live
        } else {
            rows
        };
        if live > l.rows as usize
            || rows > l.prompt_rows as usize
            || (parallel && self.chunk.is_some())
            || b.work.len() != b.assignments.len()
            || out.as_ptr() as usize % 8 != 0
            || l.bytes > out.len() as u64
            || b.context != l.context
            || b.vocabulary != l.vocab
            || b.kv_slots != l.tokens as u64 + 1
            || self.chunk == Some(0)
            || self.kv.address() != self.kv.mapping().virtual_address()
            || self.kv.mapping().object_offset() != 0
            || self.kv.bytes() < l.state_bytes
        {
            return Err(Error::Bounds);
        }
        if let Some(v) = &verification {
            if !l.state.has_mtp()
                || b.decode_rows != 0
                || v.tokens.len() != logical as usize
                || v.previous.len() != live
                || v.tokens.iter().any(|&token| token >= l.vocab)
            {
                return Err(Error::Invalid);
            }
            let mut row = 0;
            for (w, previous) in b.work.iter().zip(v.previous) {
                if w.count == 0
                    || w.count > l.state.mtp_columns()
                    || previous.is_some_and(|n| n == 0 || n > l.state.mtp_columns())
                    || v.tokens[row] != w.token
                {
                    return Err(Error::Invalid);
                }
                l.state
                    .recurrent_slot(w.handle.slot, l.state.mtp_columns() - 1)?;
                row += w.count as usize;
            }
        }
        if let Some(d) = &draft {
            if !l.state.has_mtp()
                || b.decode_rows != 0
                || self.chunk.is_some()
                || d.tokens.len() != logical as usize
                || d.step == 0
                || d.tokens.iter().any(|&token| token >= l.vocab)
            {
                return Err(Error::Invalid);
            }
        }
        let mut seqs: [MaybeUninit<plan::Sequence<'_>>; 16] = [const { MaybeUninit::uninit() }; 16];
        let mut indices = 0u64;
        let mut requests = [prompt_tables::Request::default(); 16];
        for (i, (w, a)) in b.work.iter().zip(b.assignments).enumerate() {
            let end = w.position.checked_add(w.count).ok_or(Error::Bounds)?;
            if w.count == 0
                || w.handle.slot >= l.rows
                || end > l.context
                || !a.kv().same_bytes(self.kv)
                || b.work[..i]
                    .iter()
                    .any(|previous| previous.handle.slot == w.handle.slot)
            {
                return Err(Error::Invalid);
            }
            let pages = a.slots().get(..end as usize).ok_or(Error::Bounds)?;
            if pages.is_empty() || pages.iter().any(|&p| p == 0 || p > l.tokens) {
                return Err(Error::Bounds);
            }
            let chunks = match self.chunk {
                Some(c) => end.div_ceil(c),
                None => 1,
            };
            if chunks > l.splits {
                return Err(Error::Bounds);
            }
            indices = indices.checked_add(end as u64).ok_or(Error::Bounds)?;
            seqs[i].write(plan::Sequence {
                queries: w.count,
                pages,
                last_page: 1,
            });
            requests[i] = prompt_tables::Request {
                slot: w.handle.slot + l.slot_bias,
                tokens: w.count,
                has_initial: w.position != 0,
            };
        }
        if indices > l.tokens as u64 {
            return Err(Error::Bounds);
        }
        // Immutable reserved page0 is initialized by the same owner. StoreKV
        // skips it; these rows have no Request, reservation or GDN state lease.
        let sink_page = [0u32];
        for seq in seqs.iter_mut().take(sequences).skip(live) {
            seq.write(plan::Sequence {
                queries: 1,
                pages: &sink_page,
                last_page: 1,
            });
        }
        let gdn = if parallel {
            Some(prompt_tables::Plan::new(
                &requests[..live],
                l.gdn_chunk,
                l.state_slots,
                l.prompt_rows,
            )?)
        } else {
            None
        };
        let configuration = plan::Configuration {
            query_heads: l.heads,
            kv_heads: l.kv_heads,
            query_tile: l.attention_tiles[usize::from(parallel || verifying || drafting)],
            page_size: 1,
            cache_pages: l.tokens + 1,
            kv_chunk: self.chunk,
        };
        let sequences =
            unsafe { slice::from_raw_parts(seqs.as_ptr().cast::<plan::Sequence<'_>>(), sequences) };
        let required = configuration.requirements(sequences)?;
        let span = |f: Field| l.spans[f as usize];
        if required.rows > l.prompt_rows
            || required.blocks as u64 > span(Field::Requests).bytes / 4
            || required.indices as u64 > span(Field::Indices).bytes / 4
            || required.partial_rows
                > if parallel {
                    rows as u32
                } else {
                    l.rows.checked_mul(l.splits).ok_or(Error::Bounds)?
                }
        {
            return Err(Error::Bounds);
        }
        // Existing common code checks every generation/Version/prompt/token,
        // cross-Request write alias and destination span before changing bytes.
        let base = match (&verification, &draft) {
            (Some(v), _) => b.write_tokens(&mut out[l.base as usize..], v.tokens)?,
            (_, Some(d)) => {
                b.write_tokens_for_step(&mut out[l.base as usize..], d.tokens, d.step)?
            }
            _ => match step {
                Some(step) => b.write_for_step(&mut out[l.base as usize..], step)?,
                None => b.write(&mut out[l.base as usize..])?,
            },
        };
        // All architecture-specific spans have canonical disjoint offsets.
        out[..l.base as usize].fill(0);
        let ptr = out.as_mut_ptr();
        let summary = unsafe {
            configuration.stage(
                sequences,
                plan::Tables {
                    query_indptr: words(ptr, span(Field::QueryIndptr)),
                    kv_indptr: words(ptr, span(Field::KvIndptr)),
                    indices: words(ptr, span(Field::Indices)),
                    last_page: words(ptr, span(Field::LastPage)),
                    requests: words(ptr, span(Field::Requests)),
                    query_tiles: words(ptr, span(Field::QueryTiles)),
                    kv_tiles: words(ptr, span(Field::KvTiles)),
                    output_indptr: words(ptr, span(Field::OutputIndptr)),
                    merge_indptr: words(ptr, span(Field::MergeIndptr)),
                    valid: slice::from_raw_parts_mut(
                        ptr.add(span(Field::Valid).offset as usize),
                        span(Field::Valid).bytes as usize,
                    ),
                    chunk_size: &mut *ptr.add(span(Field::Chunk).offset as usize).cast(),
                    total_rows: &mut *ptr.add(span(Field::Total).offset as usize).cast(),
                },
            )
        }?;
        // Decode dummy rows retain negative state indices and immutable KV0.
        for i in 0..if parallel || verifying || drafting {
            live
        } else {
            rows
        } {
            put(out, span(Field::Gdn), i, u32::MAX);
        }
        let mut initial_count = 0;
        let mut row = 0;
        for (i, w) in b.work.iter().enumerate() {
            if let Some(v) = &verification {
                put(out, span(Field::GdnIndptr), i, row as u32);
                put(out, span(Field::GdnIndptr), i + 1, row as u32 + w.count);
                put(out, span(Field::Accepted), i, v.previous[i].unwrap_or(1));
                for column in 0..l.state.mtp_columns() {
                    put(
                        out,
                        span(Field::SpecIndices),
                        i * l.state.mtp_columns() as usize + column as usize,
                        l.state.recurrent_slot(w.handle.slot, column)?,
                    );
                }
            }
            // Integer CPU lease descriptors are retained beside the device
            // tables. Every target row can be saved before draft scratch reuse.
            unsafe {
                ptr.add(span(Field::StateRequests).offset as usize)
                    .cast::<forward::Request>()
                    .add(i)
                    .write(forward::Request {
                        slot: w.handle.slot + l.slot_bias,
                        tokens: w.count,
                        previous: verification
                            .as_ref()
                            .and_then(|v| v.previous[i])
                            .unwrap_or(0),
                    });
            }
            for _ in 0..w.count {
                for (field, offset) in [(Field::Ids, base.ids), (Field::Store, base.slots)] {
                    let source = l.base as usize + offset as usize + row * 8;
                    let value = u64::from_le_bytes(out[source..source + 8].try_into().unwrap());
                    let at = span(field).offset as usize + row * 8;
                    out[at..at + 8].copy_from_slice(&value.to_le_bytes());
                    if let Field::Ids = field {
                        put(out, span(Field::DraftIds), row, value as u32);
                    }
                }
                let source = l.base as usize + base.positions as usize + row * 8;
                let position = u64::from_le_bytes(out[source..source + 8].try_into().unwrap());
                for axis in 0..3 {
                    let at = span(Field::Positions).offset as usize + (axis * rows + row) * 8;
                    out[at..at + 8].copy_from_slice(&position.to_le_bytes());
                }
                row += 1;
            }
            put(out, span(Field::Gdn), i, w.handle.slot + l.slot_bias);
            if w.position == 0 && !drafting {
                put(
                    out,
                    span(Field::Initial),
                    initial_count as usize,
                    w.handle.slot,
                );
                initial_count += 1;
            }
        }
        if let Some(p) = gdn {
            unsafe {
                p.write(prompt_tables::Tables {
                    indices: slice::from_raw_parts_mut(
                        ptr.add(span(Field::Gdn).offset as usize).cast(),
                        l.rows as usize,
                    ),
                    has_initial: slice::from_raw_parts_mut(
                        ptr.add(span(Field::HasInitial).offset as usize),
                        l.rows as usize,
                    ),
                    indptr: slice::from_raw_parts_mut(
                        ptr.add(span(Field::GdnIndptr).offset as usize).cast(),
                        l.rows as usize + 1,
                    ),
                    chunk_indices: slice::from_raw_parts_mut(
                        ptr.add(span(Field::ChunkIndices).offset as usize).cast(),
                        span(Field::ChunkIndices).bytes as usize / 4,
                    ),
                    chunk_offsets: slice::from_raw_parts_mut(
                        ptr.add(span(Field::ChunkOffsets).offset as usize).cast(),
                        l.rows as usize + 1,
                    ),
                })?;
            }
        }
        put(out, span(Field::Expert), 0, rows as u32);
        let zero = span(Field::Zeros);
        out[zero.offset as usize..(zero.offset + zero.bytes) as usize].fill(0);
        Ok(Written {
            summary,
            physical_rows: rows as u32,
            prompt: gdn,
            initial_count,
            bytes: l.base + base.bytes,
            verification: verifying,
            requests: live as u32,
            causal: parallel || verifying || drafting,
        })
    }
}
pub struct Prompt<'a> {
    pub plan: prompt_tables::Plan,
    pub tables: prompt::Tables<'a>,
}
pub struct Bound<'a> {
    pub inputs: forward::Inputs<'a>,
    pub physical_rows: u32,
    pub prompt: Option<Prompt<'a>>,
    pub initial_slots: &'a [u32],
    pub zeros: MappedRange<'a>,
    pub draft_ids: MappedRange<'a>,
}
impl Written {
    /// # Safety
    /// `cpu` is the exact initialized CPU alias written above, excluded from
    /// other writers until every accepted Step drains. `range` is its retained
    /// GPU destination, initialized by the same Program's CE copy before use.
    /// No metadata writer/retirement may outlive the returned borrowed views.
    pub unsafe fn bind<'a>(
        &self,
        l: &Layout,
        cpu: &'a [u8],
        range: MappedRange<'a>,
    ) -> Result<Bound<'a>> {
        if range.bytes() < l.bytes
            || (cpu.len() as u64) < self.bytes
            || self.initial_count > l.rows
            || self.requests > l.rows
            || cpu.as_ptr() as usize % 8 != 0
        {
            return Err(Error::Bounds);
        }
        let view = |f| l.view(range, f);
        let requests = slice::from_raw_parts(
            cpu.as_ptr()
                .add(l.spans[Field::StateRequests as usize].offset as usize)
                .cast(),
            self.requests as usize,
        );
        let inputs = forward::Inputs {
            requests,
            causal: self.causal,
            ids: view(Field::Ids)?,
            positions: view(Field::Positions)?,
            gdn_indices: view(Field::Gdn)?,
            store_indices: view(Field::Store)?,
            expert_mask: view(Field::Expert)?,
            summary: self.summary,
            verification: if self.verification {
                Some(forward::Verification {
                    requests,
                    state_indices: view(Field::SpecIndices)?,
                    cu_seqlens: view(Field::GdnIndptr)?,
                    accepted: view(Field::Accepted)?,
                })
            } else {
                None
            },
            tables: forward::Tables {
                query_indptr: view(Field::QueryIndptr)?,
                kv_indptr: view(Field::KvIndptr)?,
                indices: view(Field::Indices)?,
                last_page: view(Field::LastPage)?,
                requests: view(Field::Requests)?,
                query_tiles: view(Field::QueryTiles)?,
                kv_tiles: view(Field::KvTiles)?,
                merge_indptr: view(Field::MergeIndptr)?,
                output_indptr: view(Field::OutputIndptr)?,
                valid: view(Field::Valid)?,
                chunk_size: view(Field::Chunk)?,
                total_rows: view(Field::Total)?,
            },
        };
        let initial = l.spans[Field::Initial as usize];
        let initial_slots = slice::from_raw_parts(
            cpu.as_ptr().add(initial.offset as usize).cast(),
            self.initial_count as usize,
        );
        let prompt = if let Some(plan) = self.prompt {
            Some(Prompt {
                plan,
                tables: prompt::Tables {
                    indices: view(Field::Gdn)?,
                    has_initial: view(Field::HasInitial)?,
                    indptr: view(Field::GdnIndptr)?,
                    chunk_indices: view(Field::ChunkIndices)?,
                    chunk_offsets: view(Field::ChunkOffsets)?,
                },
            })
        } else {
            None
        };
        Ok(Bound {
            inputs,
            physical_rows: self.physical_rows,
            prompt,
            initial_slots,
            zeros: view(Field::Zeros)?,
            draft_ids: view(Field::DraftIds)?,
        })
    }
}
/// Coherent metadata port retained by the same activation/round owner.
pub struct Port<'a> {
    layout: Layout,
    source: MappedRange<'a>,
    destination: MappedRange<'a>,
    cpu: &'a [core::cell::UnsafeCell<u8>],
    kv: MappedRange<'a>,
}
pub struct Prepared<'a> {
    pub bound: Bound<'a>,
    pub publication: Option<super::commands::Command<'a>>,
    pub bytes: u64,
}
impl<'a> Port<'a> {
    pub(crate) fn source(&self) -> MappedRange<'a> {
        self.source
    }
    /// Copy the current serialized input data into the caller's charged slot.
    /// CPU request identities remain in this activation's stable metadata frame.
    /// The caller excludes every old reader until the matching Step drains.
    pub(crate) unsafe fn copy_source_into(
        &self,
        source: MappedRange<'a>,
        cpu: &[core::cell::UnsafeCell<u8>],
        bytes: u32,
    ) -> Result<crate::qwen3::program::InputUpload<'a>> {
        if u64::from(bytes) > source.bytes()
            || bytes as usize > cpu.len()
            || bytes as usize > self.cpu.len()
            || source.overlaps(self.destination)
            || source.overlaps(self.source)
            || source.address() & 15 != 0
        {
            return Err(Error::Invalid);
        }
        for (target, original) in cpu.iter().zip(self.cpu).take(bytes as usize) {
            target.get().write(original.get().read());
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        Ok(crate::qwen3::program::InputUpload {
            source,
            destination: self.destination,
            bytes,
        })
    }
    pub(crate) fn bytes(&self) -> u64 {
        self.layout.bytes
    }
    pub(crate) fn destination(&self) -> MappedRange<'a> {
        self.destination
    }
    pub(crate) fn kv(&self) -> MappedRange<'a> {
        self.kv
    }
    pub(crate) fn tokens(&self) -> u32 {
        self.layout.tokens
    }
    /// # Safety
    /// `cpu` is the exact coherent RAM alias of source after its MMU fence.
    /// The owner retains every allocation and excludes metadata writers until
    /// the previous accepted Step drains, including recovery and retirement.
    /// No data initialization of destination or KV follows from this call.
    pub unsafe fn after_mapping(
        layout: Layout,
        source: MappedRange<'a>,
        cpu: &'a [core::cell::UnsafeCell<u8>],
        destination: MappedRange<'a>,
        kv: MappedRange<'a>,
    ) -> Result<Self> {
        let same = core::ptr::eq(source.mapping(), destination.mapping())
            && source.address() == destination.address();
        if (cpu.len() as u64) < layout.bytes
            || cpu.len() as u64 > source.bytes()
            || destination.bytes() < layout.bytes
            || cpu.as_ptr() as usize % 8 != 0
            || source.address() % 16 != 0
            || destination.address() % 16 != 0
            || (!same && source.overlaps(destination))
            || kv.bytes() < layout.state_bytes
            || kv.address() != kv.mapping().virtual_address()
            || kv.mapping().object_offset() != 0
            || kv.mappings().any(|m| {
                m.object() == source.mapping().object()
                    || m.object() == destination.mapping().object()
            })
        {
            return Err(Error::Bounds);
        }
        Ok(Self {
            layout,
            source,
            destination,
            cpu,
            kv,
        })
    }
    /// # Safety
    /// This is the sole idle owner's metadata writer. Every old CPU/GPU reader
    /// drained, and no other writer/retirement races the returned round. The
    /// same Program records publication before state initialization/compute.
    /// The caller retains these exact Memory reservations and GDN row leases
    /// through that round's real fence; serialized indices do not retain pins.
    pub unsafe fn prepare(
        &self,
        common: common::Metadata<'_>,
        chunk: Option<u32>,
    ) -> Result<Prepared<'a>> {
        self.prepare_inner(common, chunk, None, None, None)
    }
    /// # Safety
    /// Same drained-owner and retained reservation contract as `prepare`.
    /// Candidate IDs are known inputs, never a readiness or Commit receipt.
    pub(crate) unsafe fn prepare_verification(
        &self,
        common: common::Metadata<'_>,
        verification: Verification<'_>,
        chunk: Option<u32>,
    ) -> Result<Prepared<'a>> {
        self.prepare_inner(common, chunk, Some(verification), None, None)
    }
    /// # Safety
    /// The same parent Step owns these reservations and its preceding pass
    /// has fenced. No old metadata or descriptor reader remains in flight.
    pub(crate) unsafe fn prepare_draft(
        &self,
        common: common::Metadata<'_>,
        draft: Draft<'_>,
    ) -> Result<Prepared<'a>> {
        self.prepare_inner(common, None, None, Some(draft), None)
    }
    /// # Safety
    /// The preceding pass fenced; the same parent Step retains every writer.
    pub(crate) unsafe fn prepare_for_step(
        &self,
        common: common::Metadata<'_>,
        step: u64,
    ) -> Result<Prepared<'a>> {
        self.prepare_inner(common, None, None, None, Some(step))
    }
    unsafe fn prepare_inner(
        &self,
        common: common::Metadata<'_>,
        chunk: Option<u32>,
        verification: Option<Verification<'_>>,
        draft: Option<Draft<'_>>,
        step: Option<u64>,
    ) -> Result<Prepared<'a>> {
        let out =
            slice::from_raw_parts_mut(self.cpu.as_ptr().cast::<u8>().cast_mut(), self.cpu.len());
        let round = Round {
            common,
            kv: self.kv,
            chunk,
        };
        let written = match (verification, draft) {
            (Some(v), _) => round.write_verification(&self.layout, out, v)?,
            (_, Some(d)) => round.write_draft(&self.layout, out, d)?,
            _ => match step {
                Some(step) => round.write_for_step(&self.layout, out, step)?,
                None => round.write(&self.layout, out)?,
            },
        };
        out[written.bytes as usize..].fill(0);
        let bound = written.bind(&self.layout, out, self.destination)?;
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        let same = core::ptr::eq(self.source.mapping(), self.destination.mapping())
            && self.source.address() == self.destination.address();
        let publication = if same {
            None
        } else {
            Some(super::commands::Command::Copy {
                source: self.source.address(),
                destination: self.destination.address(),
                bytes: u32::try_from(written.bytes).map_err(|_| Error::Bounds)?,
            })
        };
        Ok(Prepared {
            bound,
            publication,
            bytes: written.bytes,
        })
    }
}
