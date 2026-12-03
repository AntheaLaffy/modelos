// SPDX-License-Identifier: MIT
//! Hybrid wave metadata from the same Qwen prompt arena/Memory reservations.
//! Frozen Work and retained assignments write the kernel operands directly.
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
    spans: [Span; FIELDS],
    pub(crate) gdn_chunk: u32,
    pub(crate) conv_tokens: u32,
    heads: u32,
    kv_heads: u32,
    splits: u32,
    pub(crate) attention_tiles: [u32; 2],
    state: state::Layout,
}
impl Layout {
    pub fn for_model(schema: &Schema<'_>, tokens: u32) -> Result<Self> {
        let f = schema.facts();
        let rows = f.rows.min(workspace::PROMPT_WAVE_ROWS);
        let state = state::Layout::for_tokens(schema, tokens)?;
        let chunk = schema.compiled().unique(super::Op::PrefillKkt)?.constants()[3];
        let conv_tokens = schema.compiled().unique(super::Op::PrefillConvolution)?.constants()[0];
        let attention_tiles = [
            schema.compiled().attention(false)?.1,
            schema.compiled().attention(true)?.1,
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
            * f.attention_maximum as u64
            * (f.query_heads / f.kv_heads).div_ceil(attention_tiles[0]) as u64;
        let prompt_blocks = ((rows as u64) * (f.query_heads / f.kv_heads) as u64)
            .div_ceil(u64::from(attention_tiles[1]))
            + f.batch as u64
            - 1;
        let blocks = decode_blocks.max(prompt_blocks);
        let chunks = rows.div_ceil(chunk) + f.batch - 1;
        let mut result = Self {
            bytes: 0,
            spans: [Span::default(); FIELDS],
            gdn_chunk: chunk,
            conv_tokens,
            heads: f.query_heads,
            kv_heads: f.kv_heads,
            splits: f.attention_maximum,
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
            (Field::LastPage, f.batch as u64, 4),
            (Field::Requests, blocks, 4),
            (Field::QueryTiles, blocks, 4),
            (Field::KvTiles, blocks, 4),
            (Field::OutputIndptr, f.batch as u64 + 1, 4),
            (Field::MergeIndptr, rows as u64 + 1, 4),
            (Field::Valid, blocks, 1),
            (Field::Chunk, 1, 4),
            (Field::Total, 1, 4),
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
            (Field::Indices, tokens as u64 + f.batch as u64 - 1, 4),
        ] {
            let offset = result.bytes.next_multiple_of(16);
            let bytes = count * width;
            result.spans[field as usize] = Span { offset, bytes };
            result.bytes = offset + bytes;
        }
        Ok(result)
    }
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    /// Draft variants share the reserved KV indices after this prefix.
    pub(crate) fn draft_bytes(&self) -> usize {
        self.spans[Field::Indices as usize].offset as usize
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
    verification: bool,
    requests: u32,
    sequences: u32,
    valid: u32,
    causal: bool,
}
/// Actual input token followed by its drafts, packed in Work order. Previous
/// accepted counts include the mandatory input, as vLLM num_accepted_tokens.
pub struct Verification<'a> {
    pub tokens: &'a [u32],
    pub previous: &'a [Option<u32>],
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
    /// Write kernel inputs without publishing or claiming a writer. A draft
    /// prefix may omit KV indices, published once by the enclosing Step
    /// before selecting its variant. The activation owns the immutable zeros.
    pub fn write(
        &self,
        l: &Layout,
        out: &mut [u8],
        verification: Option<Verification<'_>>,
        draft: Option<(&[u32], u32)>,
    ) -> Result<Written> {
        let b = &self.common;
        let live = b.work.len();
        // The retained input phase survives even when only one prompt token
        // remains. Count one does not turn extend arithmetic into decode.
        let verifying = verification.is_some();
        let drafting = draft.is_some();
        let parallel = !verifying && !drafting && (b.decode_rows as usize) < live;
        let logical = b.work.iter().map(|w| w.count).sum::<u32>();
        let rows = if let Some((_, rows)) = draft {
            if rows > 16 { workspace::prompt_rows(rows)? } else { workspace::padded_rows(rows)? }
        } else if parallel {
            workspace::prompt_rows(logical)?
        } else {
            workspace::padded_rows(if verifying { logical } else { live as u32 })?
        } as usize;
        let sequences = if parallel || verifying || drafting {
            live
        } else {
            rows
        };
        let mut seqs: [MaybeUninit<plan::Sequence<'_>>; 16] = [const { MaybeUninit::uninit() }; 16];
        let mut requests = [prompt_tables::Request::default(); 16];
        for (i, (w, a)) in b.work.iter().zip(b.assignments).enumerate() {
            let end = w.position + w.count;
            let pages = &a.slots()[..end as usize];
            seqs[i].write(plan::Sequence {
                queries: w.count,
                pages,
                last_page: 1,
            });
            requests[i] = prompt_tables::Request {
                slot: w.handle.slot + u32::from(l.state.has_mtp()),
                tokens: w.count,
                has_initial: w.position != 0,
            };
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
            Some(prompt_tables::Plan::new(&requests[..live], l.gdn_chunk))
        } else {
            None
        };
        let configuration = plan::Configuration {
            query_heads: l.heads,
            kv_heads: l.kv_heads,
            query_tile: l.attention_tiles[usize::from(parallel || verifying || drafting)],
            page_size: 1,
            kv_chunk: self.chunk,
        };
        let sequences =
            unsafe { slice::from_raw_parts(seqs.as_ptr().cast::<plan::Sequence<'_>>(), sequences) };
        let span = |f: Field| l.spans[f as usize];
        // Only physical input padding is read without a preceding table write.
        for (field, bytes) in [(Field::Ids, rows * 8), (Field::DraftIds, rows * 4),
            (Field::Store, rows * 8), (Field::Positions, rows * 24)] {
            let at = span(field).offset as usize;
            out[at..at + bytes].fill(0);
        }
        let ptr = out.as_mut_ptr();
        let indices = span(Field::Indices);
        let indices = out.get_mut(indices.offset as usize..(indices.offset + indices.bytes) as usize)
            .map(|bytes| unsafe { slice::from_raw_parts_mut(bytes.as_mut_ptr().cast(), bytes.len() / 4) });
        let valid = if self.chunk.is_some() {
            rows as u32 * l.splits * (l.heads / l.kv_heads).div_ceil(configuration.query_tile)
        } else {
            (rows as u32 * (l.heads / l.kv_heads)).div_ceil(configuration.query_tile) + sequences.len() as u32 - 1
        };
        let summary = unsafe {
            configuration.stage(
                sequences,
                plan::Tables {
                    query_indptr: words(ptr, span(Field::QueryIndptr)),
                    kv_indptr: words(ptr, span(Field::KvIndptr)),
                    indices,
                    last_page: words(ptr, span(Field::LastPage)),
                    requests: words(ptr, span(Field::Requests)),
                    query_tiles: words(ptr, span(Field::QueryTiles)),
                    kv_tiles: words(ptr, span(Field::KvTiles)),
                    output_indptr: words(ptr, span(Field::OutputIndptr)),
                    merge_indptr: words(ptr, span(Field::MergeIndptr)),
                    valid: slice::from_raw_parts_mut(
                        ptr.add(span(Field::Valid).offset as usize),
                        valid as usize,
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
        for (i, (w, a)) in b.work.iter().zip(b.assignments).enumerate() {
            if let Some(v) = &verification {
                put(out, span(Field::GdnIndptr), i, row as u32);
                put(out, span(Field::GdnIndptr), i + 1, row as u32 + w.count);
                put(out, span(Field::Accepted), i, v.previous[i].unwrap_or(1));
                for column in 0..l.state.mtp_columns() {
                    put(
                        out,
                        span(Field::SpecIndices),
                        i * l.state.mtp_columns() as usize + column as usize,
                        l.state.recurrent_slot(w.handle.slot, column),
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
                        slot: w.handle.slot + u32::from(l.state.has_mtp()),
                        tokens: w.count,
                        previous: verification
                            .as_ref()
                            .and_then(|v| v.previous[i])
                            .unwrap_or(0),
                    });
            }
            for position in w.position..w.position + w.count {
                let token = match (&verification, &draft) {
                    (Some(v), _) => v.tokens[row],
                    (_, Some((d, _))) => d[row],
                    _ if i < b.decode_rows as usize => w.token,
                    _ => b.prompt_words[w.handle.slot as usize * b.prompt_stride as usize + position as usize],
                };
                for (field, value) in [(Field::Ids, token), (Field::Store, a.slots()[position as usize])] {
                    let at = span(field).offset as usize + row * 8;
                    out[at..at + 8].copy_from_slice(&u64::from(value).to_le_bytes());
                }
                put(out, span(Field::DraftIds), row, token);
                for axis in 0..3 {
                    let at = span(Field::Positions).offset as usize + (axis * rows + row) * 8;
                    out[at..at + 8].copy_from_slice(&u64::from(position).to_le_bytes());
                }
                row += 1;
            }
            put(out, span(Field::Gdn), i, w.handle.slot + u32::from(l.state.has_mtp()));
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
                        live,
                    ),
                    has_initial: slice::from_raw_parts_mut(
                        ptr.add(span(Field::HasInitial).offset as usize),
                        live,
                    ),
                    indptr: slice::from_raw_parts_mut(
                        ptr.add(span(Field::GdnIndptr).offset as usize).cast(),
                        live + 1,
                    ),
                    chunk_indices: slice::from_raw_parts_mut(
                        ptr.add(span(Field::ChunkIndices).offset as usize).cast(),
                        span(Field::ChunkIndices).bytes as usize / 4,
                    ),
                    chunk_offsets: slice::from_raw_parts_mut(
                        ptr.add(span(Field::ChunkOffsets).offset as usize).cast(),
                        live + 1,
                    ),
                });
            }
        }
        put(out, span(Field::Expert), 0, rows as u32);
        Ok(Written {
            summary,
            physical_rows: rows as u32,
            prompt: gdn,
            initial_count,
            verification: verifying,
            requests: live as u32,
            sequences: sequences.len() as u32,
            valid,
            causal: parallel || verifying || drafting,
        })
    }
}
pub struct Bound<'a> {
    pub inputs: forward::Inputs<'a>,
    pub prompt: Option<(prompt_tables::Plan, prompt::Tables<'a>)>,
    pub initial_slots: &'a [u32],
    pub(crate) written: Written,
    pub draft_ids: MappedRange<'a>,
}
impl Written {
    /// Fixed field offsets follow the original kernels, including padded input
    /// rows and the entire launched validity mask, rather than a live prefix.
    pub fn uploads<'l>(&self, l: &'l Layout, source: u64, destination: u64) -> impl Iterator<Item = modelos_core::gpu::program::CopyOperands> + 'l {
        let (r, n, b) = (self.physical_rows, self.sequences, self.summary.blocks);
        let p = self.prompt.map(|p| p.shape());
        [
            (Field::Ids, r * 8), (Field::Store, r * 8), (Field::Positions, r * 24),
            (Field::Gdn, n * 4), (Field::Expert, 4),
            (Field::QueryIndptr, (n + 1) * 4), (Field::KvIndptr, (n + 1) * 4),
            (Field::LastPage, n * 4), (Field::Indices, self.summary.indices * 4),
            (Field::Requests, b * 4), (Field::QueryTiles, b * 4), (Field::KvTiles, b * 4),
            (Field::OutputIndptr, (n + 1) * 4), (Field::MergeIndptr, (self.summary.rows + 1) * 4),
            (Field::Valid, self.valid), (Field::Chunk, 4), (Field::Total, 4),
            (Field::HasInitial, p.map_or(0, |s| s.sequences)),
            (Field::GdnIndptr, if p.is_some() || self.verification { (n + 1) * 4 } else { 0 }),
            (Field::ChunkIndices, p.map_or(0, |s| s.chunks * 8)),
            (Field::ChunkOffsets, p.map_or(0, |s| (s.sequences + 1) * 8)),
            (Field::SpecIndices, if self.verification { n * l.state.mtp_columns() * 4 } else { 0 }),
            (Field::Accepted, if self.verification { n * 4 } else { 0 }),
        ].into_iter().filter(|(_, bytes)| *bytes != 0).map(move |(field, bytes)| {
            let offset = l.spans[field as usize].offset;
            modelos_core::gpu::program::CopyOperands { source: source + offset, destination: destination + offset, bytes }
        })
    }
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
    ) -> Bound<'a> {
        let view = |f: Field| { let s = l.spans[f as usize]; range.sub(s.offset, s.bytes) };
        let requests = slice::from_raw_parts(
            cpu.as_ptr()
                .add(l.spans[Field::StateRequests as usize].offset as usize)
                .cast(),
            self.requests as usize,
        );
        let inputs = forward::Inputs {
            requests,
            causal: self.causal,
            ids: view(Field::Ids),
            positions: view(Field::Positions),
            gdn_indices: view(Field::Gdn),
            store_indices: view(Field::Store),
            expert_mask: view(Field::Expert),
            summary: self.summary,
            verification: if self.verification {
                Some(forward::Verification {
                    state_indices: view(Field::SpecIndices),
                    cu_seqlens: view(Field::GdnIndptr),
                    accepted: view(Field::Accepted),
                })
            } else {
                None
            },
            tables: forward::Tables {
                query_indptr: view(Field::QueryIndptr),
                kv_indptr: view(Field::KvIndptr),
                indices: view(Field::Indices),
                last_page: view(Field::LastPage),
                requests: view(Field::Requests),
                query_tiles: view(Field::QueryTiles),
                kv_tiles: view(Field::KvTiles),
                merge_indptr: view(Field::MergeIndptr),
                output_indptr: view(Field::OutputIndptr),
                valid: view(Field::Valid),
                chunk_size: view(Field::Chunk),
                total_rows: view(Field::Total),
            },
        };
        let initial = l.spans[Field::Initial as usize];
        let initial_slots = slice::from_raw_parts(
            cpu.as_ptr().add(initial.offset as usize).cast(),
            self.initial_count as usize,
        );
        let prompt = self.prompt.map(|plan| (plan, prompt::Tables {
            indices: view(Field::Gdn),
            has_initial: view(Field::HasInitial),
            indptr: view(Field::GdnIndptr),
            chunk_indices: view(Field::ChunkIndices),
            chunk_offsets: view(Field::ChunkOffsets),
        }));
        Bound {
            inputs,
            prompt,
            initial_slots,
            written: *self,
            draft_ids: view(Field::DraftIds),
        }
    }
}
/// Coherent metadata port retained by the same activation/round owner.
pub struct Port<'a> {
    pub(crate) layout: Layout,
    pub(crate) destination: MappedRange<'a>,
    pub(crate) kv: MappedRange<'a>,
    pub(crate) zeros: MappedRange<'a>,
}
impl<'a> Port<'a> {
    /// Retain destination, KV and the owner's immutable zero mapping; Steps supply rows.
    pub fn new(layout: Layout, destination: MappedRange<'a>, kv: MappedRange<'a>, zeros: MappedRange<'a>) -> Self {
        Self { layout, destination, kv, zeros }
    }
    /// # Safety
    /// `cpu` is this Step's charged, aligned, exclusive metadata source alias.
    /// Every old reader drained; retain it through the returned round's fence. The
    /// same Program records publication before state initialization/compute.
    /// The caller retains these exact Memory reservations and GDN row leases
    /// through that round's real fence; serialized indices do not retain pins.
    pub unsafe fn prepare(
        &self,
        cpu: &'a [core::cell::UnsafeCell<u8>],
        common: common::Metadata<'_>,
        chunk: Option<u32>,
        verification: Option<Verification<'_>>,
        draft: Option<(&[u32], u32)>,
    ) -> Result<Bound<'a>> {
        let out =
            slice::from_raw_parts_mut(cpu.as_ptr().cast::<u8>().cast_mut(), cpu.len());
        let written = Round {
            common,
            kv: self.kv,
            chunk,
        }.write(&self.layout, out, verification, draft)?;
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        Ok(written.bind(&self.layout, out, self.destination))
    }
}
