// SPDX-License-Identifier: MIT
//! Original Flash QSA projection, append, index selection and attention recipe.
//! Same recorder/Step; live page maps stay on the device in the selected bank.
use super::{
    linear::{Input, Projection, WeightId},
    product,
    program::{Arguments as Args, Call},
    state, native_qsa, Model,
};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{self, page_tables::Mapping},
    image::BankBinding,
};
type Result<T> = gpu::Result<T>;
/// CPU-owned metadata after its exact upload/coherent publication. This is
/// unrelated to the Image's INITIAL page maps and retains no live-map copy.
#[derive(Clone, Copy)]
pub struct PositionRows<'a> {
    words: &'a [i32],
    mapped: MappedRange<'a>,
}
impl<'a> PositionRows<'a> {
    /// The published words, which a Program retains with it.
    pub(super) fn words(&self) -> &'a [i32] {
        self.words
    }
    /// # Safety
    /// The owner has published exactly these words at mapped, retains its backing
    /// and excludes all writers through the same submitted Step's drainage.
    pub unsafe fn after_upload(words: &'a [i32], mapped: MappedRange<'a>) -> Self {
        Self { words, mapped }
    }
    /// Original four integers per query.
    pub(super) fn write_iter(
        out: &mut [i32],
        positions: impl ExactSizeIterator<Item = u32>,
        top_k: u32,
        block: u32,
    ) {
        let cap = top_k + block - 1;
        for (word, pos) in out.chunks_exact_mut(4).zip(positions) {
            word.copy_from_slice(&[
                pos as i32,
                (pos + 1) as i32,
                ((pos + 1) / block) as i32,
                (pos + 1).min(cap) as i32,
            ]);
        }
    }
}
pub struct Buffers<'a> {
    pub mixed_f16: MappedRange<'a>,
    pub mixed_bf16: MappedRange<'a>,
    pub mixed_low: Option<MappedRange<'a>>,
    pub key: MappedRange<'a>,
    pub value: MappedRange<'a>,
    pub query_gate: MappedRange<'a>,
    pub query: MappedRange<'a>,
    pub index_key: MappedRange<'a>,
    pub index_query: MappedRange<'a>,
    pub scores: MappedRange<'a>,
    pub ids: MappedRange<'a>,
    pub attention: MappedRange<'a>,
    pub attention_f16: MappedRange<'a>,
    pub output: MappedRange<'a>,
    pub scratch: MappedRange<'a>,
}
pub struct Qsa<'a> {
    pub layer: u32,
    pub rows: u32,
    /// Fixed query, KV and index position planes in the charged prompt frame.
    pub head_positions: MappedRange<'a>,
    pub bank: &'a BankBinding<'a>,
    pub positions: PositionRows<'a>,
    pub buffers: Buffers<'a>,
}
pub(super) fn rms(model: &Model<'_>, registry: crate::flash::program::Registry<'_>,
    sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    input: u64,
    weight: u64,
    rows: u32,
    cols: u32,
    eps: u32,
) -> Result<()> {
    let mut a = Args::new();
    for n in [input, weight, u64::from(cols), u64::from(cols)] {
        a.wide(n);
    }
    a.word(eps);
    sink(a.call(model.entry(registry, 33)?, [rows, 1, 1]))
}
pub(super) fn fwht(model: &Model<'_>, registry: crate::flash::program::Registry<'_>, sink: &mut dyn FnMut(Call<'_>) -> Result<()>, x: u64, rows: u32) -> Result<()> {
    let mut a = Args::new();
    a.wide(x);
    a.wide(x);
    a.wide(u64::from(rows));
    a.word(0x3d800000);
    sink(a.call_with(model.entry(registry, 31)?, [rows.div_ceil(4), 1, 1], [32, 4, 1], 0))
}
impl<'image> Model<'image> {
    pub(super) fn qsa_calls(
        &self,
        registry: crate::flash::program::Registry<'_>,
        p: &Qsa<'_>,
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.prompt().weights().geometry();
        // Shapes come from this Image's admitted geometry and original
        // kernel registry. Operand extents below are checked against the same
        // state schema and retained mappings, without a model-size whitelist.
        let state = self.state().map_err(|_| gpu::Error::Invalid)?.qsa_layer(p.layer / g.attention_interval);
        let index = state.running;
        let kv = state.pool;
        let cap = g.index_capacity().ok_or(gpu::Error::Bounds)?;
        let steps = p
            .positions
            .mapped
            .head(product(&[u64::from(p.rows), 16])?);
        let row = u64::from(p.rows);
        let qz = g.heads * g.head_dim;
        let kvw = g.kv_heads * g.head_dim;
        let iq = g.idx_heads * g.idx_dim;
        let b = &p.buffers;
        let matrix =
            |r, cols, bytes| Ok::<_, gpu::Error>(MappedRange::head(r, product(&[row, u64::from(cols), bytes])?));
        let mixed = matrix(b.mixed_f16, g.n, 2)?;
        let mixed_bf = matrix(b.mixed_bf16, g.n, 2)?;
        let low = if let Some(v) = b.mixed_low {
            Some(matrix(v, g.n, 2)?)
        } else {
            None
        };
        let kc = matrix(b.key, kvw, 4)?;
        let vc = matrix(b.value, kvw, 4)?;
        let qf = matrix(b.query_gate, 2 * qz, 4)?;
        let q = matrix(b.query, qz, 4)?;
        let idx = matrix(b.index_key, g.idx_dim, 4)?;
        let qi = matrix(b.index_query, iq, 4)?;
        let scores = b
            .scores
            .head(product(&[256, u64::from(index.pooled_rows), 4])?);
        let ids = matrix(b.ids, cap, 4)?;
        let attn = matrix(b.attention, qz, 4)?;
        let ah = matrix(b.attention_f16, qz, 2)?;
        let out = matrix(b.output, g.n, 4)?;
        let pool_bytes = product(&[
            u64::from(kv.physical_slots),
            u64::from(kv.page_size),
            u64::from(g.kv_heads),
            u64::from(g.head_dim),
        ])?;
        let pool = [
            p.bank.range(kv.key, pool_bytes).map_err(|_| gpu::Error::Invalid)?,
            p.bank.range(kv.value, pool_bytes).map_err(|_| gpu::Error::Invalid)?,
            p.bank.range(kv.key_scale, pool_bytes / 32).map_err(|_| gpu::Error::Invalid)?,
            p.bank.range(kv.value_scale, pool_bytes / 32).map_err(|_| gpu::Error::Invalid)?,
            p.bank.range(index.tail, u64::from(g.idx_dim) * 3 * 4).map_err(|_| gpu::Error::Invalid)?,
            p.bank.range(index.dead, u64::from(g.idx_dim) * 4).map_err(|_| gpu::Error::Invalid)?,
            p.bank.range(
                index.pooled,
                product(&[u64::from(index.pooled_rows), u64::from(g.idx_dim), 4])?,
            ).map_err(|_| gpu::Error::Invalid)?,
            p.bank.range(index.block_position, 4).map_err(|_| gpu::Error::Invalid)?,
        ];
        let pages = p.bank.range(kv.page_table_va, u64::from(kv.logical_pages) * 4).map_err(|_| gpu::Error::Invalid)?;
        let projection = |role, k, n, input, output| Projection {
            weight: WeightId::Layer {
                layer: p.layer,
                role,
            },
            rows: p.rows,
            input_stride: k,
            output_stride: n,
            input,
            output,
        };
        let native = |input| Input::QuantizedF16 {
            input,
            scratch: b.scratch,
        };
        let bf = || Input::Bf16 {
            high: mixed_bf,
            low,
        };
        for proj in [
            projection(18, g.n, kvw, native(mixed), kc),
            projection(19, g.n, kvw, native(mixed), vc),
            projection(17, g.n, 2 * qz, native(mixed), qf),
            projection(23, g.n, g.idx_dim, bf(), idx),
            projection(24, g.n, iq, bf(), qi),
        ] {
            self.projection_calls(registry, &proj, sink)?;
        }
        let capacity = p.head_positions.bytes() / (u64::from(g.heads + g.kv_heads + g.idx_heads) * 4);
        let query_positions = p.head_positions.head(capacity * u64::from(g.heads) * 4);
        let key_offset = query_positions.bytes();
        let key_positions = p.head_positions.sub(key_offset, capacity * u64::from(g.kv_heads) * 4);
        let index_positions = p.head_positions.sub(key_offset + key_positions.bytes(), capacity * u64::from(g.idx_heads) * 4);
        let role = |name| self.entry_role(registry, name);
        let norm = role(native_qsa::norm_rope_key(true))?;
        let fwht_role = role(native_qsa::FWHT_KEY)?;
        self.native_qsa_kv_calls(&native_qsa::KvInput {
            layer: p.layer, rows: p.rows, key: kc, value: vc, positions: key_positions, steps,
        }, &[super::vocabulary::BankGroup { bank: p.bank, first: 0, rows: p.rows }],
            [norm, fwht_role, role(native_qsa::kv_append_key(true))?], operands, sink)?;
        self.native_qsa_query_calls(&native_qsa::QueryInput {
            layer: p.layer, rows: p.rows, query_gate: qf, positions: query_positions, output: q,
        }, [norm, fwht_role], operands, sink)?;
        self.native_qsa_index_prefix(&native_qsa::IndexInput {
            layer: p.layer, rows: p.rows, key: idx, query: qi, steps,
            positions: index_positions, snapshot: b.scratch, scores, ids,
        }, &[super::vocabulary::BankGroup { bank: p.bank, first: 0, rows: p.rows }],
            [role(native_qsa::SNAPSHOT_KEY)?, role(native_qsa::index_append_key(true))?, norm], operands, sink)?;
        for t0 in (0..p.rows).step_by(256) {
            let nq = (p.rows - t0).min(256);
            let query = qi.address() + u64::from(t0) * u64::from(iq) * 4;
            let table = steps.address() + u64::from(t0) * 16;
            let ids = ids.address() + u64::from(t0) * u64::from(cap) * 4;
            let reach = index.pooled_rows;
            let shared = (16 * (iq + 4) + 32 * (g.idx_dim + 4)) * 4;
            let mut a = Args::new();
            for n in [
                pool[6].address(),
                query,
                table,
                u64::from(nq),
                u64::from(index.pooled_rows),
                u64::from(reach),
                scores.address(),
            ] {
                a.wide(n);
            }
            sink(a.call_with(
                self.entry(registry, 40)?,
                [reach.div_ceil(128), nq.div_ceil(16), 1],
                [128, 1, 1],
                shared,
            ).state(p.bank, &[0]))?;
            let mut a = Args::new();
            for n in [
                pool[5].address(),
                query,
                table,
                u64::from(index.pooled_rows),
                scores.address(),
            ] {
                a.wide(n);
            }
            sink(a.call_with(self.entry(registry, 41)?, [nq, 1, 1], [32, 1, 1], 0).state(p.bank, &[0]))?;
            let mut a = Args::new();
            for n in [
                scores.address(),
                table,
                u64::from(index.pooled_rows),
                u64::from(cap),
                ids,
            ] {
                a.wide(n);
            }
            sink(a.call_with(self.entry(registry, 42)?, [nq, 1, 1], [1024, 1, 1], 0))?;
        }
        let mut a = Args::new();
        a.wide(q.address());
        for n in [
            0,
            0,
            pool[0].address(),
            pool[1].address(),
            pool[2].address(),
            pool[3].address(),
            0,
            0,
            pages.address(),
        ] {
            a.wide(n);
        }
        a.wide(ids.address());
        a.wide(steps.address());
        a.word(g.kv_heads);
        a.word(kv.page_size);
        a.word(g.attn_scale);
        a.wide(attn.address());
        a.word(cap);
        sink(a.call_with(self.entry(registry, 43)?, [p.rows, g.kv_heads, 1], [128, 1, 1], 25520).state(p.bank, &[24, 32, 40, 48, 72]))?;
        fwht(self, registry, sink, attn.address(), p.rows * g.heads)?;
        let mut a = Args::new();
        for n in [
            attn.address(),
            qf.address(),
            ah.address(),
            row,
            u64::from(qz),
        ] {
            a.wide(n);
        }
        sink(
            a.call(
                self.entry(registry, 35)?,
                [
                    (row * u64::from(qz))
                        .div_ceil(256)
                        .try_into()
                        .map_err(|_| gpu::Error::Bounds)?,
                    1,
                    1,
                ],
            ),
        )?;
        self.projection_calls(registry, &projection(20, qz, g.n, native(ah), out), sink)
    }
}
#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    fn rows(positions: &[u32], top_k: u32, block: u32) -> std::vec::Vec<i32> {
        let mut out = std::vec![0; positions.len() * 4];
        PositionRows::write_iter(&mut out, positions.iter().copied(), top_k, block);
        out
    }
    #[test]
    fn each_query_gets_position_next_position_block_index_and_capped_span() {
        // top_k 8, block 4: cap = 8 + 3 = 11.
        let out = rows(&[0, 3, 40], 8, 4);
        assert_eq!(out, [0, 1, 0, 1, 3, 4, 1, 4, 40, 41, 10, 11]);
    }
}
