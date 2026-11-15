// SPDX-License-Identifier: MIT
//! Original Flash QSA projection, append, index selection and attention recipe.
//! Same recorder/Step; live page maps stay on the device in the selected bank.
use super::{
    linear::{Input, Projection, WeightId},
    program::{self, Arguments as Args, Call, Program, Registry},
    Model, Rotary,
};
use crate::{
    gpu::{
        self,
        checkpoint::MappedRange,
        execution::Key,
        page_tables::Mapping,
        program::{overlap, Storage},
    },
    image::{BankBinding, Part},
    memory::state,
    Work,
};
type Result<T> = gpu::Result<T>;
/// CPU-owned metadata after its exact upload/coherent publication. This is
/// unrelated to the Image's INITIAL page maps and retains no live-map copy.
pub struct PositionRows<'a> {
    words: &'a [i32],
    mapped: MappedRange<'a>,
}
impl<'a> PositionRows<'a> {
    /// # Safety
    /// The owner has published exactly these words at mapped, retains its backing
    /// and excludes all writers through the same submitted Step's drainage.
    pub unsafe fn after_upload(words: &'a [i32], mapped: MappedRange<'a>) -> Result<Self> {
        if words.is_empty()
            || words.len() % 4 != 0
            || words
                .len()
                .checked_mul(4)
                .is_none_or(|n| n as u64 > mapped.bytes())
        {
            return Err(gpu::Error::Bounds);
        }
        Ok(Self { words, mapped })
    }
    /// Original four integers per query. Full validation precedes any write.
    pub fn write(out: &mut [i32], position: u32, rows: u32, top_k: u32, block: u32) -> Result<()> {
        let count = usize::try_from(rows)
            .ok()
            .and_then(|n| n.checked_mul(4))
            .ok_or(gpu::Error::Bounds)?;
        let end = position.checked_add(rows).ok_or(gpu::Error::Bounds)?;
        let cap = top_k
            .checked_add(block.checked_sub(1).ok_or(gpu::Error::Invalid)?)
            .ok_or(gpu::Error::Bounds)?;
        if top_k == 0
            || rows == 0
            || out.len() != count
            || block < 2
            || end > i32::MAX as u32
            || cap > i32::MAX as u32
        {
            return Err(gpu::Error::Invalid);
        }
        for (t, word) in out.chunks_exact_mut(4).enumerate() {
            let pos = position + t as u32;
            word.copy_from_slice(&[
                pos as i32,
                (pos + 1) as i32,
                ((pos + 1) / block) as i32,
                (pos + 1).min(cap) as i32,
            ]);
        }
        Ok(())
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
    pub position: u32,
    pub bank: &'a BankBinding<'a>,
    pub positions: PositionRows<'a>,
    pub buffers: Buffers<'a>,
}
/// The original complete QSA attention half, sharing HC lowerers with GDN.
pub struct QsaHalf<'a> {
    pub read: super::hc::Read<'a>,
    pub qsa: Qsa<'a>,
    pub write: super::hc::Write<'a>,
}
fn extent(parts: &[u64]) -> Result<u64> {
    parts
        .iter()
        .try_fold(1u64, |v, &n| v.checked_mul(n).ok_or(gpu::Error::Bounds))
}
fn view<'a>(r: MappedRange<'a>, bytes: u64) -> Result<MappedRange<'a>> {
    if r.bytes() < bytes {
        return Err(gpu::Error::Bounds);
    }
    MappedRange::new(
        r.mapping(),
        r.address() - r.mapping().virtual_address(),
        bytes,
    )
}
fn rope_args(a: &mut Args, r: &Rotary) {
    for n in [
        r.theta_scale,
        r.freq_scale,
        r.corr_low,
        r.corr_high,
        r.ext_factor,
        r.attn_factor,
    ] {
        a.word(n);
    }
    a.wide(r.mrope);
    a.wide(r.cos);
    a.wide(r.sin);
    a.word(r.max_pos);
    a.word(0);
}
fn rms(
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
    sink(a.call(33, [rows, 1, 1]))
}
fn rope(
    sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    x: u64,
    rows: u32,
    heads: u32,
    dim: u32,
    stride: u32,
    position: u32,
    r: &Rotary,
) -> Result<()> {
    let mut a = Args::new();
    for n in [
        x,
        u64::from(heads),
        u64::from(dim),
        u64::from(stride),
        u64::from(position),
    ] {
        a.wide(n);
    }
    rope_args(&mut a, r);
    sink(a.call_with(
        32,
        [rows.checked_mul(heads).ok_or(gpu::Error::Bounds)?, 1, 1],
        [32, 1, 1],
        0,
    ))
}
fn fwht(sink: &mut dyn FnMut(Call<'_>) -> Result<()>, x: u64, rows: u32) -> Result<()> {
    let mut a = Args::new();
    a.wide(x);
    a.wide(x);
    a.wide(u64::from(rows));
    a.word(0x3d800000);
    sink(a.call_with(31, [rows.div_ceil(4), 1, 1], [32, 4, 1], 0))
}
impl<'image> Model<'image> {
    #[allow(clippy::too_many_arguments)]
    pub fn compile_qsa_half<'a>(
        &'a self,
        p: &QsaHalf<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        let (read, qsa, write) = (&p.read, &p.qsa, &p.write);
        super::hc::attention_views(
            read,
            write,
            qsa.layer,
            qsa.rows,
            qsa.buffers.mixed_bf16,
            qsa.buffers.mixed_f16,
            qsa.buffers.mixed_low,
            qsa.buffers.output,
        )?;
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record(registry, storage, key, batch, operands, |sink| {
            self.hc_read_calls(read, &private, batch, operands, sink)?;
            self.qsa_calls(qsa, &private, batch, operands, sink)?;
            self.hc_write_calls(write, &private, batch, operands, sink)
        })
        .map(|program| {
            program
                .with_bank(qsa.bank)
                .with_metadata(qsa.positions.words)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compile_qsa<'a>(
        &'a self,
        p: &Qsa<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record(registry, storage, key, batch, operands, |sink| {
            self.qsa_calls(p, &private, batch, operands, sink)
        })
        .map(|program| program.with_bank(p.bank).with_metadata(p.positions.words))
    }
    pub(super) fn qsa_calls(
        &self,
        p: &Qsa<'_>,
        private: &[MappedRange<'_>],
        batch: &[Work],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let weights = self.prompt().weights();
        let g = weights.geometry().map_err(|_| gpu::Error::Invalid)?;
        // The original split/gate, FWHT256, Q8 append and TOPK<33> binaries are
        // specialized to this interface. Values still come from the selected Image.
        if [
            g.heads,
            g.kv_heads,
            g.head_dim,
            g.idx_heads,
            g.idx_dim,
            g.idx_top_k,
            g.rope_dims,
        ] != [24, 2, 256, 4, 128, 2048, 64]
        {
            return Err(gpu::Error::Unsupported);
        }
        if p.layer >= g.layers
            || p.layer % g.attention_interval != g.attention_interval - 1
            || batch.len() != 1
            || p.rows == 0
            || p.rows > self.prompt().chunk()
            || self.validate_work(batch)? != p.rows
            || batch[0].position != p.position
        {
            return Err(gpu::Error::Invalid);
        }
        let end = p.position.checked_add(p.rows).ok_or(gpu::Error::Bounds)?;
        let raw = self
            .image()
            .part(Part::State)
            .map_err(|_| gpu::Error::Invalid)?
            .ok_or(gpu::Error::Missing)?;
        let state = state::qsa_layer(raw, p.layer / g.attention_interval)
            .map_err(|_| gpu::Error::Invalid)?;
        let index = state.running;
        let kv = state.pool;
        if end > i32::MAX as u32
            || u64::from(end) > state.context
            || end > index.max_cells
            || state.index_width != g.idx_dim
            || state.index_block != 4
            || kv.kv_heads != g.kv_heads
            || kv.head_dim != g.head_dim
            || kv.index_width != g.idx_dim
            || kv.index_block != 4
            || kv.pooled_rows != index.pooled_rows
            || kv.pooled != index.pooled
        {
            return Err(gpu::Error::Invalid);
        }
        let cap = g.idx_top_k.checked_add(3).ok_or(gpu::Error::Bounds)?;
        if p.positions.words.len() != p.rows as usize * 4 {
            return Err(gpu::Error::Bounds);
        }
        for (t, words) in p.positions.words.chunks_exact(4).enumerate() {
            let pos = p.position + t as u32;
            if words
                != [
                    pos as i32,
                    (pos + 1) as i32,
                    ((pos + 1) / 4) as i32,
                    (pos + 1).min(cap) as i32,
                ]
            {
                return Err(gpu::Error::Invalid);
            }
        }
        let steps = view(p.positions.mapped, extent(&[u64::from(p.rows), 16])?)?;
        let row = u64::from(p.rows);
        let qz = g.heads * g.head_dim;
        let kvw = g.kv_heads * g.head_dim;
        let iq = g.idx_heads * g.idx_dim;
        let b = &p.buffers;
        let matrix = |r, cols, bytes| view(r, extent(&[row, u64::from(cols), bytes])?);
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
        let scores = view(b.scores, extent(&[256, u64::from(index.pooled_rows), 4])?)?;
        let ids = matrix(b.ids, cap, 4)?;
        let attn = matrix(b.attention, qz, 4)?;
        let ah = matrix(b.attention_f16, qz, 2)?;
        let out = matrix(b.output, g.n, 4)?;
        let pool_bytes = extent(&[
            u64::from(kv.physical_slots),
            u64::from(kv.page_size),
            u64::from(g.kv_heads),
            u64::from(g.head_dim),
        ])?;
        let pool = [
            self.bank_operand(p.bank, kv.key, pool_bytes)?,
            self.bank_operand(p.bank, kv.value, pool_bytes)?,
            self.bank_operand(p.bank, kv.key_scale, pool_bytes / 32)?,
            self.bank_operand(p.bank, kv.value_scale, pool_bytes / 32)?,
            self.bank_operand(p.bank, index.tail, u64::from(g.idx_dim) * 3 * 4)?,
            self.bank_operand(p.bank, index.dead, u64::from(g.idx_dim) * 4)?,
            self.bank_operand(
                p.bank,
                index.pooled,
                extent(&[u64::from(index.pooled_rows), u64::from(g.idx_dim), 4])?,
            )?,
            self.bank_operand(p.bank, index.block_position, 4)?,
        ];
        let pages = self.bank_operand(p.bank, kv.page_table_va, u64::from(kv.logical_pages) * 4)?;
        let rotary = weights.state().map_err(|_| gpu::Error::Invalid)?.rotary;
        // The multimodal table is mutable request input. Its owner binding is not
        // supplied by this text path; never guess its extent or captured contents.
        if rotary.mrope != 0 || rotary.cos == 0 || rotary.sin == 0 {
            return Err(gpu::Error::Unsupported);
        }
        let cos = program::locate(
            operands,
            rotary.cos,
            extent(&[u64::from(rotary.max_pos), 32, 4])?,
        )?;
        let sin = program::locate(
            operands,
            rotary.sin,
            extent(&[u64::from(rotary.max_pos), 32, 4])?,
        )?;
        let tensor = |role| {
            weights
                .tensor(p.layer, role)
                .map_err(|_| gpu::Error::Invalid)
        };
        let mut gamma = [None; 4];
        for (i, (role, n)) in [
            (21, g.head_dim),
            (22, g.head_dim),
            (25, g.idx_dim),
            (26, g.idx_dim),
        ]
        .into_iter()
        .enumerate()
        {
            let w = tensor(role)?;
            if (w.ne0, w.ne1.max(1), w.kind) != (n, 1, 0) {
                return Err(gpu::Error::Invalid);
            }
            gamma[i] = Some(program::locate(operands, w.data, u64::from(n) * 4)?);
        }
        let mut weight_views = [None; 6];
        for (i, (role, k, n)) in [
            (18, g.n, kvw),
            (19, g.n, kvw),
            (17, g.n, 2 * qz),
            (23, g.n, g.idx_dim),
            (24, g.n, iq),
            (20, qz, g.n),
        ]
        .into_iter()
        .enumerate()
        {
            let w = tensor(role)?;
            if (w.ne0, w.ne1.max(1)) != (k, n) {
                return Err(gpu::Error::Invalid);
            }
            let (address, bytes) = if w.kind == 30 {
                (w.data, extent(&[u64::from(k), u64::from(n), 2])?)
            } else {
                let block = (0..weights.blocks())
                    .map(|i| weights.block(i))
                    .find(|v| v.as_ref().is_ok_and(|v| v.kind == w.kind))
                    .ok_or(gpu::Error::Unsupported)?
                    .map_err(|_| gpu::Error::Invalid)?;
                if k % block.elements != 0 {
                    return Err(gpu::Error::Invalid);
                }
                (
                    w.native,
                    extent(&[
                        u64::from(k / block.elements),
                        u64::from(block.bytes),
                        u64::from(n),
                    ])?,
                )
            };
            weight_views[i] = Some(program::locate(operands, address, bytes)?);
        }
        if tensor(23)?.kind != 30 || tensor(24)?.kind != 30 {
            return Err(gpu::Error::Unsupported);
        }
        let reads = [
            Some(mixed),
            Some(mixed_bf),
            low,
            Some(steps),
            Some(pages),
            Some(cos),
            Some(sin),
            gamma[0],
            gamma[1],
            gamma[2],
            gamma[3],
            weight_views[0],
            weight_views[1],
            weight_views[2],
            weight_views[3],
            weight_views[4],
            weight_views[5],
        ];
        let writes = [
            kc, vc, qf, q, idx, qi, scores, ids, attn, ah, out, b.scratch, pool[0], pool[1],
            pool[2], pool[3], pool[4], pool[5], pool[6], pool[7],
        ];
        for range in reads.iter().filter_map(|&v| v).chain(writes) {
            if !operands.iter().any(|&m| core::ptr::eq(m, range.mapping()))
                || private.iter().any(|&p| overlap(p, range))
            {
                return Err(gpu::Error::Invalid);
            }
        }
        for (i, &w) in writes.iter().enumerate() {
            if reads
                .iter()
                .filter_map(|&v| v)
                .chain(writes[..i].iter().copied())
                .any(|r| overlap(r, w))
            {
                return Err(gpu::Error::Invalid);
            }
        }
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
            self.projection_calls(&proj, operands, private, sink)?;
        }
        rms(
            sink,
            kc.address(),
            gamma[1].unwrap().address(),
            p.rows * g.kv_heads,
            g.head_dim,
            g.eps.to_bits(),
        )?;
        rope(
            sink,
            kc.address(),
            p.rows,
            g.kv_heads,
            g.head_dim,
            kvw,
            p.position,
            &rotary,
        )?;
        fwht(sink, kc.address(), p.rows * g.kv_heads)?;
        fwht(sink, vc.address(), p.rows * g.kv_heads)?;
        let mut a = Args::new();
        for n in [
            kc.address(),
            vc.address(),
            u64::from(p.position),
            pages.address(),
            u64::from(kv.page_size),
            0,
            0,
            pool[0].address(),
            pool[1].address(),
            pool[2].address(),
            pool[3].address(),
        ] {
            a.wide(n);
        }
        for _ in 0..16 {
            a.wide(0);
        }
        sink(a.call_with(36, [p.rows, g.kv_heads, 8], [64, 1, 1], 0))?;
        let mut a = Args::new();
        for n in [qf.address(), q.address(), row] {
            a.wide(n);
        }
        sink(
            a.call(
                34,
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
        rms(
            sink,
            q.address(),
            gamma[0].unwrap().address(),
            p.rows * g.heads,
            g.head_dim,
            g.eps.to_bits(),
        )?;
        rope(
            sink,
            q.address(),
            p.rows,
            g.heads,
            g.head_dim,
            qz,
            p.position,
            &rotary,
        )?;
        fwht(sink, q.address(), p.rows * g.heads)?;
        rms(
            sink,
            qi.address(),
            gamma[3].unwrap().address(),
            p.rows * g.idx_heads,
            g.idx_dim,
            g.eps.to_bits(),
        )?;
        rope(
            sink,
            qi.address(),
            p.rows,
            g.idx_heads,
            g.idx_dim,
            iq,
            p.position,
            &rotary,
        )?;
        if p.position == 0 {
            let mut a = Args::new();
            a.wide(idx.address());
            a.wide(gamma[2].unwrap().address());
            a.word(g.eps.to_bits());
            a.wide(pool[5].address());
            a.wide(pool[6].address());
            rope_args(&mut a, &rotary);
            sink(a.call(37, [1, 1, 1]))?;
        }
        let first = p.position / 4;
        let hi = (end - 1).checked_sub(3).map(|v| v / 4);
        if let Some(hi) = hi.filter(|&hi| hi >= first) {
            let mut a = Args::new();
            for n in [idx.address(), row, u64::from(p.position)] {
                a.wide(n);
            }
            a.word(0);
            a.wide(gamma[2].unwrap().address());
            a.word(g.eps.to_bits());
            for n in [
                pool[4].address(),
                pool[5].address(),
                pool[6].address(),
                pool[7].address(),
                u64::from(first),
                u64::from(hi),
            ] {
                a.wide(n);
            }
            rope_args(&mut a, &rotary);
            sink(a.call(38, [hi - first + 1, 1, 1]))?;
        }
        let mut a = Args::new();
        for n in [idx.address(), row, u64::from(p.position), pool[4].address()] {
            a.wide(n);
        }
        sink(a.call_with(39, [3, 1, 1], [g.idx_dim, 1, 1], 0))?;
        for t0 in (0..p.rows).step_by(256) {
            let nq = (p.rows - t0).min(256);
            let query = qi.address() + u64::from(t0) * u64::from(iq) * 4;
            let table = steps.address() + u64::from(t0) * 16;
            let ids = ids.address() + u64::from(t0) * u64::from(cap) * 4;
            let reach = ((p.position + t0 + nq) / 4 + 1).min(index.pooled_rows);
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
                40,
                [reach.div_ceil(128), nq.div_ceil(16), 1],
                [128, 1, 1],
                shared,
            ))?;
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
            sink(a.call_with(41, [nq, 1, 1], [32, 1, 1], 0))?;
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
            sink(a.call_with(42, [nq, 1, 1], [1024, 1, 1], 0))?;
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
        sink(a.call_with(43, [p.rows, g.kv_heads, 1], [128, 1, 1], 25520))?;
        fwht(sink, attn.address(), p.rows * g.heads)?;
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
                35,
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
        self.projection_calls(
            &projection(20, qz, g.n, native(ah), out),
            operands,
            private,
            sink,
        )
    }
}
