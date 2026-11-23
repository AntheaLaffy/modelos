// SPDX-License-Identifier: MIT
//! Original embedding and PLE launch recipes, not new GPU arithmetic.
//! CPU PLE hash/lookups and activation remain existing owner/device work.
use super::{
    linear::{Input, Projection, WeightId},
    mmq,
    program::{self, Arguments as Args, Call, Program, Registry},
    state, Model,
};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{
        self,
        execution::Key,
        page_tables::Mapping,
        program::{overlap, Storage},
    },
    image::{BankBinding, Part},
    Work,
};
type Result<T> = gpu::Result<T>;
#[cfg(test)]
#[path = "prelude_tests.rs"]
mod tests;
pub struct Embedding<'a> {
    /// Exact token IDs for the Work rows, copied into original kernel arguments.
    pub tokens: &'a [u32],
    pub embeddings: MappedRange<'a>,
    pub residual: MappedRange<'a>,
}
/// Decode's original device-token gather. Tokens are produced by the input
/// segment; this recipe emits the unchanged `iq_embed_rows` kernel.
pub struct NativeEmbedding<'a> {
    pub rows: u32,
    pub tokens: MappedRange<'a>,
    pub embeddings: MappedRange<'a>,
}
/// Original `broadcast_streams`, with one grid plane per active token.
pub struct Broadcast<'a> {
    pub rows: u32,
    pub embeddings: MappedRange<'a>,
    pub residual: MappedRange<'a>,
}
/// Original entry keys shared with the Image's kernel catalogue.
pub const NATIVE_EMBEDDING: &str = "17embed_rows_kernelEiPKhmPKilPf";
pub const BROADCAST_STREAMS: &str = "24broadcast_streams_kernelEPKfPfli";
pub struct PleBuffers<'a> {
    pub bf16: MappedRange<'a>,
    pub low: Option<MappedRange<'a>>,
    pub key: MappedRange<'a>,
    pub query: MappedRange<'a>,
    pub value: MappedRange<'a>,
    pub gate: MappedRange<'a>,
    pub gated: MappedRange<'a>,
}
pub struct Ple<'a> {
    pub rows: u32,
    pub bank: &'a BankBinding<'a>,
    /// Original PLE hash/lookup rows, initialized before their first reader.
    /// An Image initializer or a nominal VA does not prove this input ready.
    pub input: MappedRange<'a>,
    pub residual: MappedRange<'a>,
    pub buffers: PleBuffers<'a>,
}
fn size(a: u64, b: u64, c: u64) -> Result<u64> {
    a.checked_mul(b)
        .and_then(|v| v.checked_mul(c))
        .ok_or(gpu::Error::Bounds)
}
fn view<'a>(r: MappedRange<'a>, offset: u64, bytes: u64) -> Result<MappedRange<'a>> {
    if offset > r.bytes() || bytes > r.bytes() - offset {
        return Err(gpu::Error::Bounds);
    }
    MappedRange::new(
        r.mapping(),
        r.address() - r.mapping().virtual_address() + offset,
        bytes,
    )
}
// Exact original native_ple_postops / gr_broadcast binary specialization.
// The Image supplies these facts; an incompatible Image is refused explicitly.
fn geometry(model: &Model<'_>) -> Result<super::WeightGeometry> {
    let g = model
        .prompt()
        .weights()
        .geometry()
        .map_err(|_| gpu::Error::Invalid)?;
    if (g.n, g.hc) != (2560, 4) {
        return Err(gpu::Error::Unsupported);
    }
    Ok(g)
}
impl<'image> Model<'image> {
    pub(super) fn native_embedding_calls(
        &self,
        p: &NativeEmbedding<'_>,
        role: u32,
        private: &[MappedRange<'_>],
        batch: &[Work],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let rows = self.validate_work(batch)?;
        let weights = self.prompt().weights();
        let g = weights.geometry().map_err(|_| gpu::Error::Invalid)?;
        let w = weights.global(0).map_err(|_| gpu::Error::Invalid)?;
        if p.rows != rows
            || g.n % 256 != 0
            || w.ne0 != g.n
            || w.ne1 != self.image().description().vocab
        {
            return Err(gpu::Error::Invalid);
        }
        let block = (0..weights.blocks())
            .map(|i| weights.block(i))
            .find(|b| b.as_ref().is_ok_and(|b| b.kind == w.kind))
            .ok_or(gpu::Error::Missing)?
            .map_err(|_| gpu::Error::Invalid)?;
        if g.n % block.elements != 0 {
            return Err(gpu::Error::Invalid);
        }
        let row_bytes = u64::from(g.n / block.elements) * u64::from(block.bytes);
        let table = program::locate(operands, w.native, size(row_bytes, u64::from(w.ne1), 1)?)?;
        let tokens = view(p.tokens, 0, u64::from(rows) * 4)?;
        let embeddings = view(p.embeddings, 0, size(u64::from(rows), u64::from(g.n), 4)?)?;
        mmq::aliases(&[table, tokens], &[embeddings], private, operands)?;
        let mut a = Args::new();
        a.word(w.kind);
        for n in [
            table.address(),
            row_bytes,
            tokens.address(),
            u64::from(g.n),
            embeddings.address(),
        ] {
            a.wide(n);
        }
        sink(a.call_with(role, [g.n / 256, rows, 1], [32, 1, 1], 0))
    }
    pub(super) fn broadcast_calls(
        &self,
        p: &Broadcast<'_>,
        role: u32,
        private: &[MappedRange<'_>],
        batch: &[Work],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let rows = self.validate_work(batch)?;
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| gpu::Error::Invalid)?;
        if p.rows != rows {
            return Err(gpu::Error::Invalid);
        }
        let wide = g.n.checked_mul(g.hc).ok_or(gpu::Error::Bounds)?;
        let embeddings = view(p.embeddings, 0, size(u64::from(rows), u64::from(g.n), 4)?)?;
        let residual = view(p.residual, 0, size(u64::from(rows), u64::from(wide), 4)?)?;
        mmq::aliases(&[embeddings], &[residual], private, operands)?;
        let mut a = Args::new();
        a.wide(embeddings.address());
        a.wide(residual.address());
        a.wide(u64::from(g.n));
        a.word(g.hc);
        sink(a.call_with(role, [wide.div_ceil(256), rows, 1], [256, 1, 1], 0))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn compile_embedding<'a>(
        &'a self,
        p: &Embedding<'_>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record(registry, storage, key, batch, operands, |sink| {
            self.embedding_calls(p, &private, batch, operands, sink)
        })
    }
    pub(super) fn embedding_calls(
        &self,
        p: &Embedding<'_>,
        private: &[MappedRange<'_>],
        batch: &[Work],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let rows = self.validate_work(batch)?;
        if rows > self.prompt().chunk() || p.tokens.len() != rows as usize {
            return Err(gpu::Error::Invalid);
        }
        let g = geometry(self)?;
        let weights = self.prompt().weights();
        let w = weights.global(0).map_err(|_| gpu::Error::Invalid)?;
        if w.ne0 != g.n || w.ne1 != self.image().description().vocab || w.kind != 23 {
            return Err(gpu::Error::Unsupported);
        }
        let block = (0..weights.blocks())
            .map(|i| weights.block(i))
            .find(|b| b.as_ref().is_ok_and(|b| b.kind == w.kind))
            .ok_or(gpu::Error::Missing)?
            .map_err(|_| gpu::Error::Invalid)?;
        if (block.elements, block.bytes) != (256, 136) || g.n % block.elements != 0 {
            return Err(gpu::Error::Invalid);
        }
        let row_bytes = u64::from(g.n / block.elements) * u64::from(block.bytes);
        let table = program::locate(operands, w.native, size(row_bytes, u64::from(w.ne1), 1)?)?;
        let emb = view(p.embeddings, 0, size(u64::from(rows), u64::from(g.n), 4)?)?;
        let residual = view(
            p.residual,
            0,
            size(u64::from(rows), u64::from(g.n) * u64::from(g.hc), 4)?,
        )?;
        if table.address() & 15 != 0
            || emb.address() & 3 != 0
            || residual.address() & 3 != 0
            || p.tokens.iter().any(|&t| t >= w.ne1)
        {
            return Err(gpu::Error::Invalid);
        }
        mmq::aliases(&[table], &[emb, residual], private, operands)?;
        for (row, &token) in p.tokens.iter().enumerate() {
            let mut a = Args::new();
            for n in [
                table.address(),
                row_bytes,
                u64::from(token),
                1,
                u64::from(g.n / 32),
                u64::from(g.n),
                emb.address() + row as u64 * u64::from(g.n) * 4,
            ] {
                a.wide(n);
            }
            sink(a.call(25, [(g.n / 32).div_ceil(256), 1, 1]))?;
        }
        let mut a = Args::new();
        for n in [emb.address(), residual.address(), u64::from(rows)] {
            a.wide(n);
        }
        sink(
            a.call(
                0,
                [
                    (u64::from(rows) * u64::from(g.n) * u64::from(g.hc))
                        .div_ceil(256)
                        .try_into()
                        .map_err(|_| gpu::Error::Bounds)?,
                    1,
                    1,
                ],
            ),
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn compile_ple<'a>(
        &'a self,
        p: &Ple<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record(registry, storage, key, batch, operands, |sink| {
            self.ple_calls(p, &private, batch, operands, sink)
        })
        .map(|program| program.with_bank(p.bank))
    }
    pub(super) fn ple_calls(
        &self,
        p: &Ple<'_>,
        private: &[MappedRange<'_>],
        batch: &[Work],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = geometry(self)?;
        let n = u64::from(g.n);
        let d = n * u64::from(g.hc);
        if g.layers < 2
            || batch.len() != 1
            || p.rows == 0
            || p.rows > self.prompt().chunk()
            || self.validate_work(batch)? != p.rows
        {
            return Err(gpu::Error::Invalid);
        }
        let weights = self.prompt().weights();
        for (role, cols) in [(32, d), (33, n)] {
            let w = weights.tensor(1, role).map_err(|_| gpu::Error::Invalid)?;
            if (w.ne0, u64::from(w.ne1), w.kind) != (g.n, cols, 30) {
                return Err(gpu::Error::Invalid);
            }
        }
        let mut norms = [p.input; 3];
        for (i, norm) in norms.iter_mut().enumerate() {
            let w = weights
                .tensor(1, 34 + i as u32)
                .map_err(|_| gpu::Error::Invalid)?;
            if (u64::from(w.ne0), w.ne1.max(1), w.kind) != (d, 1, 0) {
                return Err(gpu::Error::Invalid);
            }
            *norm = program::locate(operands, w.data, d * 4)?;
        }
        let state = weights.state().map_err(|_| gpu::Error::Invalid)?;
        let conv = program::locate(operands, state.ple_conv, d * 4 * 2)?;
        let schema = self
            .image()
            .part(Part::State)
            .map_err(|_| gpu::Error::Invalid)?
            .ok_or(gpu::Error::Missing)?;
        let (canonical, bytes) = state::ple_history(schema).map_err(|_| gpu::Error::Invalid)?;
        if bytes != 9 * d * 4 {
            return Err(gpu::Error::Unsupported);
        }
        let history = self.bank_operand(p.bank, canonical, bytes)?;
        let rows = u64::from(p.rows);
        let nb = rows.min(128);
        let input = view(p.input, 0, rows * n * 4)?;
        let residual = view(p.residual, 0, rows * d * 4)?;
        let b = &p.buffers;
        let bf = view(b.bf16, 0, nb * n * 2)?;
        let low = b.low.map(|r| view(r, 0, nb * n * 2)).transpose()?;
        let key = view(b.key, 0, nb * d * 4)?;
        let query = view(b.query, 0, nb * d * 4)?;
        let value = view(b.value, 0, nb * n * 4)?;
        let gate = view(b.gate, 0, nb * u64::from(g.hc) * 4)?;
        let gated = view(b.gated, 0, nb * d * 4)?;
        let reads = [input, norms[0], norms[1], norms[2], conv];
        let mut writes = [history, residual, bf, key, query, value, gate, gated, bf];
        let count = if let Some(low) = low {
            writes[8] = low;
            9
        } else {
            8
        };
        if reads
            .iter()
            .chain(writes[..count].iter())
            .any(|r| r.address() & 3 != 0)
        {
            return Err(gpu::Error::Invalid);
        }
        mmq::aliases(&reads, &writes[..count], private, operands)?;
        // Projection weights are immutable across every later sub-batch too.
        for role in [32, 33] {
            let w = weights.tensor(1, role).map_err(|_| gpu::Error::Invalid)?;
            let tensor =
                program::locate(operands, w.data, u64::from(w.ne0) * u64::from(w.ne1) * 2)?;
            if writes[..count].iter().any(|&r| overlap(tensor, r)) {
                return Err(gpu::Error::Invalid);
            }
        }
        for first in (0..p.rows).step_by(128) {
            let count = (p.rows - first).min(128);
            let t = u64::from(count);
            let emb = view(input, u64::from(first) * n * 4, t * n * 4)?;
            let hidden = view(residual, u64::from(first) * d * 4, t * d * 4)?;
            let mut a = Args::new();
            for v in [
                emb.address(),
                bf.address(),
                low.map_or(0, |r| r.address()),
                t * n,
            ] {
                a.wide(v);
            }
            sink(
                a.call(
                    18,
                    [
                        (t * n)
                            .div_ceil(256)
                            .try_into()
                            .map_err(|_| gpu::Error::Bounds)?,
                        1,
                        1,
                    ],
                ),
            )?;
            for (role, cols, out) in [(32, g.n * g.hc, key), (33, g.n, value)] {
                self.projection_calls(
                    &Projection {
                        weight: WeightId::Layer { layer: 1, role },
                        rows: count,
                        input_stride: g.n,
                        output_stride: cols,
                        input: Input::Bf16 { high: bf, low },
                        output: out,
                    },
                    operands,
                    private,
                    sink,
                )?;
            }
            for (source, norm, out) in [(key, norms[0], key), (hidden, norms[1], query)] {
                let mut a = Args::new();
                for v in [source.address(), norm.address(), out.address()] {
                    a.wide(v);
                }
                sink(a.call_with(26, [count * g.hc, 1, 1], [1024, 1, 1], 0))?;
            }
            let mut a = Args::new();
            for v in [key.address(), query.address(), gate.address()] {
                a.wide(v);
            }
            a.word(g.ple_scale);
            sink(a.call_with(27, [count * g.hc, 1, 1], [512, 1, 1], 0))?;
            let mut a = Args::new();
            for v in [value.address(), gate.address(), gated.address()] {
                a.wide(v);
            }
            a.word(count);
            sink(
                a.call(
                    28,
                    [
                        (t * d)
                            .div_ceil(256)
                            .try_into()
                            .map_err(|_| gpu::Error::Bounds)?,
                        1,
                        1,
                    ],
                ),
            )?;
            let mut a = Args::new();
            for v in [gated.address(), norms[2].address(), query.address()] {
                a.wide(v);
            }
            sink(a.call_with(26, [count * g.hc, 1, 1], [1024, 1, 1], 0))?;
            let mut a = Args::new();
            for v in [
                history.address(),
                query.address(),
                conv.address(),
                hidden.address(),
                gated.address(),
            ] {
                a.wide(v);
            }
            a.word(count);
            sink(
                a.call(
                    29,
                    [
                        (t * d)
                            .div_ceil(256)
                            .try_into()
                            .map_err(|_| gpu::Error::Bounds)?,
                        1,
                        1,
                    ],
                ),
            )?;
            let mut a = Args::new();
            for v in [history.address(), query.address()] {
                a.wide(v);
            }
            a.word(count);
            sink(a.call(
                30,
                [
                    u32::try_from(d.div_ceil(256)).map_err(|_| gpu::Error::Bounds)?,
                    1,
                    1,
                ],
            ))?;
        }
        Ok(())
    }
}
