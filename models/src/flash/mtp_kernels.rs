// SPDX-License-Identifier: MIT
//! Unchanged E-9 kernel ABIs; the architecture graph supplies their order.
use super::super::{
    linear::{Matrix, Precision},
    mmq::{self, Dense, ProductBuffers},
    program::{self, Arguments as Args, Call},
    qsa, state, Model,
};
use modelos_core::{
    gpu::{self, page_tables::Mapping},
    image::{BankBinding, Part},
    memory::state::transfer::MappedRange,
};
type Result<T> = gpu::Result<T>;

fn size(terms: &[u64]) -> Result<u64> {
    terms
        .iter()
        .try_fold(1u64, |a, &b| a.checked_mul(b).ok_or(gpu::Error::Bounds))
}
pub(in crate::flash) fn view(r: MappedRange<'_>, bytes: u64) -> Result<MappedRange<'_>> {
    if r.bytes() < bytes {
        return Err(gpu::Error::Bounds);
    }
    MappedRange::new(
        r.mapping(),
        r.address() - r.mapping().virtual_address(),
        bytes,
    )
}
pub(in crate::flash) struct Rms<'a> {
    pub input: MappedRange<'a>,
    pub weight: MappedRange<'a>,
    pub rows: u32,
    pub columns: u32,
    pub groups: u32,
}
pub(in crate::flash) struct Projection<'a> {
    pub rows: u32,
    pub columns: u32,
    pub units: u32,
    pub input: MappedRange<'a>,
    pub buffers: ProductBuffers<'a>,
}
pub(in crate::flash) struct Hc<'a> {
    pub rows: u32,
    pub residual: MappedRange<'a>,
    pub norm: MappedRange<'a>,
    pub down: MappedRange<'a>,
    pub up: MappedRange<'a>,
    pub scales: MappedRange<'a>,
    pub normalized: MappedRange<'a>,
    pub low: MappedRange<'a>,
    pub low_bf16: MappedRange<'a>,
    pub gated: MappedRange<'a>,
    pub mixed: MappedRange<'a>,
    pub mixed_f16: MappedRange<'a>,
}
impl Model<'_> {
    pub(in crate::flash) fn mtp_rms_calls(
        &self,
        p: &Rms<'_>,
        grouped_role: Option<u32>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        if p.rows == 0 || p.columns == 0 || p.groups == 0 {
            return Err(gpu::Error::Invalid);
        }
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| gpu::Error::Invalid)?;
        let input = view(
            p.input,
            size(&[u64::from(p.rows), u64::from(p.columns), 4])?,
        )?;
        let weight = view(
            p.weight,
            size(&[u64::from(p.columns), u64::from(p.groups), 4])?,
        )?;
        mmq::aliases(&[weight], &[input], private, operands)?;
        if let Some(role) = grouped_role {
            if p.columns < 1024 {
                return Err(gpu::Error::Unsupported);
            }
            let mut a = Args::new();
            for x in [input.address(), weight.address(), input.address()] {
                a.wide(x);
            }
            for x in [p.columns, p.groups, g.eps.to_bits()] {
                a.word(x);
            }
            sink(a.call_with(role, [p.rows, 1, 1], [1024, 1, 1], 0))
        } else {
            if p.groups != 1 {
                return Err(gpu::Error::Invalid);
            }
            qsa::rms(
                sink,
                input.address(),
                weight.address(),
                p.rows,
                p.columns,
                g.eps.to_bits(),
            )
        }
    }
    pub(in crate::flash) fn mtp_identity_calls(
        &self,
        rows: u32,
        output: MappedRange<'_>,
        role: u32,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        if rows == 0 || rows > i32::MAX as u32 {
            return Err(gpu::Error::Invalid);
        }
        let output = view(output, u64::from(rows) * 4)?;
        mmq::aliases(&[], &[output], private, operands)?;
        let mut a = Args::new();
        a.wide(output.address());
        a.wide(u64::from(rows));
        sink(a.call(role, [rows.div_ceil(256), 1, 1]))
    }
    pub(in crate::flash) fn mtp_add_calls(
        &self,
        rows: u32,
        hidden: MappedRange<'_>,
        embedded: MappedRange<'_>,
        residual: MappedRange<'_>,
        role: u32,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| gpu::Error::Invalid)?;
        if rows == 0 {
            return Err(gpu::Error::Invalid);
        }
        let wide = g.n.checked_mul(g.hc).ok_or(gpu::Error::Bounds)?;
        let bytes = size(&[u64::from(rows), u64::from(wide), 4])?;
        let hidden = view(hidden, bytes)?;
        let residual = view(residual, bytes)?;
        let embedded = view(embedded, size(&[u64::from(rows), u64::from(g.n), 4])?)?;
        mmq::aliases(&[hidden, embedded], &[residual], private, operands)?;
        let mut a = Args::new();
        for x in [
            hidden.address(),
            embedded.address(),
            residual.address(),
            u64::from(g.n),
        ] {
            a.wide(x);
        }
        a.word(g.hc);
        sink(a.call(role, [wide.div_ceil(256), rows, 1]))
    }
    pub(in crate::flash) fn mtp_projection_calls(
        &self,
        p: &Projection<'_>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| gpu::Error::Invalid)?;
        if p.rows == 0 {
            return Err(gpu::Error::Invalid);
        }
        let mut chosen = None;
        for i in 0..self.prompt().mmq_rows() {
            let entry = self.prompt().mmq(i).map_err(|_| gpu::Error::Invalid)?;
            if entry.kind == 8 {
                chosen = Some(entry);
                break;
            }
        }
        let entry = chosen.ok_or(gpu::Error::Missing)?;
        let quantizer = self
            .prompt()
            .quantize(entry.layout)
            .map_err(|_| gpu::Error::Invalid)?[0]
            .ok_or(gpu::Error::Missing)?;
        let input = view(p.input, size(&[u64::from(p.rows), u64::from(g.n), 4])?)?;
        let quantized = view(p.buffers.quantized, mmq::q8_bytes(p.rows, g.n)?)?;
        mmq::aliases(
            &[
                input,
                p.buffers.weights,
                p.buffers.bounds,
                p.buffers.identity,
            ],
            &[quantized],
            private,
            operands,
        )?;
        // Original quantize(x, nullptr, ..., Q8_0, N, N, rows), including
        // channels=1. ggml's host wrapper passes n_expert_used=0 for the
        // non-scatter device entry, independently of the host ne3=1.
        let mut a = Args::new();
        for x in [
            input.address(),
            0,
            quantized.address(),
            u64::from(g.n),
            u64::from(g.n),
            u64::from(p.rows) * u64::from(g.n),
            u64::from(p.rows) * u64::from(g.n),
            u64::from(g.n).next_multiple_of(512),
        ] {
            a.wide(x);
        }
        for x in [p.rows, 1, 0] {
            a.word(x);
        }
        sink(a.call_with(quantizer, [p.rows, g.n.div_ceil(512), 1], [128, 1, 1], 0))?;
        self.dense_calls(
            &Dense {
                kind: 8,
                rows: p.rows,
                columns: p.columns,
                depth: g.n,
                units: p.units,
                buffers: p.buffers,
            },
            private,
            operands,
            sink,
        )
    }
    pub(in crate::flash) fn mtp_hc_calls(
        &self,
        p: &Hc<'_>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| gpu::Error::Invalid)?;
        if p.rows == 0 || (g.n, g.hc, g.lr) != (2560, 4, 320) {
            return Err(gpu::Error::Unsupported);
        }
        let n = u64::from(g.n);
        let hc = u64::from(g.hc);
        let d = n * hc;
        let lr = u64::from(g.lr);
        let rows = u64::from(p.rows);
        let r = view(p.residual, size(&[rows, d, 4])?)?;
        let norm = view(p.norm, d * 4)?;
        let down = view(p.down, size(&[d, lr, 2])?)?;
        let up = view(p.up, size(&[lr, d, 2])?)?;
        let scales = view(p.scales, rows * hc * 4)?;
        let xn = view(p.normalized, size(&[rows, d, 2])?)?;
        let lo = view(p.low, rows * lr * 4)?;
        let lo16 = view(p.low_bf16, rows * lr * 2)?;
        let gated = view(p.gated, size(&[rows, d, 4])?)?;
        let mixed = view(p.mixed, rows * n * 4)?;
        let mixed_h = view(p.mixed_f16, rows * n * 2)?;
        mmq::aliases(
            &[r, norm, down, up],
            &[scales, xn, lo, lo16, gated, mixed, mixed_h],
            private,
            operands,
        )?;
        let mut a = Args::new();
        a.wide(r.address());
        a.wide(norm.address());
        a.word(g.eps.to_bits());
        for x in [scales.address(), xn.address(), 0, d] {
            a.wide(x);
        }
        a.word(0);
        sink(a.call(
            1,
            [p.rows.checked_mul(g.hc).ok_or(gpu::Error::Bounds)?, 1, 1],
        ))?;
        let matrix = |input, weight, output, columns, depth| {
            Matrix {
                precision: Precision::Bf16,
                rows: p.rows,
                columns,
                depth,
                input,
                input_stride: depth,
                weight,
                output,
                output_stride: columns,
                accumulate: false,
            }
            .build()
        };
        let call = matrix(xn.address(), down.address(), lo.address(), g.lr, g.n * g.hc)?;
        sink(call.call())?;
        let mut a = Args::new();
        for x in [lo.address(), lo16.address(), 0, rows * lr] {
            a.wide(x);
        }
        sink(a.call(
            2,
            [
                u32::try_from((rows * lr).div_ceil(256)).map_err(|_| gpu::Error::Bounds)?,
                1,
                1,
            ],
        ))?;
        let call = matrix(
            lo16.address(),
            up.address(),
            gated.address(),
            g.n * g.hc,
            g.lr,
        )?;
        sink(call.call())?;
        let mut a = Args::new();
        for x in [
            r.address(),
            scales.address(),
            norm.address(),
            gated.address(),
            mixed.address(),
            0,
            rows,
            mixed_h.address(),
            0,
        ] {
            a.wide(x);
        }
        sink(a.call(
            3,
            [
                u32::try_from((rows * n).div_ceil(256)).map_err(|_| gpu::Error::Bounds)?,
                1,
                1,
            ],
        ))
    }
    pub(in crate::flash) fn mtp_cache_calls(
        &self,
        rows: u32,
        position: u32,
        rotate: bool,
        key: MappedRange<'_>,
        value: MappedRange<'_>,
        bank: &BankBinding<'_>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| gpu::Error::Invalid)?;
        let raw = self
            .image()
            .part(Part::State)
            .map_err(|_| gpu::Error::Invalid)?
            .ok_or(gpu::Error::Missing)?;
        let pool = state::draft_pool(raw).map_err(|_| gpu::Error::Invalid)?;
        let end = position.checked_add(rows).ok_or(gpu::Error::Bounds)?;
        if rows == 0
            || g.head_dim != 256
            || (pool.kv_heads, pool.head_dim) != (g.kv_heads, g.head_dim)
            || u64::from(end) > u64::from(pool.logical_pages) * u64::from(pool.page_size)
        {
            return Err(gpu::Error::Invalid);
        }
        let width = g
            .kv_heads
            .checked_mul(g.head_dim)
            .ok_or(gpu::Error::Bounds)?;
        let bytes = size(&[u64::from(rows), u64::from(width), 4])?;
        let key = view(key, bytes)?;
        let value = view(value, bytes)?;
        let [k, v, ks, vs, pages] = self.mtp_bank_ranges(bank)?;
        let rotary = self
            .prompt()
            .weights()
            .state()
            .map_err(|_| gpu::Error::Invalid)?
            .rotary;
        // Norm already produced K. Rotary changes K in place; rotation
        // changes K and V. Pools may not alias those inputs or the page map.
        if rotary.mrope != 0 || rotary.cos == 0 || rotary.sin == 0 {
            return Err(gpu::Error::Unsupported);
        }
        let table_bytes = size(&[u64::from(rotary.max_pos), 32, 4])?;
        let cos = program::locate(operands, rotary.cos, table_bytes)?;
        let sin = program::locate(operands, rotary.sin, table_bytes)?;
        mmq::aliases(
            &[pages, cos, sin],
            &[key, value, k, v, ks, vs],
            private,
            operands,
        )?;
        qsa::rope(
            sink,
            key.address(),
            rows,
            g.kv_heads,
            g.head_dim,
            width,
            position,
            &rotary,
        )?;
        let heads = rows.checked_mul(g.kv_heads).ok_or(gpu::Error::Bounds)?;
        if rotate {
            qsa::fwht(sink, key.address(), heads)?;
            qsa::fwht(sink, value.address(), heads)?;
        }
        let mut a = Args::new();
        for x in [
            key.address(),
            value.address(),
            u64::from(position),
            pages.address(),
            u64::from(pool.page_size),
            0,
            0,
            k.address(),
            v.address(),
            ks.address(),
            vs.address(),
        ] {
            a.wide(x);
        }
        for _ in 0..16 {
            a.wide(0);
        }
        sink(a.call_with(36, [rows, g.kv_heads, 8], [64, 1, 1], 0))
    }
}
