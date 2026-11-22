// SPDX-License-Identifier: MIT
//! Original hyper-connection read/write and optional following normalization.
//! Each segment uses the same retained Program; no device post or host wait.
use super::{
    linear::{Matrix, Precision},
    program::{self, Arguments as Args, Program, Registry},
    weights::Weight,
    Model,
};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{
        self,
        execution::Key,
        page_tables::Mapping,
        program::{overlap, Storage},
    },
    Work,
};
type Result<T> = gpu::Result<T>;
#[derive(Clone, Copy)]
pub enum Half {
    Attention,
    Ffn,
}
pub struct Buffers<'a> {
    pub residual: MappedRange<'a>,
    pub scales: MappedRange<'a>,
    pub normalized: MappedRange<'a>,
    pub low_rank: MappedRange<'a>,
    pub low_rank_bf16: MappedRange<'a>,
    pub gated: Option<MappedRange<'a>>,
    pub mixed: MappedRange<'a>,
    pub mixed_bf16: MappedRange<'a>,
    pub mixed_f16: MappedRange<'a>,
    pub mixed_low: MappedRange<'a>,
    pub injection: MappedRange<'a>,
}
pub struct Read<'a> {
    pub layer: u32,
    pub half: Half,
    pub rows: u32,
    pub normalized: bool,
    pub buffers: Buffers<'a>,
}
/// The output hyper-connection's mixed input for the decode head. It has
/// no injection projection and leaves the multi-stream residual unchanged.
pub struct Output<'a> {
    pub rows: u32,
    pub buffers: Buffers<'a>,
}
struct ReadWeights {
    norm: Weight,
    down: Weight,
    up: Weight,
    injection: Option<Weight>,
}
/// Optional fusion writes the following half's normalized input as well.
pub struct Next<'a> {
    pub layer: u32,
    pub half: Half,
    pub scales: MappedRange<'a>,
    pub normalized: MappedRange<'a>,
}
pub struct Write<'a> {
    pub layer: u32,
    pub half: Half,
    pub rows: u32,
    pub residual: MappedRange<'a>,
    pub value: MappedRange<'a>,
    pub injection: MappedRange<'a>,
    pub next: Option<Next<'a>>,
}
/// Exact HC producer/consumer ports for either original attention backend.
#[allow(clippy::too_many_arguments)]
pub(super) fn attention_views(
    read: &Read<'_>,
    write: &Write<'_>,
    layer: u32,
    rows: u32,
    mixed_bf: MappedRange<'_>,
    mixed_f16: MappedRange<'_>,
    low: Option<MappedRange<'_>>,
    output: MappedRange<'_>,
) -> Result<()> {
    let same = |a: MappedRange<'_>, b: MappedRange<'_>| {
        core::ptr::eq(a.mapping(), b.mapping()) && a.address() == b.address()
    };
    if !matches!(read.half, Half::Attention)
        || !matches!(write.half, Half::Attention)
        || read.layer != layer
        || write.layer != layer
        || read.rows != rows
        || write.rows != rows
        || !same(read.buffers.residual, write.residual)
        || !same(read.buffers.injection, write.injection)
        || !same(read.buffers.mixed_bf16, mixed_bf)
        || !same(read.buffers.mixed_f16, mixed_f16)
        || low.is_some_and(|low| !same(read.buffers.mixed_low, low))
        || !same(output, write.value)
    {
        Err(gpu::Error::Invalid)
    } else {
        Ok(())
    }
}
fn view<'a>(range: MappedRange<'a>, bytes: u64) -> Result<MappedRange<'a>> {
    if range.bytes() < bytes {
        return Err(gpu::Error::Bounds);
    }
    MappedRange::new(
        range.mapping(),
        range.address() - range.mapping().virtual_address(),
        bytes,
    )
}
impl<'image> Model<'image> {
    /// Original MOSPRM01 hyper-connection half read. When normalized is true,
    /// the same model Step's prior write must already produce scales/xn16.
    /// Data values/visibility remain part of unsafe Submission preparation.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_hc_read<'a>(
        &'a self,
        p: &Read<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record(registry, storage, key, batch, operands, |sink| {
            self.hc_read_calls(p, &private, batch, operands, sink)
        })
    }
    pub(super) fn hc_read_calls(
        &self,
        p: &Read<'_>,
        private: &[MappedRange<'_>],
        batch: &[Work],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let role = match p.half {
            Half::Attention => 0,
            Half::Ffn => 4,
        };
        let weights = self.prompt().weights();
        let wn = weights
            .tensor(p.layer, role)
            .map_err(|_| gpu::Error::Invalid)?;
        let wd = weights
            .tensor(p.layer, role + 1)
            .map_err(|_| gpu::Error::Invalid)?;
        let wu = weights
            .tensor(p.layer, role + 2)
            .map_err(|_| gpu::Error::Invalid)?;
        let wi = weights
            .tensor(p.layer, role + 3)
            .map_err(|_| gpu::Error::Invalid)?;
        self.read_calls(
            p.rows,
            p.normalized,
            &p.buffers,
            &ReadWeights {
                norm: wn,
                down: wd,
                up: wu,
                injection: Some(wi),
            },
            private,
            batch,
            operands,
            sink,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn compile_hc_output<'a>(
        &'a self,
        p: &Output<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record(registry, storage, key, batch, operands, |sink| {
            self.hc_output_calls(p, &private, batch, operands, sink)
        })
    }
    pub(super) fn hc_output_calls(
        &self,
        p: &Output<'_>,
        private: &[MappedRange<'_>],
        batch: &[Work],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let weights = self.prompt().weights();
        let [norm, down, up] = [1, 2, 3].map(|role| weights.global(role));
        let w = ReadWeights {
            norm: norm.map_err(|_| gpu::Error::Invalid)?,
            down: down.map_err(|_| gpu::Error::Invalid)?,
            up: up.map_err(|_| gpu::Error::Invalid)?,
            injection: None,
        };
        // Strata's lm_head_mix reads these three engine forms, without an
        // injection weight (src/core/layer.cpp).
        if (w.norm.kind, w.down.kind, w.up.kind) != (0, 30, 30) {
            return Err(gpu::Error::Invalid);
        }
        self.read_calls(
            p.rows, false, &p.buffers, &w, private, batch, operands, sink,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn read_calls(
        &self,
        rows: u32,
        is_normalized: bool,
        buffers: &Buffers<'_>,
        weights: &ReadWeights,
        private: &[MappedRange<'_>],
        batch: &[Work],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| gpu::Error::Invalid)?;
        if rows == 0
            || rows > self.prompt().chunk()
            || self.validate_work(batch)? != rows
            || g.n % 32 != 0
            || g.hc != 4
        {
            return Err(gpu::Error::Unsupported);
        }
        let d = g.n.checked_mul(g.hc).ok_or(gpu::Error::Bounds)?;
        let row = u64::from(rows);
        let extent = |a: u64, b: u64, bytes: u64| {
            a.checked_mul(b)
                .and_then(|v| v.checked_mul(bytes))
                .ok_or(gpu::Error::Bounds)
        };
        let (wn, wd, wu, wi) = (weights.norm, weights.down, weights.up, weights.injection);
        if (wn.ne0, wn.ne1.max(1)) != (d, 1)
            || (wd.ne0, wd.ne1) != (d, g.lr)
            || (wu.ne0, wu.ne1) != (g.lr, d)
            || wi.is_some_and(|w| (w.ne0, w.ne1) != (d, g.hc))
        {
            return Err(gpu::Error::Invalid);
        }
        let b = buffers;
        let residual = view(b.residual, extent(row, u64::from(d), 4)?)?;
        let scales = view(b.scales, extent(row, u64::from(g.hc), 4)?)?;
        let normalized = view(b.normalized, extent(row, u64::from(d), 2)?)?;
        let low_rank = view(b.low_rank, extent(row, u64::from(g.lr), 4)?)?;
        let low_bf = view(b.low_rank_bf16, extent(row, u64::from(g.lr), 2)?)?;
        let mixed = view(b.mixed, extent(row, u64::from(g.n), 4)?)?;
        let bf = view(b.mixed_bf16, extent(row, u64::from(g.n), 2)?)?;
        let f16 = view(b.mixed_f16, extent(row, u64::from(g.n), 2)?)?;
        let low = view(b.mixed_low, extent(row, u64::from(g.n), 2)?)?;
        let inject = wi
            .map(|_| view(b.injection, extent(row, 8, 4)?))
            .transpose()?;
        let norm = program::locate(operands, wn.data, extent(1, u64::from(d), 4)?)?;
        let down = program::locate(operands, wd.data, extent(u64::from(d), u64::from(g.lr), 2)?)?;
        let up = program::locate(operands, wu.data, extent(u64::from(g.lr), u64::from(d), 2)?)?;
        let injection = wi
            .map(|w| program::locate(operands, w.data, extent(u64::from(d), u64::from(g.hc), 2)?))
            .transpose()?;
        let gated = if rows < 33 {
            Some(view(
                b.gated.ok_or(gpu::Error::Missing)?,
                extent(row, u64::from(d), 4)?,
            )?)
        } else {
            None
        };
        let mut writes = [
            Some(low_rank),
            Some(low_bf),
            Some(mixed),
            Some(bf),
            Some(f16),
            Some(low),
            inject,
            gated,
            None,
            None,
        ];
        if !is_normalized {
            writes[8] = Some(scales);
            writes[9] = Some(normalized);
        }
        let reads = [
            Some(residual),
            Some(norm),
            Some(down),
            Some(up),
            injection,
            if is_normalized { Some(scales) } else { None },
            if is_normalized {
                Some(normalized)
            } else {
                None
            },
        ];
        for range in reads.iter().chain(writes.iter()).filter_map(|&r| r) {
            if !operands.iter().any(|&m| core::ptr::eq(m, range.mapping()))
                || private.iter().any(|&r| overlap(r, range))
            {
                return Err(gpu::Error::Invalid);
            }
        }
        for (i, range) in writes
            .iter()
            .enumerate()
            .filter_map(|(i, &r)| r.map(|r| (i, r)))
        {
            if reads
                .iter()
                .filter_map(|&r| r)
                .chain(writes[..i].iter().filter_map(|&r| r))
                .any(|other| overlap(other, range))
            {
                return Err(gpu::Error::Invalid);
            }
        }
        let matrix = |input, stride, weight, columns, depth, output, out_stride| {
            Matrix {
                precision: Precision::Bf16,
                rows: rows,
                columns,
                depth,
                input,
                input_stride: stride,
                weight,
                output,
                output_stride: out_stride,
                accumulate: false,
            }
            .build()
        };
        let down = matrix(
            normalized.address(),
            d,
            wd.data,
            g.lr,
            d,
            low_rank.address(),
            g.lr,
        )?;
        let inject_gemm = match (wi, inject) {
            (Some(wi), Some(inject)) => Some(matrix(
                normalized.address(),
                d,
                wi.data,
                g.hc,
                d,
                inject.address(),
                8,
            )?),
            _ => None,
        };
        let up = if let Some(gated) = gated {
            Some(matrix(
                low_bf.address(),
                g.lr,
                wu.data,
                d,
                g.lr,
                gated.address(),
                d,
            )?)
        } else {
            None
        };
        let mut norm = Args::new();
        norm.wide(residual.address());
        norm.wide(wn.data);
        norm.word(g.eps.to_bits());
        norm.wide(scales.address());
        norm.wide(normalized.address());
        norm.wide(0);
        norm.wide(u64::from(d));
        norm.word(0);
        let mut silu = Args::new();
        for v in [
            low_rank.address(),
            low_bf.address(),
            0,
            row * u64::from(g.lr),
        ] {
            silu.wide(v);
        }
        let mut mix = Args::new();
        if rows >= 33 {
            for v in [
                low_bf.address(),
                wu.data,
                residual.address(),
                scales.address(),
                wn.data,
                mixed.address(),
                bf.address(),
                f16.address(),
                low.address(),
                row,
            ] {
                mix.wide(v);
            }
        } else {
            for v in [
                residual.address(),
                scales.address(),
                wn.data,
                gated.unwrap().address(),
                mixed.address(),
                bf.address(),
                row,
                f16.address(),
                low.address(),
            ] {
                mix.wide(v);
            }
        }
        {
            if !is_normalized {
                sink(norm.call(1, [rows.checked_mul(g.hc).ok_or(gpu::Error::Bounds)?, 1, 1]))?;
            }
            sink(down.call())?;
            sink(
                silu.call(
                    2,
                    [
                        u32::try_from((row * u64::from(g.lr)).div_ceil(256))
                            .map_err(|_| gpu::Error::Bounds)?,
                        1,
                        1,
                    ],
                ),
            )?;
            if let Some(up) = up {
                sink(up.call())?;
                sink(
                    mix.call(
                        3,
                        [
                            u32::try_from((row * u64::from(g.n)).div_ceil(256))
                                .map_err(|_| gpu::Error::Bounds)?,
                            1,
                            1,
                        ],
                    ),
                )?;
            } else {
                sink(mix.call(14, [g.n / 32, rows.div_ceil(128), 1]))?;
            }
            if let Some(injection) = inject_gemm {
                sink(injection.call())?;
            }
            Ok(())
        }
    }
    /// Original write or write+next-normalization. The same Step must order
    /// the half's actual value/injection producers before this segment.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_hc_write<'a>(
        &'a self,
        p: &Write<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record(registry, storage, key, batch, operands, |sink| {
            self.hc_write_calls(p, &private, batch, operands, sink)
        })
    }
    pub(super) fn hc_write_calls(
        &self,
        p: &Write<'_>,
        private: &[MappedRange<'_>],
        batch: &[Work],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| gpu::Error::Invalid)?;
        if p.layer >= g.layers
            || p.rows == 0
            || p.rows > self.prompt().chunk()
            || self.validate_work(batch)? != p.rows
            || g.hc != 4
        {
            return Err(gpu::Error::Invalid);
        }
        let d = g.n.checked_mul(g.hc).ok_or(gpu::Error::Bounds)?;
        let extent = |columns: u32, bytes: u64| {
            u64::from(p.rows)
                .checked_mul(u64::from(columns))
                .and_then(|v| v.checked_mul(bytes))
                .ok_or(gpu::Error::Bounds)
        };
        let residual = view(p.residual, extent(d, 4)?)?;
        let value = view(p.value, extent(g.n, 4)?)?;
        let inject = view(p.injection, extent(8, 4)?)?;
        let mut args = Args::new();
        for v in [residual.address(), value.address(), inject.address(), 8] {
            args.wide(v);
        }
        let mut writes = [Some(residual), None, None];
        let mut reads = [Some(value), Some(inject), None];
        let (index, grid) = if let Some(next) = &p.next {
            let expected = match p.half {
                Half::Attention => (p.layer, Half::Ffn),
                Half::Ffn => (
                    p.layer.checked_add(1).ok_or(gpu::Error::Bounds)?,
                    Half::Attention,
                ),
            };
            if next.layer >= g.layers
                || next.layer != expected.0
                || !matches!(
                    (next.half, expected.1),
                    (Half::Attention, Half::Attention) | (Half::Ffn, Half::Ffn)
                )
            {
                return Err(gpu::Error::Invalid);
            }
            let role = match next.half {
                Half::Attention => 0,
                Half::Ffn => 4,
            };
            let norm = self
                .prompt()
                .weights()
                .tensor(next.layer, role)
                .map_err(|_| gpu::Error::Invalid)?;
            if (norm.ne0, norm.ne1.max(1)) != (d, 1) {
                return Err(gpu::Error::Invalid);
            }
            let norm = program::locate(operands, norm.data, u64::from(d) * 4)?;
            let scales = view(next.scales, extent(g.hc, 4)?)?;
            let normalized = view(next.normalized, extent(d, 2)?)?;
            writes[1] = Some(scales);
            writes[2] = Some(normalized);
            reads[2] = Some(norm);
            args.wide(norm.address());
            args.word(g.eps.to_bits());
            args.wide(scales.address());
            args.wide(normalized.address());
            args.wide(0);
            args.wide(u64::from(d));
            args.word(0);
            (5, p.rows.checked_mul(g.hc).ok_or(gpu::Error::Bounds)?)
        } else {
            args.wide(u64::from(p.rows));
            (
                4,
                u32::try_from((u64::from(p.rows) * u64::from(d)).div_ceil(256))
                    .map_err(|_| gpu::Error::Bounds)?,
            )
        };
        for range in reads.iter().chain(writes.iter()).filter_map(|&r| r) {
            if !operands.iter().any(|&m| core::ptr::eq(m, range.mapping()))
                || private.iter().any(|&r| overlap(r, range))
            {
                return Err(gpu::Error::Invalid);
            }
        }
        for (i, range) in writes
            .iter()
            .enumerate()
            .filter_map(|(i, &r)| r.map(|r| (i, r)))
        {
            if reads
                .iter()
                .filter_map(|&r| r)
                .chain(writes[..i].iter().filter_map(|&r| r))
                .any(|other| overlap(other, range))
            {
                return Err(gpu::Error::Invalid);
            }
        }
        sink(args.call(index, [grid, 1, 1]))
    }
}
