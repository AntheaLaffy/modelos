// SPDX-License-Identifier: MIT
//! Original hyper-connection read/write and optional following normalization.
//! Each segment uses the same retained Program; no device post or host wait.
use super::{
    linear::{Matrix, Precision},
    product,
    program::{self, Arguments as Args},
    weights::Weight,
    Model,
};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{self, page_tables::Mapping},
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
impl<'image> Model<'image> {
    /// Original MOSPRM01 hyper-connection half read. When normalized is true,
    /// the same model Step's prior write must already produce scales/xn16.
    /// Data values/visibility remain part of unsafe Submission preparation.
    pub(super) fn hc_read_calls(
        &self,
        registry: crate::flash::program::Registry<'_>,
        p: &Read<'_>,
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
        self.read_calls(registry,
            p.rows,
            p.normalized,
            &p.buffers,
            &ReadWeights {
                norm: wn,
                down: wd,
                up: wu,
                injection: Some(wi),
            },
            sink,
        )
    }
    pub(super) fn hc_output_calls(
        &self,
        registry: crate::flash::program::Registry<'_>,
        p: &Output<'_>,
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
        self.read_calls(registry, p.rows, false, &p.buffers, &w, sink)
    }
    fn read_calls(
        &self,
        registry: crate::flash::program::Registry<'_>,
        rows: u32,
        is_normalized: bool,
        buffers: &Buffers<'_>,
        weights: &ReadWeights,
        sink: &mut dyn FnMut(program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.prompt().weights().geometry();
        let d = g.n.checked_mul(g.hc).ok_or(gpu::Error::Bounds)?;
        let row = u64::from(rows);
        let (wn, wd, wu, wi) = (weights.norm, weights.down, weights.up, weights.injection);
        let b = buffers;
        let residual = b.residual.head(product(&[row, u64::from(d), 4])?);
        let scales = b.scales.head(product(&[row, u64::from(g.hc), 4])?);
        let normalized = b.normalized.head(product(&[row, u64::from(d), 2])?);
        let low_rank = b.low_rank.head(product(&[row, u64::from(g.lr), 4])?);
        let low_bf = b.low_rank_bf16.head(product(&[row, u64::from(g.lr), 2])?);
        let mixed = b.mixed.head(product(&[row, u64::from(g.n), 4])?);
        let bf = b.mixed_bf16.head(product(&[row, u64::from(g.n), 2])?);
        let f16 = b.mixed_f16.head(product(&[row, u64::from(g.n), 2])?);
        let low = b.mixed_low.head(product(&[row, u64::from(g.n), 2])?);
        let inject = if wi.is_some() {
            Some(b.injection.head(product(&[row, 8, 4])?))
        } else { None };

        let gated = if rows < 33 {
            Some(
                b.gated
                    .ok_or(gpu::Error::Missing)?
                    .head(product(&[row, u64::from(d), 4])?),
            )
        } else {
            None
        };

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
        );
        let inject_gemm = match (wi, inject) {
            (Some(wi), Some(inject)) => Some(matrix(
                normalized.address(),
                d,
                wi.data,
                g.hc,
                d,
                inject.address(),
                8,
            )),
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
            ))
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
                sink(norm.call(self.entry(registry, 1)?, [rows.checked_mul(g.hc).ok_or(gpu::Error::Bounds)?, 1, 1]))?;
            }
            sink(down.call(self, registry)?)?;
            sink(
                silu.call(
                    self.entry(registry, 2)?,
                    [
                        u32::try_from((row * u64::from(g.lr)).div_ceil(256))
                            .map_err(|_| gpu::Error::Bounds)?,
                        1,
                        1,
                    ],
                ),
            )?;
            if let Some(up) = up {
                sink(up.call(self, registry)?)?;
                sink(
                    mix.call(
                        self.entry(registry, 3)?,
                        [
                            u32::try_from((row * u64::from(g.n)).div_ceil(256))
                                .map_err(|_| gpu::Error::Bounds)?,
                            1,
                            1,
                        ],
                    ),
                )?;
            } else {
                sink(mix.call(self.entry(registry, 14)?, [g.n / 32, rows.div_ceil(128), 1]))?;
            }
            if let Some(injection) = inject_gemm {
                sink(injection.call(self, registry)?)?;
            }
            Ok(())
        }
    }
    /// Original write or write+next-normalization. The same Step must order
    /// the half's actual value/injection producers before this segment.
    pub(super) fn hc_write_calls(
        &self,
        registry: crate::flash::program::Registry<'_>,
        p: &Write<'_>,
        operands: &[&Mapping],
        sink: &mut dyn FnMut(program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.prompt().weights().geometry();
        let d = g.n.checked_mul(g.hc).ok_or(gpu::Error::Bounds)?;
        let extent =
            |columns: u32, bytes: u64| product(&[u64::from(p.rows), u64::from(columns), bytes]);
        let residual = p.residual.head(extent(d, 4)?);
        let value = p.value.head(extent(g.n, 4)?);
        let inject = p.injection.head(extent(8, 4)?);
        let mut args = Args::new();
        for v in [residual.address(), value.address(), inject.address(), 8] {
            args.wide(v);
        }

        let (index, grid) = if let Some(next) = &p.next {
            let role = match next.half {
                Half::Attention => 0,
                Half::Ffn => 4,
            };
            let norm = self
                .prompt()
                .weights()
                .tensor(next.layer, role)
                .map_err(|_| gpu::Error::Invalid)?;
            let norm = modelos_core::image::retained_range(operands, norm.data, u64::from(d) * 4)?;
            let scales = next.scales.head(extent(g.hc, 4)?);
            let normalized = next.normalized.head(extent(d, 2)?);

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

        sink(args.call(self.entry(registry, index)?, [grid, 1, 1]))
    }
}
