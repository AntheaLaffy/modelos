// SPDX-License-Identifier: MIT
//! Original hyper-connection read/write and optional following normalization.
//! Each segment uses the same retained Program; no device post or host wait.
use crate::flash::program::Call;
use modelos_core::gpu::program::Recipe;
use super::{
    linear::{Matrix, Precision},
    product,
    program,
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
pub(super) struct ReadWeights {
    pub norm: Weight,
    pub down: Weight,
    pub up: Weight,
    pub injection: Option<Weight>,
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
    pub(super) fn read_calls(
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
        let norm = Recipe::arguments::<256>([
            (8, residual.address()), (8, wn.data), (4, (g.eps.to_bits()) as u64), (8, scales.address()),
            (8, normalized.address()), (8, 0), (8, u64::from(d)), (4, (0) as u64),
        ]);
        let silu = Recipe::arguments::<256>([
            (8, low_rank.address()), (8, low_bf.address()), (8, 0), (8, row * u64::from(g.lr)),
        ]);
        let mix = if rows >= 33 {
            Recipe::arguments::<256>([low_bf.address(), wu.data, residual.address(), scales.address(), wn.data,
                mixed.address(), bf.address(), f16.address(), low.address(), row].map(|v| (8, v)))
        } else {
            Recipe::arguments::<256>([residual.address(), scales.address(), wn.data, gated.unwrap().address(),
                mixed.address(), bf.address(), row, f16.address(), low.address()].map(|v| (8, v)))
        };
        {
            if !is_normalized {
                sink(Call::new(&norm, self.entry(registry, 1)?, [rows.checked_mul(g.hc).ok_or(gpu::Error::Bounds)?, 1, 1]))?;
            }
            sink(down.call(self, registry)?)?;
            sink(
                Call::new(&silu,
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
                    Call::new(&mix,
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
                sink(Call::new(&mix, self.entry(registry, 14)?, [g.n / 32, rows.div_ceil(128), 1]))?;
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
        let base = [(8, residual.address()), (8, value.address()), (8, inject.address()), (8, 8)];

        let (args, index, grid) = if let Some(next) = &p.next {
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

            let args = Recipe::arguments::<256>(base.into_iter().chain([
                (8, norm.address()), (4, u64::from(g.eps.to_bits())), (8, scales.address()),
                (8, normalized.address()), (8, 0), (8, u64::from(d)), (4, 0),
            ]));
            (args, 5, p.rows.checked_mul(g.hc).ok_or(gpu::Error::Bounds)?)
        } else {
            (Recipe::arguments::<256>(base.into_iter().chain([(8, u64::from(p.rows))])), 4,
                u32::try_from((u64::from(p.rows) * u64::from(d)).div_ceil(256))
                    .map_err(|_| gpu::Error::Bounds)?)
        };
        sink(Call::new(&args, self.entry(registry, index)?, [grid, 1, 1]))
    }
}
