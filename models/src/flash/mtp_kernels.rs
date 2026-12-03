// SPDX-License-Identifier: MIT
//! Unchanged E-9 kernel ABIs; the architecture graph supplies their order.
use modelos_core::gpu::program::Recipe;
use super::super::{
    linear::{Matrix, Precision},
    mmq::{self, Dense, ProductBuffers},
    program::Call,
    qsa, Model,
};
use modelos_core::{
    gpu::{self},
    memory::state::transfer::MappedRange,
};
type Result<T> = gpu::Result<T>;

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
        registry: crate::flash::program::Registry<'_>,
        p: &Rms<'_>,
        grouped_role: Option<&crate::flash::program::Entry<'_>>,
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        if p.rows == 0 || p.columns == 0 || p.groups == 0 {
            return Err(gpu::Error::Invalid);
        }
        let g = self.prompt().weights().geometry();
        let input = p
            .input
            .head(crate::flash::product(&[u64::from(p.rows), u64::from(p.columns), 4])?);
        let weight = p
            .weight
            .head(crate::flash::product(&[u64::from(p.columns), u64::from(p.groups), 4])?);

        if let Some(role) = grouped_role {
            if p.columns < 1024 {
                return Err(gpu::Error::Unsupported);
            }
            let a = Recipe::arguments::<256>([
                (8, input.address()), (8, weight.address()), (8, input.address()), (4, (p.columns) as u64),
                (4, (p.groups) as u64), (4, (g.eps.to_bits()) as u64),
            ]);
            sink(Call::with(&a, role, [p.rows, 1, 1], [1024, 1, 1], 0))
        } else {
            if p.groups != 1 {
                return Err(gpu::Error::Invalid);
            }
            qsa::rms(self, registry,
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
        role: &crate::flash::program::Entry<'_>,
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        if rows == 0 || rows > i32::MAX as u32 {
            return Err(gpu::Error::Invalid);
        }
        let output = output.head(u64::from(rows) * 4);

        let a = Recipe::arguments::<256>([(8, output.address()), (8, u64::from(rows))]);
        sink(Call::new(&a, role, [rows.div_ceil(256), 1, 1]))
    }
    pub(in crate::flash) fn mtp_add_calls(
        &self,
        rows: u32,
        hidden: MappedRange<'_>,
        embedded: MappedRange<'_>,
        residual: MappedRange<'_>,
        role: &crate::flash::program::Entry<'_>,
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.prompt().weights().geometry();
        if rows == 0 {
            return Err(gpu::Error::Invalid);
        }
        let wide = g.n.checked_mul(g.hc).ok_or(gpu::Error::Bounds)?;
        let bytes = crate::flash::product(&[u64::from(rows), u64::from(wide), 4])?;
        let hidden = hidden.head(bytes);
        let residual = residual.head(bytes);
        let embedded = embedded.head(crate::flash::product(&[u64::from(rows), u64::from(g.n), 4])?);

        let a = Recipe::arguments::<256>([
            (8, hidden.address()), (8, embedded.address()), (8, residual.address()), (8, u64::from(g.n)),
            (4, (g.hc) as u64),
        ]);
        sink(Call::new(&a, role, [wide.div_ceil(256), rows, 1]))
    }
    pub(in crate::flash) fn mtp_projection_calls(
        &self,
        registry: crate::flash::program::Registry<'_>,
        p: &Projection<'_>,
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.prompt().weights().geometry();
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
        let input = p
            .input
            .head(crate::flash::product(&[u64::from(p.rows), u64::from(g.n), 4])?);
        let quantized = p.buffers.quantized.head(mmq::q8_bytes(p.rows, g.n)?);

        // Original quantize(x, nullptr, ..., Q8_0, N, N, rows), including
        // channels=1. ggml's host wrapper passes n_expert_used=0 for the
        // non-scatter device entry, independently of the host ne3=1.
        let a = Recipe::arguments::<256>([
            (8, input.address()), (8, 0), (8, quantized.address()), (8, u64::from(g.n)), (8, u64::from(g.n)),
            (8, u64::from(p.rows) * u64::from(g.n)), (8, u64::from(p.rows) * u64::from(g.n)),
            (8, u64::from(g.n).next_multiple_of(512)), (4, (p.rows) as u64), (4, (1) as u64), (4, (0) as u64),
        ]);
        sink(Call::with(&a, self.entry(registry, quantizer)?, [p.rows, g.n.div_ceil(512), 1], [128, 1, 1], 0))?;
        self.dense_calls(registry,
            &Dense {
                kind: 8,
                rows: p.rows,
                columns: p.columns,
                depth: g.n,
                units: p.units,
                buffers: p.buffers,
            },
            sink,
        )
    }
    pub(in crate::flash) fn mtp_hc_calls(
        &self,
        registry: crate::flash::program::Registry<'_>,
        p: &Hc<'_>,
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.prompt().weights().geometry();
        if p.rows == 0 || (g.n, g.hc, g.lr) != (2560, 4, 320) {
            return Err(gpu::Error::Unsupported);
        }
        let n = u64::from(g.n);
        let hc = u64::from(g.hc);
        let d = n * hc;
        let lr = u64::from(g.lr);
        let rows = u64::from(p.rows);
        let r = p.residual.head(crate::flash::product(&[rows, d, 4])?);
        let norm = p.norm.head(d * 4);
        let down = p.down.head(crate::flash::product(&[d, lr, 2])?);
        let up = p.up.head(crate::flash::product(&[lr, d, 2])?);
        let scales = p.scales.head(rows * hc * 4);
        let xn = p.normalized.head(crate::flash::product(&[rows, d, 2])?);
        let lo = p.low.head(rows * lr * 4);
        let lo16 = p.low_bf16.head(rows * lr * 2);
        let gated = p.gated.head(crate::flash::product(&[rows, d, 4])?);
        let mixed = p.mixed.head(rows * n * 4);
        let mixed_h = p.mixed_f16.head(rows * n * 2);

        let a = Recipe::arguments::<256>([
            (8, r.address()), (8, norm.address()), (4, (g.eps.to_bits()) as u64), (8, scales.address()),
            (8, xn.address()), (8, 0), (8, d), (4, (0) as u64),
        ]);
        sink(Call::new(&a,
            self.entry(registry, 1)?,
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
        let call = matrix(xn.address(), down.address(), lo.address(), g.lr, g.n * g.hc);
        sink(call.call(self, registry)?)?;
        let a = Recipe::arguments::<256>([(8, lo.address()), (8, lo16.address()), (8, 0), (8, rows * lr)]);
        sink(Call::new(&a,
            self.entry(registry, 2)?,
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
        );
        sink(call.call(self, registry)?)?;
        let a = Recipe::arguments::<256>([
            (8, r.address()), (8, scales.address()), (8, norm.address()), (8, gated.address()),
            (8, mixed.address()), (8, 0), (8, rows), (8, mixed_h.address()), (8, 0),
        ]);
        sink(Call::new(&a,
            self.entry(registry, 3)?,
            [
                u32::try_from((rows * n).div_ceil(256)).map_err(|_| gpu::Error::Bounds)?,
                1,
                1,
            ],
        ))
    }
}
