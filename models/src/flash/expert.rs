// SPDX-License-Identifier: MIT
//! Original shared Expert and frozen-blob GPU group composition.
//! Transfers and CPU-Expert rendezvous stay on the Engine's existing devices.
use super::{
    linear::{Input, Projection, WeightId},
    mmq::{Phase, Product, Quantize},
    product,
    program::{Arguments as Args, Call},
    Model,
};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{
        self,
        page_tables::Mapping,
        program::{CoherentFlag, Sequence},
    },
    Work,
};
type Result<T> = gpu::Result<T>;
pub struct Shared<'a> {
    pub layer: u32,
    pub rows: u32,
    pub input: MappedRange<'a>,
    pub input_f16: MappedRange<'a>,
    pub gate: MappedRange<'a>,
    pub up: MappedRange<'a>,
    pub hidden_f16: MappedRange<'a>,
    pub output: MappedRange<'a>,
    pub scalar: MappedRange<'a>,
    pub scratch: MappedRange<'a>,
}
/// A frozen faithful blob, not a pointer inferred from initial residency.
pub struct ExpertBlob<'a, 'image> {
    model: &'a Model<'image>,
    layer: u32,
    expert: u32,
    data: MappedRange<'a>,
}
impl<'a, 'image> ExpertBlob<'a, 'image> {
    /// # Safety
    /// The owner completed the exact Image Expert transfer into data, retained
    /// its Object/assignment, and excludes relocation and writers until drainage
    /// of every submitted reader, including cancellation or failure.
    pub unsafe fn after_transfer(
        model: &'a Model<'image>,
        layer: u32,
        expert: u32,
        data: MappedRange<'a>,
    ) -> Result<Self> {
        let f = model
            .experts()
            .format(layer)
            .map_err(|_| gpu::Error::Invalid)?;
        if expert >= model.experts().experts() || data.bytes() < f.bytes || data.address() & 15 != 0
        {
            return Err(gpu::Error::Invalid);
        }
        Ok(Self {
            model,
            layer,
            expert,
            data,
        })
    }
    pub fn expert(&self) -> u32 {
        self.expert
    }
    pub fn data(&self) -> MappedRange<'a> {
        self.data
    }
}
/// Group membership is borrowed only while recording; blob mappings remain
/// borrowed by the Program through its retained operands.
pub struct Gather<'plan, 'a, 'image> {
    pub layer: u32,
    pub phase: Phase,
    pub blobs: &'plan [ExpertBlob<'a, 'image>],
    pub gate_up: MappedRange<'a>,
    pub down: MappedRange<'a>,
}
pub struct Group<'plan, 'a, 'image> {
    pub gather: Gather<'plan, 'a, 'image>,
    pub product: Product<'a>,
}
#[derive(Clone, Copy)]
pub struct Hidden<'a> {
    pub layer: u32,
    pub active_rows: u32,
    pub gate_up: MappedRange<'a>,
    pub hidden: MappedRange<'a>,
    pub quantized: MappedRange<'a>,
}
/// Original routed/shared sum plus HC write. CPU and GPU product writers
/// must be ordered by the existing Step before consumption; this is NOT a
/// CPU-Expert fence or a replacement for the Engine's worker rendezvous.
pub struct Combine<'a> {
    pub layer: u32,
    pub rows: u32,
    pub routed: MappedRange<'a>,
    pub slots: MappedRange<'a>,
    pub weights: MappedRange<'a>,
    pub shared: MappedRange<'a>,
    pub scalar: MappedRange<'a>,
    pub residual: MappedRange<'a>,
    pub injection: MappedRange<'a>,
    pub intermediate: Option<MappedRange<'a>>,
    pub next: Option<super::hc::Next<'a>>,
}
/// The owner supplies the CPU half before routing/grouping. These are the
/// coherent input-ready and source-ready ports retained by the enclosing Step.
#[derive(Clone, Copy)]
pub struct CpuExchange<'f, 'a> {
    pub input: MappedRange<'a>,
    /// Published once the layer's routing and expert input are visible.
    pub h: &'f CoherentFlag<'a>,
    /// Waited before the routed groups: the worker wrote their tables.
    pub tables: &'f CoherentFlag<'a>,
    /// Waited before the combine: the worker's CPU share is in place.
    pub x: &'f CoherentFlag<'a>,
}
impl<'image> Model<'image> {
    pub(super) fn exchange_control<'a>(
        &self,
        rows: u32,
        cpu: &CpuExchange<'_, 'a>,
    ) -> Result<[MappedRange<'a>; 3]> {
        let g = self.geometry();
        let mirror = cpu
            .input
            .head(product(&[u64::from(rows), u64::from(g.n), 4])?)?;
        let control = [mirror, cpu.h.range(), cpu.x.range()];

        Ok(control)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn exchange_input_download(
        &self,
        rows: u32,
        source: MappedRange<'_>,
        cpu: &CpuExchange<'_, '_>,
        sequence: &mut Sequence<'_>,
    ) -> Result<()> {
        let g = self.geometry();
        let bytes = product(&[u64::from(rows), u64::from(g.n), 4])?;
        let input = source.head(bytes)?;
        let control = self.exchange_control(rows, cpu)?;

        sequence.copy(
            input.address(),
            control[0].address(),
            u32::try_from(bytes).map_err(|_| gpu::Error::Bounds)?,
            Some(cpu.h),
        )?;
        Ok(())
    }

    pub(super) fn combine_calls(
        &self,
        p: &Combine<'_>,
        batch: &[Work],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.geometry();
        let f = self
            .experts()
            .format(p.layer)
            .map_err(|_| gpu::Error::Invalid)?;
        if [g.n, g.hc, g.top_k] != [2560, 4, 10] || f.tail != 0 {
            return Err(gpu::Error::Unsupported);
        } // original combine binary contract
        let rows = u64::from(p.rows);
        let entries = rows * u64::from(g.top_k);
        let d = g.n.checked_mul(g.hc).ok_or(gpu::Error::Bounds)?;
        let routed = p.routed.head(product(&[entries, u64::from(g.n), 4])?)?;
        let slots = p.slots.head(entries * 4)?;
        let weights = p.weights.head(entries * 4)?;
        let shared = p.shared.head(product(&[rows, u64::from(g.n), 4])?)?;
        let scalar = p.scalar.head(rows * 4)?;
        let residual = p.residual.head(product(&[rows, u64::from(d), 4])?)?;
        let injection = p.injection.head(product(&[rows, 8, 4])?)?;

        if let Some(next) = &p.next {
            let w = self
                .prompt()
                .weights()
                .tensor(next.layer, 0)
                .map_err(|_| gpu::Error::Invalid)?;
            let norm = super::program::locate(operands, w.data, u64::from(d) * 4)?;
            let scales = next.scales.head(product(&[rows, u64::from(g.hc), 4])?)?;
            let normalized = next.normalized.head(product(&[rows, u64::from(d), 2])?)?;

            let mut a = Args::new();
            for n in [
                routed.address(),
                slots.address(),
                weights.address(),
                shared.address(),
                scalar.address(),
                0,
                residual.address(),
                injection.address(),
                8,
                norm.address(),
            ] {
                a.wide(n);
            }
            a.word(g.eps.to_bits());
            for n in [scales.address(), normalized.address(), 0, u64::from(d)] {
                a.wide(n);
            }
            a.word(0);
            sink(a.call(22, [p.rows, 1, 1]))
        } else {
            let out = p.intermediate.ok_or(gpu::Error::Missing)?.head(product(&[
                rows,
                u64::from(g.n),
                4,
            ])?)?;

            let mut a = Args::new();
            for n in [
                routed.address(),
                slots.address(),
                weights.address(),
                shared.address(),
                scalar.address(),
                out.address(),
                rows,
                0,
            ] {
                a.wide(n);
            }
            sink(
                a.call(
                    23,
                    [
                        (rows * u64::from(g.n / 4))
                            .div_ceil(256)
                            .try_into()
                            .map_err(|_| gpu::Error::Bounds)?,
                        1,
                        1,
                    ],
                ),
            )?;
            self.hc_write_calls(
                &super::hc::Write {
                    layer: p.layer,
                    half: super::hc::Half::Ffn,
                    rows: p.rows,
                    residual,
                    value: out,
                    injection,
                    next: None,
                },
                batch,
                operands,
                sink,
            )
        }
    }

    pub(super) fn shared_calls(
        &self,
        p: &Shared<'_>,
        _batch: &[Work],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let weights = self.prompt().weights();
        let g = self.geometry();
        if g.ff != 640 {
            return Err(gpu::Error::Unsupported);
        } // original swiglu_pair binary
        let row = u64::from(p.rows);
        let input = p.input.head(product(&[row, u64::from(g.n), 4])?)?;
        let f16 = p.input_f16.head(product(&[row, u64::from(g.n), 2])?)?;
        let gate = p.gate.head(product(&[row, u64::from(g.ff), 4])?)?;
        let up = p.up.head(product(&[row, u64::from(g.ff), 4])?)?;
        let hidden = p.hidden_f16.head(product(&[row, u64::from(g.ff), 2])?)?;
        let out = p.output.head(product(&[row, u64::from(g.n), 4])?)?;
        let scalar = p.scalar.head(row * 4)?;
        let w = weights
            .tensor(p.layer, 28)
            .map_err(|_| gpu::Error::Invalid)?;
        let weight = super::program::locate(operands, w.data, u64::from(g.n) * 2)?;

        let proj = |role, k, n, input, output| Projection {
            weight: WeightId::Layer {
                layer: p.layer,
                role,
            },
            rows: p.rows,
            input_stride: k,
            output_stride: n,
            input: Input::QuantizedF16 {
                input,
                scratch: p.scratch,
            },
            output,
        };
        self.projection_calls(&proj(29, g.n, g.ff, f16, gate), sink)?;
        self.projection_calls(&proj(30, g.n, g.ff, f16, up), sink)?;
        let mut a = Args::new();
        for n in [gate.address(), up.address(), hidden.address(), row] {
            a.wide(n);
        }
        sink(
            a.call(
                20,
                [
                    (row * u64::from(g.ff))
                        .div_ceil(256)
                        .try_into()
                        .map_err(|_| gpu::Error::Bounds)?,
                    1,
                    1,
                ],
            ),
        )?;
        self.projection_calls(&proj(31, g.ff, g.n, hidden, out), sink)?;
        let mut best = 32;
        let mut iterations = g.n.div_ceil(64);
        for block in (64..=256).step_by(32) {
            let n = g.n.div_ceil(2 * block);
            if n < iterations {
                iterations = n;
                best = block;
            }
        }
        for t0 in (0..p.rows).step_by(8) {
            let mut a = Args::new();
            for n in [
                input.address() + u64::from(t0) * u64::from(g.n) * 4,
                u64::from(g.n),
                weight.address(),
                scalar.address() + u64::from(t0) * 4,
                1,
            ] {
                a.wide(n);
            }
            a.word(g.n);
            a.word((p.rows - t0).min(8));
            sink(a.call_with(50 + (best - 32) / 32, [1, 1, 1], [best, 1, 1], 0))?;
        }
        Ok(())
    }
    pub(super) fn group_calls(
        &self,
        p: &Group<'_, '_, 'image>,
        batch: &[Work],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = &p.gather;
        let m = &p.product;
        self.gather_calls(g, sink)?;
        self.mmq_calls(m, batch, sink)
    }
    pub(super) fn gather_calls(
        &self,
        p: &Gather<'_, '_, 'image>,
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let n = u32::try_from(p.blobs.len()).map_err(|_| gpu::Error::Bounds)?;
        let f = self
            .experts()
            .format(p.layer)
            .map_err(|_| gpu::Error::Invalid)?;
        let (_, _, _, gu, _, _) = self.mmq_geometry(p.layer, Phase::GateUp)?;
        let (_, _, _, down, _, _) = self.mmq_geometry(p.layer, Phase::Down)?;
        let gout = p.gate_up.head(
            product(&[u64::from(n), gu, 1])?
                .checked_add(4096)
                .ok_or(gpu::Error::Bounds)?,
        )?;
        let dout = p.down.head(
            product(&[u64::from(n), down, 1])?
                .checked_add(4096)
                .ok_or(gpu::Error::Bounds)?,
        )?;

        let mut a = Args::new();
        for i in 0..16 {
            let address = if let Some(blob) = p.blobs.get(i) {
                let data = blob.data.head(f.bytes)?;

                data.address()
            } else {
                0
            };
            a.wide(address);
        }
        for v in [f.up / 16, f.down / 16, gu / 16, down / 16, 4096 / 16] {
            a.wide(v);
        }
        a.word(0);
        a.word(n);
        let na = if p.phase == Phase::GateUp { gu / 32 } else { 0 };
        let nc = if p.phase == Phase::Down { down / 16 } else { 0 };
        let nz = 4096 / 16;
        for v in [na, nc, nz, gout.address(), dout.address(), 0] {
            a.wide(v);
        }
        let grid = (2 * na + nc + 2 * nz)
            .div_ceil(256)
            .try_into()
            .map_err(|_| gpu::Error::Bounds)?;
        sink(a.call(48, [grid, n, 1]))
    }
    pub(super) fn hidden_calls(
        &self,
        p: &Hidden<'_>,
        batch: &[Work],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.geometry();
        let input = p
            .gate_up
            .head(product(&[u64::from(p.active_rows), u64::from(g.ff), 8])?)?;
        let hidden = p
            .hidden
            .head(product(&[u64::from(p.active_rows), u64::from(g.ff), 4])?)?;

        let mut a = Args::new();
        for n in [
            input.address(),
            hidden.address(),
            u64::from(p.active_rows),
            u64::from(g.ff),
        ] {
            a.wide(n);
        }
        a.byte(0);
        sink(
            a.call(
                49,
                [
                    u64::from(p.active_rows)
                        .checked_mul(u64::from(g.ff))
                        .ok_or(gpu::Error::Bounds)?
                        .div_ceil(256)
                        .try_into()
                        .map_err(|_| gpu::Error::Bounds)?,
                    1,
                    1,
                ],
            ),
        )?;
        self.quantize_calls(
            &Quantize {
                layer: p.layer,
                phase: Phase::Down,
                active_rows: p.active_rows,
                input: hidden,
                slots: None,
                output: p.quantized,
            },
            batch,
            sink,
        )
    }
}
