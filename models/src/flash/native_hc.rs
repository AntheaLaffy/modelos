// SPDX-License-Identifier: MIT
//! Original FusedGrArgs/GrMulti CUDA ABI. These are argument data, not an
//! admitted launch: the graph recorder still requires retained operand and
//! entry bindings. No GPU arithmetic or variant selector lives here.
use modelos_core::gpu::program::{Launch, Recipe};
use super::{
    program::Call,
    weights::Weight,
    Model,
};
use modelos_core::gpu::{Error, Result};
use modelos_core::{gpu::page_tables::Mapping, memory::state::transfer::MappedRange};

pub const MAX_ROWS: usize = 8;
pub const ROW_BYTES: usize = 168;
pub const MULTI_BYTES: usize = MAX_ROWS * ROW_BYTES + 16;
pub const PARAMETERS: usize = MULTI_BYTES + 16;

/// include/strata/kernels/fused_gr.hpp, in its original field order. The
/// source's bool between R_out and bo_prev is part of the ABI.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Row {
    pub residual: u64,
    pub residual_out: u64,
    pub apply: bool,
    pub previous_output: u64,
    pub previous_injection: u64,
    pub norm: u64,
    pub down: u64,
    pub up: u64,
    pub inject: u64,
    pub eps: u32,
    pub low: u64,
    pub scales: u64,
    pub injection_out: u64,
    pub mixed: u64,
    pub q8_down: u64,
    pub q8_up: u64,
    pub q8_inject: u64,
    pub q8_mixed: u64,
    pub q8_count: u64,
    pub down_scale: u64,
    pub up_scale: u64,
}
/// v3/v4 down/up receive GrMulti by value, then partials and sums of squares.
pub fn parameters(
    rows: &[Row],
    normalized: u64,
    partials: u64,
    squares: u64,
) -> Result<Launch<PARAMETERS>> {
    if rows.is_empty() || rows.len() > MAX_ROWS { return Err(Error::Invalid); }
    Ok(Recipe::arguments((0..MAX_ROWS).flat_map(|i| {
        let r = rows.get(i).copied().unwrap_or_default();
        [
            (8, r.residual), (8, r.residual_out), (1, (u8::from(r.apply)) as u64),
            (8, r.previous_output), (8, r.previous_injection), (8, r.norm),
            (8, r.down), (8, r.up), (8, r.inject),
            (4, (r.eps) as u64), (8, r.low), (8, r.scales),
            (8, r.injection_out), (8, r.mixed), (8, r.q8_down),
            (8, r.q8_up), (8, r.q8_inject), (8, r.q8_mixed),
            (8, r.q8_count), (8, r.down_scale), (8, r.up_scale),
        ]
    }).chain([(8, normalized), (4, rows.len() as u64), (8, partials), (8, squares)])))
}

/// Original HC operands, independent of the main layer/drafter tensor
/// namespace. A pending output/injection pair folds its residual write into
/// this read. With no pair, the residual remains read-only.
#[derive(Clone, Copy)]
pub struct ReadBuffers<'a> {
    pub rows: u32,
    pub residual: MappedRange<'a>,
    pub low: MappedRange<'a>,
    pub scales: MappedRange<'a>,
    /// Required when the tensor set has an injection projection. Otherwise
    /// the original kernel permits an unused output pointer.
    pub injection: Option<MappedRange<'a>>,
    pub mixed: MappedRange<'a>,
    pub scratch: MappedRange<'a>,
    pub previous: Option<(MappedRange<'a>, MappedRange<'a>)>,
}
pub(in crate::flash) struct Tensors {
    pub norm: Weight,
    pub down: Weight,
    pub up: Weight,
    pub inject: Option<Weight>,
}
/// Ordinary v4 entry, bitwise the same arithmetic as the source's PDL
/// instantiation; its dispatch needs no programmatic stream attribute.
pub fn down_key(rows: u32) -> Result<&'static str> {
    Ok(match rows {
        1 => "17gr_down_v4_kernelILi1ELb1ELb0ELi2EEEvNS1_7GrMultiEPfS4_",
        2 => "17gr_down_v4_kernelILi2ELb1ELb0ELi2EEEvNS1_7GrMultiEPfS4_",
        3 => "17gr_down_v4_kernelILi3ELb1ELb0ELi2EEEvNS1_7GrMultiEPfS4_",
        4 => "17gr_down_v4_kernelILi4ELb1ELb0ELi2EEEvNS1_7GrMultiEPfS4_",
        5 => "17gr_down_v4_kernelILi5ELb1ELb0ELi2EEEvNS1_7GrMultiEPfS4_",
        6 => "17gr_down_v4_kernelILi6ELb1ELb0ELi2EEEvNS1_7GrMultiEPfS4_",
        7 | 8 => "17gr_down_v4_kernelILi8ELb0ELb0ELi2EEEvNS1_7GrMultiEPfS4_",
        _ => return Err(Error::Invalid),
    })
}
pub fn up_key(rows: u32) -> Result<&'static str> {
    Ok(match rows {
        1 => "15gr_up_v4_kernelILi1ELb1ELb0EEEvNS1_7GrMultiEPKfS5_",
        2 => "15gr_up_v4_kernelILi2ELb1ELb0EEEvNS1_7GrMultiEPKfS5_",
        3 => "15gr_up_v4_kernelILi3ELb1ELb0EEEvNS1_7GrMultiEPKfS5_",
        4 => "15gr_up_v4_kernelILi4ELb1ELb0EEEvNS1_7GrMultiEPKfS5_",
        5 => "15gr_up_v4_kernelILi5ELb1ELb0EEEvNS1_7GrMultiEPKfS5_",
        6 => "15gr_up_v4_kernelILi6ELb1ELb0EEEvNS1_7GrMultiEPKfS5_",
        7 | 8 => "15gr_up_v4_kernelILi8ELb0ELb0EEEvNS1_7GrMultiEPKfS5_",
        _ => return Err(Error::Invalid),
    })
}
impl Model<'_> {
    pub(in crate::flash) fn native_hc_bound_calls(
        &self,
        p: &ReadBuffers<'_>,
        tensors: Tensors,
        roles: [&crate::flash::program::Entry<'_>; 2],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.prompt().weights().geometry();
        let tensor = |w: Weight, ne0: u32, ne1: u32, kind: u32| {
            modelos_core::image::retained_range(
                operands,
                w.data,
                u64::from(ne0) * u64::from(ne1) * if kind == 0 { 4 } else { 2 },
            )
        };
        let wide = g.n * g.hc;
        let rows = u64::from(p.rows);
        let norm = tensor(tensors.norm, wide, 1, 0)?;
        let down = tensor(tensors.down, wide, g.lr, 30)?;
        let up = tensor(tensors.up, g.lr, wide, 30)?;
        let residual = p.residual.head(rows * u64::from(wide) * 4);
        let low = p.low.head(rows * u64::from(g.lr) * 4);
        let scales = p.scales.head(rows * u64::from(g.hc) * 4);
        let (inject, injection) = match (tensors.inject, p.injection) {
            (Some(w), Some(out)) => (
                Some(tensor(w, wide, g.hc, 30)?),
                Some(out.head(rows * u64::from(g.hc) * 4)),
            ),
            (None, Some(unused)) => (None, Some(unused)),
            (None, None) => (None, None),
            _ => return Err(Error::Invalid),
        };
        let mixed = p.mixed.head(rows * u64::from(g.n) * 4);
        let partial_bytes = rows * u64::from(g.hc) * 2 * u64::from(g.lr + g.hc) * 4;
        let scratch = p.scratch.head(partial_bytes + rows * u64::from(g.hc) * 4);
        let mut args = [Row::default(); MAX_ROWS];
        for (i, a) in args[..p.rows as usize].iter_mut().enumerate() {
            let row = i as u64;
            *a = Row {
                residual: residual.address() + row * u64::from(wide) * 4,
                residual_out: residual.address() + row * u64::from(wide) * 4,
                apply: p.previous.is_some(),
                previous_output: p
                    .previous
                    .map_or(0, |(r, _)| r.address() + row * u64::from(g.n) * 4),
                previous_injection: p
                    .previous
                    .map_or(0, |(_, r)| r.address() + row * u64::from(g.hc) * 4),
                norm: norm.address(),
                down: down.address(),
                up: up.address(),
                inject: inject.map_or(0, |r| r.address()),
                eps: g.eps.to_bits(),
                low: low.address() + row * u64::from(g.lr) * 4,
                scales: scales.address() + row * u64::from(g.hc) * 4,
                injection_out: injection.map_or(0, |r| r.address() + row * u64::from(g.hc) * 4),
                mixed: mixed.address() + row * u64::from(g.n) * 4,
                ..Row::default()
            };
        }
        let args = parameters(
            &args[..p.rows as usize],
            scratch.address(),
            scratch.address(),
            scratch.address() + partial_bytes,
        )?;
        for (role, grid, shared) in [
            (roles[0], [g.lr / 16 + 1, g.hc, 1], p.rows * g.n * 4),
            (roles[1], [g.n / 16, 1, 1], 0),
        ] {
            sink(Call {
                entry: role,
                parameters: args.bytes(),
                grid,
                block: [256, 1, 1],
                shared,
                cluster: None, state: None, row: None, patches: &[],
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "native_hc_tests.rs"]
mod tests;

pub const POST_KEY: &str = "4postEPKfS3_S3_Pfiif";
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Post {
    pub residual: u64,
    pub value: u64,
    pub injection: u64,
    pub output: u64,
    pub width: u32,
    pub streams: u32,
    pub scale: u32,
}
impl Post {
    pub fn parameters(&self) -> Launch<48> {
        Recipe::arguments::<48>([
            (8, self.residual), (8, self.value), (8, self.injection), (8, self.output),
            (4, (self.width) as u64), (4, (self.streams) as u64), (4, (self.scale) as u64),
        ])
    }
}
/// Original boundary write; exact residual/output alias is intentional.
pub(in crate::flash) struct Write<'a> {
    pub rows: u32,
    pub residual: MappedRange<'a>,
    pub value: MappedRange<'a>,
    pub injection: MappedRange<'a>,
}
impl Model<'_> {
    pub(in crate::flash) fn native_hc_write_calls(
        &self,
        registry: crate::flash::program::Registry<'_>,
        p: &Write<'_>,
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.prompt().weights().geometry();
        let bytes = u64::from(p.rows) * u64::from(g.n) * 4;
        let residual = p.residual.head(bytes * u64::from(g.hc));
        let value = p.value.head(bytes);
        let injection = p.injection.head(u64::from(p.rows) * u64::from(g.hc) * 4);

        let role = self.entry_role(registry, POST_KEY)?;
        let args = Post {
            residual: residual.address(),
            value: value.address(),
            injection: injection.address(),
            output: residual.address(),
            width: g.n,
            streams: g.hc,
            scale: 0.25f32.to_bits(),
        }
        .parameters();
        sink(Call::with(&args,
            role,
            [(g.n * g.hc).div_ceil(256), p.rows, 1],
            [256, 1, 1],
            0,
        ))
    }
}
#[cfg(test)]
#[path = "native_hc_write_tests.rs"]
mod write_tests;
