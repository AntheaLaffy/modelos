// SPDX-License-Identifier: MIT
//! Original FusedGrArgs/GrMulti CUDA ABI. These are argument data, not an
//! admitted launch: the graph recorder still requires retained operand and
//! entry bindings. No GPU arithmetic or variant selector lives here.
use super::{
    hc::Half,
    mmq,
    program::{self, ArgumentBytes, Call},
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
impl Row {
    fn write(&self, out: &mut ArgumentBytes<PARAMETERS>) {
        out.wide(self.residual);
        out.wide(self.residual_out);
        out.byte(u8::from(self.apply));
        for v in [
            self.previous_output,
            self.previous_injection,
            self.norm,
            self.down,
            self.up,
            self.inject,
        ] {
            out.wide(v);
        }
        out.word(self.eps);
        for v in [
            self.low,
            self.scales,
            self.injection_out,
            self.mixed,
            self.q8_down,
            self.q8_up,
            self.q8_inject,
            self.q8_mixed,
            self.q8_count,
            self.down_scale,
            self.up_scale,
        ] {
            out.wide(v);
        }
    }
}

/// v3/v4 down/up receive GrMulti by value, then partials and sums of squares.
pub struct Parameters(ArgumentBytes<PARAMETERS>);
impl Parameters {
    pub fn new(rows: &[Row], normalized: u64, partials: u64, squares: u64) -> Result<Self> {
        if rows.is_empty() || rows.len() > MAX_ROWS {
            return Err(Error::Invalid);
        }
        let mut bytes = ArgumentBytes::new();
        for i in 0..MAX_ROWS {
            rows.get(i).copied().unwrap_or_default().write(&mut bytes);
        }
        bytes.wide(normalized);
        bytes.word(rows.len() as u32);
        // The following pointers align GrMulti's tail to its original size.
        bytes.wide(partials);
        bytes.wide(squares);
        Ok(Self(bytes))
    }
    pub fn bytes(&self) -> &[u8] {
        self.0.call(0, [1, 1, 1]).parameters
    }
}

pub(in crate::flash) struct Read<'a> {
    pub layer: u32,
    pub half: Half,
    pub rows: u32,
    pub residual: MappedRange<'a>,
    pub low: MappedRange<'a>,
    pub scales: MappedRange<'a>,
    pub injection: MappedRange<'a>,
    pub mixed: MappedRange<'a>,
    pub scratch: MappedRange<'a>,
    pub previous: Option<(MappedRange<'a>, MappedRange<'a>)>,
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
    pub(in crate::flash) fn native_hc_calls(
        &self,
        p: &Read<'_>,
        roles: [u32; 2],
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        down_key(p.rows)?;
        let weights = self.prompt().weights();
        let g = weights.geometry().map_err(|_| Error::Invalid)?;
        // These are the unchanged source kernels' compiled dimensions.
        if (g.n, g.hc, g.lr) != (2560, 4, 320) || p.layer >= g.layers {
            return Err(Error::Unsupported);
        }
        let base: u32 = match p.half {
            Half::Attention => 0,
            Half::Ffn => 4,
        };
        let tensor = |role| {
            weights
                .tensor(p.layer, base + role)
                .map_err(|_| Error::Invalid)
        };
        self.native_hc_bound_calls(
            &ReadBuffers {
                rows: p.rows,
                residual: p.residual,
                low: p.low,
                scales: p.scales,
                injection: Some(p.injection),
                mixed: p.mixed,
                scratch: p.scratch,
                previous: p.previous,
            },
            Tensors {
                norm: tensor(0)?,
                down: tensor(1)?,
                up: tensor(2)?,
                inject: Some(tensor(3)?),
            },
            roles,
            private,
            operands,
            sink,
        )
    }

    pub(in crate::flash) fn native_hc_bound_calls(
        &self,
        p: &ReadBuffers<'_>,
        tensors: Tensors,
        roles: [u32; 2],
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        down_key(p.rows)?;
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        if (g.n, g.hc, g.lr) != (2560, 4, 320) {
            return Err(Error::Unsupported);
        }
        let tensor = |w: Weight, ne0: u32, ne1: u32, kind: u32| {
            if (w.ne0, w.ne1.max(1), w.kind) != (ne0, ne1, kind) {
                return Err(Error::Invalid);
            }
            program::locate(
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
        let view = super::program::view;
        let residual = view(p.residual, rows * u64::from(wide) * 4)?;
        let low = view(p.low, rows * u64::from(g.lr) * 4)?;
        let scales = view(p.scales, rows * u64::from(g.hc) * 4)?;
        let (inject, injection) = match (tensors.inject, p.injection) {
            (Some(w), Some(out)) => (
                Some(tensor(w, wide, g.hc, 30)?),
                Some(view(out, rows * u64::from(g.hc) * 4)?),
            ),
            (None, Some(unused)) => (None, Some(unused)),
            (None, None) => (None, None),
            _ => return Err(Error::Invalid),
        };
        let mixed = view(p.mixed, rows * u64::from(g.n) * 4)?;
        let partial_bytes = rows * u64::from(g.hc) * 2 * u64::from(g.lr + g.hc) * 4;
        let scratch = view(p.scratch, partial_bytes + rows * u64::from(g.hc) * 4)?;
        let mut reads =
            heapless::Vec::<_, 6>::from_slice(&[norm, down, up]).map_err(|_| Error::Bounds)?;
        let mut writes = heapless::Vec::<_, 6>::from_slice(&[low, scales, mixed, scratch])
            .map_err(|_| Error::Bounds)?;
        if let Some(inject) = inject {
            reads.push(inject).map_err(|_| Error::Bounds)?;
        }
        if let Some(injection) = injection.filter(|_| inject.is_some()) {
            writes.push(injection).map_err(|_| Error::Bounds)?;
        }
        if let Some((output, previous)) = p.previous {
            reads
                .push(view(output, rows * u64::from(g.n) * 4)?)
                .map_err(|_| Error::Bounds)?;
            reads
                .push(view(previous, rows * u64::from(g.hc) * 4)?)
                .map_err(|_| Error::Bounds)?;
            writes.push(residual).map_err(|_| Error::Bounds)?;
        } else {
            reads.push(residual).map_err(|_| Error::Bounds)?;
        }
        mmq::aliases(&reads, &writes, private, operands)?;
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
        let args = Parameters::new(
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
                index: role,
                parameters: args.bytes(),
                grid,
                block: [256, 1, 1],
                shared,
                cluster: None,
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
pub struct PostParameters(ArgumentBytes<48>);
impl PostParameters {
    pub fn bytes(&self) -> &[u8] {
        self.0.call(0, [1, 1, 1]).parameters
    }
}
impl Post {
    pub fn parameters(&self) -> PostParameters {
        let mut a = ArgumentBytes::new();
        for v in [self.residual, self.value, self.injection, self.output] {
            a.wide(v);
        }
        for v in [self.width, self.streams, self.scale] {
            a.word(v);
        }
        PostParameters(a)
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
        p: &Write<'_>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        down_key(p.rows)?;
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        if (g.n, g.hc) != (2560, 4) {
            return Err(Error::Unsupported);
        }
        let bytes = u64::from(p.rows) * u64::from(g.n) * 4;
        let residual = super::program::view(p.residual, bytes * u64::from(g.hc))?;
        let value = super::program::view(p.value, bytes)?;
        let injection = super::program::view(p.injection, u64::from(p.rows) * u64::from(g.hc) * 4)?;
        if (residual.address() | value.address() | injection.address()) & 3 != 0 {
            return Err(Error::Invalid);
        }
        mmq::aliases(&[value, injection], &[residual], private, operands)?;
        let role = self
            .prompt()
            .kernel_role(POST_KEY)
            .map_err(|_| Error::Invalid)?
            .ok_or(Error::Missing)?;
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
        sink(args.0.call_with(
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
