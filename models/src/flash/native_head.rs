// SPDX-License-Identifier: MIT
//! Original head mixer and greedy picker. Arithmetic stays in Strata's
//! unchanged device modules; the final residual remains available to MTP.
use super::{
    program::{Arguments, Call, Program, Registry},
    Model,
};
use modelos_core::{
    gpu::{execution::Key, page_tables::Mapping, program::Storage, Error, Result},
    memory::state::transfer::MappedRange,
    Work,
};

pub const GREEDY_KEY: &str = "29sampler_greedy_cluster_kernelEPKfiPi";

/// Optional views appended after the original globals and E-9 tensors.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tensor {
    Full = 0,
    Draft = 1,
    Vocabulary = 2,
}

pub struct Parameters(Arguments);
impl Parameters {
    pub fn bytes(&self) -> &[u8] {
        self.0.call(0, [1, 1, 1]).parameters
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Greedy {
    pub logits: u64,
    pub vocabulary: u32,
    pub ids: u64,
}
impl Greedy {
    pub fn parameters(&self) -> Parameters {
        let mut a = Arguments::new();
        a.wide(self.logits);
        a.word(self.vocabulary);
        a.wide(self.ids);
        Parameters(a)
    }
}

/// A contiguous FP32 logit row per query, producing one int32 ID per row.
/// `vocabulary` is the head's actual width, including a draft subset width;
/// mapping subset IDs to tokens is a separate original operation.
pub struct Pick<'a> {
    pub rows: u32,
    pub vocabulary: u32,
    pub logits: MappedRange<'a>,
    pub ids: MappedRange<'a>,
}

/// The final HC read, using output_hc_norm/down/up from global roles 1..3.
/// It has neither an injection projection nor a pending residual write.
pub struct Mix<'a> {
    pub rows: u32,
    pub residual: MappedRange<'a>,
    pub low: MappedRange<'a>,
    pub scales: MappedRange<'a>,
    pub mixed: MappedRange<'a>,
    pub scratch: MappedRange<'a>,
}
impl<'image> Model<'image> {
    #[allow(clippy::too_many_arguments)]
    pub fn compile_native_head_mix<'a>(
        &'a self,
        p: &Mix<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        if self.validate_work(batch)? != p.rows {
            return Err(Error::Invalid);
        }
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record(registry, storage, key, batch, operands, |sink| {
            self.native_head_mix_calls(p, &private, operands, sink)
        })
    }

    pub(in crate::flash) fn native_head_mix_calls(
        &self,
        p: &Mix<'_>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        use super::native_hc::{self, Row, MAX_ROWS};
        let keys = [native_hc::down_key(p.rows)?, native_hc::up_key(p.rows)?];
        let weights = self.prompt().weights();
        let g = weights.geometry().map_err(|_| Error::Invalid)?;
        if (g.n, g.hc, g.lr) != (2560, 4, 320) {
            return Err(Error::Unsupported);
        }
        let tensor = |role, ne0, ne1, kind| {
            let w = weights.global(role).map_err(|_| Error::Invalid)?;
            if (w.ne0, w.ne1.max(1), w.kind) != (ne0, ne1, kind) {
                return Err(Error::Invalid);
            }
            super::program::locate(
                operands,
                w.data,
                u64::from(ne0) * u64::from(ne1) * if kind == 0 { 4 } else { 2 },
            )
        };
        let wide = g.n * g.hc;
        let norm = tensor(1, wide, 1, 0)?;
        let down = tensor(2, wide, g.lr, 30)?;
        let up = tensor(3, g.lr, wide, 30)?;
        let rows = u64::from(p.rows);
        let view = super::program::view;
        let residual = view(p.residual, rows * u64::from(wide) * 4)?;
        let low = view(p.low, rows * u64::from(g.lr) * 4)?;
        let scales = view(p.scales, rows * u64::from(g.hc) * 4)?;
        let mixed = view(p.mixed, rows * u64::from(g.n) * 4)?;
        let partial_bytes = rows * u64::from(g.hc) * 2 * u64::from(g.lr + g.hc) * 4;
        let scratch = view(p.scratch, partial_bytes + rows * u64::from(g.hc) * 4)?;
        super::mmq::aliases(
            &[norm, down, up, residual],
            &[low, scales, mixed, scratch],
            private,
            operands,
        )?;
        let role = |key| {
            self.prompt()
                .kernel_role(key)
                .map_err(|_| Error::Invalid)?
                .ok_or(Error::Missing)
        };
        let roles = [role(keys[0])?, role(keys[1])?];
        let mut args = [Row::default(); MAX_ROWS];
        for (i, a) in args[..p.rows as usize].iter_mut().enumerate() {
            let row = i as u64;
            *a = Row {
                residual: residual.address() + row * u64::from(wide) * 4,
                residual_out: residual.address() + row * u64::from(wide) * 4,
                norm: norm.address(),
                down: down.address(),
                up: up.address(),
                eps: g.eps.to_bits(),
                low: low.address() + row * u64::from(g.lr) * 4,
                scales: scales.address() + row * u64::from(g.hc) * 4,
                mixed: mixed.address() + row * u64::from(g.n) * 4,
                ..Row::default()
            };
        }
        let args = native_hc::Parameters::new(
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

    #[allow(clippy::too_many_arguments)]
    pub fn compile_native_greedy<'a>(
        &'a self,
        p: &Pick<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        if self.validate_work(batch)? != p.rows {
            return Err(Error::Invalid);
        }
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record(registry, storage, key, batch, operands, |sink| {
            self.native_greedy_calls(p, &private, operands, sink)
        })
    }

    /// Architecture stages append this call to their existing recorder.
    pub(in crate::flash) fn native_greedy_calls(
        &self,
        p: &Pick<'_>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        // sample_greedy_cluster's CUDA wrapper accepts these row bounds.
        if p.rows == 0 || p.rows > 65535 || p.vocabulary == 0 || p.vocabulary > i32::MAX as u32 {
            return Err(Error::Invalid);
        }
        let logits =
            super::program::view(p.logits, u64::from(p.rows) * u64::from(p.vocabulary) * 4)?;
        let ids = super::program::view(p.ids, u64::from(p.rows) * 4)?;
        if (logits.address() | ids.address()) & 3 != 0 {
            return Err(Error::Invalid);
        }
        super::mmq::aliases(&[logits], &[ids], private, operands)?;
        let role = self
            .prompt()
            .kernel_role(GREEDY_KEY)
            .map_err(|_| Error::Invalid)?
            .ok_or(Error::Missing)?;
        let args = Greedy {
            logits: logits.address(),
            vocabulary: p.vocabulary,
            ids: ids.address(),
        }
        .parameters();
        sink(Call {
            index: role,
            parameters: args.bytes(),
            grid: [8, p.rows, 1],
            block: [1024, 1, 1],
            shared: 0,
            cluster: Some(modelos_core::gpu::launch::Cluster {
                dimensions: [8, 1, 1],
            }),
        })
    }
}

#[cfg(test)]
#[path = "native_head_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "native_head_mix_tests.rs"]
mod mix_tests;

#[cfg(test)]
#[path = "native_head_bindings_tests.rs"]
mod bindings_tests;

#[cfg(test)]
#[path = "native_head_graph_tests.rs"]
mod graph_tests;
