// SPDX-License-Identifier: MIT
//! Original hyper-connection ingress: norm, low-rank projection, activation,
//! upmix and injection. One retained Program; no device post or host wait.
use super::{
    linear::{Matrix, Precision},
    program::{self, Call, Program, Registry},
    Model,
};
use crate::{
    gpu::{
        self,
        checkpoint::MappedRange,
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
struct Args {
    bytes: [u8; 96],
    used: usize,
}
impl Args {
    fn new() -> Self {
        Self {
            bytes: [0; 96],
            used: 0,
        }
    }
    fn wide(&mut self, v: u64) {
        self.used = (self.used + 7) & !7;
        self.bytes[self.used..self.used + 8].copy_from_slice(&v.to_le_bytes());
        self.used += 8;
    }
    fn word(&mut self, v: u32) {
        self.used = (self.used + 3) & !3;
        self.bytes[self.used..self.used + 4].copy_from_slice(&v.to_le_bytes());
        self.used += 4;
    }
    fn call(&self, index: u32, grid: [u32; 3]) -> Call<'_> {
        Call {
            index,
            parameters: &self.bytes[..self.used],
            grid,
            block: [256, 1, 1],
            shared: 0,
        }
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
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| gpu::Error::Invalid)?;
        if p.rows == 0
            || p.rows > self.prompt().chunk()
            || self.validate_work(batch)? != p.rows
            || g.n % 32 != 0
            || g.hc != 4
        {
            return Err(gpu::Error::Unsupported);
        }
        let d = g.n.checked_mul(g.hc).ok_or(gpu::Error::Bounds)?;
        let row = u64::from(p.rows);
        let extent = |a: u64, b: u64, bytes: u64| {
            a.checked_mul(b)
                .and_then(|v| v.checked_mul(bytes))
                .ok_or(gpu::Error::Bounds)
        };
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
        if (wn.ne0, wn.ne1.max(1)) != (d, 1)
            || (wd.ne0, wd.ne1) != (d, g.lr)
            || (wu.ne0, wu.ne1) != (g.lr, d)
            || (wi.ne0, wi.ne1) != (d, g.hc)
        {
            return Err(gpu::Error::Invalid);
        }
        let b = &p.buffers;
        let residual = view(b.residual, extent(row, u64::from(d), 4)?)?;
        let scales = view(b.scales, extent(row, u64::from(g.hc), 4)?)?;
        let normalized = view(b.normalized, extent(row, u64::from(d), 2)?)?;
        let low_rank = view(b.low_rank, extent(row, u64::from(g.lr), 4)?)?;
        let low_bf = view(b.low_rank_bf16, extent(row, u64::from(g.lr), 2)?)?;
        let mixed = view(b.mixed, extent(row, u64::from(g.n), 4)?)?;
        let bf = view(b.mixed_bf16, extent(row, u64::from(g.n), 2)?)?;
        let f16 = view(b.mixed_f16, extent(row, u64::from(g.n), 2)?)?;
        let low = view(b.mixed_low, extent(row, u64::from(g.n), 2)?)?;
        let inject = view(b.injection, extent(row, 8, 4)?)?;
        let norm = program::locate(operands, wn.data, extent(1, u64::from(d), 4)?)?;
        let down = program::locate(operands, wd.data, extent(u64::from(d), u64::from(g.lr), 2)?)?;
        let up = program::locate(operands, wu.data, extent(u64::from(g.lr), u64::from(d), 2)?)?;
        let injection =
            program::locate(operands, wi.data, extent(u64::from(d), u64::from(g.hc), 2)?)?;
        let gated = if p.rows < 33 {
            Some(view(
                b.gated.ok_or(gpu::Error::Missing)?,
                extent(row, u64::from(d), 4)?,
            )?)
        } else {
            None
        };
        let private = [storage.descriptors, storage.push, storage.signal];
        let mut writes = [
            Some(low_rank),
            Some(low_bf),
            Some(mixed),
            Some(bf),
            Some(f16),
            Some(low),
            Some(inject),
            gated,
            None,
            None,
        ];
        if !p.normalized {
            writes[8] = Some(scales);
            writes[9] = Some(normalized);
        }
        let reads = [
            Some(residual),
            Some(norm),
            Some(down),
            Some(up),
            Some(injection),
            if p.normalized { Some(scales) } else { None },
            if p.normalized { Some(normalized) } else { None },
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
                rows: p.rows,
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
        let inject_gemm = matrix(
            normalized.address(),
            d,
            wi.data,
            g.hc,
            d,
            inject.address(),
            8,
        )?;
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
        if p.rows >= 33 {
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
        self.record(registry, storage, key, batch, operands, |sink| {
            if !p.normalized {
                sink(norm.call(
                    1,
                    [p.rows.checked_mul(g.hc).ok_or(gpu::Error::Bounds)?, 1, 1],
                ))?;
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
                sink(mix.call(14, [g.n / 32, p.rows.div_ceil(128), 1]))?;
            }
            sink(inject_gemm.call())
        })
    }
}
