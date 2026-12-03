// SPDX-License-Identifier: MIT
//! Original ggml Expert MMQ/quantize ABI, selected from this Image's table.
//! No GPU implementation, placement policy, allocator, upload or host wait.
use super::{
    product,
    program::{Arguments as Args, Call},
    Model, PromptMmq,
};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::gpu::{self};
type Result<T> = gpu::Result<T>;
#[cfg(test)]
#[path = "mmq_tests.rs"]
mod tests;
#[derive(Clone, Copy)]
pub struct Selection {
    pub entry: PromptMmq,
    pub grid: [u32; 3],
    pub fixup: bool,
    pub fixup_bytes: u64,
    pub expert_bytes: u64,
}
/// Original FastDivisorU32's (mp,l,d), not an alternate GPU divider.
pub fn fast_divisor(d: u32) -> Result<[u32; 3]> {
    if d == 0 { return Err(gpu::Error::Invalid); }
    let l = 32 - (d - 1).leading_zeros();
    let mp = ((1u128 << 32) * ((1u128 << l) - u128::from(d)) / u128::from(d)) + 1;
    Ok([u32::try_from(mp).map_err(|_| gpu::Error::Bounds)?, l, d])
}
fn fd(a: &mut Args, d: u32) -> Result<()> {
    for n in fast_divisor(d)? {
        a.word(n);
    }
    Ok(())
}
pub fn q8_bytes(rows: u32, cols: u32) -> Result<u64> {
    if rows == 0 { return Err(gpu::Error::Invalid); }
    u64::from(rows)
        .checked_mul(u64::from(cols).div_ceil(512) * 4 * 144)
        .and_then(|n| n.checked_add(128 * 144))
        .ok_or(gpu::Error::Bounds)
}
#[derive(Clone, Copy)]
pub struct ProductBuffers<'a> {
    pub weights: MappedRange<'a>,
    pub quantized: MappedRange<'a>,
    pub bounds: MappedRange<'a>,
    pub identity: MappedRange<'a>,
    pub output: MappedRange<'a>,
    pub fixup: Option<MappedRange<'a>>,
}
/// A dense projection uses the same original MMQ ABI as one Expert, with
/// contiguous identity rows and one bounds interval. E-9's hidden branch
/// has `rows * hc` rows, independently of the main prompt's row count.
pub struct Dense<'a> {
    pub kind: u32,
    pub rows: u32,
    pub columns: u32,
    pub depth: u32,
    pub units: u32,
    pub buffers: ProductBuffers<'a>,
}

impl<'image> Model<'image> {
    fn select_mmq_shape(
        &self,
        kind: u32,
        rows: u32,
        experts: u32,
        max_rows: u32,
        units: u32,
        expert_bytes: u64,
    ) -> Result<Selection> {
        let fallback = u32::from(rows % 128 != 0);
        let mut best = None;
        let mut tiles = u32::MAX;
        for i in 0..self.prompt().mmq_rows() {
            let entry = self.prompt().mmq(i).map_err(|_| gpu::Error::Invalid)?;
            if entry.kind != kind || entry.fallback != fallback || entry.shared > 100 * 1024 {
                continue;
            }
            let n = max_rows.div_ceil(entry.j);
            if n < tiles {
                tiles = n;
                best = Some(entry);
                if tiles == 1 {
                    break;
                }
            }
        }
        let entry = best.ok_or(gpu::Error::Unsupported)?;
        let y = rows.div_ceil(entry.i);
        let x = max_rows.div_ceil(entry.j);
        let all = x
            .checked_mul(y)
            .and_then(|n| n.checked_mul(experts))
            .ok_or(gpu::Error::Bounds)?;
        let mut grid = [y, x, experts];
        let mut fixup = false;
        if entry.stream_k != 0 {
            let waves = all.div_ceil(units);
            let efficiency = u64::from(all) * 100 / (u64::from(units) * u64::from(waves));
            grid = [if efficiency >= 90 { all } else { units }, 1, 1];
            fixup = all % grid[0] != 0;
        }
        let fixup_bytes = if fixup {
            product(&[
                u64::from(grid[0]),
                u64::from(entry.i),
                u64::from(entry.j),
                4,
            ])?
        } else {
            0
        };
        Ok(Selection {
            entry,
            grid,
            fixup,
            fixup_bytes,
            expert_bytes,
        })
    }
    /// Lower E-9's Q8_0 matrices through the registered MMQ kernels. The
    /// caller produces identity/bounds and quantizes its FP32 branch first.
    pub(super) fn dense_calls(
        &self,
        registry: crate::flash::program::Registry<'_>,
        p: &Dense<'_>,
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let weights = self.prompt().weights();
        let block = (0..weights.blocks())
            .map(|i| weights.block(i))
            .find(|b| b.as_ref().is_ok_and(|b| b.kind == p.kind))
            .ok_or(gpu::Error::Unsupported)?
            .map_err(|_| gpu::Error::Invalid)?;
        let bytes = product(&[
            u64::from(p.depth / block.elements),
            u64::from(block.bytes),
            u64::from(p.columns),
        ])?;
        let plan = self.select_mmq_shape(p.kind, p.columns, 1, p.rows, p.units, bytes)?;
        // Original SM120 Q8_0 configs fall through Blackwell to Ampere's
        // K_vram=MMQ_ITER_K=256. overread_bytes therefore needs only the
        // remaining Q8_0 blocks of that K tile, not an Expert-ring guard.
        let tail = if p.kind == 8 {
            u64::from((256 - p.depth % 256) % 256 / block.elements) * u64::from(block.bytes)
        } else {
            4096
        };
        self.product_calls(registry,
            &p.buffers,
            1,
            p.rows,
            p.rows,
            p.columns,
            p.depth,
            block.elements,
            block.bytes,
            plan,
            tail,
            sink,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn product_calls(
        &self,
        registry: crate::flash::program::Registry<'_>,
        buffers: &ProductBuffers<'_>,
        experts: u32,
        total: u32,
        max_rows: u32,
        w_rows: u32,
        w_cols: u32,
        elements: u32,
        bytes: u32,
        plan: Selection,
        readable_tail: u64,
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let best = plan.entry;
        let weights = buffers.weights.head(
            product(&[u64::from(experts), plan.expert_bytes])?
                .checked_add(readable_tail)
                .ok_or(gpu::Error::Bounds)?,
        );
        let xq = buffers.quantized.head(q8_bytes(total, w_cols)?);
        let bounds = buffers.bounds.head((u64::from(experts) + 1) * 4);
        let ids = buffers.identity.head(u64::from(total) * 4);
        let output_bytes = product(&[u64::from(total), u64::from(w_rows), 4])?;
        if buffers.output.bytes() < output_bytes { return Err(gpu::Error::Bounds); }
        let out = buffers.output.head(output_bytes);
        let fixup = if plan.fixup {
            Some(
                buffers
                    .fixup
                    .ok_or(gpu::Error::Missing)?
                    .head(plan.fixup_bytes),
            )
        } else {
            None
        };

        let stride =
            u32::try_from(plan.expert_bytes / u64::from(bytes)).map_err(|_| gpu::Error::Bounds)?;
        let mut a = Args::new();
        for n in [
            weights.address(),
            xq.address(),
            ids.address(),
            bounds.address(),
            out.address(),
            fixup.map_or(0, |f| f.address()),
            0,
        ] {
            a.wide(n);
        }
        fd(&mut a, w_cols / elements)?;
        for n in [w_rows, total, w_cols / elements, total, w_rows] {
            a.word(n);
        }
        fd(&mut a, 1)?;
        fd(&mut a, experts)?;
        for n in [stride, 0, 0] {
            a.word(n);
        }
        fd(&mut a, 1)?;
        fd(&mut a, 1)?;
        for n in [0, 0, 0] {
            a.word(n);
        }
        fd(&mut a, max_rows.div_ceil(best.j))?;
        sink(a.call_with(
            self.entry(registry, best.kernel)?,
            plan.grid,
            [32, best.threads / 32, 1],
            best.shared,
        ))?;
        if let Some(fixup) = fixup {
            let mut a = Args::new();
            for n in [
                ids.address(),
                bounds.address(),
                out.address(),
                fixup.address(),
            ] {
                a.wide(n);
            }
            fd(&mut a, w_cols / elements)?;
            for n in [w_rows, total, w_rows] {
                a.word(n);
            }
            fd(&mut a, experts)?;
            a.word(0);
            fd(&mut a, 1)?;
            a.word(0);
            fd(&mut a, max_rows.div_ceil(best.j))?;
            sink(a.call_with(
                self.entry(registry, best.fixup)?,
                [plan.grid[0], best.i / 32, 1],
                [32, best.threads / 64, 1],
                0,
            ))?;
        }
        Ok(())
    }
}
