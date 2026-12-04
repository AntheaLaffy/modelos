// SPDX-License-Identifier: MIT
//! Original ggml Expert MMQ/quantize ABI, selected from this Image's table.
//! No GPU implementation, placement policy, allocator, upload or host wait.
use modelos_core::gpu::program::Recipe;
use super::{
    product,
    program::Command,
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
}
/// Original FastDivisorU32's (mp,l,d), not an alternate GPU divider.
pub fn fast_divisor(d: u32) -> Result<[u32; 3]> {
    if d == 0 { return Err(gpu::Error::Invalid); }
    let l = 32 - (d - 1).leading_zeros();
    let mp = ((1u128 << 32) * ((1u128 << l) - u128::from(d)) / u128::from(d)) + 1;
    Ok([u32::try_from(mp).map_err(|_| gpu::Error::Bounds)?, l, d])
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
        max_rows: u32,
        units: u32,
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
        let all = x.checked_mul(y).ok_or(gpu::Error::Bounds)?;
        let mut grid = [y, x, 1];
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
        })
    }
    /// Lower E-9's Q8_0 matrices through the registered MMQ kernels. The
    /// caller produces identity/bounds and quantizes its FP32 branch first.
    pub(super) fn dense_calls(
        &self,
        registry: crate::flash::program::Registry<'_>,
        p: &Dense<'_>,
        sink: &mut dyn FnMut(Command<'_>) -> Result<()>,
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
        let plan = self.select_mmq_shape(p.kind, p.columns, p.rows, p.units)?;
        // Original SM120 Q8_0 configs fall through Blackwell to Ampere's
        // K_vram=MMQ_ITER_K=256. overread_bytes therefore needs only the
        // remaining Q8_0 blocks of that K tile, not an Expert-ring guard.
        let tail = if p.kind == 8 {
            u64::from((256 - p.depth % 256) % 256 / block.elements) * u64::from(block.bytes)
        } else {
            4096
        };
        let best = plan.entry;
        let weights = p.buffers.weights.head(
            bytes.checked_add(tail)
                .ok_or(gpu::Error::Bounds)?,
        );
        let xq = p.buffers.quantized.head(q8_bytes(p.rows, p.depth)?);
        let bounds = p.buffers.bounds.head(8);
        let ids = p.buffers.identity.head(u64::from(p.rows) * 4);
        let output_bytes = product(&[u64::from(p.rows), u64::from(p.columns), 4])?;
        let out = p.buffers.output.head(output_bytes);
        let fixup = if plan.fixup {
            Some(
                p.buffers
                    .fixup
                    .ok_or(gpu::Error::Missing)?
                    .head(plan.fixup_bytes),
            )
        } else {
            None
        };

        let stride =
            u32::try_from(bytes / u64::from(block.bytes)).map_err(|_| gpu::Error::Bounds)?;
        let words = fast_divisor(p.depth / block.elements)?.into_iter()
            .chain([p.columns, p.rows, p.depth / block.elements, p.rows, p.columns])
            .chain(fast_divisor(1)?).chain(fast_divisor(1)?)
            .chain([stride, 0, 0]).chain(fast_divisor(1)?).chain(fast_divisor(1)?)
            .chain([0, 0, 0]).chain(fast_divisor(p.rows.div_ceil(best.j))?);
        let a = Recipe::arguments::<256>([weights.address(), xq.address(), ids.address(), bounds.address(),
            out.address(), fixup.map_or(0, |f| f.address()), 0].map(|v| (8, v)).into_iter()
            .chain(words.map(|v| (4, u64::from(v)))));
        sink(Command::Kernel { role: (self.entry(registry, best.kernel)?, None, &[], &[]), parameters: a.bytes(), grid: plan.grid, block: [32, best.threads / 32, 1], shared: best.shared })?;
        if let Some(fixup) = fixup {
            let words = fast_divisor(p.depth / block.elements)?.into_iter().chain([p.columns, p.rows, p.columns])
                .chain(fast_divisor(1)?).chain([0]).chain(fast_divisor(1)?)
                .chain([0]).chain(fast_divisor(p.rows.div_ceil(best.j))?);
            let a = Recipe::arguments::<256>([ids.address(), bounds.address(), out.address(), fixup.address()]
                .map(|v| (8, v)).into_iter().chain(words.map(|v| (4, u64::from(v)))));
            sink(Command::Kernel { role: (self.entry(registry, best.fixup)?, None, &[], &[]), parameters: a.bytes(), grid: [plan.grid[0], best.i / 32, 1], block: [32, best.threads / 64, 1], shared: 0 })?;
        }
        Ok(())
    }
}
