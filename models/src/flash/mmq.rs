// SPDX-License-Identifier: MIT
//! Original ggml Expert MMQ/quantize ABI, selected from this Image's table.
//! No GPU implementation, placement policy, allocator, upload or host wait.
use super::{
    program::{Arguments as Args, Call, Program, Registry},
    Model, PromptMmq,
};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{
        self,
        execution::Key,
        page_tables::Mapping,
        program::{overlap, Storage},
    },
    Work,
};
type Result<T> = gpu::Result<T>;
#[cfg(test)]
#[path = "mmq_tests.rs"]
mod tests;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    GateUp,
    Down,
}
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
    if d == 0 {
        return Err(gpu::Error::Invalid);
    }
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
    if rows == 0 || cols == 0 {
        return Err(gpu::Error::Invalid);
    }
    let width = u64::from(cols).checked_add(511).ok_or(gpu::Error::Bounds)? & !511;
    u64::from(rows)
        .checked_mul(width / 128)
        .and_then(|n| n.checked_mul(144))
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
#[derive(Clone, Copy)]
pub struct Product<'a> {
    pub layer: u32,
    pub phase: Phase,
    pub experts: u32,
    /// Gate/up uses all routed pairs; down uses this group's own rows.
    pub total_rows: u32,
    pub max_rows: u32,
    pub units: u32,
    pub buffers: ProductBuffers<'a>,
}
pub struct Quantize<'a> {
    pub layer: u32,
    pub phase: Phase,
    pub active_rows: u32,
    pub input: MappedRange<'a>,
    pub slots: Option<MappedRange<'a>>,
    pub output: MappedRange<'a>,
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
fn view<'a>(r: MappedRange<'a>, bytes: u64) -> Result<MappedRange<'a>> {
    if r.bytes() < bytes {
        return Err(gpu::Error::Bounds);
    }
    MappedRange::new(
        r.mapping(),
        r.address() - r.mapping().virtual_address(),
        bytes,
    )
}
fn product(parts: &[u64]) -> Result<u64> {
    parts
        .iter()
        .try_fold(1u64, |a, &b| a.checked_mul(b).ok_or(gpu::Error::Bounds))
}
pub(super) fn aliases(
    reads: &[MappedRange<'_>],
    writes: &[MappedRange<'_>],
    private: &[MappedRange<'_>],
    operands: &[&Mapping],
) -> Result<()> {
    for &r in reads.iter().chain(writes) {
        if !operands.iter().any(|&m| core::ptr::eq(m, r.mapping()))
            || private.iter().any(|&p| overlap(p, r))
        {
            return Err(gpu::Error::Invalid);
        }
    }
    for (i, &r) in writes.iter().enumerate() {
        if reads.iter().chain(&writes[..i]).any(|&p| overlap(p, r)) {
            return Err(gpu::Error::Invalid);
        }
    }
    Ok(())
}
impl<'image> Model<'image> {
    pub(super) fn mmq_geometry(
        &self,
        layer: u32,
        phase: Phase,
    ) -> Result<(u32, u32, u32, u64, u32, u32)> {
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| gpu::Error::Invalid)?;
        let f = self
            .experts()
            .format(layer)
            .map_err(|_| gpu::Error::Invalid)?;
        if f.n != g.n || f.ff != g.ff || f.tail != 0 || f.hadamard != 0 {
            return Err(gpu::Error::Unsupported);
        }
        let (kind, rows, cols) = match phase {
            Phase::GateUp => (
                f.gu_type,
                g.ff.checked_mul(2).ok_or(gpu::Error::Bounds)?,
                g.n,
            ),
            Phase::Down => (f.down_type, g.n, g.ff),
        };
        let weights = self.prompt().weights();
        let b = (0..weights.blocks())
            .map(|i| weights.block(i))
            .find(|b| b.as_ref().is_ok_and(|b| b.kind == kind))
            .ok_or(gpu::Error::Unsupported)?
            .map_err(|_| gpu::Error::Invalid)?;
        if cols % b.elements != 0 {
            return Err(gpu::Error::Invalid);
        }
        let stride = product(&[u64::from(cols / b.elements), u64::from(b.bytes)])?;
        let declared = match phase {
            Phase::GateUp => f.gu_row,
            Phase::Down => f.down_row,
        };
        if stride != declared {
            return Err(gpu::Error::Invalid);
        }
        Ok((
            kind,
            rows,
            cols,
            product(&[u64::from(rows), stride])?,
            b.elements,
            b.bytes,
        ))
    }
    /// Preserve ggml's original first minimum-column-tiles choice, stream-k
    /// waves/90% rule and fixup decision. units is actual device-owner metadata.
    pub fn select_mmq(
        &self,
        layer: u32,
        phase: Phase,
        experts: u32,
        max_rows: u32,
        units: u32,
    ) -> Result<Selection> {
        if experts == 0
            || experts > 16
            || max_rows == 0
            || max_rows > self.prompt().chunk()
            || units == 0
        {
            return Err(gpu::Error::Invalid);
        }
        let (kind, rows, _, expert_bytes, _, _) = self.mmq_geometry(layer, phase)?;
        self.select_mmq_shape(kind, rows, experts, max_rows, units, expert_bytes)
    }
    fn select_mmq_shape(
        &self,
        kind: u32,
        rows: u32,
        experts: u32,
        max_rows: u32,
        units: u32,
        expert_bytes: u64,
    ) -> Result<Selection> {
        if rows == 0 || experts == 0 || max_rows == 0 || units == 0 {
            return Err(gpu::Error::Invalid);
        }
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
        if entry.threads % 64 != 0 || entry.i % 32 != 0 {
            return Err(gpu::Error::Invalid);
        }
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
    #[allow(clippy::too_many_arguments)]
    pub fn compile_expert_product<'a>(
        &'a self,
        p: &Product<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record(registry, storage, key, batch, operands, |sink| {
            self.mmq_calls(p, &private, batch, operands, sink)
        })
    }
    pub(super) fn mmq_calls(
        &self,
        p: &Product<'_>,
        private: &[MappedRange<'_>],
        batch: &[Work],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| gpu::Error::Invalid)?;
        let rows = self.validate_work(batch)?;
        if rows > self.prompt().chunk() || p.max_rows > rows {
            return Err(gpu::Error::Invalid);
        }
        let pairs = rows.checked_mul(g.top_k).ok_or(gpu::Error::Bounds)?;
        let total = p.total_rows;
        if total == 0
            || total > pairs
            || p.max_rows > total
            || (p.phase == Phase::GateUp && total != pairs)
        {
            return Err(gpu::Error::Invalid);
        }
        let plan = self.select_mmq(p.layer, p.phase, p.experts, p.max_rows, p.units)?;
        let (_, w_rows, w_cols, _, elements, bytes) = self.mmq_geometry(p.layer, p.phase)?;
        self.product_calls(
            &p.buffers, p.experts, total, p.max_rows, w_rows, w_cols, elements, bytes, plan, 4096,
            private, operands, sink,
        )
    }
    /// Lower E-9's Q8_0 matrices through the registered MMQ kernels. The
    /// caller produces identity/bounds and quantizes its FP32 branch first.
    pub(super) fn dense_calls(
        &self,
        p: &Dense<'_>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let weights = self.prompt().weights();
        let block = (0..weights.blocks())
            .map(|i| weights.block(i))
            .find(|b| b.as_ref().is_ok_and(|b| b.kind == p.kind))
            .ok_or(gpu::Error::Unsupported)?
            .map_err(|_| gpu::Error::Invalid)?;
        if p.depth == 0 || p.depth % block.elements != 0 {
            return Err(gpu::Error::Invalid);
        }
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
        self.product_calls(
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
            private,
            operands,
            sink,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn product_calls(
        &self,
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
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let best = plan.entry;
        let weights = view(
            buffers.weights,
            product(&[u64::from(experts), plan.expert_bytes])?
                .checked_add(readable_tail)
                .ok_or(gpu::Error::Bounds)?,
        )?;
        let xq = view(buffers.quantized, q8_bytes(total, w_cols)?)?;
        let bounds = view(buffers.bounds, (u64::from(experts) + 1) * 4)?;
        let ids = view(buffers.identity, u64::from(total) * 4)?;
        let out = view(
            buffers.output,
            product(&[u64::from(total), u64::from(w_rows), 4])?,
        )?;
        let fixup = if plan.fixup {
            Some(view(
                buffers.fixup.ok_or(gpu::Error::Missing)?,
                plan.fixup_bytes,
            )?)
        } else {
            None
        };
        if [weights, xq, out]
            .into_iter()
            .chain(fixup)
            .any(|r| r.address() & 15 != 0)
        {
            return Err(gpu::Error::Invalid);
        }
        let reads = [weights, xq, bounds, ids];
        let writes = [Some(out), fixup];
        for r in writes.iter().filter_map(|&v| v) {
            aliases(&reads, &[r], private, operands)?;
        }
        if fixup.is_some_and(|r| overlap(r, out)) {
            return Err(gpu::Error::Invalid);
        }
        let stride =
            u32::try_from(plan.expert_bytes / u64::from(bytes)).map_err(|_| gpu::Error::Bounds)?;
        if plan.expert_bytes % u64::from(bytes) != 0 {
            return Err(gpu::Error::Invalid);
        }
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
            best.kernel,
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
                best.fixup,
                [plan.grid[0], best.i / 32, 1],
                [32, best.threads / 64, 1],
                0,
            ))?;
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn compile_expert_quantize<'a>(
        &'a self,
        p: &Quantize<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record(registry, storage, key, batch, operands, |sink| {
            self.quantize_calls(p, &private, batch, operands, sink)
        })
    }
    pub(super) fn quantize_calls(
        &self,
        p: &Quantize<'_>,
        private: &[MappedRange<'_>],
        batch: &[Work],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| gpu::Error::Invalid)?;
        let rows = self.validate_work(batch)?;
        let total = rows.checked_mul(g.top_k).ok_or(gpu::Error::Bounds)?;
        if rows > self.prompt().chunk() || p.active_rows == 0 || p.active_rows > total {
            return Err(gpu::Error::Invalid);
        }
        let (kind, _, cols, _, _, _) = self.mmq_geometry(p.layer, p.phase)?;
        let mut chosen = None;
        for i in 0..self.prompt().mmq_rows() {
            let m = self.prompt().mmq(i).map_err(|_| gpu::Error::Invalid)?;
            if m.kind == kind {
                chosen = Some(m);
                break;
            }
        }
        let chosen = chosen.ok_or(gpu::Error::Unsupported)?;
        let slots = match (p.phase, p.slots) {
            (Phase::GateUp, Some(s)) if p.active_rows == rows => {
                Some(view(s, u64::from(total) * 4)?)
            }
            (Phase::Down, None) => None,
            _ => return Err(gpu::Error::Invalid),
        };
        let input = view(
            p.input,
            product(&[u64::from(p.active_rows), u64::from(cols), 4])?,
        )?;
        let total = if p.phase == Phase::Down {
            p.active_rows
        } else {
            total
        };
        let output = view(p.output, q8_bytes(total, cols)?)?;
        if (input.address() | output.address()) & 15 != 0 {
            return Err(gpu::Error::Invalid);
        }
        let reads = [Some(input), slots];
        for r in reads.iter().filter_map(|&v| v) {
            aliases(&[r], &[output], private, operands)?;
        }
        let index = self
            .prompt()
            .quantize(chosen.layout)
            .map_err(|_| gpu::Error::Invalid)?[usize::from(slots.is_some())]
        .ok_or(gpu::Error::Unsupported)?;
        let width = (u64::from(cols) + 511) & !511;
        let mut a = Args::new();
        for n in [
            input.address(),
            slots.map_or(0, |s| s.address()),
            output.address(),
            u64::from(cols),
        ] {
            a.wide(n);
        }
        if slots.is_some() {
            for n in [0, u64::from(cols), 0] {
                a.wide(n);
            }
        } else {
            for n in [
                u64::from(cols),
                u64::from(p.active_rows) * u64::from(cols),
                u64::from(p.active_rows) * u64::from(cols),
            ] {
                a.wide(n);
            }
        }
        a.wide(width);
        for n in [total, 1, if slots.is_some() { g.top_k } else { 0 }] {
            a.word(n);
        }
        sink(
            a.call_with(
                index,
                [
                    p.active_rows,
                    (width.div_ceil(512))
                        .try_into()
                        .map_err(|_| gpu::Error::Bounds)?,
                    1,
                ],
                [128, 1, 1],
                0,
            ),
        )
    }
}
