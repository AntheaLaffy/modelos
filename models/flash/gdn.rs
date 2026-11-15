// SPDX-License-Identifier: MIT
//! Original Flash GDN projections, convolution and recurrence in one Program.
//! Selected state is bound through actual retained bank owners, not a VA guess.
use super::{
    linear::{Input, Projection, WeightId},
    program::{self, Arguments as Args, Program, Registry},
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
    image::{BankBinding, Part},
    memory::state,
    Work,
};
type Result<T> = gpu::Result<T>;
pub struct Buffers<'a> {
    pub mixed_bf16: MappedRange<'a>,
    pub mixed_low: Option<MappedRange<'a>>,
    pub mixed_f16: MappedRange<'a>,
    pub qkv: MappedRange<'a>,
    pub z: MappedRange<'a>,
    pub ab: MappedRange<'a>,
    pub gate: MappedRange<'a>,
    pub beta: MappedRange<'a>,
    pub convolved: MappedRange<'a>,
    pub value: MappedRange<'a>,
    pub value_f16: MappedRange<'a>,
    pub output: MappedRange<'a>,
    pub scratch: MappedRange<'a>,
    pub chunks: Option<MappedRange<'a>>,
}
pub struct Gdn<'a> {
    pub layer: u32,
    pub rows: u32,
    pub bank: &'a BankBinding<'a>,
    pub buffers: Buffers<'a>,
}
/// The original attention half around one GDN state update, with exact
/// producer/consumer views. This is not an arbitrary request graph.
pub struct GdnHalf<'a> {
    pub read: super::hc::Read<'a>,
    pub gdn: Gdn<'a>,
    pub write: super::hc::Write<'a>,
}
fn same(a: MappedRange<'_>, b: MappedRange<'_>) -> bool {
    core::ptr::eq(a.mapping(), b.mapping()) && a.address() == b.address()
}
fn view<'a>(r: MappedRange<'a>, bytes: u64) -> Result<MappedRange<'a>> {
    if bytes > r.bytes() {
        return Err(gpu::Error::Bounds);
    }
    MappedRange::new(
        r.mapping(),
        r.address() - r.mapping().virtual_address(),
        bytes,
    )
}
fn checked_product(parts: &[u64]) -> Result<u64> {
    parts
        .iter()
        .try_fold(1u64, |n, &p| n.checked_mul(p).ok_or(gpu::Error::Bounds))
}
impl<'image> Model<'image> {
    /// Norm/read -> complete GDN -> write/next norm, one recorder, tail
    /// release, native ticket and bank borrow. No temporary stage Program.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_gdn_half<'a>(
        &'a self,
        p: &GdnHalf<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        use super::hc::Half;
        let (read, gdn, write) = (&p.read, &p.gdn, &p.write);
        if !matches!(read.half, Half::Attention)
            || !matches!(write.half, Half::Attention)
            || read.layer != gdn.layer
            || write.layer != gdn.layer
            || read.rows != gdn.rows
            || write.rows != gdn.rows
            || !same(read.buffers.residual, write.residual)
            || !same(read.buffers.injection, write.injection)
            || !same(read.buffers.mixed_bf16, gdn.buffers.mixed_bf16)
            || !same(read.buffers.mixed_f16, gdn.buffers.mixed_f16)
            || gdn
                .buffers
                .mixed_low
                .is_some_and(|low| !same(read.buffers.mixed_low, low))
            || !same(gdn.buffers.output, write.value)
        {
            return Err(gpu::Error::Invalid);
        }
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record(registry, storage, key, batch, operands, |sink| {
            self.hc_read_calls(read, &private, batch, operands, sink)?;
            self.gdn_calls(gdn, &private, batch, operands, sink)?;
            self.hc_write_calls(write, &private, batch, operands, sink)
        })
        .map(|program| program.with_bank(gdn.bank))
    }
    /// One Request's selected bank. A multi-Request Step appends independent
    /// bank-bound Ops without host waits. Work position/Commit remain Engine's.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_gdn<'a>(
        &'a self,
        p: &Gdn<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record(registry, storage, key, batch, operands, |sink| {
            self.gdn_calls(p, &private, batch, operands, sink)
        })
        .map(|program| program.with_bank(p.bank))
    }
    pub(super) fn gdn_calls(
        &self,
        p: &Gdn<'_>,
        private: &[MappedRange<'_>],
        batch: &[Work],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let weights = self.prompt().weights();
        let g = weights.geometry().map_err(|_| gpu::Error::Invalid)?;
        if p.layer >= g.layers
            || p.layer % g.attention_interval == g.attention_interval - 1
            || batch.len() != 1
            || p.rows == 0
            || p.rows > self.prompt().chunk()
            || self.validate_work(batch)? != p.rows
            || g.hv % g.hk != 0
            || g.s % 32 != 0
            || g.s > 1024
            || g.zv != g.hv.checked_mul(g.s).ok_or(gpu::Error::Bounds)?
            || g.conv < 2
        {
            return Err(gpu::Error::Invalid);
        }
        let channels =
            g.hk.checked_mul(g.s)
                .and_then(|n| n.checked_mul(2))
                .and_then(|n| n.checked_add(g.zv))
                .ok_or(gpu::Error::Bounds)?;
        if channels % 128 != 0 {
            return Err(gpu::Error::Unsupported);
        }
        let heads = g.hv / g.hk;
        // Original compiled launch tiling, not a new policy or model geometry.
        if heads.checked_mul(128).is_none_or(|n| n > 1024) {
            return Err(gpu::Error::Unsupported);
        }
        let index = p.layer - p.layer / g.attention_interval;
        let raw = self
            .image()
            .part(Part::State)
            .map_err(|_| gpu::Error::Invalid)?
            .ok_or(gpu::Error::Missing)?;
        let (canonical, state_bytes) =
            state::gdn_layer(raw, index).map_err(|_| gpu::Error::Invalid)?;
        let bound = p
            .bank
            .range(canonical, state_bytes)
            .map_err(|_| gpu::Error::Invalid)?;
        // The exact selected slot of this Image must name the bound range.
        let schema = self
            .slot_schema(p.bank.selected())
            .map_err(|_| gpu::Error::Invalid)?;
        let mut same = false;
        for i in 0..schema.ranges() {
            let r = schema.range(i).map_err(|_| gpu::Error::Invalid)?;
            if canonical >= r.canonical
                && canonical - r.canonical < r.bytes
                && state_bytes <= r.bytes - (canonical - r.canonical)
            {
                same = bound.address() == r.selected + (canonical - r.canonical);
                break;
            }
        }
        if !same {
            return Err(gpu::Error::Invalid);
        }
        let state = view(
            MappedRange::new(bound.mapping(), bound.offset(), bound.bytes())?,
            state_bytes,
        )?;
        let conv_offset = weights
            .state()
            .map_err(|_| gpu::Error::Invalid)?
            .gdn_conv_offset;
        let recurrence = checked_product(&[u64::from(g.hv), u64::from(g.s), u64::from(g.s), 4])?;
        let history = checked_product(&[u64::from(channels), u64::from(g.conv - 1), 4])?;
        if conv_offset < recurrence
            || conv_offset
                .checked_add(history)
                .is_none_or(|n| n > state_bytes)
        {
            return Err(gpu::Error::Bounds);
        }
        let conv = state
            .address()
            .checked_add(conv_offset)
            .ok_or(gpu::Error::Bounds)?;
        let row = u64::from(p.rows);
        let b = &p.buffers;
        let extent = |cols: u32, bytes: u64| checked_product(&[row, u64::from(cols), bytes]);
        let mixed_bf = view(b.mixed_bf16, extent(g.n, 2)?)?;
        let mixed_f16 = view(b.mixed_f16, extent(g.n, 2)?)?;
        let low = if let Some(r) = b.mixed_low {
            Some(view(r, extent(g.n, 2)?)?)
        } else {
            None
        };
        let qkv = view(b.qkv, extent(channels, 4)?)?;
        let z = view(b.z, extent(g.zv, 4)?)?;
        let ab = view(
            b.ab,
            extent(g.hv.checked_mul(2).ok_or(gpu::Error::Bounds)?, 4)?,
        )?;
        let gate = view(b.gate, extent(g.hv, 4)?)?;
        let beta = view(b.beta, extent(g.hv, 4)?)?;
        let hbuf = view(b.convolved, extent(channels, 4)?)?;
        let y = view(b.value, extent(g.zv, 4)?)?;
        let yh = view(b.value_f16, extent(g.zv, 2)?)?;
        let out = view(b.output, extent(g.n, 4)?)?;
        let nb = p.rows.min(2048).div_ceil(32);
        let plane = checked_product(&[u64::from(nb), u64::from(g.hv), 32, 32, 4])?;
        let chunk_bytes = checked_product(&[u64::from(nb), u64::from(g.hv), 2 * 32 * 32 + 32, 4])?;
        let chunks = if p.rows >= 128 {
            Some(view(b.chunks.ok_or(gpu::Error::Missing)?, chunk_bytes)?)
        } else {
            None
        };
        let tensor = |role| {
            weights
                .tensor(p.layer, role)
                .map_err(|_| gpu::Error::Invalid)
        };
        let mut vector = [None; 4];
        for (i, (role, n, k)) in [
            (13, channels, g.conv),
            (14, g.s, 1),
            (15, g.hv, 1),
            (16, g.hv, 1),
        ]
        .into_iter()
        .enumerate()
        {
            let w = tensor(role)?;
            let shape = if role == 13 { (k, n) } else { (n, k) };
            if (w.ne0, w.ne1.max(1)) != shape || w.kind != 0 {
                return Err(gpu::Error::Invalid);
            }
            vector[i] = Some(program::locate(
                operands,
                w.data,
                checked_product(&[u64::from(n), u64::from(k), 4])?,
            )?);
        }
        let mut weights_views = [None; 5];
        for (i, (role, k, n)) in [
            (8, g.n, channels),
            (9, g.n, g.zv),
            (11, g.n, g.hv),
            (12, g.n, g.hv),
            (10, g.zv, g.n),
        ]
        .into_iter()
        .enumerate()
        {
            let w = tensor(role)?;
            if (w.ne0, w.ne1.max(1)) != (k, n) {
                return Err(gpu::Error::Invalid);
            }
            let (address, bytes) = if w.kind == 30 {
                (w.data, checked_product(&[u64::from(k), u64::from(n), 2])?)
            } else {
                let block = (0..weights.blocks())
                    .map(|i| weights.block(i))
                    .find(|v| v.as_ref().is_ok_and(|v| v.kind == w.kind))
                    .ok_or(gpu::Error::Unsupported)?
                    .map_err(|_| gpu::Error::Invalid)?;
                if k % block.elements != 0 {
                    return Err(gpu::Error::Invalid);
                }
                (
                    w.native,
                    checked_product(&[
                        u64::from(k / block.elements),
                        u64::from(block.bytes),
                        u64::from(n),
                    ])?,
                )
            };
            weights_views[i] = Some(program::locate(operands, address, bytes)?);
        }
        if tensor(11)?.kind != 30 || tensor(12)?.kind != 30 {
            return Err(gpu::Error::Unsupported);
        }
        let reads = [
            Some(mixed_bf),
            low,
            Some(mixed_f16),
            vector[0],
            vector[1],
            vector[2],
            vector[3],
            weights_views[0],
            weights_views[1],
            weights_views[2],
            weights_views[3],
            weights_views[4],
        ];
        let writes = [
            Some(state),
            Some(qkv),
            Some(z),
            Some(ab),
            Some(gate),
            Some(beta),
            Some(hbuf),
            Some(y),
            Some(yh),
            Some(out),
            Some(b.scratch),
            chunks,
        ];
        for r in reads.iter().chain(writes.iter()).filter_map(|&v| v) {
            if !operands.iter().any(|&m| core::ptr::eq(m, r.mapping()))
                || private.iter().any(|&p| overlap(p, r))
            {
                return Err(gpu::Error::Invalid);
            }
        }
        for (i, r) in writes
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| v.map(|v| (i, v)))
        {
            if reads
                .iter()
                .filter_map(|&v| v)
                .chain(writes[..i].iter().filter_map(|&v| v))
                .any(|v| overlap(v, r))
            {
                return Err(gpu::Error::Invalid);
            }
        }
        let projection = |role, k, n, input, output| Projection {
            weight: WeightId::Layer {
                layer: p.layer,
                role,
            },
            rows: p.rows,
            input_stride: k,
            output_stride: n,
            input,
            output,
        };
        let native = |input| Input::QuantizedF16 {
            input,
            scratch: b.scratch,
        };
        let bf = || Input::Bf16 {
            high: mixed_bf,
            low,
        };
        let beta_out = MappedRange::new(
            ab.mapping(),
            ab.address() - ab.mapping().virtual_address() + u64::from(g.hv) * 4,
            ab.bytes() - u64::from(g.hv) * 4,
        )?;
        {
            for p in [
                projection(8, g.n, channels, native(mixed_f16), qkv),
                projection(9, g.n, g.zv, native(mixed_f16), z),
                projection(11, g.n, 2 * g.hv, bf(), ab),
                projection(12, g.n, 2 * g.hv, bf(), beta_out),
            ] {
                self.projection_calls(&p, operands, &private, sink)?;
            }
            let mut a = Args::new();
            for n in [
                ab.address(),
                vector[2].unwrap().address(),
                vector[3].unwrap().address(),
                gate.address(),
                beta.address(),
                row,
            ] {
                a.wide(n);
            }
            sink(
                a.call_with(
                    6,
                    [
                        (row * u64::from(g.hv))
                            .div_ceil(256)
                            .try_into()
                            .map_err(|_| gpu::Error::Bounds)?,
                        1,
                        1,
                    ],
                    [256, 1, 1],
                    0,
                ),
            )?;
            let mut a = Args::new();
            for n in [
                conv,
                qkv.address(),
                vector[0].unwrap().address(),
                hbuf.address(),
                row,
            ] {
                a.wide(n);
            }
            if p.rows <= 64 {
                sink(a.call_with(7, [channels / 128, 1, 1], [128, 1, 1], 0))?;
            } else {
                sink(a.call_with(8, [channels / 128, p.rows.div_ceil(64), 1], [128, 1, 1], 0))?;
                let mut a = Args::new();
                for n in [conv, qkv.address(), row] {
                    a.wide(n);
                }
                sink(a.call_with(9, [channels / 128, 1, 1], [128, 1, 1], 0))?;
            }
            let mut a = Args::new();
            a.wide(hbuf.address());
            a.word(g.eps.to_bits());
            sink(a.call_with(10, [2 * g.hk, p.rows, 1], [g.s, 1, 1], 0))?;
            if let Some(chunk) = chunks {
                let prep = 4 * (2 * 32 * (g.s + 1) + 2 * 32 * (32 + 1));
                let scan = 4 * (3 * 32 * (g.s + 4) + heads * (g.s * 16 + 3 * 32 * 16));
                for t0 in (0..p.rows).step_by(2048) {
                    let count = (p.rows - t0).min(2048).div_ceil(32);
                    let addresses = [
                        chunk.address(),
                        chunk.address() + plane,
                        chunk.address() + 2 * plane,
                    ];
                    let mut a = Args::new();
                    for n in [
                        hbuf.address(),
                        gate.address(),
                        beta.address(),
                        addresses[0],
                        addresses[1],
                        addresses[2],
                        u64::from(t0),
                        row,
                    ] {
                        a.wide(n);
                    }
                    sink(a.call_with(12, [count, g.hk, 1], [256, 1, 1], prep))?;
                    let mut a = Args::new();
                    for n in [
                        state.address(),
                        hbuf.address(),
                        beta.address(),
                        addresses[0],
                        addresses[1],
                        addresses[2],
                        y.address(),
                        u64::from(t0),
                    ] {
                        a.wide(n);
                    }
                    a.word(count);
                    a.wide(row);
                    sink(a.call_with(13, [g.hk, g.s / 16, 1], [128 * heads, 1, 1], scan))?;
                }
            } else {
                let mut a = Args::new();
                for n in [
                    state.address(),
                    hbuf.address(),
                    gate.address(),
                    beta.address(),
                    y.address(),
                    row,
                ] {
                    a.wide(n);
                }
                sink(a.call_with(11, [g.hk * (g.s / 32), 1, 1], [32, 4, heads], 0))?;
            }
            let mut a = Args::new();
            a.wide(z.address());
            a.wide(vector[1].unwrap().address());
            a.word(g.eps.to_bits());
            a.wide(y.address());
            a.wide(yh.address());
            a.wide(u64::from(g.zv));
            sink(a.call_with(16, [p.rows, g.hv, 1], [g.s, 1, 1], 0))?;
            self.projection_calls(
                &projection(10, g.zv, g.n, native(yh), out),
                operands,
                private,
                sink,
            )
        }
    }
}
