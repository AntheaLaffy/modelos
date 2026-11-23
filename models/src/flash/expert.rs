// SPDX-License-Identifier: MIT
//! Original shared Expert and frozen-blob GPU group composition.
//! Transfers and CPU-Expert rendezvous stay on the Engine's existing devices.
use super::{
    linear::{Input, Projection, WeightId},
    mmq::{self, Phase, Product, Quantize},
    program::{Arguments as Args, Call, Program, Registry},
    Model,
};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{
        self,
        execution::Key,
        page_tables::Mapping,
        program::{overlap, CoherentFlag, Sequence, Storage},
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
    /// of every submitted reader, including cancellation/error/quarantine.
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
    pub(super) fn belongs_to(&self, model: &Model<'image>, layer: u32) -> bool {
        core::ptr::eq(self.model, model) && self.layer == layer
    }
}
/// One contiguous id-ordered Scan interval. Every source is copied, including
/// Experts with no routed rows. The ring remains held until compute drains.
pub struct ScanBatch<'plan, 'a, 'image> {
    pub layer: u32,
    pub first: u32,
    pub sources: &'plan [ExpertBlob<'a, 'image>],
    pub ring: MappedRange<'a>,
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
/// One already-fenced source and one owner-selected ring extent. The source
/// may reside in RAM; these are actual mappings, never initial-residency VAs.
pub struct StreamInput<'plan, 'a, 'image> {
    pub source: &'plan ExpertBlob<'a, 'image>,
    pub destination: MappedRange<'a>,
}
/// Original group gather/MMQ after ordered CE transfers in the SAME Program.
/// Only the selected phase's source bytes are copied; the other phase is not
/// declared initialized. Pending disk Moves must fence before source admission.
pub struct StreamGroup<'plan, 'a, 'image> {
    pub layer: u32,
    pub phase: Phase,
    pub inputs: &'plan [StreamInput<'plan, 'a, 'image>],
    pub gate_up: MappedRange<'a>,
    pub down: MappedRange<'a>,
    pub product: Product<'a>,
}
/// Membership in original Expert-id order. Cache hits keep their actual
/// place; misses have an owner-selected ring destination for this group.
pub enum GroupInput<'plan, 'a, 'image> {
    Resident(&'plan ExpertBlob<'a, 'image>),
    Streamed(StreamInput<'plan, 'a, 'image>),
}
impl<'plan, 'a, 'image> GroupInput<'plan, 'a, 'image> {
    fn source(&self) -> &'plan ExpertBlob<'a, 'image> {
        match self {
            Self::Resident(p) => p,
            Self::Streamed(p) => p.source,
        }
    }
    fn destination(&self) -> Option<MappedRange<'a>> {
        match self {
            Self::Resident(_) => None,
            Self::Streamed(p) => Some(p.destination),
        }
    }
}
pub struct MixedGroup<'plan, 'a, 'image> {
    pub layer: u32,
    pub phase: Phase,
    pub inputs: &'plan [GroupInput<'plan, 'a, 'image>],
    pub gate_up: MappedRange<'a>,
    pub down: MappedRange<'a>,
    pub product: Product<'a>,
}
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
/// same coherent ports `Exchange` uses, retained by the enclosing Step.
#[derive(Clone, Copy)]
pub struct CpuExchange<'a> {
    pub input: MappedRange<'a>,
    pub h: &'a CoherentFlag<'a>,
    pub x: &'a CoherentFlag<'a>,
}
/// Device half of a cooperating CPU/GPU Expert exchange. It records input
/// download/H, independent original shared Expert work, X wait, then combine.
/// This does not create a CPU task, execute CPU Expert math or report its result.
/// The existing owner must put that producer Op in the SAME Step before post.
pub struct Exchange<'a> {
    pub shared: &'a Shared<'a>,
    pub combine: &'a Combine<'a>,
    pub cpu_input: MappedRange<'a>,
    pub h: &'a CoherentFlag<'a>,
    pub x: &'a CoherentFlag<'a>,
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
fn size(a: u64, b: u64, c: u64) -> Result<u64> {
    a.checked_mul(b)
        .and_then(|n| n.checked_mul(c))
        .ok_or(gpu::Error::Bounds)
}
fn same(a: MappedRange<'_>, b: MappedRange<'_>) -> bool {
    core::ptr::eq(a.mapping(), b.mapping()) && a.address() == b.address()
}
impl<'image> Model<'image> {
    /// Stage a complete bounded Scan interval, with a tail fence independent
    /// of its later compute readers. Only this fence permits releasing RAM.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_scan_stage<'a>(
        &'a self,
        p: &ScanBatch<'_, 'a, 'image>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record_sequence(registry, storage, key, batch, operands, false, |sequence| {
            self.scan_stage_sequence(p, registry, &private, batch, operands, sequence)
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn scan_stage_sequence(
        &self,
        p: &ScanBatch<'_, '_, 'image>,
        registry: Registry<'_>,
        private: &[MappedRange<'_>],
        batch: &[Work],
        operands: &[&Mapping],
        sequence: &mut Sequence<'_>,
    ) -> Result<()> {
        self.validate_work(batch)?;
        let f = self
            .experts()
            .format(p.layer)
            .map_err(|_| gpu::Error::Invalid)?;
        if p.sources.is_empty()
            || p.sources.len() > 16
            || p.first
                .checked_add(p.sources.len() as u32)
                .is_none_or(|end| end > self.experts().experts())
            || p.sources.iter().enumerate().any(|(i, b)| {
                !core::ptr::eq(b.model, self)
                    || b.layer != p.layer
                    || b.expert != p.first + i as u32
            })
        {
            return Err(gpu::Error::Invalid);
        }
        let destination = view(p.ring, size(p.sources.len() as u64, f.bytes, 1)?)?;
        let sources: [_; 16] = core::array::from_fn(|i| p.sources[i.min(p.sources.len() - 1)].data);
        mmq::aliases(
            &sources[..p.sources.len()],
            &[destination],
            private,
            operands,
        )?;
        for (i, source) in p.sources.iter().enumerate() {
            let at = MappedRange::new(
                destination.mapping(),
                destination.address() - destination.mapping().virtual_address()
                    + i as u64 * f.bytes,
                f.bytes,
            )?;
            super::program::copy_range(
                view(source.data, f.bytes)?,
                at,
                registry,
                private,
                operands,
                sequence,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compile_expert_exchange<'a>(
        &'a self,
        p: &Exchange<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        let s = p.shared;
        let c = p.combine;
        if s.layer != c.layer
            || s.rows != c.rows
            || !same(s.output, c.shared)
            || !same(s.scalar, c.scalar)
        {
            return Err(gpu::Error::Invalid);
        }
        let private = [storage.descriptors, storage.push, storage.signal];
        let cpu = CpuExchange {
            input: p.cpu_input,
            h: p.h,
            x: p.x,
        };
        let control = self.exchange_control(s.rows, &cpu, registry, &private, operands)?;
        let protected = [
            private[0], private[1], private[2], control[0], control[1], control[2],
        ];
        self.record_sequence(registry, storage, key, batch, operands, false, |sequence| {
            self.exchange_download(s, &cpu, registry, &private, operands, sequence)?;
            self.shared_calls(s, &protected, batch, operands, &mut |call: Call<'_>| {
                self.record_call(registry, sequence, call)
            })?;
            sequence.wait_external(p.x)?;
            self.combine_calls(c, &protected, batch, operands, &mut |call: Call<'_>| {
                self.record_call(registry, sequence, call)
            })
        })
        .map(|program| program.with_exchange(p.h, p.x))
    }

    pub(super) fn exchange_control<'a>(
        &self,
        rows: u32,
        cpu: &CpuExchange<'a>,
        registry: Registry<'_>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
    ) -> Result<[MappedRange<'a>; 3]> {
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| gpu::Error::Invalid)?;
        let mirror = view(cpu.input, size(u64::from(rows), u64::from(g.n), 4)?)?;
        let control = [mirror, cpu.h.range(), cpu.x.range()];
        mmq::aliases(&[], &control, private, operands)?;
        for range in control {
            if registry
                .entries
                .iter()
                .map(|e| e.code())
                .chain(registry.functions.iter().map(|f| f.code()))
                .any(|code| overlap(range, MappedRange::new(code, 0, code.bytes()).unwrap()))
            {
                return Err(gpu::Error::Invalid);
            }
        }
        Ok(control)
    }

    pub(super) fn exchange_download(
        &self,
        shared: &Shared<'_>,
        cpu: &CpuExchange<'_>,
        registry: Registry<'_>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sequence: &mut Sequence<'_>,
    ) -> Result<()> {
        self.exchange_input_download(
            shared.rows,
            shared.input,
            cpu,
            registry,
            private,
            operands,
            sequence,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn exchange_input_download(
        &self,
        rows: u32,
        source: MappedRange<'_>,
        cpu: &CpuExchange<'_>,
        registry: Registry<'_>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sequence: &mut Sequence<'_>,
    ) -> Result<()> {
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| gpu::Error::Invalid)?;
        let bytes = size(u64::from(rows), u64::from(g.n), 4)?;
        let input = view(source, bytes)?;
        let control = self.exchange_control(rows, cpu, registry, private, operands)?;
        mmq::aliases(&[input], &control, private, operands)?;
        sequence.copy_publish(
            input.address(),
            control[0].address(),
            u32::try_from(bytes).map_err(|_| gpu::Error::Bounds)?,
            cpu.h,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compile_expert_combine<'a>(
        &'a self,
        p: &Combine<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record(registry, storage, key, batch, operands, |sink| {
            self.combine_calls(p, &private, batch, operands, sink)
        })
    }
    pub(super) fn combine_calls(
        &self,
        p: &Combine<'_>,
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
        let f = self
            .experts()
            .format(p.layer)
            .map_err(|_| gpu::Error::Invalid)?;
        if [g.n, g.hc, g.top_k] != [2560, 4, 10] || f.tail != 0 {
            return Err(gpu::Error::Unsupported);
        } // original combine binary contract
        if p.rows == 0 || p.rows > self.prompt().chunk() || self.validate_work(batch)? != p.rows {
            return Err(gpu::Error::Invalid);
        }
        let rows = u64::from(p.rows);
        let entries = rows * u64::from(g.top_k);
        let d = g.n.checked_mul(g.hc).ok_or(gpu::Error::Bounds)?;
        let routed = view(p.routed, size(entries, u64::from(g.n), 4)?)?;
        let slots = view(p.slots, entries * 4)?;
        let weights = view(p.weights, entries * 4)?;
        let shared = view(p.shared, size(rows, u64::from(g.n), 4)?)?;
        let scalar = view(p.scalar, rows * 4)?;
        let residual = view(p.residual, size(rows, u64::from(d), 4)?)?;
        let injection = view(p.injection, size(rows, 8, 4)?)?;
        let reads = [routed, slots, weights, shared, scalar, injection];
        if let Some(next) = &p.next {
            if next.layer != p.layer.checked_add(1).ok_or(gpu::Error::Bounds)?
                || next.layer >= g.layers
                || !matches!(next.half, super::hc::Half::Attention)
            {
                return Err(gpu::Error::Invalid);
            }
            let w = self
                .prompt()
                .weights()
                .tensor(next.layer, 0)
                .map_err(|_| gpu::Error::Invalid)?;
            if (w.ne0, w.ne1.max(1), w.kind) != (d, 1, 0) {
                return Err(gpu::Error::Invalid);
            }
            let norm = super::program::locate(operands, w.data, u64::from(d) * 4)?;
            let scales = view(next.scales, size(rows, u64::from(g.hc), 4)?)?;
            let normalized = view(next.normalized, size(rows, u64::from(d), 2)?)?;
            let writes = [residual, scales, normalized];
            mmq::aliases(&reads, &writes, private, operands)?;
            mmq::aliases(&[norm], &writes, private, operands)?;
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
            let out = view(
                p.intermediate.ok_or(gpu::Error::Missing)?,
                size(rows, u64::from(g.n), 4)?,
            )?;
            mmq::aliases(&reads, &[out, residual], private, operands)?;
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
                private,
                batch,
                operands,
                sink,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compile_shared_expert<'a>(
        &'a self,
        p: &Shared<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record(registry, storage, key, batch, operands, |sink| {
            self.shared_calls(p, &private, batch, operands, sink)
        })
    }
    pub(super) fn shared_calls(
        &self,
        p: &Shared<'_>,
        private: &[MappedRange<'_>],
        batch: &[Work],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let weights = self.prompt().weights();
        let g = weights.geometry().map_err(|_| gpu::Error::Invalid)?;
        if g.ff != 640 {
            return Err(gpu::Error::Unsupported);
        } // original swiglu_pair binary
        if p.rows == 0 || p.rows > self.prompt().chunk() || self.validate_work(batch)? != p.rows {
            return Err(gpu::Error::Invalid);
        }
        let row = u64::from(p.rows);
        let input = view(p.input, size(row, u64::from(g.n), 4)?)?;
        let f16 = view(p.input_f16, size(row, u64::from(g.n), 2)?)?;
        let gate = view(p.gate, size(row, u64::from(g.ff), 4)?)?;
        let up = view(p.up, size(row, u64::from(g.ff), 4)?)?;
        let hidden = view(p.hidden_f16, size(row, u64::from(g.ff), 2)?)?;
        let out = view(p.output, size(row, u64::from(g.n), 4)?)?;
        let scalar = view(p.scalar, row * 4)?;
        let w = weights
            .tensor(p.layer, 28)
            .map_err(|_| gpu::Error::Invalid)?;
        if (w.ne0, w.ne1.max(1), w.kind) != (g.n, 1, 30) || g.n & 1 != 0 {
            return Err(gpu::Error::Invalid);
        }
        let weight = super::program::locate(operands, w.data, u64::from(g.n) * 2)?;
        let mut native = [None; 3];
        for (i, (role, k, n)) in [(29, g.n, g.ff), (30, g.n, g.ff), (31, g.ff, g.n)]
            .into_iter()
            .enumerate()
        {
            let w = weights
                .tensor(p.layer, role)
                .map_err(|_| gpu::Error::Invalid)?;
            if (w.ne0, w.ne1.max(1)) != (k, n) {
                return Err(gpu::Error::Invalid);
            }
            let b = (0..weights.blocks())
                .map(|i| weights.block(i))
                .find(|b| b.as_ref().is_ok_and(|b| b.kind == w.kind))
                .ok_or(gpu::Error::Unsupported)?
                .map_err(|_| gpu::Error::Invalid)?;
            if k % b.elements != 0 {
                return Err(gpu::Error::Invalid);
            }
            native[i] = Some(super::program::locate(
                operands,
                w.native,
                size(u64::from(k / b.elements), u64::from(b.bytes), u64::from(n))?,
            )?);
        }
        let reads = [
            input,
            f16,
            weight,
            native[0].unwrap(),
            native[1].unwrap(),
            native[2].unwrap(),
        ];
        let writes = [gate, up, hidden, out, scalar, p.scratch];
        mmq::aliases(&reads, &writes, private, operands)?;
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
        self.projection_calls(&proj(29, g.n, g.ff, f16, gate), operands, private, sink)?;
        self.projection_calls(&proj(30, g.n, g.ff, f16, up), operands, private, sink)?;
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
        self.projection_calls(&proj(31, g.ff, g.n, hidden, out), operands, private, sink)?;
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
    #[allow(clippy::too_many_arguments)]
    pub fn compile_expert_group<'a>(
        &'a self,
        p: &Group<'_, 'a, 'image>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record(registry, storage, key, batch, operands, |sink| {
            self.group_calls(p, &private, batch, operands, sink)
        })
    }
    pub(super) fn group_calls(
        &self,
        p: &Group<'_, '_, 'image>,
        private: &[MappedRange<'_>],
        batch: &[Work],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = &p.gather;
        let m = &p.product;
        let weights = match g.phase {
            Phase::GateUp => g.gate_up,
            Phase::Down => g.down,
        };
        if g.layer != m.layer
            || g.phase != m.phase
            || g.blobs.len() != m.experts as usize
            || !same(weights, m.buffers.weights)
        {
            return Err(gpu::Error::Invalid);
        }
        self.gather_calls(g, private, operands, sink)?;
        self.mmq_calls(m, private, batch, operands, sink)
    }
    /// The owner supplies frozen group membership and real source/ring leases.
    /// No CPU prefix sum, policy decision, host post or per-layer wait occurs.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_streamed_expert_group<'a>(
        &'a self,
        p: &StreamGroup<'_, 'a, 'image>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record_sequence(registry, storage, key, batch, operands, false, |sequence| {
            self.streamed_group_sequence(p, registry, &private, batch, operands, sequence)
        })
    }
    pub(super) fn streamed_group_sequence(
        &self,
        p: &StreamGroup<'_, '_, 'image>,
        registry: Registry<'_>,
        private: &[MappedRange<'_>],
        batch: &[Work],
        operands: &[&Mapping],
        sequence: &mut Sequence<'_>,
    ) -> Result<()> {
        let count = p.inputs.len();
        if count == 0 || count > 16 {
            return Err(gpu::Error::Invalid);
        }
        let inputs: [GroupInput<'_, '_, 'image>; 16] = core::array::from_fn(|i| {
            let input = &p.inputs[i.min(count - 1)];
            GroupInput::Streamed(StreamInput {
                source: input.source,
                destination: input.destination,
            })
        });
        self.mixed_group_sequence(
            &MixedGroup {
                layer: p.layer,
                phase: p.phase,
                inputs: &inputs[..count],
                gate_up: p.gate_up,
                down: p.down,
                product: p.product,
            },
            registry,
            private,
            batch,
            operands,
            sequence,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn compile_mixed_expert_group<'a>(
        &'a self,
        p: &MixedGroup<'_, 'a, 'image>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record_sequence(registry, storage, key, batch, operands, false, |sequence| {
            self.mixed_group_sequence(p, registry, &private, batch, operands, sequence)
        })
    }
    pub(super) fn mixed_group_sequence(
        &self,
        p: &MixedGroup<'_, '_, 'image>,
        registry: Registry<'_>,
        private: &[MappedRange<'_>],
        batch: &[Work],
        operands: &[&Mapping],
        sequence: &mut Sequence<'_>,
    ) -> Result<()> {
        let count = p.inputs.len();
        let weights = match p.phase {
            Phase::GateUp => p.gate_up,
            Phase::Down => p.down,
        };
        if count == 0
            || count > 16
            || p.product.experts as usize != count
            || p.product.layer != p.layer
            || p.product.phase != p.phase
            || !same(weights, p.product.buffers.weights)
        {
            return Err(gpu::Error::Invalid);
        }
        let f = self
            .experts()
            .format(p.layer)
            .map_err(|_| gpu::Error::Invalid)?;
        let (_, _, _, gu, _, _) = self.mmq_geometry(p.layer, Phase::GateUp)?;
        let (_, _, _, down, _, _) = self.mmq_geometry(p.layer, Phase::Down)?;
        if gu & 1 != 0
            || gu / 2 > f.bytes
            || f.up > f.bytes - gu / 2
            || down > f.bytes
            || f.down > f.bytes - down
        {
            return Err(gpu::Error::Invalid);
        }
        let mut sources = [None; 16];
        let mut rings = [None; 16];
        let b = &p.product.buffers;
        let buffers = [
            Some(p.gate_up),
            Some(p.down),
            Some(b.quantized),
            Some(b.bounds),
            Some(b.identity),
            Some(b.output),
            b.fixup,
        ];
        for (i, input) in p.inputs.iter().enumerate() {
            let source = input.source();
            if !core::ptr::eq(source.model, self)
                || source.layer != p.layer
                || input.destination().is_some_and(|to| to.address() & 15 != 0)
                || p.inputs[..i]
                    .iter()
                    .any(|old| old.source().expert == source.expert)
            {
                return Err(gpu::Error::Invalid);
            }
            let from = view(source.data, f.bytes)?;
            let to = input
                .destination()
                .map(|to| view(to, f.bytes))
                .transpose()?;
            if let Some(to) = to {
                mmq::aliases(&[from], &[to], private, operands)?;
            } else {
                mmq::aliases(&[from], &[], private, operands)?;
            }
            // Copy destinations cannot overwrite another live blob, any MMQ
            // operand or original executable module, including physical aliases.
            for range in core::iter::once(from).chain(to) {
                if buffers.iter().flatten().any(|&b| overlap(range, b))
                    || registry
                        .entries
                        .iter()
                        .map(|e| e.code())
                        .chain(registry.functions.iter().map(|f| f.code()))
                        .any(|code| {
                            overlap(range, MappedRange::new(code, 0, code.bytes()).unwrap())
                        })
                {
                    return Err(gpu::Error::Invalid);
                }
            }
            sources[i] = Some(from);
            rings[i] = to;
        }
        for i in 0..count {
            let Some(to) = rings[i] else {
                continue;
            };
            if sources.iter().flatten().any(|&from| overlap(to, from))
                || rings[..i].iter().flatten().any(|&old| overlap(to, old))
            {
                return Err(gpu::Error::Invalid);
            }
        }
        for i in 0..count {
            let Some(to) = rings[i] else {
                continue;
            };
            let from = sources[i].unwrap().address();
            let to = to.address();
            let mut copy = |offset: u64, bytes: u64| {
                sequence.copy(
                    from + offset,
                    to + offset,
                    u32::try_from(bytes).map_err(|_| gpu::Error::Bounds)?,
                )
            };
            match p.phase {
                Phase::GateUp => {
                    copy(0, gu / 2)?;
                    copy(f.up, gu / 2)?;
                }
                Phase::Down => copy(f.down, down)?,
            }
        }
        // These private bindings are valid for this selected-phase gather
        // only AFTER the recorded CE acquires. They cannot escape as a
        // public already-fenced ExpertBlob or be used by the other phase.
        let planned: [ExpertBlob<'_, 'image>; 16] = core::array::from_fn(|i| ExpertBlob {
            model: self,
            layer: p.layer,
            expert: p.inputs[i.min(count - 1)].source().expert,
            data: rings[i.min(count - 1)].unwrap_or(sources[i.min(count - 1)].unwrap()),
        });
        let gather = Gather {
            layer: p.layer,
            phase: p.phase,
            blobs: &planned[..count],
            gate_up: p.gate_up,
            down: p.down,
        };
        let mut sink = |call: Call<'_>| self.record_call(registry, sequence, call);
        self.gather_calls(&gather, private, operands, &mut sink)?;
        self.mmq_calls(&p.product, private, batch, operands, &mut sink)?;
        Ok(())
    }
    pub(super) fn gather_calls(
        &self,
        p: &Gather<'_, '_, 'image>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let n = u32::try_from(p.blobs.len()).map_err(|_| gpu::Error::Bounds)?;
        if n == 0 || n > 16 {
            return Err(gpu::Error::Invalid);
        }
        let f = self
            .experts()
            .format(p.layer)
            .map_err(|_| gpu::Error::Invalid)?;
        let (_, _, _, gu, _, _) = self.mmq_geometry(p.layer, Phase::GateUp)?;
        let (_, _, _, down, _, _) = self.mmq_geometry(p.layer, Phase::Down)?;
        if gu % 32 != 0
            || down % 16 != 0
            || f.up % 16 != 0
            || f.down % 16 != 0
            || gu > u64::from(u32::MAX)
            || down > u64::from(u32::MAX)
            || gu / 2 > f.bytes
            || f.up > f.bytes - gu / 2
            || down > f.bytes
            || f.down > f.bytes - down
        {
            return Err(gpu::Error::Invalid);
        }
        let gout = view(
            p.gate_up,
            size(u64::from(n), gu, 1)?
                .checked_add(4096)
                .ok_or(gpu::Error::Bounds)?,
        )?;
        let dout = view(
            p.down,
            size(u64::from(n), down, 1)?
                .checked_add(4096)
                .ok_or(gpu::Error::Bounds)?,
        )?;
        mmq::aliases(&[], &[gout, dout], private, operands)?;
        let mut a = Args::new();
        for i in 0..16 {
            let address = if let Some(blob) = p.blobs.get(i) {
                if !core::ptr::eq(blob.model, self)
                    || blob.layer != p.layer
                    || p.blobs[..i].iter().any(|b| b.expert == blob.expert)
                {
                    return Err(gpu::Error::Invalid);
                }
                let data = view(blob.data, f.bytes)?;
                mmq::aliases(&[data], &[gout, dout], private, operands)?;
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
    #[allow(clippy::too_many_arguments)]
    pub fn compile_expert_hidden<'a>(
        &'a self,
        p: &Hidden<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record(registry, storage, key, batch, operands, |sink| {
            self.hidden_calls(p, &private, batch, operands, sink)
        })
    }
    pub(super) fn hidden_calls(
        &self,
        p: &Hidden<'_>,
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
        if p.active_rows == 0 || p.active_rows > total {
            return Err(gpu::Error::Invalid);
        }
        self.mmq_geometry(p.layer, Phase::Down)?;
        let input = view(
            p.gate_up,
            size(u64::from(p.active_rows), u64::from(g.ff), 8)?,
        )?;
        let hidden = view(
            p.hidden,
            size(u64::from(p.active_rows), u64::from(g.ff), 4)?,
        )?;
        mmq::aliases(&[input], &[hidden], private, operands)?;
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
            private,
            batch,
            operands,
            sink,
        )
    }
}
