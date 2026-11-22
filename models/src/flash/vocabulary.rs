// SPDX-License-Identifier: MIT
//! Flash's operations as a kernel vocabulary for the OS's one composer
//! (`modelos_core::model::graph`, design.md §5 "Per-model code").
//!
//! Each operation a graph names is one of Flash's stage builders: the graph
//! hands it resolved operands in the order its stage lists them, and the
//! builder emits its original launches into the round being recorded. The
//! order of operations, the buffers between them and the layers they run on
//! are the graph's; nothing here walks layers (`docs/todo.md` item 4).
use super::{
    expert::{Combine, CpuExchange, Group, Hidden, Shared, StreamGroup},
    gdn::{Buffers as GdnBuffers, Gdn},
    hc::{Buffers as HcBuffers, Half, Next, Output, Read, Write},
    linear::{Input, Projection, WeightId},
    mmq::Quantize,
    prelude::{Embedding, Ple, PleBuffers},
    program::{self, Arguments as Args, Call, Program, Registry},
    qsa::{Buffers as QsaBuffers, PositionRows, Qsa},
    Model,
};
use core::cell::{Cell, RefCell};
use modelos_core::image::BankBinding;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::model::graph::{compose, Graph, Operand, Places, Resolved};
use modelos_core::{
    gpu::{
        self,
        execution::Key,
        page_tables::Mapping,
        program::{Sequence, Storage},
    },
    Work,
};

/// The operations this vocabulary registers.
pub const OPERATIONS: [&str; 11] = [
    "embedding",
    "ple",
    "hc_read",
    "gdn",
    "qsa",
    "hc_write",
    "hc_output",
    "router",
    "shared",
    "expert_groups",
    "combine",
];
/// The router's weight role (`ffn_gate_inp`, `models/flash/weights.py`) and
/// its top-k kernel (`route_kernel<16>`, Strata's prompt pass for 512 Experts).
const ROUTER_ROLE: u32 = 27;
const ROUTE_KERNEL: u32 = 19;

/// The Live role holding the walk's group tables for a layer.
pub const GROUP_PLAN: u32 = 0;
/// The CPU PLE hash/lookups, already prepared for the Step's token rows.
pub const PLE_INPUT: u32 = 1;

/// Existing builders in the order the walk planned. The vocabulary does no
/// routing or placement: membership, tables, buffers and transfers are the
/// owner's, retained until the Program drains.
pub enum ExpertOp<'a, 'image> {
    Quantize(Quantize<'a>),
    Resident(Group<'a, 'image>),
    Streamed(StreamGroup<'a, 'image>),
    Hidden(Hidden<'a>),
}

pub struct GroupPlan<'a, 'image> {
    pub layer: u32,
    /// The retained Live table this plan names, not a host pointer in the graph.
    pub table: MappedRange<'a>,
    pub ops: &'a [ExpertOp<'a, 'image>],
    /// Input download/H before SHARED; X wait before combine.
    pub exchange: Option<CpuExchange<'a>>,
}

struct PlanPlaces<'p, 'a, 'image> {
    places: &'p dyn Places,
    plans: &'p [GroupPlan<'a, 'image>],
}
impl Places for PlanPlaces<'_, '_, '_> {
    fn weight(&self, layer: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
        self.places.weight(layer, role)
    }
    fn state(&self, group: u32) -> modelos_core::Result<(u64, u64)> {
        self.places.state(group)
    }
    fn live(&self, layer: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
        if role != GROUP_PLAN {
            return self.places.live(layer, role);
        }
        let mut plans = self.plans.iter().filter(|p| p.layer == layer);
        let p = plans.next().ok_or(modelos_core::Error::Invalid)?;
        if plans.next().is_some() {
            return Err(modelos_core::Error::Invalid);
        }
        Ok((p.table.address(), p.table.bytes()))
    }
}

struct Vocabulary<'s, 'record, 'plan, 'a, 'image> {
    model: &'a Model<'image>,
    bank: &'a BankBinding<'a>,
    batch: &'a [Work],
    operands: &'a [&'a Mapping],
    private: [MappedRange<'a>; 3],
    sequence: RefCell<&'s mut Sequence<'record>>,
    registry: Registry<'a>,
    plans: &'plan [GroupPlan<'a, 'image>],
    tokens: &'plan [u32],
    /// The round's QSA position records, published by the caller.
    positions: Option<PositionRows<'a>>,
    failure: Cell<Option<gpu::Error>>,
}

fn half(value: u64) -> gpu::Result<Half> {
    match value {
        0 => Ok(Half::Attention),
        1 => Ok(Half::Ffn),
        _ => Err(gpu::Error::Invalid),
    }
}

impl<'a> Vocabulary<'_, '_, '_, 'a, '_> {
    /// Operand `i` as the retained mapping range it names.
    fn range(&self, o: &[Resolved], i: usize) -> gpu::Result<MappedRange<'a>> {
        let r = o.get(i).ok_or(gpu::Error::Invalid)?;
        program::locate(self.operands, r.value, r.bytes)
    }
    fn emit_inner(&self, op: &str, layer: u32, rows: u32, o: &[Resolved]) -> gpu::Result<()> {
        let range = |i: usize| self.range(o, i);
        let value =
            |i: usize| -> gpu::Result<u64> { Ok(o.get(i).ok_or(gpu::Error::Invalid)?.value) };
        let exchange = self
            .plans
            .iter()
            .find(|p| p.layer == layer)
            .and_then(|p| p.exchange);
        let mut protected = [self.private[0]; 6];
        protected[..3].copy_from_slice(&self.private);
        let private = if let Some(cpu) = &exchange {
            protected[3..].copy_from_slice(&self.model.exchange_control(
                rows,
                cpu,
                self.registry,
                &self.private,
                self.operands,
            )?);
            &protected[..]
        } else {
            &self.private[..]
        };
        let mut sequence = self.sequence.borrow_mut();
        let mut sink = |call: Call<'_>| self.model.record_call(self.registry, &mut sequence, call);
        match op {
            "embedding" => {
                let p = Embedding {
                    tokens: self.tokens,
                    embeddings: range(0)?,
                    residual: range(1)?,
                };
                self.model
                    .embedding_calls(&p, private, self.batch, self.operands, &mut sink)
            }
            "ple" => {
                let p = Ple {
                    rows,
                    bank: self.bank,
                    input: range(0)?,
                    residual: range(1)?,
                    buffers: PleBuffers {
                        bf16: range(2)?,
                        low: Some(range(3)?),
                        key: range(4)?,
                        query: range(5)?,
                        value: range(6)?,
                        gate: range(7)?,
                        gated: range(8)?,
                    },
                };
                self.model
                    .ple_calls(&p, private, self.batch, self.operands, &mut sink)
            }
            "hc_output" => {
                let p = Output {
                    rows,
                    buffers: HcBuffers {
                        residual: range(0)?,
                        scales: range(1)?,
                        normalized: range(2)?,
                        low_rank: range(3)?,
                        low_rank_bf16: range(4)?,
                        gated: Some(range(5)?),
                        mixed: range(6)?,
                        mixed_bf16: range(7)?,
                        mixed_f16: range(8)?,
                        mixed_low: range(9)?,
                        injection: range(10)?,
                    },
                };
                self.model
                    .hc_output_calls(&p, private, self.batch, self.operands, &mut sink)
            }
            "hc_read" => {
                let p = Read {
                    layer,
                    half: half(value(0)?)?,
                    rows,
                    normalized: value(1)? != 0,
                    buffers: HcBuffers {
                        residual: range(2)?,
                        scales: range(3)?,
                        normalized: range(4)?,
                        low_rank: range(5)?,
                        low_rank_bf16: range(6)?,
                        gated: Some(range(7)?),
                        mixed: range(8)?,
                        mixed_bf16: range(9)?,
                        mixed_f16: range(10)?,
                        mixed_low: range(11)?,
                        injection: range(12)?,
                    },
                };
                self.model
                    .hc_read_calls(&p, private, self.batch, self.operands, &mut sink)
            }
            "gdn" => {
                let p = Gdn {
                    layer,
                    rows,
                    bank: self.bank,
                    buffers: GdnBuffers {
                        mixed_bf16: range(0)?,
                        mixed_low: Some(range(1)?),
                        mixed_f16: range(2)?,
                        qkv: range(3)?,
                        z: range(4)?,
                        ab: range(5)?,
                        gate: range(6)?,
                        beta: range(7)?,
                        convolved: range(8)?,
                        value: range(9)?,
                        value_f16: range(10)?,
                        output: range(11)?,
                        scratch: range(12)?,
                        chunks: Some(range(13)?),
                    },
                };
                self.model
                    .gdn_calls(&p, private, self.batch, self.operands, &mut sink)
            }
            "qsa" => {
                let p = Qsa {
                    layer,
                    rows,
                    position: self.batch.first().ok_or(gpu::Error::Invalid)?.position,
                    bank: self.bank,
                    positions: self.positions.ok_or(gpu::Error::Missing)?,
                    buffers: QsaBuffers {
                        mixed_f16: range(0)?,
                        mixed_bf16: range(1)?,
                        mixed_low: Some(range(2)?),
                        key: range(3)?,
                        value: range(4)?,
                        query_gate: range(5)?,
                        query: range(6)?,
                        index_key: range(7)?,
                        index_query: range(8)?,
                        scores: range(9)?,
                        ids: range(10)?,
                        attention: range(11)?,
                        attention_f16: range(12)?,
                        output: range(13)?,
                        scratch: range(14)?,
                    },
                };
                self.model
                    .qsa_calls(&p, private, self.batch, self.operands, &mut sink)
            }
            "router" => {
                // Strata: `bf16_proj` of `ffn_gate_inp` over the mixed rows
                // into the logits, then `route` for each row's top 10.
                let g = self
                    .model
                    .prompt()
                    .weights()
                    .geometry()
                    .map_err(|_| gpu::Error::Invalid)?;
                if g.experts != 512 {
                    return Err(gpu::Error::Unsupported);
                }
                let (logits, ids, weights) = (range(2)?, range(3)?, range(4)?);
                let p = Projection {
                    weight: WeightId::Layer {
                        layer,
                        role: ROUTER_ROLE,
                    },
                    rows,
                    input_stride: g.n,
                    output_stride: g.experts,
                    input: Input::Bf16 {
                        high: range(0)?,
                        low: Some(range(1)?),
                    },
                    output: logits,
                };
                self.model
                    .projection_calls(&p, self.operands, private, &mut sink)?;
                let mut a = Args::new();
                a.wide(logits.address());
                a.wide(ids.address());
                a.wide(weights.address());
                a.wide(u64::from(rows));
                sink(a.call_with(ROUTE_KERNEL, [rows.div_ceil(8), 1, 1], [256, 1, 1], 0))
            }
            "expert_groups" => {
                let live = o
                    .first()
                    .filter(|o| o.kind == Operand::LIVE)
                    .ok_or(gpu::Error::Invalid)?;
                let p = self
                    .plans
                    .iter()
                    .find(|p| p.layer == layer)
                    .ok_or(gpu::Error::Missing)?;
                let table = range(0)?;
                if table.address() != p.table.address() || live.bytes != p.table.bytes() {
                    return Err(gpu::Error::Invalid);
                }
                for op in p.ops {
                    match op {
                        ExpertOp::Quantize(p) if p.layer == layer => self.model.quantize_calls(
                            p,
                            private,
                            self.batch,
                            self.operands,
                            &mut |call| self.model.record_call(self.registry, &mut sequence, call),
                        )?,
                        ExpertOp::Resident(p) if p.gather.layer == layer => self
                            .model
                            .group_calls(p, private, self.batch, self.operands, &mut |call| {
                                self.model.record_call(self.registry, &mut sequence, call)
                            })?,
                        ExpertOp::Streamed(p) if p.layer == layer => {
                            self.model.streamed_group_sequence(
                                p,
                                self.registry,
                                private,
                                self.batch,
                                self.operands,
                                &mut sequence,
                            )?
                        }
                        ExpertOp::Hidden(p) if p.layer == layer => self.model.hidden_calls(
                            p,
                            private,
                            self.batch,
                            self.operands,
                            &mut |call| self.model.record_call(self.registry, &mut sequence, call),
                        )?,
                        _ => return Err(gpu::Error::Invalid),
                    }
                }
                Ok(())
            }
            "shared" => {
                let p = Shared {
                    layer,
                    rows,
                    input: range(0)?,
                    input_f16: range(1)?,
                    gate: range(2)?,
                    up: range(3)?,
                    hidden_f16: range(4)?,
                    output: range(5)?,
                    scalar: range(6)?,
                    scratch: range(7)?,
                };
                if let Some(cpu) = &exchange {
                    self.model.exchange_download(
                        &p,
                        cpu,
                        self.registry,
                        &self.private,
                        self.operands,
                        &mut sequence,
                    )?;
                }
                self.model
                    .shared_calls(&p, private, self.batch, self.operands, &mut |call| {
                        self.model.record_call(self.registry, &mut sequence, call)
                    })
            }
            "combine" => {
                let next = if value(8)? != 0 {
                    Some(Next {
                        layer: layer.checked_add(1).ok_or(gpu::Error::Invalid)?,
                        half: Half::Attention,
                        scales: range(9)?,
                        normalized: range(10)?,
                    })
                } else {
                    None
                };
                let p = Combine {
                    layer,
                    rows,
                    routed: range(0)?,
                    slots: range(1)?,
                    weights: range(2)?,
                    shared: range(3)?,
                    scalar: range(4)?,
                    residual: range(5)?,
                    injection: range(6)?,
                    intermediate: if next.is_none() {
                        Some(range(7)?)
                    } else {
                        None
                    },
                    next,
                };
                if let Some(cpu) = &exchange {
                    sequence.wait_external(cpu.x)?;
                }
                self.model
                    .combine_calls(&p, private, self.batch, self.operands, &mut |call| {
                        self.model.record_call(self.registry, &mut sequence, call)
                    })
            }
            "hc_write" => {
                let next = if value(4)? != 0 {
                    let delta = u32::try_from(value(5)?).map_err(|_| gpu::Error::Invalid)?;
                    Some(Next {
                        layer: layer.checked_add(delta).ok_or(gpu::Error::Invalid)?,
                        half: half(value(6)?)?,
                        scales: range(7)?,
                        normalized: range(8)?,
                    })
                } else {
                    None
                };
                let p = Write {
                    layer,
                    half: half(value(0)?)?,
                    rows,
                    residual: range(1)?,
                    value: range(2)?,
                    injection: range(3)?,
                    next,
                };
                self.model
                    .hc_write_calls(&p, private, self.batch, self.operands, &mut sink)
            }
            _ => Err(gpu::Error::Unsupported),
        }
    }
}

impl modelos_core::model::graph::Vocabulary for Vocabulary<'_, '_, '_, '_, '_> {
    fn emit(
        &self,
        op: &str,
        layer: u32,
        rows: u32,
        operands: &[Resolved],
    ) -> modelos_core::Result<()> {
        self.emit_inner(op, layer, rows, operands).map_err(|error| {
            self.failure.set(Some(error));
            modelos_core::Error::Invalid
        })
    }
}

impl<'image> Model<'image> {
    /// A round composed by the OS's one composer from an architecture graph
    /// (`flash::arch`): the `layers` of it and the stages of the `segments`
    /// (a bit a segment) for `rows` rows, its buffers in the
    /// arena at `arena`, recorded into one Program over this Request's state
    /// `bank`, with the round's QSA position records when it has QSA layers.
    /// The arena and every weight the operations read are among `operands`.
    /// `plans` are the walk's layer plans; EXPERTS requires one, even when
    /// there are no GPU groups (all routed rows came from CPU Experts).
    /// PRELUDE takes the exact `tokens` for these rows and the prepared PLE
    /// input through `Places::live` role PLE_INPUT.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_graph<'a>(
        &'a self,
        graph: &Graph<'_>,
        layers: core::ops::Range<u32>,
        segments: u32,
        rows: u32,
        arena: u64,
        places: &dyn Places,
        plans: &[GroupPlan<'a, 'image>],
        tokens: &[u32],
        bank: &'a BankBinding<'a>,
        positions: Option<PositionRows<'a>>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> gpu::Result<Program<'a, 'image>> {
        let private = [storage.descriptors, storage.push, storage.signal];
        let program = self
            .record_sequence(registry, storage, key, batch, operands, false, |sequence| {
                let vocabulary = Vocabulary {
                    model: self,
                    bank,
                    batch,
                    operands,
                    private,
                    sequence: RefCell::new(sequence),
                    registry,
                    plans,
                    tokens,
                    positions,
                    failure: Cell::new(None),
                };
                match compose(
                    graph,
                    &vocabulary,
                    &PlanPlaces { places, plans },
                    layers,
                    segments,
                    rows,
                    arena,
                ) {
                    Ok(_) => Ok(()),
                    Err(_) => Err(vocabulary.failure.take().unwrap_or(gpu::Error::Invalid)),
                }
            })?
            .with_bank(bank);
        // The plan borrows its coherent flags for the Program's entire lifetime;
        // their mappings are also among the retained operands checked above.
        let program = if let Some(cpu) = plans.iter().find_map(|p| p.exchange) {
            program.with_exchange(cpu.h, cpu.x)
        } else {
            program
        };
        Ok(match positions {
            Some(rows) => program.with_metadata(rows.words()),
            None => program,
        })
    }
}
