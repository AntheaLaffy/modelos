// SPDX-License-Identifier: MIT
//! Flash's operations as a kernel vocabulary for the OS's one composer
//! (`modelos_core::model::graph`, design.md §5 "Per-model code").
//!
//! Each operation a graph names is one of Flash's stage builders: the graph
//! hands it resolved operands in the order its stage lists them, and the
//! builder emits its original launches into the round being recorded. The
//! order of operations, the buffers between them and the layers they run on
//! are the graph's; nothing here walks layers (`docs/todo.md` item 4).
extern crate alloc;
use modelos_core::gpu::program::Recipe;
use alloc::vec::Vec;
use super::{
    expert::CpuExchange,
    hc::{Buffers as HcBuffers, Half, Next, ReadWeights, Write},
    linear::{Input, Matrix, Precision, Projection, WeightId},
    mmq::{Dense, ProductBuffers},
    mtp,
    prelude::{self, Broadcast, NativeEmbedding},
    program::{copy_range, Call, Registry},
    qsa::{Buffers as QsaBuffers, PositionRows, Qsa},
    product, Model,
};
use modelos_core::image::{retained_range, BankBinding};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::model::graph::{Places, Resolved};
use modelos_core::{
    gpu::{
        self,
        page_tables::Mapping,
        program::{CopySlot, Sequence},
    },
};

/// The router's weight role (`ffn_gate_inp`, `models/flash/weights.py`) and
/// its top-k kernel (`route_kernel<16>`, Strata's prompt pass for 512 Experts).
const ROUTER_ROLE: u32 = 27;
const ROUTE_KERNEL: u32 = 19;

/// The Live role holding the walk's group tables for a layer.
pub const GROUP_PLAN: u32 = 0;
/// The CPU PLE hash/lookups, already prepared for the Step's token rows.
pub const PLE_INPUT: u32 = 1;
/// Coherent output rows, shared by the GPU groups and CPU Experts.
pub const ROUTED_OUTPUT: u32 = 4;
/// The inverse map from routed token pairs to grouped output rows.
pub const EXPERT_SLOTS: u32 = 5;
/// CPU-visible route ids, published by the route Program's completion fence.
pub const ROUTE_READBACK: u32 = 6;
/// Coherent CPU mirror of this layer's MoE input.
pub const EXPERT_INPUT: u32 = 7;
/// Policy-owned Join strategy and per-Expert destination table.
pub const JOIN_STRATEGY: u32 = 8;
pub const JOIN_TABLE: u32 = 9;
/// Original captured router's Live ids, independent of prompt readback.
pub const WINDOW_KEYS: u32 = 21;
/// Owner-prepared slices for one exact E-9 batch, including its tail.
pub const MTP_NEXT_TOKENS: u32 = 25;
pub const MTP_RESIDUAL: u32 = 26;
/// Four integers {0, rows, 0, rows*hc}, in retained coherent storage.
pub const MTP_BOUNDS: u32 = 27;
/// Retained scratch owned by the MMQ context, independent of prompt rows.
pub const MTP_MMQ_FIXUP: u32 = 28;
/// Actual native projection outputs and the solo window's initialized keep word.
pub const GDN_MIXED: u32 = 29;
pub const GDN_KEEP: u32 = 32;
/// Native index products and published row positions, separate from replay.
pub const QSA_INDEX_STEPS: u32 = 35;
pub const QSA_INDEX_POSITIONS: u32 = 36;
pub const QSA_KEY_POSITIONS: u32 = 40;
pub const QSA_QUERY_POSITIONS: u32 = 41;
/// The prompt chunk's token ids, one i32 a row, in the host buffer the owner fills.
pub const PROMPT_TOKENS: u32 = 72;
pub const PROMPT_POSITIONS: u32 = 73;
/// Native FFN products, retained by the round owner.
/// Native residual boundary ports, independently of captured input templates.
pub const NATIVE_RESIDUAL: u32 = 49;
pub const NATIVE_BLOCK_OUTPUT: u32 = 50;
pub const NATIVE_INJECTION: u32 = 51;
/// Both template producers consume these caller-owned input records.
pub const NATIVE_WINDOW_TOKENS: u32 = 52;
pub const NATIVE_WINDOW_STEPS: u32 = 53;
pub const NATIVE_WINDOW_POSITIONS: u32 = 54;
/// Native drafter ID row and selected row, independent of captured Live.
pub const NATIVE_MTP_IDS: u32 = 55;
pub const NATIVE_MTP_ROW: u32 = 56;
/// Chain destinations and mapped host publications, held by its owner.
pub const NATIVE_MTP_NEXT_RESIDUAL: u32 = 57;
pub const NATIVE_MTP_NEXT_TOKEN: u32 = 58;
pub const NATIVE_MTP_OUTPUT: u32 = 59;
pub const NATIVE_MTP_PROBABILITY: u32 = 60;
/// The front pass's plain Q8_1 mixed row, after K/V projection consumers.
pub const NATIVE_MTP_QUANTIZED: u32 = 61;
/// Retained accepted-prefix records, device records, and native window Commit inputs.
pub const NATIVE_COMMIT_HOST: u32 = 62;
pub const NATIVE_COMMIT_RECORDS: u32 = 63;
pub const NATIVE_COMMIT_QKV: u32 = 64;
pub const NATIVE_COMMIT_CONVOLVED: u32 = 65;
pub const NATIVE_COMMIT_GATE: u32 = 66;
pub const NATIVE_COMMIT_BETA: u32 = 67;
pub const NATIVE_COMMIT_INDEX: u32 = 68;
pub const NATIVE_COMMIT_SNAPSHOT: u32 = 69;
pub const NATIVE_COMMIT_PLE: u32 = 70;
/// Charged coherent readback of the native target head's row IDs.
pub const NATIVE_TARGET_IDS: u32 = 71;

/// An already-published policy table and its actual coherent GPU aliases.
/// This view is recording metadata; source Mappings remain retained separately.
#[derive(Clone, Copy)]
pub struct JoinPolicy<'a> {
    pub(crate) strategy: MappedRange<'a>,
    pub(crate) targets: MappedRange<'a>,
}
/// Stage the original MtpDrafter::prefill E-4 records, without deriving the
/// next token from this cell's token. The caller supplies each known next
/// token (the final cell may be deferred until the decode window answers).
/// The owner supplies admitted tokens, positions and heads, and exactly
/// `(heads + 5) * next_tokens.len()` output cells.
pub fn write_mtp_records(
    out: &mut [i32],
    next_tokens: &[u32],
    position: u32,
    heads: u32,
) {
    let rows = next_tokens.len();
    let (tokens, rest) = out.split_at_mut(rows);
    let (steps, positions) = rest.split_at_mut(rows * 4);
    for (i, &token) in next_tokens.iter().enumerate() {
        let cell = position + i as u32;
        tokens[i] = token as i32;
        steps[i * 4..i * 4 + 4].copy_from_slice(&[
            cell as i32,
            (cell + 1) as i32,
            ((cell + 1) / 4) as i32,
            (cell + 1) as i32,
        ]);
        positions[i * heads as usize..(i + 1) * heads as usize].fill(cell as i32);
    }
}

/// The plan and its membership arrays may be discarded after recording.
/// Mappings and exchange flags retain their independent Program lifetime.
pub struct GroupPlan<'plan, 'a, 'image> {
    /// The whole dictionary is resident; only the device plans its groups.
    pub device_plan: bool,
    /// The retained Live table this plan names, not a host pointer in the graph.
    pub table: MappedRange<'a>,
    pub routed: MappedRange<'a>,
    pub slots: MappedRange<'a>,
    /// Original fused GU/Q81 + down over the owner's already-published tables.
    pub groups: &'plan super::native_moe::DeclaredGroups<'a, 'image>,
    pub work: super::native_moe::GroupWork<'a>,
    /// Input download/H before SHARED; X wait before combine.
    pub exchange: Option<CpuExchange<'plan, 'a>>,
    /// The policy published at this group's declared Join point.
    pub join: JoinPolicy<'plan>,
}

#[derive(Clone, Copy)]
pub struct PlanPlaces<'p, 'a, 'image> {
    places: &'p dyn Places,
    window: Option<(&'p super::runtime::NativeWindowFrame<'p>, super::runtime::Stage)>,
    pub(super) plans: &'p [GroupPlan<'p, 'a, 'image>],
}
impl<'p> PlanPlaces<'p, 'p, 'p> {
    pub fn new(places: &'p dyn Places) -> Self {
        Self { places, window: None, plans: &[] }
    }
    pub(crate) fn window(
        places: &'p dyn Places,
        window: &'p super::runtime::NativeWindowFrame<'p>,
        stage: super::runtime::Stage,
    ) -> Self {
        Self { window: Some((window, stage)), ..Self::new(places) }
    }
}
impl Places for PlanPlaces<'_, '_, '_> {
    fn weight(&self, layer: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
        self.places.weight(layer, role)
    }
    fn state(&self, group: u32) -> modelos_core::Result<(u64, u64)> {
        self.places.state(group)
    }
    fn live(&self, layer: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
        if let Some((window, stage)) = self.window {
            if let Some(view) = window.live(stage, layer, role)? { return Ok(view); }
        }
        if !matches!(
            role,
            GROUP_PLAN | ROUTED_OUTPUT | EXPERT_SLOTS | JOIN_STRATEGY | JOIN_TABLE
        ) {
            return self.places.live(layer, role);
        }
        let p = match self.plans.get(layer as usize) {
            Some(plan) => plan,
            None if matches!(role, JOIN_STRATEGY | JOIN_TABLE) => {
                return self.places.live(layer, role)
            }
            None => return Err(modelos_core::Error::Invalid),
        };
        if matches!(role, JOIN_STRATEGY | JOIN_TABLE) {
            let range = if role == JOIN_STRATEGY { p.join.strategy } else { p.join.targets };
            return Ok((range.address(), range.bytes()));
        }
        let range = match role {
            GROUP_PLAN => p.table,
            ROUTED_OUTPUT => p.routed,
            EXPERT_SLOTS => p.slots,
            _ => unreachable!(),
        };
        Ok((range.address(), range.bytes()))
    }
}

/// Contiguous rows belonging to one retained state bank, as in Strata's
/// batch row layout. The owner retains every binding through the Program.
#[derive(Clone, Copy)]
pub struct BankGroup<'a> {
    pub bank: &'a BankBinding<'a>,
    pub first: u32,
    pub rows: u32,
}
impl BankGroup<'_> {
    pub(super) fn slice<'a>(
        &self,
        range: MappedRange<'a>,
        row_bytes: u64,
    ) -> MappedRange<'a> {
        range.sub(u64::from(self.first) * row_bytes, u64::from(self.rows) * row_bytes)
    }
}
#[derive(Clone, Copy)]
pub struct BankGroups<'plan, 'a> {
    groups: &'plan [BankGroup<'a>],
    rows: u32,
    // Source CB=2+max_t, supplied by the charged window at Commit preparation.
    commit_stride: Option<u32>,
}
impl<'plan, 'a> BankGroups<'plan, 'a> {
    /// Each slot owns exactly one contiguous group; together they cover the
    /// active device rows. Held engine Works need no group of device rows.
    /// The row table is read during recording and binding; its bank leases
    /// remain retained for the Program lifetime, like the GroupPlan inputs.
    pub fn new(groups: &'plan [BankGroup<'a>], rows: u32) -> Self {
        Self {
            groups,
            rows,
            commit_stride: None,
        }
    }
    pub(super) fn row(self, row: u32) -> &'plan BankGroup<'a> {
        self.groups.iter().find(|g| row >= g.first && row < g.first + g.rows).unwrap()
    }
    pub(super) fn iter_rows(self) -> impl Iterator<Item = BankGroup<'a>> + 'plan {
        (0..self.rows).map(move |first| BankGroup { bank: self.row(first).bank, first, rows: 1 })
    }
    pub(super) fn commit_rows(self) -> impl Iterator<Item = BankGroup<'a>> + 'plan {
        (0..if self.commit_stride.is_some() { self.rows } else { 1 }).map(move |first| {
            let group = self.row(first);
            BankGroup { bank: group.bank, first, rows: if first == group.first { group.rows } else { 0 } }
        })
    }
    pub(super) fn row_value(self, row: u32, value: super::program::RowValue) -> u64 {
        use super::program::RowValue::*;
        let active = |row| if row < self.rows { let g = self.row(row); if g.first == row { g.rows } else { 0 } } else { 0 };
        match value {
            First => u64::from(self.row(row).first),
            Local => u64::from(row - self.row(row).first),
            ActiveRows => u64::from(active(row)),
            PairRows => u64::from(active(row)) | (u64::from(active(row + 1)) << 32),
            Active => u64::from(self.row(row).first == row),
        }
    }
    pub(super) fn argument(self, model: &Model<'_>, port: usize) -> u64 {
        if port & 0x8000 != 0 {
            use super::program::RowValue::*;
            return self.row_value(((port & 0x7fff) / 8) as u32, [First, Local, ActiveRows, PairRows, Active][port % 8]);
        }
        let schema = model.slot_schema(0);
        let ranges = schema.ranges() as usize;
        schema.select(self.row((port / ranges) as u32).bank.selected()).range((port % ranges) as u32).1
    }
    fn primary(self) -> &'a BankBinding<'a> {
        self.groups[0].bank
    }
    fn one(self) -> gpu::Result<&'a BankBinding<'a>> {
        match self.groups {
            [group] => Ok(group.bank),
            _ => Err(gpu::Error::Unsupported),
        }
    }
    pub fn groups(&self) -> &'plan [BankGroup<'a>] {
        self.groups
    }
    pub fn rows(&self) -> u32 {
        self.rows
    }
    pub(in crate::flash) fn for_commit(mut self, capacity: u32) -> Self {
        self.commit_stride = Some(capacity + 2);
        self
    }
    pub(in crate::flash) fn commit_record<'m>(
        self,
        group: &BankGroup<'_>,
        records: MappedRange<'m>,
    ) -> MappedRange<'m> {
        let Some(stride) = self.commit_stride else {
            return records;
        };
        let stride = u64::from(stride) * 4;
        let offset = u64::from(group.first) * stride;
        let bytes = (u64::from(group.rows) + 2) * 4;
        records.sub(offset, bytes)
    }
}

pub(super) struct Vocabulary<'plan, 'a, 'image> {
    pub(super) model: &'a Model<'image>,
    pub(super) banks: BankGroups<'plan, 'a>,
    pub(super) operands: &'a [&'a Mapping],
    pub(super) registry: Registry<'a>,
    pub(super) plans: &'plan [GroupPlan<'plan, 'a, 'image>],
    /// The round's QSA position records, published by the caller.
    pub(super) positions: Option<PositionRows<'a>>,
    pub(super) input: Option<MappedRange<'a>>,
}

fn half(value: u64) -> gpu::Result<Half> {
    match value {
        0 => Ok(Half::Attention),
        1 => Ok(Half::Ffn),
        _ => Err(gpu::Error::Invalid),
    }
}

impl<'a> Vocabulary<'_, 'a, '_> {
    /// Operand `i` as the retained mapping range it names.
    fn range(&self, o: &[Resolved], i: usize) -> gpu::Result<MappedRange<'a>> {
        let r = o.get(i).ok_or(gpu::Error::Invalid)?;
        if let Some(input) = self.input {
            if r.value >= input.address() && r.value - input.address() < input.bytes() {
                return Ok(input.sub(r.value - input.address(), r.bytes));
            }
        }
        retained_range(self.operands, r.value, r.bytes)
    }
    pub(in crate::flash) fn emit(
        &self,
        sequence: &mut Sequence<'_>,
        op: &str,
        layer: u32,
        rows: u32,
        o: &[Resolved],
        copies: &mut Vec<CopySlot>,
    ) -> gpu::Result<()> {
        let range = |i: usize| self.range(o, i);
        let value =
            |i: usize| -> gpu::Result<u64> { Ok(o.get(i).ok_or(gpu::Error::Invalid)?.value) };
        let scalar =
            |i| -> gpu::Result<u32> { value(i)?.try_into().map_err(|_| gpu::Error::Bounds) };
        let role = |index| self.model.entry(self.registry, index);
        let exchange = self
            .plans
            .get(layer as usize)
            .filter(|p| !p.device_plan)
            .and_then(|p| p.exchange);
        // Native windows read coherent n-gram rows in the mapped copy before
        // native_ple. Wait there so first touch observes the completed producer.
        if (op == "native_ple" && self.input.is_none())
            || (op == "mapped_i32" && self.input.is_some_and(|input|
                o.first().is_some_and(|source| source.value == input.address()))) {
            if let Some(plan) = self.plans.first().filter(|p| p.device_plan) {
                sequence.wait_external(plan.exchange.as_ref().unwrap().x)?;
            }
        }
        let mut sink = |call: Call<'_>| {
            let Call { entry, parameters, grid, block, shared, cluster, state, patches } = call;
            sequence.kernel(entry.resources(), entry.template(), parameters, grid, block, shared, cluster, entry.vendor)?;
            for &(bank, first, offsets) in state {
                let schema = self.model.slot_schema(bank.selected());
                for &offset in offsets.iter().filter(|_| schema.ranges() != 0) {
                    let address = u64::from_le_bytes(parameters[offset..offset + 8].try_into().unwrap());
                    let (i, base) = (0..schema.ranges()).find_map(|i| {
                        let (_, base, bytes) = schema.range(i);
                        (address >= base && address - base < bytes).then_some((i, base))
                    }).expect("declared state pointer belongs to its bank");
                    sequence.argument(offset, (1 + first * schema.ranges() + i) as u16, base);
                }
            }
            for p in patches {
                sequence.argument_scaled(p.offset, 1 + (0x8000 | p.row as u16 * 8 | p.value as u16),
                    self.banks.row_value(p.row, p.value) * p.scale, p.scale);
            }
            Ok(())
        };
        match op {
            "native_mtp_hc" => {
                use mtp::tensor as W;
                let (norm, down, up, inject) = match scalar(0)? {
                    0 => (W::HC_NORM, W::HC_DOWN, W::HC_UP, Some(W::ATTENTION_INJECT)),
                    1 => (W::FFN_NORM, W::FFN_DOWN, W::FFN_UP, Some(W::FFN_INJECT)),
                    2 => (W::MIXER_NORM, W::MIXER_DOWN, W::MIXER_UP, None),
                    _ => return Err(gpu::Error::Invalid),
                };
                let tensor = |r| self.model.prompt().weights().draft_tensor(r).map_err(|_| gpu::Error::Invalid);
                self.model.native_hc_bound_calls(&super::native_hc::ReadBuffers {
                        rows,
                        residual: range(2)?,
                        low: range(3)?,
                        scales: range(4)?,
                        injection: if inject.is_some() { Some(range(5)?) } else { None },
                        mixed: range(6)?,
                        scratch: range(7)?,
                        previous: if scalar(1)? != 0 { Some((range(8)?, range(9)?)) } else { None },
                    },
                    super::native_hc::Tensors {
                        norm: tensor(norm)?, down: tensor(down)?, up: tensor(up)?,
                        inject: inject.map(tensor).transpose()?,
                    },
                    [role(super::native_hc::down_key(rows)?)?, role(super::native_hc::up_key(rows)?)?],
                    self.operands,
                    &mut sink,
                )
            }
            "native_mtp_cache" => self.model.native_mtp_cache_calls(self.registry,
                &super::native_mtp_qsa::Cache {
                    rows, bank: self.banks.one()?, key: range(0)?, value: range(1)?, positions: range(2)?, steps: range(3)?,
                }, self.operands, &mut sink,
            ),
            "native_mtp_attention" => {
                if rows != 1 {
                    return Err(gpu::Error::Invalid);
                }
                self.model.native_mtp_attention_calls(self.registry,
                    &super::native_mtp_qsa::Buffers {
                        capacity: scalar(0)?,
                        bank: self.banks.one()?,
                        query_gate: range(1)?,
                        positions: range(2)?,
                        query: range(3)?,
                        steps: range(4)?,
                        ids: range(5)?,
                        scratch: range(6)?,
                        attention: range(7)?,
                        output: range(8)?,
                    },
                    self.operands,
                    &mut sink,
                )
            }
            "native_mtp_head_tail" => self.model.native_mtp_head_tail_calls(self.registry,
                &super::native_mtp_head::Tail {
                    rows,
                    draft: scalar(0)?,
                    logits: range(1)?,
                    ids: range(2)?,
                    probabilities: range(3)?,
                    scratch: range(4)?,
                    residual: range(5)?,
                    row: range(6)?,
                    next_residual: range(7)?,
                    next_token: range(8)?,
                    output: range(9)?,
                    output_probability: range(10)?,
                },
                self.operands,
                &mut sink,
            ),
            "native_expert_input" => {
                if let Some(cpu) = &exchange {
                    self.model
                        .exchange_input_download(rows, range(0)?, cpu, &mut *sequence)?;
                }
                Ok(())
            }
            "native_expert_quantize" => self.model.native_expert_quantize_calls(self.registry,
                &super::native_mmvq::QuantizeInput {
                    rows,
                    inputs: scalar(2)?,
                    input: range(0)?,
                    output: range(1)?,
                },
                &mut sink,
            ),
            "native_hc_write" => self.model.native_hc_write_calls(self.registry,
                &super::native_hc::Write {
                    rows,
                    residual: range(0)?,
                    value: range(1)?,
                    injection: range(2)?,
                },
                &mut sink,
            ),
            "native_combine" => {
                let p = super::native_moe::CombineInput {
                    rows,
                    parts: range(0)?,
                    weights: range(1)?,
                    shared: range(2)?,
                    output: range(3)?,
                };
                if let Some(cpu) = &exchange {
                    sequence.wait_external(cpu.x)?;
                }
                self.model.native_combine_calls(self.registry, &p, &mut |call| {
                    sequence.kernel(call.entry.resources(), call.entry.template(), call.parameters, call.grid, call.block, call.shared, call.cluster, call.entry.vendor)
                })
            }
            "native_quantize" => self.model.native_quantize_calls(&super::native_mmvq::QuantizeInput {
                    inputs: scalar(2)?,
                    rows,
                    input: range(0)?,
                    output: range(1)?,
                },
                role(super::native_mmvq::QUANTIZE_KEY)?,
                &mut sink,
            ),
            // The original single-column path consumes plain Q8_1 blocks.
            "native_interleave" if rows == 1 => Ok(()),
            "native_interleave" => {
                let i = super::native_mmvq::Interleave::new(
                    range(0)?.address(), range(1)?.address(), scalar(2)?, rows,
                )?;
                sink(Call::new(&i.parameters(),
                    role(super::native_mmvq::INTERLEAVE_KEY)?,
                    [i.elements.div_ceil(256), 1, 1],
                ))
            }
            "native_mmvq" => self.model.native_mmvq_calls(self.registry,
                &super::native_mmvq::Projection {
                    weight: match scalar(4)? {
                        0 => WeightId::Layer {
                            layer,
                            role: scalar(3)?,
                        },
                        1 => WeightId::Global { role: scalar(3)? },
                        _ => return Err(gpu::Error::Invalid),
                    },
                    rows,
                    input: range(0)?,
                    interleaved: if o.get(1).ok_or(gpu::Error::Invalid)?.bytes == 0 {
                        None
                    } else {
                        Some(range(1)?)
                    },
                    output: range(2)?,
                },
                self.operands,
                &mut sink,
            ),
            "native_greedy" => self.model.native_greedy_calls(self.registry,
                &super::native_head::Pick {
                    rows,
                    logits: range(0)?,
                    ids: range(1)?,
                    vocabulary: scalar(2)?,
                },
                &mut sink,
            ),
            "native_head_mix" => {
                let weights = self.model.prompt().weights();
                let tensor = |role| weights.global(role).map_err(|_| gpu::Error::Invalid);
                self.model.native_hc_bound_calls(&super::native_hc::ReadBuffers {
                        rows,
                        residual: range(0)?,
                        low: range(1)?,
                        scales: range(2)?,
                        mixed: range(3)?,
                        scratch: range(4)?,
                        injection: None,
                        previous: None,
                    },
                    super::native_hc::Tensors {
                        norm: tensor(1)?,
                        down: tensor(2)?,
                        up: tensor(3)?,
                        inject: None,
                    },
                    [
                        role(super::native_hc::down_key(rows)?)?,
                        role(super::native_hc::up_key(rows)?)?,
                    ],
                    self.operands,
                    &mut sink,
                )
            }
            "native_hc" => {
                let previous = match scalar(1)? {
                    0 => None,
                    1 => Some((range(8)?, range(9)?)),
                    _ => return Err(gpu::Error::Invalid),
                };
                let base: u32 = match half(value(0)?)? {
                    Half::Attention => 0,
                    Half::Ffn => 4,
                };
                let weights = self.model.prompt().weights();
                let tensor = |role| {
                    weights
                        .tensor(layer, base + role)
                        .map_err(|_| gpu::Error::Invalid)
                };
                self.model.native_hc_bound_calls(&super::native_hc::ReadBuffers {
                        rows,
                        residual: range(2)?,
                        low: range(3)?,
                        scales: range(4)?,
                        injection: Some(range(5)?),
                        mixed: range(6)?,
                        scratch: range(7)?,
                        previous,
                    },
                    super::native_hc::Tensors {
                        norm: tensor(0)?,
                        down: tensor(1)?,
                        up: tensor(2)?,
                        inject: Some(tensor(3)?),
                    },
                    [
                        role(super::native_hc::down_key(rows)?)?,
                        role(super::native_hc::up_key(rows)?)?,
                    ],
                    self.operands,
                    &mut sink,
                )
            }
            "mtp_identity" => {
                self.model
                    .mtp_identity_calls(scalar(0)?, range(1)?, role(mtp::IOTA)?, &mut sink)
            }
            "mtp_inputs" => {
                // Pinned bounds first, then next-token IDs, as E-9 uploads
                // them. The hidden D2D copy follows the embedding branch.
                copy_range(range(1)?.head(16), range(3)?, sequence)?;
                copies.push(copy_range(
                    range(0)?.head(u64::from(rows) * 4), range(2)?, sequence,
                )?);
                Ok(())
            }
            "mtp_hidden" => {
                let g = self.model.prompt().weights().geometry();
                let bytes = u64::from(rows) * u64::from(g.n) * u64::from(g.hc) * 4;
                copies.push(copy_range(range(0)?.head(bytes), range(1)?, sequence)?);
                Ok(())
            }
            "mtp_rms" => {
                let groups = scalar(4)?;
                let columns = scalar(2)?;
                let rows = rows.checked_mul(scalar(3)?).ok_or(gpu::Error::Bounds)?;
                let g = self.model.prompt().weights().geometry();
                let input = range(0)?
                    .head(crate::flash::product(&[u64::from(rows), u64::from(columns), 4])?);
                let weight = range(1)?
                    .head(crate::flash::product(&[u64::from(columns), u64::from(groups), 4])?);

                if groups > 1 {
                    if columns < 1024 {
                        return Err(gpu::Error::Unsupported);
                    }
                    let role = role(mtp::GROUPED_NORM)?;
                    let a = Recipe::arguments::<256>([
                        (8, input.address()), (8, weight.address()), (8, input.address()), (4, (columns) as u64),
                        (4, (groups) as u64), (4, (g.eps.to_bits()) as u64),
                    ]);
                    sink(Call::with(&a, role, [rows, 1, 1], [1024, 1, 1], 0))
                } else {
                    super::qsa::rms(self.model, self.registry,
                        &mut sink,
                        input.address(),
                        weight.address(),
                        rows,
                        columns,
                        g.eps.to_bits(),
                    )
                }
            }
            "native_shared_swiglu" => self.model.native_shared_swiglu_calls(self.registry,
                &super::native_moe::SwigluInput {
                    rows,
                    gate: range(0)?,
                    up: range(1)?,
                    output: range(2)?,
                },
                &mut sink,
            ),
            "native_shared_scale" => self.model.native_shared_scale_calls(self.registry,
                &super::native_moe::ScaleInput {
                    rows,
                    scalar: range(0)?,
                    output: range(1)?,
                },
                &mut sink,
            ),
            "native_mmvf" => {
                let weight = match scalar(3)? {
                    0 => WeightId::Layer {
                        layer,
                        role: scalar(2)?,
                    },
                    1 => WeightId::Global { role: scalar(2)? },
                    _ => return Err(gpu::Error::Invalid),
                };
                self.model.native_mmvf_calls(self.registry,
                    &super::native_mmvf::Read {
                        weight,
                        rows,
                        input: range(0)?,
                        output: range(1)?,
                    },
                    self.operands,
                    &mut sink,
                )
            }
            "native_mtp_experts" => self.model.native_mtp_experts_calls(self.registry,
                &super::native_mtp_experts::Buffers {
                    rows,
                    mixed: range(0)?,
                    ids: range(1)?,
                    tables: super::native_moe::GroupTables {
                        pointers: range(2)?,
                        starts: range(3)?,
                        counts: range(4)?,
                        tokens: range(5)?,
                        destinations: range(6)?,
                    },
                    input_blocks: range(7)?,
                    input_scales: range(8)?,
                    scratch: range(9)?,
                    parts: range(10)?,
                },
                self.operands,
                &mut sink,
            ),
            "native_router" => self.model.native_router_calls(self.registry,
                &super::native_moe::RouterInput {
                    rows,
                    logits: range(0)?,
                    ids: range(1)?,
                    weights: range(2)?,
                },
                &mut sink,
            ),
            "resident_plan" if self.plans.get(layer as usize).is_some_and(|p| !p.device_plan) => Ok(()),
            "resident_plan" => self.model.resident_plan_calls(self.registry,
                &super::native_moe::PlanInput {
                    layer,
                    rows,
                    ids: range(0)?,
                },
                &mut sink,
            ),
            "native_qsa_index_projection" => self.model.native_mmvf_calls(self.registry,
                &super::native_mmvf::Read {
                    weight: WeightId::Layer { layer, role: scalar(2)? },
                    rows,
                    input: range(0)?,
                    output: range(1)?,
                },
                self.operands,
                &mut sink,
            ),
            "native_qsa_attention" => {
                use crate::flash::native_qsa::{self as qsa, Chunks, Pools, HostPools, Merge, Fwht, Gate, attention_scratch_floats};
                use gpu::Error;
                let model = self.model;
                let groups = self.banks;
                let query = range(0)?;
                let query_gate = range(1)?;
                let steps = range(2)?;
                let ids = range(3)?;
                let scratch_range = range(4)?;
                let attention = range(5)?;
                let output = range(6)?;
                let roles = [role(qsa::chunks_key(1)?)?, role(qsa::MERGE_KEY)?, role(qsa::FWHT_KEY)?, role(qsa::GATE_KEY)?];

                let g = model.prompt().weights().geometry();
                let capacity = g.index_capacity().ok_or(Error::Bounds)?;
                let width = u64::from(g.heads) * u64::from(g.head_dim) * 4;
                let scratch = attention_scratch_floats(g.heads, g.head_dim, capacity)?
                    .checked_mul(4)
                    .ok_or(Error::Bounds)?;
                for group in groups.iter_rows() {
                    let query = group.slice(query, width);
                    let query_gate = group.slice(query_gate, width * 2);
                    let steps = group.slice(steps, 16);
                    let ids = group.slice(ids, u64::from(capacity) * 4);
                    let row_scratch = group.slice(scratch_range, scratch);
                    let attention = group.slice(attention, width);
                    let output = group.slice(output, width);
                    // The original attention entry is compiled for HD256/G12.
                    let raw = model.state().map_err(|_| Error::Invalid)?;
                    let s = raw.qsa_layer(layer / g.attention_interval)
                        .pool;
                    let pool_bytes = u64::from(s.physical_slots)
                        * u64::from(s.page_size)
                        * u64::from(s.kv_heads)
                        * u64::from(s.head_dim);
                    let key = group.bank.range(s.key, pool_bytes).map_err(|_| Error::Invalid)?;
                    let value = group.bank.range(s.value, pool_bytes).map_err(|_| Error::Invalid)?;
                    let key_scale = group.bank.range(s.key_scale, pool_bytes / 32).map_err(|_| Error::Invalid)?;
                    let value_scale = group.bank.range(s.value_scale, pool_bytes / 32).map_err(|_| Error::Invalid)?;
                    let pages = group.bank.range(s.page_table_va, u64::from(s.logical_pages) * 4).map_err(|_| Error::Invalid)?;
                    let chunks = capacity.div_ceil(64);

                    let stride = scratch / 4;
                    let accumulators = row_scratch.address();
                    let maxima =
                        accumulators + u64::from(chunks) * u64::from(g.heads) * u64::from(g.head_dim) * 4;
                    let sums = maxima + u64::from(chunks) * u64::from(g.heads) * 4;
                    let part = Chunks {
                        query: query.address(),
                        pools: Pools {
                            storage: HostPools {
                                key_q8: key.address(),
                                value_q8: value.address(),
                                key_scale: key_scale.address(),
                                value_scale: value_scale.address(),
                                ..HostPools::default()
                            },
                            page_table: pages.address(),
                        },
                        ids: ids.address(),
                        steps: steps.address(),
                        kv_heads: g.kv_heads,
                        page_size: s.page_size,
                        scale: 0x3d800000,
                        accumulators,
                        maxima,
                        sums,
                        chunks,
                        capacity,
                        scratch_stride: stride,
                    }
                    .parameters();
                    sink(
                        Call::with(&part, roles[0], [chunks, g.kv_heads, group.rows], [256, 1, 1], 0).state(&[(group.bank, group.first, &[24, 32, 40, 48, 72])]),
                    )?;
                    let merge = Merge {
                        accumulators,
                        maxima,
                        sums,
                        chunks,
                        steps: steps.address(),
                        output: attention.address(),
                        scratch_stride: stride,
                    }
                    .parameters();
                    sink(
                        Call::with(&merge, roles[1], [g.heads, group.rows, 1], [256, 1, 1], 0),
                    )?;
                    let vectors = group.rows.checked_mul(g.heads).ok_or(Error::Bounds)?;
                    let fwht = Fwht {
                        input: attention.address(),
                        output: attention.address(),
                        rows: u64::from(vectors),
                        scale: 0x3d800000,
                    }
                    .parameters();
                    sink(
                        Call::with(&fwht, roles[2], [vectors.div_ceil(4), 1, 1], [32, 4, 1], 0),
                    )?;
                    let gate = Gate {
                        attention: attention.address(),
                        query_gate: query_gate.address(),
                        output: output.address(),
                        heads: vectors,
                        dimension: g.head_dim,
                    }
                    .parameters();
                    sink(Call::with(&gate, roles[3], [vectors, 1, 1], [256, 1, 1], 0))?;
                }
                Ok(())
            }

            "native_qsa_kv" => {
                use super::native_qsa as qsa;
                let input = qsa::KvInput {
                    layer,
                    rows,
                    key: range(0)?,
                    value: range(1)?,
                    steps: range(2)?,
                    positions: range(3)?,
                };
                let roles = [
                    role(qsa::norm_rope_key(true))?,
                    role(qsa::FWHT_KEY)?,
                    role(qsa::kv_append_key(true))?,
                ];
                self.model.native_qsa_kv_calls(&input,
                    &self.banks.iter_rows().collect::<heapless::Vec<_, 8>>(),
                    roles,
                    self.operands,
                    &mut sink,
                )
            }
            "native_qsa_query" => {
                use super::native_qsa as qsa;
                self.model.native_qsa_query_calls(&qsa::QueryInput {
                        layer,
                        rows,
                        query_gate: range(0)?,
                        positions: range(1)?,
                        output: range(2)?,
                    },
                    [role(qsa::norm_rope_key(true))?, role(qsa::FWHT_KEY)?],
                    self.operands,
                    &mut sink,
                )
            }
            "native_qsa_index" => {
                use super::native_qsa as qsa;
                let input = qsa::IndexInput {
                    layer,
                    rows,
                    key: range(0)?,
                    query: range(1)?,
                    steps: range(2)?,
                    positions: range(3)?,
                    snapshot: range(4)?,
                    scores: range(5)?,
                    ids: range(6)?,
                };
                let roles = [
                    role(qsa::SNAPSHOT_KEY)?,
                    role(qsa::index_append_key(true))?,
                    role(qsa::norm_rope_key(true))?,
                    role(qsa::SCORES_KEY)?,
                    role(qsa::TOPK_KEY)?,
                ];
                self.model.native_qsa_banked_index_calls(&input,
                    self.banks,
                    roles,
                    self.operands,
                    &mut sink,
                )
            }
            "native_gdn_commit" => {
                use super::native_commit as c;
                let input = c::GdnInput {
                    layer,
                    records: range(0)?,
                    qkv: range(1)?,
                    convolved: range(2)?,
                    gate: range(3)?,
                    beta: range(4)?,
                };
                let roles = [role(c::CONV_KEY)?, role(c::STEP_KEY)?];
                self.model
                    .native_gdn_banked_commit_calls(&input, self.banks, roles, &mut sink)
            }
            "native_qsa_commit" => {
                use super::native_commit as c;
                let input = c::IndexInput {
                    layer,
                    records: range(0)?,
                    key: range(1)?,
                    snapshot: range(2)?,
                };
                let roles = role(c::index_key(true))?;
                self.model.native_qsa_banked_commit_calls(&input,
                    self.banks,
                    roles,
                    self.operands,
                    &mut sink,
                )
            }
            "native_ple_commit" => {
                use super::native_commit as c;
                let input = c::PleInput {
                    records: range(0)?,
                    snapshots: range(1)?,
                };
                let roles = role(c::COPY_KEY)?;
                self.model
                    .native_ple_banked_commit_calls(&input, self.banks, roles, &mut sink)
            }
            "native_gdn_phase" => {
                use crate::flash::native_gdn::{Ab, Conv, Groups, Step, Phase, MAX_ROWS};
                use gpu::Error;
                let model = self.model;
                let groups = self.banks;
                let operands = self.operands;
                let bank = groups.primary();
                let keep = if o.get(3).ok_or(gpu::Error::Invalid)?.bytes == 0 { None } else { Some(range(3)?) };
                let roles = [role(crate::flash::native_gdn::ab_key(rows)?)?, role(crate::flash::native_gdn::CONV_KEY)?, role(crate::flash::native_gdn::step_key(keep.is_none(), false))?];
                let phase = match scalar(8)? { 0 => Phase::Convolution, 1 => Phase::Gates, 2 => Phase::Recurrence, _ => return Err(Error::Invalid) };
                let mixed = range(0)?;
                let qkv = range(1)?;
                let z = range(2)?;
                let convolved = range(4)?;
                let gate = range(5)?;
                let beta = range(6)?;
                let output = range(7)?;

                let weights = model.prompt().weights();
                let g = model.prompt().weights().geometry();
                let channels = g.channels().ok_or(Error::Bounds)?;
                let tensor = |role, ne0, ne1, kind| {
                    let w = weights.tensor(layer, role).map_err(|_| Error::Invalid)?;
                    modelos_core::image::retained_range(
                        operands,
                        w.data,
                        u64::from(ne0) * u64::from(ne1) * if kind == 0 { 4 } else { 2 },
                    )
                };
                let alpha = tensor(11, g.n, g.hv, 30)?;
                let beta_weight = tensor(12, g.n, g.hv, 30)?;
                let conv_weight = tensor(13, g.conv, channels, 0)?;
                let norm = tensor(14, g.s, 1, 0)?;
                let dt = tensor(15, g.hv, 1, 0)?;
                let ssm_a = tensor(16, g.hv, 1, 0)?;
                let raw = model.state().map_err(|_| Error::Invalid)?;
                let ordinal = layer - layer / g.attention_interval;
                let (address, n) = raw.gdn_layer(ordinal);
                let state = bank.range(address, n).map_err(|_| Error::Invalid)?;
                let at = weights.state().map_err(|_| Error::Invalid)?.gdn_conv_offset;
                let ab = Ab {
                    mixed: mixed.address(),
                    alpha_weight: alpha.address(),
                    beta_weight: beta_weight.address(),
                    dt: dt.address(),
                    ssm_a: ssm_a.address(),
                    gate: gate.address(),
                    beta: beta.address(),
                    hidden: g.n,
                    heads: g.hv,
                    rows,
                }
                .parameters();
                if phase == Phase::Gates {
                    sink(Call::with(&ab, roles[0], [g.hv, 1, 1], [64, 1, 1], 0))?;
                }
                use crate::flash::program::{RowPatch, RowValue::*};
                if phase == Phase::Convolution {
                    // A fixed launch per global row. The original ABI indexes both
                    // QKV and output by the request-local first scalar.
                    for row in 0..rows {
                        let group = groups.row(row);
                        let state = group.bank.range(address, n).map_err(|_| Error::Invalid)?;
                        let patches = [
                            RowPatch { offset: 8, row, value: First, scale: u64::from(channels) * 4 },
                            RowPatch { offset: 24, row, value: First, scale: u64::from(channels) * 4 },
                            RowPatch { offset: 40, row, value: Local, scale: 1 << 32 },
                        ];
                        let conv = Conv {
                            history: state.address() + at,
                            qkv: qkv.address() + u64::from(group.first) * u64::from(channels) * 4,
                            weight: conv_weight.address(),
                            output: convolved.address() + u64::from(group.first) * u64::from(channels) * 4,
                            channels, qk_heads: 2 * g.hk, eps: g.eps.to_bits(),
                            first: row - group.first, commit: keep.is_some(),
                        }.parameters();
                        sink(Call::with(&conv, roles[1], [channels / 128, 1, 1], [128, 1, 1], 0)
                            .state(&[(group.bank, row, &[0])]).patch(&patches))?;
                    }
                }
                if phase == Phase::Recurrence {
                    // GdnGroups has no count guard. Supply a valid bank at every fixed
                    // grid.y entry; zero-width entries perform no recurrence or store.
                    let mut table = Groups { count: rows as i32, ..Groups::default() };
                    let offsets: [_; MAX_ROWS] = core::array::from_fn(|row| [112 + row * 8]);
                    let bindings: heapless::Vec<_, { MAX_ROWS + 1 }> = core::iter::once((bank, 0, &[0][..]))
                        .chain((0..rows).map(|row| (groups.row(row).bank, row, &offsets[row as usize][..]))).collect();
                    let mut patches = [RowPatch { offset: 0, row: 0, value: PairRows, scale: 1 }; MAX_ROWS / 2];
                    for row in 0..rows {
                        let group = groups.row(row);
                        table.state[row as usize] = group.bank.range(address, n).map_err(|_| Error::Invalid)?.address();
                        table.keep[row as usize] = keep.map_or(0, |r| r.address());
                        table.first[row as usize] = row as i32;
                        table.rows[row as usize] = groups.row_value(row, ActiveRows) as i32;
                        if row % 2 == 0 {
                            patches[row as usize / 2] = RowPatch { offset: 272 + row as usize * 4, row, value: PairRows, scale: 1 };
                        }
                    }
                    let step = Step {
                        state: state.address(), convolved: convolved.address(), channels,
                        gate: gate.address(), beta: beta.address(), z: z.address(),
                        gamma: norm.address(), eps: g.eps.to_bits(), output: output.address(),
                        key_heads: g.hk, value_heads: g.hv, rows,
                        keep: keep.map_or(0, |r| r.address()), groups: table, ..Step::default()
                    }.parameters();
                    sink(Call::with(&step, roles[2], [g.hv, rows, 1], [128, 4, 1], 0)
                        .state(&bindings).patch(&patches[..rows.div_ceil(2) as usize]))?;
                }
                Ok(())
            }

            "mtp_projection" => {
                let g = self.model.prompt().weights().geometry();
                let factor = scalar(0)?;
                if factor != 1 && factor != g.hc {
                    return Err(gpu::Error::Invalid);
                }
                let bounds = range(7)?.sub(if factor == 1 { 0 } else { 8 }, 8);
                let rows = rows.checked_mul(factor).ok_or(gpu::Error::Bounds)?;
                let columns = scalar(1)?;
                let units = scalar(2)?;
                let buffers = ProductBuffers {
                    weights: range(3)?,
                    output: range(5)?,
                    quantized: range(6)?,
                    bounds,
                    identity: range(8)?,
                    fixup: Some(range(9)?),
                };
                let mut chosen = None;
                for i in 0..self.model.prompt().mmq_rows() {
                    let entry = self.model.prompt().mmq(i).map_err(|_| gpu::Error::Invalid)?;
                    if entry.kind == 8 {
                        chosen = Some(entry);
                        break;
                    }
                }
                let entry = chosen.ok_or(gpu::Error::Missing)?;
                let quantizer = self.model
                    .prompt()
                    .quantize(entry.layout)
                    .map_err(|_| gpu::Error::Invalid)?[0]
                    .ok_or(gpu::Error::Missing)?;
                let input = range(4)?
                    .head(crate::flash::product(&[u64::from(rows), u64::from(g.n), 4])?);
                let quantized = buffers.quantized.head(super::mmq::q8_bytes(rows, g.n)?);

                // Original quantize(x, nullptr, ..., Q8_0, N, N, rows), including
                // channels=1. ggml's host wrapper passes n_expert_used=0 for the
                // non-scatter device entry, independently of the host ne3=1.
                let a = Recipe::arguments::<256>([
                    (8, input.address()), (8, 0), (8, quantized.address()), (8, u64::from(g.n)), (8, u64::from(g.n)),
                    (8, u64::from(rows) * u64::from(g.n)), (8, u64::from(rows) * u64::from(g.n)),
                    (8, u64::from(g.n).next_multiple_of(512)), (4, (rows) as u64), (4, (1) as u64), (4, (0) as u64),
                ]);
                sink(Call::with(&a, self.model.entry(self.registry, quantizer)?, [rows, g.n.div_ceil(512), 1], [128, 1, 1], 0))?;
                self.model.dense_calls(self.registry,
                    &Dense {
                        kind: 8,
                        rows,
                        columns,
                        depth: g.n,
                        units,
                        buffers,
                    },
                    &mut sink,
                )
            }
            "mtp_add" => self.model.mtp_add_calls(rows,
                range(0)?,
                range(1)?,
                range(2)?,
                role(mtp::ADD_STREAMS)?,
                &mut sink,
            ),
            "mtp_hc" => {
                let g = self.model.prompt().weights().geometry();
                if (g.n, g.hc, g.lr) != (2560, 4, 320) {
                    return Err(gpu::Error::Unsupported);
                }
                let n = u64::from(g.n);
                let hc = u64::from(g.hc);
                let d = n * hc;
                let lr = u64::from(g.lr);
                let count = u64::from(rows);
                let r = range(0)?.head(crate::flash::product(&[count, d, 4])?);
                let norm = range(1)?.head(d * 4);
                let down = range(2)?.head(crate::flash::product(&[d, lr, 2])?);
                let up = range(3)?.head(crate::flash::product(&[lr, d, 2])?);
                let scales = range(4)?.head(count * hc * 4);
                let xn = range(5)?.head(crate::flash::product(&[count, d, 2])?);
                let lo = range(6)?.head(count * lr * 4);
                let lo16 = range(7)?.head(count * lr * 2);
                let gated = range(8)?.head(crate::flash::product(&[count, d, 4])?);
                let mixed = range(9)?.head(count * n * 4);
                let mixed_h = range(10)?.head(count * n * 2);

                let a = Recipe::arguments::<256>([
                    (8, r.address()), (8, norm.address()), (4, (g.eps.to_bits()) as u64), (8, scales.address()),
                    (8, xn.address()), (8, 0), (8, d), (4, (0) as u64),
                ]);
                sink(Call::new(&a,
                    self.model.entry(self.registry, 1)?,
                    [rows.checked_mul(g.hc).ok_or(gpu::Error::Bounds)?, 1, 1],
                ))?;
                let matrix = |input, weight, output, columns, depth| {
                    Matrix {
                        precision: Precision::Bf16,
                        rows,
                        columns,
                        depth,
                        input,
                        input_stride: depth,
                        weight,
                        output,
                        output_stride: columns,
                        accumulate: false,
                    }
                    .build()
                };
                let (index, call) = matrix(xn.address(), down.address(), lo.address(), g.lr, g.n * g.hc);
                sink(Call::with(&call, self.model.entry(self.registry, index)?, call.grid, call.block, call.shared))?;
                let a = Recipe::arguments::<256>([(8, lo.address()), (8, lo16.address()), (8, 0), (8, count * lr)]);
                sink(Call::new(&a,
                    self.model.entry(self.registry, 2)?,
                    [
                        u32::try_from((count * lr).div_ceil(256)).map_err(|_| gpu::Error::Bounds)?,
                        1,
                        1,
                    ],
                ))?;
                let (index, call) = matrix(
                    lo16.address(),
                    up.address(),
                    gated.address(),
                    g.n * g.hc,
                    g.lr,
                );
                sink(Call::with(&call, self.model.entry(self.registry, index)?, call.grid, call.block, call.shared))?;
                let a = Recipe::arguments::<256>([
                    (8, r.address()), (8, scales.address()), (8, norm.address()), (8, gated.address()),
                    (8, mixed.address()), (8, 0), (8, count), (8, mixed_h.address()), (8, 0),
                ]);
                sink(Call::new(&a,
                    self.model.entry(self.registry, 3)?,
                    [
                        u32::try_from((count * n).div_ceil(256)).map_err(|_| gpu::Error::Bounds)?,
                        1,
                        1,
                    ],
                ))
            }
            "dense_mmq" => self.model.dense_calls(self.registry,
                &Dense {
                    rows: rows.checked_mul(scalar(0)?).ok_or(gpu::Error::Bounds)?,
                    columns: scalar(1)?,
                    depth: scalar(2)?,
                    kind: scalar(3)?,
                    units: scalar(4)?,
                    buffers: ProductBuffers {
                        weights: range(5)?,
                        quantized: range(6)?,
                        bounds: range(7)?,
                        identity: range(8)?,
                        output: range(9)?,
                        fixup: if o.len() > 10 { Some(range(10)?) } else { None },
                    },
                },
                &mut sink,
            ),
            "native_embedding" => {
                let role = self.model.entry(self.registry, prelude::NATIVE_EMBEDDING)?;
                self.model.native_embedding_calls(&NativeEmbedding {
                        rows,
                        tokens: range(0)?,
                        embeddings: range(1)?,
                    },
                    role,
                    self.operands,
                    &mut sink,
                )
            }
            "broadcast_streams" => {
                let role = self.model.entry(self.registry, prelude::BROADCAST_STREAMS)?;
                self.model.broadcast_calls(&Broadcast {
                        rows,
                        embeddings: range(0)?,
                        residual: range(1)?,
                    },
                    role,
                    &mut sink,
                )
            }
            "mapped_i32" => {
                let destination = range(1)?;
                let source = range(0)?;

                let copy = role(71)?;
                let args = Recipe::arguments::<256>([
                    (8, destination.address()), (8, source.address()),
                    (4, ((destination.bytes() / 4) as u32) as u64),
                ]);
                sink(Call::with(&args, copy, [1, 1, 1], [128, 1, 1], 0))
            }
            "embedding" => {
                self.model.native_embedding_calls(&NativeEmbedding {
                        rows,
                        tokens: range(2)?,
                        embeddings: range(0)?,
                    },
                    role(prelude::NATIVE_EMBEDDING)?,
                    self.operands,
                    &mut sink,
                )?;
                self.model.broadcast_calls(&Broadcast {
                        rows,
                        embeddings: range(0)?,
                        residual: range(1)?,
                    },
                    role(prelude::BROADCAST_STREAMS)?,
                    &mut sink,
                )
            }
            "native_ple" => {
                if layer != 1 {
                    return Err(gpu::Error::Invalid);
                }
                let input = super::native_ple::Buffers {
                    rows,
                    input: range(0)?,
                    residual: range(1)?,
                    key: range(2)?,
                    value: range(3)?,
                    key_norm: range(4)?,
                    normalized: range(5)?,
                    gate: range(6)?,
                    gated: range(7)?,
                    conv: range(8)?,
                    snapshots: range(9)?,
                };
                self.model
                    .native_ple_banked_calls(self.registry, &input, self.banks, self.operands, &mut sink)
            }
            "ple" => {
                let weights = self.model.prompt().weights();
                let g = weights.geometry();
                if (g.n, g.hc) != (2560, 4) { return Err(gpu::Error::Unsupported); }
                let d = u64::from(g.n) * u64::from(g.hc);
                let bank = self.banks.one()?;
                let (canonical, bytes) = self.model.state().map_err(|_| gpu::Error::Invalid)?.ple_history();
                let history = bank.range(canonical, bytes).map_err(|_| gpu::Error::Invalid)?;
                let mut addresses = [0; 16];
                for (i, address) in addresses[..9].iter_mut().enumerate() {
                    *address = range(i)?.address();
                }
                for (i, address) in addresses[9..12].iter_mut().enumerate() {
                    let w = weights.tensor(1, 34 + i as u32).map_err(|_| gpu::Error::Invalid)?;
                    *address = retained_range(self.operands, w.data, d * 4)?.address();
                }
                addresses[12] = retained_range(self.operands,
                    weights.state().map_err(|_| gpu::Error::Invalid)?.ple_conv, d * 8)?.address();
                addresses[13] = history.address();
                for (i, address) in addresses[14..].iter_mut().enumerate() {
                    *address = weights.tensor(1, 32 + i as u32).map_err(|_| gpu::Error::Invalid)?.data;
                }
                self.model.recipe.stage(b"ple", 0, |_| Ok(i64::from(rows)), &addresses, &mut |step, _| {
                    let modelos_core::gpu::program::Step::Kernel {
                        role, parameters, grid, block, shared,
                    } = step else { return Err(gpu::Error::Invalid) };
                    let role: &[u8; 8] = role.try_into().map_err(|_| gpu::Error::Invalid)?;
                    let index = u32::from_le_bytes(role[..4].try_into().unwrap());
                    let state = u32::from_le_bytes(role[4..].try_into().unwrap());
                    let offset = [state.wrapping_sub(1) as usize];
                    let bindings = [(bank, 0, &offset[..])];
                    sink(Call {
                        entry: self.model.entry(self.registry, index)?, parameters, grid, block, shared,
                        cluster: None, state: &bindings[..usize::from(state != 0)], patches: &[],
                    })
                })
            }
            "hc_output" | "hc_read" => {
                let weights = self.model.prompt().weights();
                let output = op == "hc_output";
                let (offset, normalized, tensors) = if output {
                    let tensor = |role| weights.global(role).map_err(|_| gpu::Error::Invalid);
                    (0, false, ReadWeights {
                        norm: tensor(1)?, down: tensor(2)?, up: tensor(3)?, injection: None,
                    })
                } else {
                    let base: u32 = match half(value(0)?)? { Half::Attention => 0, Half::Ffn => 4 };
                    let tensor = |role| weights.tensor(layer, base + role).map_err(|_| gpu::Error::Invalid);
                    (2, value(1)? != 0, ReadWeights {
                        norm: tensor(0)?, down: tensor(1)?, up: tensor(2)?, injection: Some(tensor(3)?),
                    })
                };
                self.model.read_calls(self.registry, rows, normalized,
                    &HcBuffers {
                        residual: range(offset)?,
                        scales: range(offset + 1)?,
                        normalized: range(offset + 2)?,
                        low_rank: range(offset + 3)?,
                        low_rank_bf16: range(offset + 4)?,
                        gated: Some(range(offset + 5)?),
                        mixed: range(offset + 6)?,
                        mixed_bf16: range(offset + 7)?,
                        mixed_f16: range(offset + 8)?,
                        mixed_low: range(offset + 9)?,
                        injection: range(offset + 10)?,
                    },
                    &tensors, &mut sink,
                )
            }
            "gdn" => {
                let model = self.model;
                let registry = self.registry;
                let operands = self.operands;
                let bank = self.banks.one()?;
                let mixed_bf = range(0)?;
                let low = Some(range(1)?);
                let mixed_f16 = range(2)?;
                let qkv = range(3)?;
                let z = range(4)?;
                let ab = range(5)?;
                let gate = range(6)?;
                let beta = range(7)?;
                let hbuf = range(8)?;
                let y = range(9)?;
                let yh = range(10)?;
                let out = range(11)?;
                let scratch = range(12)?;
                let chunks = range(13)?;

                let weights = model.prompt().weights();
                let g = model.prompt().weights().geometry();
                let channels = g.channels().ok_or(gpu::Error::Bounds)?;
                let heads = g.hv / g.hk;
                // Original compiled launch tiling, not a new policy or model geometry.
                let index = layer - layer / g.attention_interval;
                let (canonical, state_bytes) = model.state().map_err(|_| gpu::Error::Invalid)?.gdn_layer(index);
                let state = bank.range(canonical, state_bytes).map_err(|_| gpu::Error::Invalid)?;
                let conv_offset = weights
                    .state()
                    .map_err(|_| gpu::Error::Invalid)?
                    .gdn_conv_offset;
                let conv = state
                    .address()
                    .checked_add(conv_offset)
                    .ok_or(gpu::Error::Bounds)?;
                let row = u64::from(rows);
                let nb = rows.min(2048).div_ceil(32);
                let plane = product(&[u64::from(nb), u64::from(g.hv), 32, 32, 4])?;
                let tensor = |role| {
                    weights
                        .tensor(layer, role)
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
                    vector[i] = Some(modelos_core::image::retained_range(
                        operands,
                        w.data,
                        product(&[u64::from(n), u64::from(k), 4])?,
                    )?);
                }

                let projection = |role, k, n, input, output| Projection {
                    weight: WeightId::Layer {
                        layer,
                        role,
                    },
                    rows,
                    input_stride: k,
                    output_stride: n,
                    input,
                    output,
                };
                let native = |input| Input::QuantizedF16 {
                    input,
                    scratch,
                };
                let bf = || Input::Bf16 {
                    high: mixed_bf,
                    low,
                };
                let beta_out = ab.sub(u64::from(g.hv) * 4, ab.bytes() - u64::from(g.hv) * 4);
                {
                    for p in [
                        projection(8, g.n, channels, native(mixed_f16), qkv),
                        projection(9, g.n, g.zv, native(mixed_f16), z),
                        projection(11, g.n, 2 * g.hv, bf(), ab),
                        projection(12, g.n, 2 * g.hv, bf(), beta_out),
                    ] {
                        model.projection_calls(registry, &p, &mut sink)?;
                    }
                    let a = Recipe::arguments::<256>([
                        (8, ab.address()), (8, vector[2].unwrap().address()), (8, vector[3].unwrap().address()),
                        (8, gate.address()), (8, beta.address()), (8, row),
                    ]);
                    sink(
                        Call::with(&a,
                            model.entry(registry, 6)?,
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
                    let a = Recipe::arguments::<256>([conv, qkv.address(), vector[0].unwrap().address(),
                        hbuf.address(), row].map(|v| (8, v)));
                    if rows <= 64 {
                        sink(Call::with(&a, model.entry(registry, 7)?, [channels / 128, 1, 1], [128, 1, 1], 0).state(&[(bank, 0, &[0])]))?;
                    } else {
                        sink(Call::with(&a, model.entry(registry, 8)?, [channels / 128, rows.div_ceil(64), 1], [128, 1, 1], 0).state(&[(bank, 0, &[0])]))?;
                        let a = Recipe::arguments::<256>([(8, conv), (8, qkv.address()), (8, row)]);
                        sink(Call::with(&a, model.entry(registry, 9)?, [channels / 128, 1, 1], [128, 1, 1], 0).state(&[(bank, 0, &[0])]))?;
                    }
                    let a = Recipe::arguments::<256>([(8, hbuf.address()), (4, (g.eps.to_bits()) as u64)]);
                    sink(Call::with(&a, model.entry(registry, 10)?, [2 * g.hk, rows, 1], [g.s, 1, 1], 0))?;
                    if rows >= 128 {
                        let chunk = chunks;
                        let prep = 4 * (2 * 32 * (g.s + 1) + 2 * 32 * (32 + 1));
                        let scan = 4 * (3 * 32 * (g.s + 4) + heads * (g.s * 16 + 3 * 32 * 16));
                        for t0 in (0..rows).step_by(2048) {
                            let count = (rows - t0).min(2048).div_ceil(32);
                            let addresses = [
                                chunk.address(),
                                chunk.address() + plane,
                                chunk.address() + 2 * plane,
                            ];
                            let a = Recipe::arguments::<256>([
                                (8, hbuf.address()), (8, gate.address()), (8, beta.address()), (8, addresses[0]),
                                (8, addresses[1]), (8, addresses[2]), (8, u64::from(t0)), (8, row),
                            ]);
                            sink(Call::with(&a, model.entry(registry, 12)?, [count, g.hk, 1], [256, 1, 1], prep))?;
                            let a = Recipe::arguments::<256>([
                                (8, state.address()), (8, hbuf.address()), (8, beta.address()), (8, addresses[0]),
                                (8, addresses[1]), (8, addresses[2]), (8, y.address()), (8, u64::from(t0)),
                                (4, (count) as u64), (8, row),
                            ]);
                            sink(Call::with(&a, model.entry(registry, 13)?, [g.hk, g.s / 16, 1], [128 * heads, 1, 1], scan).state(&[(bank, 0, &[0])]))?;
                        }
                    } else {
                        let a = Recipe::arguments::<256>([
                            (8, state.address()), (8, hbuf.address()), (8, gate.address()), (8, beta.address()),
                            (8, y.address()), (8, row),
                        ]);
                        sink(Call::with(&a, model.entry(registry, 11)?, [g.hk * (g.s / 32), 1, 1], [32, 4, heads], 0).state(&[(bank, 0, &[0])]))?;
                    }
                    let a = Recipe::arguments::<256>([
                        (8, z.address()), (8, vector[1].unwrap().address()), (4, (g.eps.to_bits()) as u64),
                        (8, y.address()), (8, yh.address()), (8, u64::from(g.zv)),
                    ]);
                    sink(Call::with(&a, model.entry(registry, 16)?, [rows, g.hv, 1], [g.s, 1, 1], 0))?;
                    model.projection_calls(registry, &projection(10, g.zv, g.n, native(yh), out), &mut sink)
                }
            }

            "qsa" => {
                let p = Qsa {
                    layer,
                    rows,
                    head_positions: range(15)?,
                    bank: self.banks.one()?,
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
                    .qsa_calls(self.registry, &p, self.operands, &mut sink)
            }
            "router" => {
                // Strata: `bf16_proj` of `ffn_gate_inp` over the mixed rows
                // into the logits, then `route` for each row's top 10.
                let g = self.model.prompt().weights().geometry();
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
                self.model.projection_calls(self.registry, &p, &mut sink)?;
                let a = Recipe::arguments::<256>([
                    (8, logits.address()), (8, ids.address()), (8, weights.address()), (8, u64::from(rows)),
                ]);
                sink(Call::with(&a, self.model.entry(self.registry, ROUTE_KERNEL)?, [rows.div_ceil(8), 1, 1], [256, 1, 1], 0))
            }
            "route_readback" if self.plans.get(layer as usize).is_some_and(|p| p.device_plan) => Ok(()),
            "route_readback" | "expert_input_readback" => {
                copy_range(range(0)?, range(1)?, sequence).map(|_| ())
            }

            "expert_groups" => {
                let p = self
                    .plans
                    .get(layer as usize)
                    .ok_or(gpu::Error::Missing)?;
                let cpu = p.exchange.as_ref().ok_or(gpu::Error::Invalid)?;
                if !p.device_plan { sequence.wait_external(cpu.tables)?; }
                p.groups.native_grouped_calls(self.registry, &p.work, &mut |call| {
                    sequence.kernel(call.entry.resources(), call.entry.template(), call.parameters, call.grid, call.block, call.shared, call.cluster, call.entry.vendor)
                })
            }
            "shared" => {
                let model = self.model;
                let registry = self.registry;
                let operands = self.operands;
                let input = range(0)?;
                let f16 = range(1)?;
                let gate = range(2)?;
                let up = range(3)?;
                let hidden = range(4)?;
                let out = range(5)?;
                let scalar = range(6)?;
                let scratch = range(7)?;
                if let Some(cpu) = &exchange {
                    model.exchange_input_download(rows, input, cpu, sequence)?;
                }
                let mut sink = |call: Call<'_>| sequence.kernel(
                    call.entry.resources(), call.entry.template(), call.parameters, call.grid,
                    call.block, call.shared, call.cluster, call.entry.vendor,
                );

                let weights = model.prompt().weights();
                let g = model.prompt().weights().geometry();
                if g.ff != 640 {
                    return Err(gpu::Error::Unsupported);
                } // original swiglu_pair binary
                let row = u64::from(rows);
                let w = weights
                    .tensor(layer, 28)
                    .map_err(|_| gpu::Error::Invalid)?;
                let weight = modelos_core::image::retained_range(operands, w.data, u64::from(g.n) * 2)?;

                let proj = |role, k, n, input, output| Projection {
                    weight: WeightId::Layer {
                        layer,
                        role,
                    },
                    rows,
                    input_stride: k,
                    output_stride: n,
                    input: Input::QuantizedF16 {
                        input,
                        scratch,
                    },
                    output,
                };
                model.projection_calls(registry, &proj(29, g.n, g.ff, f16, gate), &mut sink)?;
                model.projection_calls(registry, &proj(30, g.n, g.ff, f16, up), &mut sink)?;
                let a = Recipe::arguments::<256>([(8, gate.address()), (8, up.address()), (8, hidden.address()), (8, row)]);
                sink(
                    Call::new(&a,
                        model.entry(registry, 20)?,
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
                model.projection_calls(registry, &proj(31, g.ff, g.n, hidden, out), &mut sink)?;
                let mut best = 32;
                let mut iterations = g.n.div_ceil(64);
                for block in (64..=256).step_by(32) {
                    let n = g.n.div_ceil(2 * block);
                    if n < iterations {
                        iterations = n;
                        best = block;
                    }
                }
                for t0 in (0..rows).step_by(8) {
                    let a = Recipe::arguments::<256>([
                        (8, input.address() + u64::from(t0) * u64::from(g.n) * 4), (8, u64::from(g.n)),
                        (8, weight.address()), (8, scalar.address() + u64::from(t0) * 4), (8, 1), (4, (g.n) as u64),
                        (4, ((rows - t0).min(8)) as u64),
                    ]);
                    sink(Call::with(&a, model.entry(registry, 50 + (best - 32) / 32)?, [1, 1, 1], [best, 1, 1], 0))?;
                }
                Ok(())
            }

            "combine" => {
                let model = self.model;
                let active_rows = rows;
                let registry = self.registry;
                let operands = self.operands;
                let routed = range(0)?;
                let slots = range(1)?;
                let weights = range(2)?;
                let shared = range(3)?;
                let scalar = range(4)?;
                let residual = range(5)?;
                let injection = range(6)?;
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
                let intermediate = if next.is_none() { Some(range(7)?) } else { None };
                if let Some(cpu) = &exchange { sequence.wait_external(cpu.x)?; }
                let mut sink = |call: Call<'_>| sequence.kernel(
                    call.entry.resources(), call.entry.template(), call.parameters, call.grid,
                    call.block, call.shared, call.cluster, call.entry.vendor,
                );

                let g = model.prompt().weights().geometry();
                let f = model.experts()
                    .format(layer)
                    .map_err(|_| gpu::Error::Invalid)?;
                if [g.n, g.hc, g.top_k] != [2560, 4, 10] || f.tail != 0 {
                    return Err(gpu::Error::Unsupported);
                } // original combine binary contract
                let rows = u64::from(rows);
                let d = g.n.checked_mul(g.hc).ok_or(gpu::Error::Bounds)?;

                if let Some(next) = &next {
                    let w = model.prompt()
                        .weights()
                        .tensor(next.layer, 0)
                        .map_err(|_| gpu::Error::Invalid)?;
                    let norm = modelos_core::image::retained_range(operands, w.data, u64::from(d) * 4)?;
                    let scales = next.scales.head(product(&[rows, u64::from(g.hc), 4])?);
                    let normalized = next.normalized.head(product(&[rows, u64::from(d), 2])?);

                    let a = Recipe::arguments::<256>([
                        (8, routed.address()), (8, slots.address()), (8, weights.address()), (8, shared.address()),
                        (8, scalar.address()), (8, 0), (8, residual.address()), (8, injection.address()), (8, 8),
                        (8, norm.address()), (4, (g.eps.to_bits()) as u64), (8, scales.address()),
                        (8, normalized.address()), (8, 0), (8, u64::from(d)), (4, (0) as u64),
                    ]);
                    sink(Call::new(&a, model.entry(registry, 22)?, [active_rows, 1, 1]))
                } else {
                    let out = intermediate.ok_or(gpu::Error::Missing)?.head(product(&[
                        rows,
                        u64::from(g.n),
                        4,
                    ])?);

                    let a = Recipe::arguments::<256>([
                        (8, routed.address()), (8, slots.address()), (8, weights.address()), (8, shared.address()),
                        (8, scalar.address()), (8, out.address()), (8, rows), (8, 0),
                    ]);
                    sink(
                        Call::new(&a,
                            model.entry(registry, 23)?,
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
                    model.hc_write_calls(registry,
                        &crate::flash::hc::Write {
                            rows: active_rows,
                            residual,
                            value: out,
                            injection,
                            next: None,
                        },
                        operands,
                        &mut sink,
                    )
                }
            }

            "hc_write" => {
                half(value(0)?)?;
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
                    rows,
                    residual: range(1)?,
                    value: range(2)?,
                    injection: range(3)?,
                    next,
                };
                self.model
                    .hc_write_calls(self.registry, &p, self.operands, &mut sink)
            }
            _ => Err(gpu::Error::Unsupported),
        }
    }
}

#[cfg(test)]
#[path = "vocabulary_tests.rs"]
pub(super) mod tests;

#[cfg(test)]
#[path = "native_mtp_hc_tests.rs"]
mod mtp_hc_tests;
