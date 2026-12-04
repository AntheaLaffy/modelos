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
    hc::{Half, Next, Write},
    linear::{Input, Projection, WeightId},
    mmq::{Dense, ProductBuffers},
    mtp,
    program::{Command, Registry},
    qsa::{Buffers as QsaBuffers, PositionRows, Qsa},
    product, Model,
};
use modelos_core::image::{retained_range, BankBinding};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::model::graph::{Operand, Places, Resolved};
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
    /// Resident results stay in VRAM; windows also plan their groups there.
    pub resident: bool,
    pub device_plan: bool,
    /// The retained group-plan storage, in coherent RAM or resident VRAM.
    pub table: MappedRange<'a>,
    pub routed: MappedRange<'a>,
    pub slots: MappedRange<'a>,
    /// Original fused GU/Q81 + down over the owner's already-published tables.
    pub groups: super::native_moe::DeclaredGroups<'a, 'image>,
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
    pub work: modelos_core::Work,
    pub known: bool,
    pub answer: Option<u32>,
    pub reset: bool,
    pub first: u32,
    pub rows: u32,
}
impl<'a> BankGroup<'a> {
    pub(super) fn new(bank: &'a BankBinding<'a>, first: u32, rows: u32) -> Self {
        Self { bank, first, rows, work: Default::default(), known: false, answer: None, reset: false }
    }
    pub(super) fn slice<'m>(
        &self,
        range: MappedRange<'m>,
        row_bytes: u64,
    ) -> MappedRange<'m> {
        range.sub(u64::from(self.first) * row_bytes, u64::from(self.rows) * row_bytes)
    }
}
#[derive(Clone, Copy)]
pub struct BankGroups<'plan, 'a> {
    groups: &'plan [BankGroup<'a>],
    rows: u32,
    // Source CB=2+max_t, supplied by the charged window at Commit preparation.
    pub(super) commit_stride: Option<u32>,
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
        (0..self.rows).map(move |first| BankGroup { first, rows: 1, ..*self.row(first) })
    }
    pub(super) fn commit_rows(self) -> impl Iterator<Item = BankGroup<'a>> + 'plan {
        (0..if self.commit_stride.is_some() { self.rows } else { 1 }).map(move |first| {
            let group = self.row(first);
            BankGroup { first, rows: if first == group.first { group.rows } else { 0 }, ..*group }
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
    fn primary(self) -> &'a BankBinding<'a> {
        self.groups[0].bank
    }
    pub fn groups(&self) -> &'plan [BankGroup<'a>] {
        self.groups
    }
    pub fn rows(&self) -> u32 {
        self.rows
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
    pub(super) patch_copies: bool,
}

impl<'a> Vocabulary<'_, 'a, '_> {
    pub(in crate::flash) fn emit(
        &self,
        sequence: &mut Sequence<'_>,
        op: &str,
        layer: u32,
        rows: u32,
        o: &[Resolved],
        copies: &mut Vec<CopySlot>,
    ) -> gpu::Result<()> {
        let range = |i: usize| {
            let r = o[i];
            if let Some(input) = self.input {
                if r.value >= input.address() && r.value - input.address() < input.bytes() {
                    return Ok(input.sub(r.value - input.address(), r.bytes));
                }
            }
            retained_range(self.operands, r.value, r.bytes)
        };
        let value = |i: usize| o[i].value;
        let scalar = |i| value(i) as u32;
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
        if op == "expert_groups" {
            let p = self.plans.get(layer as usize).ok_or(gpu::Error::Missing)?;
            let cpu = p.exchange.as_ref().ok_or(gpu::Error::Invalid)?;
            if !p.device_plan { sequence.wait_external(cpu.tables)?; }
        }
        if matches!(op, "native_combine" | "combine") {
            if let Some(cpu) = &exchange { sequence.wait_external(cpu.x)?; }
        }
        let mut sink = |call: Command<'_>| {
            let Command::Kernel { role: (entry, cluster, state, patches), parameters, grid, block, shared } = call else {
                return Err(gpu::Error::Invalid);
            };
            sequence.kernel(entry.resources(), entry.template(), parameters, grid, block, shared, cluster, entry.vendor)?;
            for &(bank, first, i, offsets) in state {
                let schema = self.model.slot_schema(bank.selected());
                for &offset in offsets.iter().filter(|_| schema.ranges() != 0) {
                    let (_, base, _) = schema.range(i);
                    sequence.argument(offset, (1 + first * schema.ranges() + i) as u16, base, 1);
                }
            }
            for p in patches {
                sequence.argument(p.offset, 1 + (0x8000 | p.row as u16 * 8 | p.value as u16),
                    self.banks.row_value(p.row, p.value) * p.scale, p.scale);
            }
            Ok(())
        };
        match op {
            "native_mtp_cache" => {
                use super::native_qsa as qsa;
                let w = self.model.prompt().weights();
                let rotate = w.draft_options().ok_or(gpu::Error::Missing)?.rotate_cache;
                self.model.native_qsa_kv_calls(
                    &qsa::KvInput { rows, key: range(0)?, value: range(1)?, positions: range(2)?, steps: range(3)? },
                    self.model.state()?.draft_pool(),
                    w.draft_tensor(mtp::tensor::KEY_NORM).map_err(|_| gpu::Error::Invalid)?.data,
                    [BankGroup::new(self.banks.primary(), 0, rows)],
                    [role(qsa::norm_rope_key(true))?, role(qsa::kv_append_key(true))?],
                    if rotate { Some(role(qsa::FWHT_KEY)?) } else { None },
                    self.operands, &mut sink,
                )
            }
            "native_mtp_attention" => {
                self.model.native_mtp_attention_calls(self.registry,
                    &super::native_mtp_qsa::Buffers {
                        capacity: scalar(0),
                        bank: self.banks.primary(),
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
                    draft: scalar(0),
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
                if let Some(cpu) = exchange.filter(|_| !self.plans[layer as usize].resident) {
                    let g = self.model.prompt().weights().geometry();
                    let bytes = product(&[u64::from(rows), u64::from(g.n), 4])?;
                    sequence.copy(
                        range(0)?.address(),
                        cpu.input.address(),
                        u32::try_from(bytes).map_err(|_| gpu::Error::Bounds)?,
                        Some(cpu.h), None,
                    )?;
                }
                Ok(())
            }
            "native_expert_quantize" => self.model.native_expert_quantize_calls(self.registry,
                &super::native_mmvq::QuantizeInput {
                    rows,
                    inputs: scalar(2),
                    input: range(0)?,
                    output: range(1)?,
                },
                &mut sink,
            ),
            "native_combine" => {
                let g = self.model.prompt().weights().geometry();
                let args = Recipe::arguments::<256>([
                    (8, range(0)?.address()), (8, range(1)?.address()),
                    (8, range(2)?.address()), (8, range(3)?.address()), (8, u64::from(g.n / 4)),
                ]);
                sink(Command::Kernel { role: (role(super::native_moe::COMBINE_KEY)?, None, &[], &[]), parameters: args.bytes(), grid: [(g.n / 4).div_ceil(128), rows, 1], block: [128, 1, 1], shared: 0 })
            }
            "native_quantize" => {
                let elements = scalar(2) * rows;
                let args = Recipe::arguments::<20>([
                    (8, range(0)?.address()), (8, range(1)?.address()), (4, u64::from(elements)),
                ]);
                sink(Command::Kernel { role: (role(super::native_mmvq::QUANTIZE_KEY)?, None, &[], &[]), parameters: args.bytes(), grid: [elements.div_ceil(256), 1, 1], block: [256, 1, 1], shared: 0 })
            }
            // The original single-column path consumes plain Q8_1 blocks.
            "native_interleave" if rows == 1 => Ok(()),
            "native_interleave" => {
                let i = super::native_mmvq::Interleave::new(
                    range(0)?.address(), range(1)?.address(), scalar(2), rows,
                )?;
                sink(Command::Kernel { role: (role(super::native_mmvq::INTERLEAVE_KEY)?, None, &[], &[]), parameters: (i.parameters()).bytes(), grid: [i.elements.div_ceil(256), 1, 1], block: [256, 1, 1], shared: 0 })
            }
            "native_mmvq" => self.model.native_mmvq_calls(self.registry,
                &super::native_mmvq::Projection {
                    weight: match scalar(4) {
                        0 => WeightId::Layer {
                            layer,
                            role: scalar(3),
                        },
                        1 => WeightId::Global { role: scalar(3) },
                        _ => return Err(gpu::Error::Invalid),
                    },
                    rows,
                    input: range(0)?,
                    interleaved: if o[1].bytes == 0 {
                        None
                    } else {
                        Some(range(1)?)
                    },
                    output: range(2)?,
                },
                self.operands,
                &mut sink,
            ),
            "native_greedy" => {
                // The head's actual width may be a draft subset; token mapping is separate.
                let args = Recipe::arguments::<256>([
                    (8, range(0)?.address()), (4, u64::from(scalar(2))), (8, range(1)?.address()),
                ]);
                sink(Command::Kernel { role: (role(super::native_head::GREEDY_KEY)?, Some(gpu::launch::Cluster {
                    dimensions: [8, 1, 1],
                }), &[], &[]), parameters: args.bytes(), grid: [8, rows, 1], block: [1024, 1, 1], shared: 0 })
            }
            "mtp_inputs" => {
                // Pinned bounds first, then next-token IDs, as E-9 uploads
                // them. The hidden D2D copy follows the embedding branch.
                let (source, destination) = (range(1)?.head(16), range(3)?);
                sequence.copy(source.address(), destination.address(), source.bytes() as u32, None, None)?;
                let (source, destination) = (range(0)?.head(u64::from(rows) * 4), range(2)?);
                copies.push(sequence.copy(source.address(), destination.address(), source.bytes() as u32, None, self.patch_copies.then_some(copies.len()))?);
                Ok(())
            }
            "mtp_hidden" => {
                let g = self.model.prompt().weights().geometry();
                let bytes = u64::from(rows) * u64::from(g.n) * u64::from(g.hc) * 4;
                let (source, destination) = (range(0)?.head(bytes), range(1)?);
                copies.push(sequence.copy(source.address(), destination.address(), source.bytes() as u32, None, self.patch_copies.then_some(copies.len()))?);
                Ok(())
            }
            "native_shared_swiglu" => {
                let (gate, up, output) = (range(0)?, range(1)?, range(2)?);
                let elements = rows * self.model.prompt().weights().geometry().ff;
                let entry = role(super::native_moe::SWIGLU_KEY)?;
                let args = Recipe::arguments::<256>([
                    (8, gate.address()), (8, up.address()), (8, output.address()), (4, u64::from(elements)),
                ]);
                sink(Command::Kernel { role: (entry, None, &[], &[]), parameters: args.bytes(), grid: [elements.div_ceil(256), 1, 1], block: [256, 1, 1], shared: 0 })
            }
            "native_shared_scale" => {
                let (scalar, output) = (range(0)?, range(1)?);
                let g = self.model.prompt().weights().geometry();
                let entry = role(super::native_moe::SCALE_KEY)?;
                let args = Recipe::arguments::<256>([
                    (8, output.address()), (8, scalar.address()), (4, u64::from(g.n / 4)),
                ]);
                sink(Command::Kernel { role: (entry, None, &[], &[]), parameters: args.bytes(), grid: [(g.n / 4).div_ceil(128), rows, 1], block: [128, 1, 1], shared: 0 })
            }
            "native_mmvf" => {
                let weight = match scalar(3) {
                    0 => WeightId::Layer {
                        layer,
                        role: scalar(2),
                    },
                    1 => WeightId::Global { role: scalar(2) },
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
            "native_router" => {
                let (logits, ids, weights) = (range(0)?, range(1)?, range(2)?);
                let entry = role(super::native_moe::router_key(rows)?)?;
                let args = Recipe::arguments::<256>([
                    (8, logits.address()), (8, ids.address()), (8, weights.address()),
                ].into_iter().chain((rows > 1).then_some((4, u64::from(rows)))));
                sink(Command::Kernel { role: (entry, None, &[], &[]), parameters: args.bytes(), grid: [rows.div_ceil(8), 1, 1], block: [32, 8, 1], shared: 0 })
            }
            "resident_plan" if self.plans.get(layer as usize).is_some_and(|p| !p.device_plan) => Ok(()),
            "resident_plan" => {
                let g = self.model.prompt().weights().geometry();
                let live = self.model.live();
                let args = Recipe::arguments::<96>([
                    (8, range(0)?.address()), (4, u64::from(rows * g.top_k)), (4, u64::from(g.top_k)),
                    (8, live.residency.va + u64::from(layer) * u64::from(g.experts) * 4),
                    (4, u64::from(g.experts)), (8, live.plan.cache_base), (8, live.residency.offsets_va()),
                    (8, live.plan.cache_blob), (8, self.plans.get(layer as usize).map_or(live.roles.plan.va, |p| p.table.address())), (8, u64::from(live.plan.cap)),
                    (8, 0), (4, 0), (8, live.roles.plan_err.va),
                ]);
                sink(Command::Kernel { role: (role(super::native_moe::RESIDENT_PLAN_KEY)?, None, &[], &[]), parameters: args.bytes(), grid: [1, 1, 1], block: [128, 1, 1], shared: 0 })
            }
            "native_qsa_index_projection" => self.model.native_mmvf_calls(self.registry,
                &super::native_mmvf::Read {
                    weight: WeightId::Layer { layer, role: scalar(2) },
                    rows,
                    input: range(0)?,
                    output: range(1)?,
                },
                self.operands,
                &mut sink,
            ),
            "native_qsa_attention" => {
                use super::native_qsa as qsa;
                let g = self.model.prompt().weights().geometry();
                self.model.native_qsa_attention_calls(
                    self.model.state()?.qsa_layer(layer / g.attention_interval).pool,
                    self.banks.iter_rows(), g.index_capacity().ok_or(gpu::Error::Bounds)?,
                    [range(0)?, range(1)?, range(2)?, range(3)?, range(4)?, range(5)?, range(6)?],
                    [role(qsa::chunks_key(1)?)?, role(qsa::MERGE_KEY)?, role(qsa::GATE_KEY)?],
                    Some(role(qsa::FWHT_KEY)?), &mut sink,
                )
            }

            "native_qsa_kv" => {
                use super::native_qsa as qsa;
                let input = qsa::KvInput {
                    rows,
                    key: range(0)?,
                    value: range(1)?,
                    steps: range(2)?,
                    positions: range(3)?,
                };
                let roles = [role(qsa::norm_rope_key(true))?, role(qsa::kv_append_key(true))?];
                self.model.native_qsa_kv_calls(&input,
                    self.model.state()?.qsa_layer(layer / self.model.prompt().weights().geometry().attention_interval).pool,
                    self.model.prompt().weights().tensor(layer, 22).map_err(|_| gpu::Error::Invalid)?.data,
                    self.banks.iter_rows(),
                    roles, Some(role(qsa::FWHT_KEY)?),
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
                self.model.native_qsa_index_calls(&input, self.banks.iter_rows(),
                    [role(qsa::SNAPSHOT_KEY)?, role(qsa::index_append_key(true))?, role(qsa::norm_rope_key(true))?],
                    self.operands, &mut sink)?;
                let g = self.model.prompt().weights().geometry();
                let ordinal = layer / g.attention_interval;
                let capacity = u64::from(g.index_capacity().ok_or(gpu::Error::Bounds)?);
                // Every bank's complete append precedes every row's score. The original
                // ScoreRows ABI selects that row's pooled/dead state in one fixed grid.
                let state = self.model.state()?.qsa_layer(ordinal).running;
                let blocks = u64::from(state.pooled_rows);
                let mut addresses = [0; 21];
                addresses[2..5].copy_from_slice(&[input.query.address(), input.steps.address(), input.scores.address()]);
                let offsets: [_; 8] = core::array::from_fn(|row| [64 + row * 8, 128 + row * 8]);
                let bindings: heapless::Vec<_, 8> = (0..rows).map(|row|
                    (self.banks.row(row).bank, row, 0, &offsets[row as usize][..])).collect();
                for row in 0..rows as usize {
                    let bank = self.banks.row(row as u32).bank;
                    addresses[5 + row] = bank.range(state.pooled, blocks * u64::from(g.idx_dim) * 4).map_err(|_| gpu::Error::Invalid)?.address();
                    addresses[13 + row] = bank.range(state.dead, u64::from(g.idx_dim) * 4).map_err(|_| gpu::Error::Invalid)?.address();
                }
                let score = self.model.recipe.launch_frame::<256>(self.model.recipe.entry(b"qsa_scores")?,
                    &[i64::from(rows), blocks as i64, 1, i64::from(rows)], &addresses)?;
                sink(Command::Kernel { role: (role(qsa::SCORES_KEY)?, None, &bindings, &[]), parameters: score.bytes(), grid: score.grid, block: score.block, shared: score.shared })?;
                let top = self.model.recipe.launch_frame::<256>(self.model.recipe.entry(b"qsa_topk")?,
                    &[i64::from(rows), blocks as i64, capacity as i64],
                    &[input.scores.address(), input.steps.address(), input.ids.address()])?;
                sink(Command::Kernel { role: (role(qsa::TOPK_KEY)?, Some(modelos_core::gpu::launch::Cluster { dimensions: [8, 1, 1] }), &[], &[]),
                    parameters: top.bytes(), grid: top.grid, block: top.block, shared: top.shared })?;
                Ok(())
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
                use crate::flash::native_gdn::{self as gdn, Groups, MAX_ROWS, AB_BYTES, CONV_BYTES, STEP_BYTES};
                use crate::flash::program::{RowPatch, RowValue::*};
                use gpu::Error;
                let model = self.model;
                let groups = self.banks;
                let operands = self.operands;
                let weights = model.prompt().weights();
                let g = weights.geometry();
                let tensor = |role, ne0, ne1, kind| {
                    let w = weights.tensor(layer, role).map_err(|_| Error::Invalid)?;
                    modelos_core::image::retained_range(
                        operands,
                        w.data,
                        u64::from(ne0) * u64::from(ne1) * if kind == 0 { 4 } else { 2 },
                    )
                };
                match scalar(8) {
                    0 => {
                        let role = role(gdn::CONV_KEY)?;
                        let channels = g.channels().ok_or(Error::Bounds)?;
                        let conv_weight = tensor(13, g.conv, channels, 0)?;
                        let (address, n) = model.state().map_err(|_| Error::Invalid)?
                            .gdn_layer(layer - layer / g.attention_interval);
                        let at = weights.state().map_err(|_| Error::Invalid)?.gdn_conv_offset;
                        let qkv = range(1)?;
                        let convolved = range(4)?;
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
                            let conv = Recipe::arguments::<CONV_BYTES>([
                                (8, state.address() + at),
                                (8, qkv.address() + u64::from(group.first) * u64::from(channels) * 4),
                                (8, conv_weight.address()),
                                (8, convolved.address() + u64::from(group.first) * u64::from(channels) * 4),
                                (4, u64::from(channels)), (4, u64::from(2 * g.hk)), (4, u64::from(g.eps.to_bits())),
                                (4, u64::from(row - group.first)), (1, u64::from(o[3].bytes != 0)),
                            ]);
                            sink(Command::Kernel { role: (role, None, &[(group.bank, row, 0, &[0])], &patches), parameters: conv.bytes(), grid: [channels / 128, 1, 1], block: [128, 1, 1], shared: 0 })?;
                        }
                    }
                    1 => {
                        let role = role(gdn::ab_key(rows)?)?;
                        let ab = Recipe::arguments::<AB_BYTES>([
                            (8, range(0)?.address()), (8, tensor(11, g.n, g.hv, 30)?.address()),
                            (8, tensor(12, g.n, g.hv, 30)?.address()), (8, tensor(15, g.hv, 1, 0)?.address()),
                            (8, tensor(16, g.hv, 1, 0)?.address()), (8, range(5)?.address()), (8, range(6)?.address()),
                            (4, u64::from(g.n)), (4, u64::from(g.hv)), (4, u64::from(rows)),
                        ]);
                        sink(Command::Kernel { role: (role, None, &[], &[]), parameters: ab.bytes(), grid: [g.hv, 1, 1], block: [64, 1, 1], shared: 0 })?;
                    }
                    2 => {
                        let keep = if o[3].bytes == 0 { None } else { Some(range(3)?) };
                        let role = role(gdn::step_key(keep.is_none(), false))?;
                        let channels = g.channels().ok_or(Error::Bounds)?;
                        let (address, n) = model.state().map_err(|_| Error::Invalid)?
                            .gdn_layer(layer - layer / g.attention_interval);
                        let bank = groups.primary();
                        let state = bank.range(address, n).map_err(|_| Error::Invalid)?;
                        // GdnGroups has no count guard. Supply a valid bank at every fixed
                        // grid.y entry; zero-width entries perform no recurrence or store.
                        let mut table = Groups { count: rows as i32, ..Groups::default() };
                        let offsets: [_; MAX_ROWS] = core::array::from_fn(|row| [112 + row * 8]);
                        let bindings: heapless::Vec<_, { MAX_ROWS + 1 }> = core::iter::once((bank, 0, 0, &[0][..]))
                            .chain((0..rows).map(|row| (groups.row(row).bank, row, 0, &offsets[row as usize][..]))).collect();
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
                        let step = Recipe::arguments::<STEP_BYTES>([
                            (8, state.address()), (8, range(4)?.address()), (4, u64::from(channels)),
                            (8, range(5)?.address()), (8, range(6)?.address()), (8, range(2)?.address()),
                            (8, tensor(14, g.s, 1, 0)?.address()), (4, u64::from(g.eps.to_bits())), (8, range(7)?.address()),
                            (4, u64::from(g.hk)), (4, u64::from(g.hv)), (4, u64::from(rows)),
                            (8, keep.map_or(0, |r| r.address())), (4, 0), (8, 0),
                        ].into_iter()
                            .chain(table.state.into_iter().chain(table.keep).map(|v| (8, v)))
                            .chain(table.first.into_iter().chain(table.rows).map(|v| (4, u64::from(v as u32))))
                            .chain([(4, u64::from(table.count as u32)), (4, 0)]));
                        sink(Command::Kernel { role: (role, None, &bindings, &patches[..rows.div_ceil(2) as usize]), parameters: step.bytes(), grid: [g.hv, rows, 1], block: [128, 4, 1], shared: 0 })?;
                    }
                    _ => return Err(Error::Invalid),
                }
                Ok(())
            }

            "mtp_projection" => {
                let g = self.model.prompt().weights().geometry();
                let factor = scalar(0);
                if factor != 1 && factor != g.hc {
                    return Err(gpu::Error::Invalid);
                }
                let bounds = range(7)?.sub(if factor == 1 { 0 } else { 8 }, 8);
                let rows = rows.checked_mul(factor).ok_or(gpu::Error::Bounds)?;
                let columns = scalar(1);
                let units = scalar(2);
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
                sink(Command::Kernel { role: (self.model.entry(self.registry, quantizer)?, None, &[], &[]), parameters: a.bytes(), grid: [rows, g.n.div_ceil(512), 1], block: [128, 1, 1], shared: 0 })?;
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
            "dense_mmq" => self.model.dense_calls(self.registry,
                &Dense {
                    rows: rows.checked_mul(scalar(0)).ok_or(gpu::Error::Bounds)?,
                    columns: scalar(1),
                    depth: scalar(2),
                    kind: scalar(3),
                    units: scalar(4),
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
            "ple" | "gdn" => {
                let weights = self.model.prompt().weights();
                let g = weights.geometry();
                let bank = self.banks.primary();
                let mut addresses = [0; 16];
                let count = if op == "ple" {
                    let d = u64::from(g.n) * u64::from(g.hc);
                    let (canonical, bytes) = self.model.state().map_err(|_| gpu::Error::Invalid)?.ple_history();
                    addresses[13] = bank.range(canonical, bytes).map_err(|_| gpu::Error::Invalid)?.address();
                    for (i, address) in addresses[9..12].iter_mut().enumerate() {
                        let w = weights.tensor(1, 34 + i as u32).map_err(|_| gpu::Error::Invalid)?;
                        *address = retained_range(self.operands, w.data, d * 4)?.address();
                    }
                    addresses[12] = retained_range(self.operands,
                        weights.state().map_err(|_| gpu::Error::Invalid)?.ple_conv, d * 8)?.address();
                    for (i, address) in addresses[14..].iter_mut().enumerate() {
                        *address = weights.tensor(1, 32 + i as u32).map_err(|_| gpu::Error::Invalid)?.data;
                    }
                    9
                } else {
                    let index = layer - layer / g.attention_interval;
                    let (canonical, bytes) = self.model.state().map_err(|_| gpu::Error::Invalid)?.gdn_layer(index);
                    addresses[13] = bank.range(canonical, bytes).map_err(|_| gpu::Error::Invalid)?.address();
                    addresses[14] = addresses[13] + weights.state().map_err(|_| gpu::Error::Invalid)?.gdn_conv_offset;
                    for (i, (n, k)) in [(g.channels().ok_or(gpu::Error::Bounds)?, g.conv), (g.s, 1), (g.hv, 1), (g.hv, 1)].into_iter().enumerate() {
                        let w = weights.tensor(layer, 13 + i as u32).map_err(|_| gpu::Error::Invalid)?;
                        addresses[9 + i] = retained_range(self.operands, w.data, u64::from(n) * u64::from(k) * 4)?.address();
                    }
                    9
                };
                for (i, address) in addresses[..count].iter_mut().enumerate() {
                    *address = range(i)?.address();
                }
                self.model.recipe.stage(op.as_bytes(), 0, |name| Ok(i64::from(
                    if name == b"eps" { g.eps.to_bits() } else { rows })),
                    &addresses[..if op == "ple" { 16 } else { 15 }], &mut |step, _| {
                    let modelos_core::gpu::program::Step::Kernel {
                        role, parameters, grid, block, shared,
                    } = step else { return Err(gpu::Error::Invalid) };
                    let role: &[u8; 8] = role.try_into().map_err(|_| gpu::Error::Invalid)?;
                    let index = u32::from_le_bytes(role[..4].try_into().unwrap());
                    let state = u32::from_le_bytes(role[4..].try_into().unwrap());
                    let offset = [state.wrapping_sub(1) as usize];
                    let bindings = [(bank, 0, 0, &offset[..])];
                    sink(Command::Kernel { role: (self.model.entry(self.registry, index)?, None, &bindings[..usize::from(state != 0)], &[]), parameters: parameters, grid: grid, block: block, shared: shared })
                })
            }
            "projection" => {
                let output = range(5)?;
                let offset = value(6);
                self.model.projection_calls(self.registry, &Projection {
                    weight: WeightId::Layer { layer, role: scalar(0) }, rows,
                    input_stride: scalar(1), output_stride: scalar(2),
                    input: if o[4].kind == Operand::CONSTANT {
                        Input::QuantizedF16 { input: range(3)?, scratch: range(7)? }
                    } else {
                        Input::Bf16 { high: range(3)?, low: Some(range(4)?) }
                    },
                    output: output.sub(offset, output.bytes() - offset),
                }, &mut sink)
            }

            "qsa" => {
                let p = Qsa {
                    layer,
                    rows,
                    head_positions: range(15)?,
                    bank: self.banks.primary(),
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
                sink(Command::Kernel { role: (self.model.entry(self.registry, ROUTE_KERNEL)?, None, &[], &[]), parameters: a.bytes(), grid: [rows.div_ceil(8), 1, 1], block: [256, 1, 1], shared: 0 })
            }
            "route_readback" if self.plans.get(layer as usize).is_some_and(|p| p.device_plan) => Ok(()),
            "route_readback" | "expert_input_readback" => {
                let (source, destination) = (range(0)?, range(1)?);
                sequence.copy(source.address(), destination.address(), source.bytes() as u32,
                    exchange.filter(|_| self.plans[layer as usize].resident && op == "route_readback").map(|cpu| cpu.h), None).map(|_| ())
            }

            "expert_groups" => {
                let p = &self.plans[layer as usize];
                p.groups.native_grouped_calls(self.registry, &p.work, &mut sink)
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
                    Command::Kernel { role: (model.entry(registry, 20)?, None, &[], &[]), parameters: a.bytes(), grid: [
                            (row * u64::from(g.ff))
                                .div_ceil(256)
                                .try_into()
                                .map_err(|_| gpu::Error::Bounds)?,
                            1,
                            1,
                        ], block: [256, 1, 1], shared: 0 },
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
                    sink(Command::Kernel { role: (model.entry(registry, 50 + (best - 32) / 32)?, None, &[], &[]), parameters: a.bytes(), grid: [1, 1, 1], block: [best, 1, 1], shared: 0 })?;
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
                let next = if value(8) != 0 {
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

                let g = model.prompt().weights().geometry();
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
                    sink(Command::Kernel { role: (model.entry(registry, 22)?, None, &[], &[]), parameters: a.bytes(), grid: [active_rows, 1, 1], block: [256, 1, 1], shared: 0 })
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
                        Command::Kernel { role: (model.entry(registry, 23)?, None, &[], &[]), parameters: a.bytes(), grid: [
                                (rows * u64::from(g.n / 4))
                                    .div_ceil(256)
                                    .try_into()
                                    .map_err(|_| gpu::Error::Bounds)?,
                                1,
                                1,
                            ], block: [256, 1, 1], shared: 0 },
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
                let next = if value(4) != 0 {
                    let delta = scalar(5);
                    Some(Next {
                        layer: layer.checked_add(delta).ok_or(gpu::Error::Invalid)?,
                        half: if scalar(6) == 0 { Half::Attention } else { Half::Ffn },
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
            _ => self.model.ordinary_calls(self.registry, op, layer, rows,
                &o.iter().map(|v| v.value).chain((op == "mapped_i32").then(|| o[1].bytes / 4)).collect::<heapless::Vec<_, 17>>(), self.operands, &mut sink),
        }
    }
}

#[cfg(test)]
#[path = "vocabulary_tests.rs"]
pub(super) mod tests;

#[cfg(test)]
#[path = "native_mtp_hc_tests.rs"]
mod mtp_hc_tests;

impl Model<'_> {
    /// Resolve model-owned operands; the Image supplies ordinary launches and their ABI.
    pub(in crate::flash) fn ordinary_calls(
        &self, registry: Registry<'_>, op: &str, layer: u32, rows: u32,
        o: &[u64], operands: &[&Mapping], sink: &mut dyn FnMut(Command<'_>) -> gpu::Result<()>,
    ) -> gpu::Result<()> {
        let weights = self.prompt().weights();
        let g = weights.geometry();
        let mut addresses = [0; 16];
        let (mut kind, mut row_bytes, mut previous, mut injected, mut count, mut elements) = (0, 0, 0, 0, 0, 0);
        let (mut columns, mut groups, mut factor, mut eps, mut normalized, mut separate) = (0, 1, 1, g.eps.to_bits(), 0, 0);
        let (stage, n) = match op {
            "native_embedding" | "embedding" => {
                let w = weights.global(0).map_err(|_| gpu::Error::Invalid)?;
                let block = (0..weights.blocks()).map(|i| weights.block(i))
                    .find(|b| b.kind == w.kind).ok_or(gpu::Error::Missing)?;
                kind = i64::from(w.kind);
                row_bytes = i64::from(g.n / block.elements) * i64::from(block.bytes);
                addresses[..4].copy_from_slice(&[retained_range(operands, w.native,
                    row_bytes as u64 * u64::from(w.ne1))?.address(),
                    o[if op == "embedding" { 2 } else { 0 }],
                    o[if op == "embedding" { 0 } else { 1 }],
                    if op == "embedding" { o[1] } else { 0 }]);
                (op, 4)
            }
            "native_mtp_hc" | "native_hc" | "native_head_mix" => {
                let head = op == "native_head_mix";
                let (base, inject_role) = if head { (1, None) } else if op == "native_hc" {
                    (o[0] as u32 * 4, Some(o[0] as u32 * 4 + 3))
                } else {
                    use mtp::tensor as W;
                    match o[0] {
                        0 => (W::HC_NORM, Some(W::ATTENTION_INJECT)),
                        1 => (W::FFN_NORM, Some(W::FFN_INJECT)),
                        2 => (W::MIXER_NORM, None),
                        _ => return Err(gpu::Error::Invalid),
                    }
                };
                let tensor = |role| {
                    let w = if head { weights.global(role) } else if op == "native_hc" {
                        weights.tensor(layer, role)
                    } else { weights.draft_tensor(role) }.map_err(|_| gpu::Error::Invalid)?;
                    retained_range(operands, w.data, u64::from(w.ne0) * u64::from(w.ne1)
                        * if w.kind == 0 { 4 } else { 2 }).map(|r| r.address())
                };
                if head {
                    addresses[..6].copy_from_slice(&[o[0], o[1], o[2], 0, o[3], o[4]]);
                } else {
                    addresses[..6].copy_from_slice(&o[2..8]);
                    previous = i64::from(o[1] != 0);
                    if previous != 0 { addresses[6..8].copy_from_slice(&o[8..10]); }
                    if inject_role.is_none() { addresses[3] = 0; }
                }
                addresses[8..11].copy_from_slice(&[tensor(base)?, tensor(base + 1)?, tensor(base + 2)?]);
                if let Some(role) = inject_role { addresses[11] = tensor(role)?; injected = 1; }
                ("native_hc", 12)
            }
            "mtp_hc" | "hc_read" | "hc_output" => {
                if op == "mtp_hc" {
                    separate = 1;
                    addresses[..15].copy_from_slice(&[o[0],o[4],o[5],o[6],o[7],o[8],o[9],0,o[10],0,0,o[1],o[2],o[3],0]);
                } else {
                    let output = op == "hc_output";
                    let offset = if output { 0 } else { 2 };
                    addresses[..11].copy_from_slice(&o[offset..offset+11]);
                    let base = if output { 1 } else { o[0] as u32 * 4 };
                    for i in 0..if output { 3 } else { 4 } {
                        addresses[11+i] = if output { weights.global(base+i as u32) }
                            else { weights.tensor(layer, base+i as u32) }.map_err(|_| gpu::Error::Invalid)?.data;
                    }
                    if !output { normalized = i64::from(o[1] != 0); injected = 1; }
                }
                ("hc_read", 15)
            }
            "mtp_rms" | "rms" => {
                addresses[..2].copy_from_slice(&o[..2]);
                columns = o[2] as i64;
                if op == "mtp_rms" { factor = o[3] as i64; groups = o[4] as i64; }
                else { eps = o[3] as u32; }
                ("mtp_rms", 2)
            }
            "mtp_identity" => { count = o[0] as i64; addresses[0] = o[1]; (op, 1) }
            "mapped_i32" => {
                addresses[..2].copy_from_slice(&o[..2]);
                elements = o[2] as i64;
                (op, 2)
            }
            "broadcast_streams" | "mtp_add" | "native_hc_write" => {
                addresses[..o.len()].copy_from_slice(o); (op, o.len())
            }
            _ => return Err(gpu::Error::Unsupported),
        };
        self.recipe.stage(stage.as_bytes(), 0, |name| Ok(match name {
            b"rows" => i64::from(rows), b"eps" => i64::from(eps),
            b"columns" => columns, b"groups" => groups, b"factor" => factor,
            b"kind" => kind, b"row_bytes" => row_bytes, b"previous" => previous,
            b"injected" => injected, b"normalized" => normalized, b"separate" => separate, b"count" => count, b"elements" => elements,
            _ => return Err(gpu::Error::Missing),
        }), &addresses[..n], &mut |step, _| {
            let modelos_core::gpu::program::Step::Kernel { role, parameters, grid, block, shared } = step
                else { return Err(gpu::Error::Invalid) };
            let index = u32::from_le_bytes(role.get(..4).ok_or(gpu::Error::Invalid)?.try_into().unwrap());
            sink(Command::Kernel { role: (self.entry(registry, index)?, None, &[], &[]),
                parameters, grid, block, shared })
        })
    }
}
