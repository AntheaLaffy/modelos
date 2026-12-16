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
    hc::{Half, Next, Write},
    linear::{Input, Projection, WeightId},
    mmq::{Dense, ProductBuffers},
    mtp,
    program::{Command, Registry},
    qsa::PositionRows, native_qsa,
    Model,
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
pub struct GroupPlan<'plan, 'a> {
    /// Resident results stay in VRAM; windows also plan their groups there.
    pub resident: bool,
    pub device_plan: bool,
    /// The retained group-plan storage, in coherent RAM or resident VRAM.
    pub table: MappedRange<'a>,
    pub routed: MappedRange<'a>,
    pub slots: MappedRange<'a>,
    /// Original fused GU/Q81 + down over the owner's already-published tables.
    /// The producer orders table writes before readers; retained sources and
    /// immutable assignments remain alive until all readers drain.
    pub groups: super::native_moe::GroupTables<'a>,
    pub mixed: MappedRange<'a>,
    pub hidden: MappedRange<'a>,
    /// Input download; layer ports are H, tables-ready, X at 3 * layer + 0..3.
    pub exchange: Option<MappedRange<'a>>,
    /// The policy published at this group's declared Join point.
    pub join: JoinPolicy<'plan>,
}

#[derive(Clone, Copy)]
pub struct PlanPlaces<'p, 'a> {
    places: &'p dyn Places,
    window: Option<(&'p super::runtime::NativeWindowFrame<'p>, super::runtime::Stage)>,
    pub(super) plans: &'p [GroupPlan<'p, 'a>],
}
impl<'p> PlanPlaces<'p, 'p> {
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
impl Places for PlanPlaces<'_, '_> {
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
    /// Each slot owns one contiguous group, in row order; together they cover the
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
    pub(super) fn iter_rows(self) -> impl Iterator<Item = BankGroup<'a>> + 'plan {
        self.groups.iter().flat_map(|group| (group.first..group.first + group.rows)
            .map(move |first| BankGroup { first, rows: 1, ..*group }))
    }
    pub(super) fn commit_rows(self) -> impl Iterator<Item = BankGroup<'a>> + 'plan {
        self.groups.iter().flat_map(|group| (group.first..group.first + group.rows)
            .map(move |first| BankGroup { first, rows: if first == group.first { group.rows } else { 0 }, ..*group }))
            .take(if self.commit_stride.is_some() { self.rows as usize } else { 1 })
    }
    pub(super) fn row_value(self, row: u32, value: usize, model: &Model<'_>) -> u64 {
        if value == 5 { return model.rotary().unwrap().cos; }
        if value == 6 { return model.rotary().unwrap().sin; }
        let index = self.groups.partition_point(|g| g.first <= row) - 1;
        let group = &self.groups[index];
        let active = u64::from(if row == group.first { group.rows } else { 0 });
        let next = self.groups.get(index + 1).filter(|g| g.first == row + 1).map_or(0, |g| u64::from(g.rows));
        [u64::from(group.first), u64::from(row - group.first), active,
            active | (next << 32), u64::from(row == group.first)][value]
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
    pub(super) plans: &'plan [GroupPlan<'plan, 'a>],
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
        let role = |index| self.registry.role(self.model.prompt.program_role(index));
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
            if self.plans.first().is_some_and(|p| p.device_plan) {
                sequence.wait_external(2)?;
            }
        }
        if op == "expert_groups" {
            let p = self.plans.get(layer as usize).ok_or(gpu::Error::Missing)?;
            if !p.device_plan { sequence.wait_external(3 * layer as usize + 1)?; }
        }
        if matches!(op, "native_combine" | "combine") {
            if exchange.is_some() { sequence.wait_external(3 * layer as usize + 2)?; }
        }
        let ranges = self.model.slot_schema(0).ranges();
        let mut sink = |call: Command<'_>| {
            let Command::Kernel { role: (entry, cluster, state, patches), parameters, grid, block, shared } = call else {
                return Err(gpu::Error::Invalid);
            };
            sequence.kernel(entry.resources(), entry.template(), parameters, grid, block, shared, cluster, entry.vendor)?;
            for &(bank, first, i, offsets) in state {
                let schema = self.model.slot_schema(bank.selected());
                for &offset in offsets.iter().filter(|_| schema.ranges() != 0) {
                    let (_, base, _) = schema.range(i);
                    sequence.argument(offset, (1 + first * (schema.ranges() + 7) + i) as u16, base, 1)?;
                }
            }
            for p in patches {
                sequence.argument(p.offset, (1 + p.row * (ranges + 7) + ranges + p.value as u32) as u16,
                    self.banks.row_value(p.row, p.value as usize, self.model) * p.scale, p.scale)?;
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
                    self.model.state().draft_pool(),
                    w.draft_tensor(mtp::tensor::KEY_NORM).map_err(|_| gpu::Error::Invalid)?.data,
                    [BankGroup::new(self.banks.primary(), 0, rows)],
                    [role(qsa::NORM_ROPE_KEY)?, role(qsa::KV_APPEND_KEY)?],
                    if rotate { Some(role(qsa::FWHT_KEY)?) } else { None },
                    self.operands, &mut sink,
                )
            }
            "native_mtp_attention" => {
                let w = self.model.prompt().weights();
                let g = self.model.prompt().weights().geometry();
                let options = w.draft_options().ok_or(gpu::Error::Missing)?;
                let s = self.model.state().draft_pool();
                let n = u64::from(g.heads) * u64::from(g.head_dim) * 4;
                let query_gate = range(1)?.head(n * 2);
                let positions = range(2)?.head(u64::from(g.heads) * 4);
                let query = range(3)?.head(n);
                // Every entry is resolved before any descriptor is emitted.
                let norm_role = role(native_qsa::NORM_ROPE_KEY)?;
                let chunk_role = role(native_qsa::CHUNKS_KEY)?;
                let merge_role = role(native_qsa::MERGE_KEY)?;
                let gate_role = role(native_qsa::GATE_KEY)?;
                let fwht_role = if options.rotate_cache {
                    Some(role(native_qsa::FWHT_KEY)?)
                } else {
                    None
                };
                let weight = w.draft_tensor(super::mtp::tensor::QUERY_NORM).map_err(|_| gpu::Error::Invalid)?;
                let norm = self.model.native_qsa_norm(weight.data, g.heads, 2 * g.head_dim,
                    [query_gate.address(), query.address(), positions.address()], self.operands)?;
                sink(Command::Kernel { role: (norm_role, None, &[], &native_qsa::ROTARY), parameters: norm.bytes(), grid: norm.grid, block: norm.block, shared: norm.shared })?;
                if let Some(role) = fwht_role {
                    let a = self.model.recipe.launch_frame::<256>(self.model.recipe.entry(b"qsa_fwht")?,
                        &[i64::from(g.heads)], &[query.address(), query.address()])?;
                    sink(Command::Kernel { role: (role, None, &[], &[]), parameters: a.bytes(), grid: a.grid, block: a.block, shared: a.shared })?;
                }
                self.model.native_qsa_attention_calls(
                    s, [BankGroup::new(self.banks.primary(), 0, 1)], scalar(0),
                    [query, query_gate, range(4)?, range(5)?, range(6)?, range(7)?, range(8)?],
                    [chunk_role, merge_role, gate_role], fwht_role, &mut sink,
                )
            }
            "native_mtp_head_tail" => {
                let w = self.model.prompt().weights();
                let vocab = w.global(6 + mtp::tensor::FRONT_COUNT * u32::from(w.draft_options().is_some()))
                    .map_err(|_| gpu::Error::Invalid)?;
                let vocabulary = retained_range(self.operands, vocab.data, u64::from(vocab.ne0) * 4)?;
                self.model.recipe.stage(op.as_bytes(), 0, |name| Ok(i64::from(match name {
                    b"rows" => rows, b"vocab" => vocab.ne0, b"row" => scalar(0),
                    _ => return Err(gpu::Error::Missing),
                })), &[range(1)?.address(), range(2)?.address(), range(3)?.address(), range(4)?.address(),
                    vocabulary.address(), range(5)?.address(), range(6)?.address(), range(7)?.address(),
                    range(8)?.address(), range(9)?.address(), range(10)?.address()],
                    (&|_| (0, 0), &[]), &mut |step, _| {
                    let gpu::program::Step::Kernel { role, parameters, grid, block, shared } = step else { return Err(gpu::Error::Invalid) };
                    sink(Command::Kernel { role: (self.registry.role(role)?, None, &[], &[]), parameters, grid, block, shared })
                })
            }
            "native_expert_input" => {
                if let Some(cpu) = exchange.filter(|_| !self.plans[layer as usize].resident) {
                    let g = self.model.prompt().weights().geometry();
                    let bytes = u64::from(rows) * u64::from(g.n) * 4;
                    sequence.copy(
                        range(0)?.address(),
                        cpu.address(),
                        u32::try_from(bytes).map_err(|_| gpu::Error::Bounds)?,
                        Some(3 * layer as usize), None,
                    )?;
                }
                Ok(())
            }
            "native_expert_quantize" => {
                let elements = scalar(2) * rows;
                let args = Recipe::arguments::<256>([
                    (8, range(0)?.address()), (8, range(1)?.address()), (8, u64::from(elements)),
                ]);
                sink(Command::Kernel { role: (role(super::native_moe::EXPERT_QUANTIZE_KEY)?, None, &[], &[]), parameters: args.bytes(), grid: [elements.div_ceil(256), 1, 1], block: [256, 1, 1], shared: 0 })
            }
            "native_combine" => {
                let g = self.model.prompt().weights().geometry();
                let args = Recipe::arguments::<256>([
                    (8, range(0)?.address()), (8, range(1)?.address()),
                    (8, range(2)?.address()), (8, range(3)?.address()), (8, u64::from(g.n / 4)),
                ]);
                let key = super::native_moe::combine_role(self.model.prompt(), &g)?;
                sink(Command::Kernel { role: (role(key)?, None, &[], &[]), parameters: args.bytes(), grid: [(g.n / 4).div_ceil(128), rows, 1], block: [128, 1, 1], shared: 0 })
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
                );
                sink(Command::Kernel { role: (role(super::native_mmvq::INTERLEAVE_KEY)?, None, &[], &[]), parameters: (i.parameters()).bytes(), grid: [i.elements.div_ceil(256), 1, 1], block: [256, 1, 1], shared: 0 })
            }
            "native_mmvq" => {
                use super::native_mmvq::{q8_bytes, Interleave, Dot};
                use gpu::Error;
                let weight_id = match scalar(4) {
                    0 => WeightId::Layer { layer, role: scalar(3) },
                    1 => WeightId::Global { role: scalar(3) },
                    _ => return Err(Error::Invalid),
                };
                let (input, output) = (range(0)?, range(2)?);
                let interleaved = if o[1].bytes == 0 { None } else { Some(range(1)?) };
                let weights = self.model.prompt().weights();
                let w = match weight_id {
                    WeightId::Layer { layer, role } => weights.tensor(layer, role),
                    WeightId::Global { role } => weights.global(role),
                }
                .map_err(|_| Error::Invalid)?;
                let selection = self.model.prompt()
                    .native_mmvq_for(w.kind, w.ne0, rows, w.ne1)
                    .ok_or(Error::Missing)?;
                let role = self.registry.role(self.model.prompt.program_role(selection.kernel))?;
                let block = (0..weights.blocks())
                    .map(|i| weights.block(i))
                    .find(|b| b.kind == w.kind)
                    .ok_or(Error::Missing)?;
                let weight = modelos_core::image::retained_range(
                    self.operands,
                    w.native,
                    u64::from(w.ne0 / block.elements) * u64::from(w.ne1) * u64::from(block.bytes),
                )?;
                let input = input.head(q8_bytes(w.ne0 * rows));
                let output = output.head(u64::from(rows) * u64::from(w.ne1) * 4);

                let interleave = if selection.layout >= 2 && rows > 1 {
                    let r = interleaved.ok_or(Error::Missing)?;
                    Some(Interleave::new(input.address(), r.address(), w.ne0, rows))
                } else {
                    None
                };

                let parameters = selection.parameters(
                    Dot {
                        weights: weight.address(),
                        input: input.address(),
                        output: output.address(),
                        inputs: w.ne0,
                        outputs: w.ne1,
                    },
                    interleave.as_ref(),
                )?;
                sink(
                    Command::Kernel { role: (role, None, &[], &[]), parameters: parameters.bytes(), grid: selection.grid, block: selection.block, shared: 0 },
                )
            }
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
            "native_mtp_experts" => {
                // The GPU router supplies ten distinct IDs per token in 0..512.
                // Its publication precedes these calls; mappings stay retained
                // through the Step. Counts has two int32 slots: groups and hits.
                let w = self.model.prompt().weights().global(4 + 3 + mtp::tensor::COUNT)?;
                let pool = retained_range(self.operands, w.data, u64::from(w.ne0))?;
                self.model.recipe.stage(b"native_mtp_experts", 0, |_| Ok(i64::from(rows)), &[
                    range(1)?.address(), pool.address(), range(2)?.address(), range(3)?.address(), range(4)?.address(),
                    range(6)?.address(), range(5)?.address(), range(0)?.address(), range(7)?.address(), range(8)?.address(),
                    range(9)?.address(), range(10)?.address(),
                ], (&|_| (0, 0), &[]), &mut |step, _| {
                    let gpu::program::Step::Kernel { role, parameters, grid, block, shared } = step else { return Err(gpu::Error::Invalid) };
                    sink(Command::Kernel { role: (self.registry.role(role)?, None, &[], &[]), parameters, grid, block, shared })
                })
            }
            "native_router" => {
                let (logits, ids, weights) = (range(0)?, range(1)?, range(2)?);
                let g = self.model.prompt().weights().geometry();
                // The 256-expert, top-8 router always takes the row count.
                let topk = g.experts == 256 && g.top_k == 8;
                let entry = if topk {
                    role(self.model.prompt().find(&["route_topk"]).ok_or(gpu::Error::Missing)?)?
                } else {
                    role(if rows == 1 { 263 } else { 264 })?
                };
                let args = Recipe::arguments::<256>([
                    (8, logits.address()), (8, ids.address()), (8, weights.address()),
                ].into_iter().chain((topk || rows > 1).then_some((4, u64::from(rows)))));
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
                    self.model.state().qsa_layer(layer / g.attention_interval).pool,
                    self.banks.iter_rows(), g.index_capacity().ok_or(gpu::Error::Bounds)?,
                    [range(0)?, range(1)?, range(2)?, range(3)?, range(4)?, range(5)?, range(6)?],
                    [role(qsa::CHUNKS_KEY)?, role(qsa::MERGE_KEY)?, role(qsa::GATE_KEY)?],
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
                let roles = [role(qsa::NORM_ROPE_KEY)?, role(qsa::KV_APPEND_KEY)?];
                self.model.native_qsa_kv_calls(&input,
                    self.model.state().qsa_layer(layer / self.model.prompt().weights().geometry().attention_interval).pool,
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
                    [role(qsa::NORM_ROPE_KEY)?, role(qsa::FWHT_KEY)?],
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
                    [role(qsa::SNAPSHOT_KEY)?, role(qsa::INDEX_APPEND_KEY)?, role(qsa::NORM_ROPE_KEY)?],
                    self.operands, &mut sink)?;
                let g = self.model.prompt().weights().geometry();
                let ordinal = layer / g.attention_interval;
                let capacity = u64::from(g.index_capacity().ok_or(gpu::Error::Bounds)?);
                // Every bank's complete append precedes every row's score. The original
                // ScoreRows ABI selects that row's pooled/dead state in one fixed grid.
                let state = self.model.state().qsa_layer(ordinal).running;
                let blocks = u64::from(state.pooled_rows);
                let mut addresses = [0; 21];
                addresses[2..5].copy_from_slice(&[input.query.address(), input.steps.address(), input.scores.address()]);
                let offsets: [_; 8] = core::array::from_fn(|row| [64 + row * 8, 128 + row * 8]);
                let bindings: heapless::Vec<_, 8> = self.banks.iter_rows().map(|g|
                    (g.bank, g.first, 0, &offsets[g.first as usize][..])).collect();
                for group in self.banks.iter_rows() {
                    let (row, bank) = (group.first as usize, group.bank);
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
                use gpu::Error;
                let [records, qkv, convolved, gate, beta] = [0, 1, 2, 3, 4].map(range);
                let (records, qkv, convolved, gate, beta) = (records?, qkv?, convolved?, gate?, beta?);
                let g = self.model.prompt().weights().geometry();
                let channels = g.channels().ok_or(Error::Bounds)?;
                for group in self.banks.commit_rows() {
                    let records = self.banks.commit_record(&group, records).head((u64::from(group.rows) + 2) * 4);
                    let w = self.model.prompt().weights();
                    let (canonical, bytes) = self.model.state().gdn_layer(layer - layer / g.attention_interval);
                    let state = group.bank.range(canonical, bytes).map_err(|_| Error::Invalid)?;
                    let offset = w.state().map_err(|_| Error::Invalid)?.gdn_conv_offset;
                    let recurrent = u64::from(g.hv) * u64::from(g.s) * u64::from(g.s) * 4;
                    let history_bytes = u64::from(channels) * u64::from(g.conv - 1) * 4;
                    let history = state.sub(offset, history_bytes);
                    let recurrence = state.sub(0, recurrent);
                    let qkv = group.slice(qkv, u64::from(channels) * 4);
                    let h = group.slice(convolved, u64::from(channels) * 4);
                    let gate = group.slice(gate, u64::from(g.hv) * 4);
                    let beta = group.slice(beta, u64::from(g.hv) * 4);

                    self.record_recipe(op, sequence, |_| Ok(0), &[
                        history.address(), qkv.address(), records.address(), recurrence.address(),
                        h.address(), gate.address(), beta.address(),
                    ], &[], &[
                        self.bank_port(group.bank, group.first, 0), (0, 0), (0, 0),
                        self.bank_port(group.bank, group.first, 0),
                    ])?;
                }
                Ok(())
            }
            "native_qsa_commit" => {
                use gpu::Error;
                let (records, key, snapshot) = (range(0)?, range(1)?, range(2)?);
                let w = self.model.prompt().weights();
                let g = w.geometry();
                let s = self.model.state().qsa_layer(layer / g.attention_interval);
                let width = u64::from(g.idx_dim);
                let tail_bytes = u64::from(s.index_block - 1) * width * 4;
                let t = w.tensor(layer, 25).map_err(|_| Error::Invalid)?;
                let gamma = modelos_core::image::retained_range(self.operands, t.data, width * 4)?;
                let rot = self.model.rotary().map_err(|_| Error::Invalid)?;
                for group in self.banks.commit_rows() {
                    let records = self.banks.commit_record(&group, records).head((u64::from(group.rows) + 2) * 4);
                    let tail = group.bank.range(s.running.tail, tail_bytes).map_err(|_| Error::Invalid)?;
                    let dead = group.bank.range(s.running.dead, width * 4).map_err(|_| Error::Invalid)?;
                    let pooled = group.bank.range(s.running.pooled, u64::from(s.running.pooled_rows) * width * 4)
                        .map_err(|_| Error::Invalid)?;
                    let block_positions = group.bank.range(s.running.block_position, 4).map_err(|_| Error::Invalid)?;
                    let key = group.slice(key, width * 4);
                    let snapshot = snapshot.sub(u64::from(group.first) * tail_bytes, tail_bytes);
                    let port = |value: super::program::RowValue| {
                        let ranges = self.model.slot_schema(0).ranges();
                        ((1 + group.first * (ranges + 7) + ranges + value as u32) as u16,
                            self.banks.row_value(group.first, value as usize, self.model))
                    };
                    self.record_recipe(op, sequence, |name| Ok(match name {
                        b"rows" => i64::from(group.rows),
                        b"active_rows" => self.banks.row_value(group.first, super::program::RowValue::ActiveRows as usize, self.model) as i64,
                        b"active" => i64::from(group.rows != 0), b"eps" => i64::from(g.eps.to_bits()),
                        b"max_cells" => i64::from(s.running.max_cells), b"theta" => i64::from(rot.theta_scale),
                        b"frequency" => i64::from(rot.freq_scale), b"corr_low" => i64::from(rot.corr_low),
                        b"corr_high" => i64::from(rot.corr_high), b"extrapolation" => i64::from(rot.ext_factor),
                        b"magnitude" => i64::from(rot.attn_factor), b"max_pos" => i64::from(rot.max_pos),
                        _ => return Err(gpu::Error::Missing),
                    }), &[key.address(), records.address(), gamma.address(), snapshot.address(),
                        tail.address(), dead.address(), pooled.address(), block_positions.address(), rot.cos, rot.sin],
                        &[("active_rows", port(super::program::RowValue::ActiveRows)), ("active", port(super::program::RowValue::Active))],
                        &[(0, 0), (0, 0), (0, 0), (0, 0),
                            self.bank_port(group.bank, group.first, 0), self.bank_port(group.bank, group.first, 0),
                            self.bank_port(group.bank, group.first, 0), self.bank_port(group.bank, group.first, 0),
                            ((1 + self.model.slot_schema(0).ranges() + super::program::RowValue::Cos as u32) as u16, rot.cos),
                            ((1 + self.model.slot_schema(0).ranges() + super::program::RowValue::Sin as u32) as u16, rot.sin)])?;
                }
                Ok(())
            }
            "native_ple_commit" => {
                use gpu::Error;
                let (records, snapshots) = (range(0)?, range(1)?);
                for group in self.banks.commit_rows() {
                    let records = self.banks.commit_record(&group, records).head((u64::from(group.rows) + 2) * 4);
                    let (canonical, bytes) = self.model.state().ple_history();
                    let history = group.bank.range(canonical, bytes).map_err(|_| Error::Invalid)?;
                    let snapshots = group.slice(snapshots, bytes);

                    self.record_recipe(op, sequence, |name| match name {
                        b"elements" => Ok((bytes / 4) as i64), _ => Err(gpu::Error::Missing),
                    }, &[history.address(), snapshots.address(), records.address()], &[],
                        &[self.bank_port(group.bank, group.first, 0)])?;
                }
                Ok(())
            }
            "native_gdn_phase" => {
                use super::program::RowValue;
                let w = self.model.prompt().weights();
                let g = w.geometry();
                let channels = g.channels().ok_or(gpu::Error::Bounds)?;
                let tensor = |role, elements, width| {
                    let t = w.tensor(layer, role).map_err(|_| gpu::Error::Invalid)?;
                    retained_range(self.operands, t.data, u64::from(elements) * width).map(|r| r.address())
                };
                let (address, bytes) = self.model.state().gdn_layer(layer - layer / g.attention_interval);
                let at = w.state().map_err(|_| gpu::Error::Invalid)?.gdn_conv_offset;
                let bank = self.banks.primary();
                let mut addresses = [0; 24];
                addresses[..16].copy_from_slice(&[
                    0, range(1)?.address(), tensor(13, g.conv * channels, 4)?, range(4)?.address(),
                    range(0)?.address(), tensor(11, g.n*g.hv, 2)?, tensor(12, g.n*g.hv, 2)?,
                    tensor(15, g.hv, 4)?, tensor(16, g.hv, 4)?, range(5)?.address(), range(6)?.address(),
                    bank.range(address, bytes).map_err(|_| gpu::Error::Invalid)?.address(),
                    range(2)?.address(), tensor(14, g.s, 4)?, range(7)?.address(),
                    if o[3].bytes == 0 { 0 } else { range(3)?.address() },
                ]);
                let mut bindings = [(0, 0); 24];
                bindings[11] = self.bank_port(bank, 0, 0);
                for group in self.banks.iter_rows() {
                    let row = group.first;
                    addresses[16 + row as usize] = group.bank.range(address, bytes).map_err(|_| gpu::Error::Invalid)?.address();
                    bindings[16 + row as usize] = self.bank_port(group.bank, row, 0);
                }
                for group in self.banks.groups() {
                  for row in group.first..group.first + group.rows {
                    addresses[0] = group.bank.range(address, bytes).map_err(|_| gpu::Error::Invalid)?.address() + at;
                    bindings[0] = self.bank_port(group.bank, row, 0);
                    let port = |r, value: RowValue| ((1 + r * (self.model.slot_schema(0).ranges() + 7)
                        + self.model.slot_schema(0).ranges() + value as u32) as u16,
                        self.banks.row_value(r, value as usize, self.model));
                    self.record_recipe(op, sequence, |name| Ok(match name {
                        b"rows" => i64::from(rows), b"phase" => i64::from(scalar(8)), b"row" => i64::from(row),
                        b"first" => i64::from(group.first), b"local" => i64::from(row - group.first),
                        b"keep" => i64::from(o[3].bytes != 0),
                        b"pair0" => self.banks.row_value(0, RowValue::PairRows as usize, self.model) as i64,
                        b"pair1" => if rows > 2 { self.banks.row_value(2, RowValue::PairRows as usize, self.model) as i64 } else { 0 },
                        b"pair2" => if rows > 4 { self.banks.row_value(4, RowValue::PairRows as usize, self.model) as i64 } else { 0 },
                        b"pair3" => if rows > 6 { self.banks.row_value(6, RowValue::PairRows as usize, self.model) as i64 } else { 0 },
                        _ => return Err(gpu::Error::Missing),
                    }), &addresses, &[("first", port(row, RowValue::First)), ("local", port(row, RowValue::Local)),
                        ("pair0", port(0, RowValue::PairRows)), ("pair1", port(2, RowValue::PairRows)),
                        ("pair2", port(4, RowValue::PairRows)), ("pair3", port(6, RowValue::PairRows))], &bindings)?;
                  }
                }
                Ok(())
            }

            "mtp_projection" => {
                let g = self.model.prompt().weights().geometry();
                let factor = scalar(0);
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
                let input = range(4)?.head(u64::from(rows) * u64::from(g.n) * 4);
                let quantized = buffers.quantized.head(u64::from(rows) * u64::from(g.n).div_ceil(512) * 4 * 144 + 128 * 144);
                self.model.recipe.stage(b"mtp_quantize", 0, |_| Ok(i64::from(rows)),
                    &[input.address(), quantized.address()], (&|_| (0, 0), &[]), &mut |step, _| {
                    let gpu::program::Step::Kernel { role, parameters, grid, block, shared } = step else { return Err(gpu::Error::Invalid) };
                    sink(Command::Kernel { role: (self.registry.role(role)?, None, &[], &[]), parameters, grid, block, shared })
                })?;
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
                use gpu::Error;
                let input = range(0)?;
                let residual = range(1)?;
                let key = range(2)?;
                let value = range(3)?;
                let key_norm = range(4)?;
                let normalized = range(5)?;
                let gate = range(6)?;
                let gated = range(7)?;
                let conv = range(8)?;
                let snapshots = range(9)?;
                let w = self.model.prompt().weights();
                let g = self.model.prompt().weights().geometry();
                let n = u64::from(g.n);
                let d = n * u64::from(g.hc);

                let norm = |role| {
                    let t = w.tensor(1, role).map_err(|_| Error::Invalid)?;
                    modelos_core::image::retained_range(self.operands, t.data, d * 4)
                };
                let norms = [norm(34)?, norm(35)?, norm(36)?];
                let conv_weight = modelos_core::image::retained_range(
                    self.operands,
                    w.state().map_err(|_| Error::Invalid)?.ple_conv,
                    d * 4 * 2,
                )?;
                let (canonical, history_bytes) = self.model.state().ple_history();
                let projections = [32, 33].map(|role| {
                    let t = w.tensor(1, role).map_err(|_| Error::Invalid)?;
                    modelos_core::image::retained_range(self.operands, t.data,
                        u64::from(t.ne0) * u64::from(t.ne1.max(1)) * 2)
                });
                let projection_weights = [projections[0]?, projections[1]?];
                for (row, bank) in self.banks.iter_rows().map(|group| (u64::from(group.first), group.bank)) {
                    let history = bank.range(canonical, history_bytes).map_err(|_| Error::Invalid)?;
                    self.record_recipe(op, sequence, |name| Ok(match name {
                        b"rows" => i64::from(rows), b"row" => row as i64,
                        _ => return Err(Error::Missing),
                    }), &[
                        key.address() + row * d * 4, residual.address() + row * d * 4,
                        value.address() + row * n * 4, key_norm.address(),
                        normalized.address(), gate.address(), gated.address(), conv.address(),
                        snapshots.address() + row * history_bytes,
                        norms[0].address(), norms[1].address(), norms[2].address(),
                        conv_weight.address(), history.address(), input.address(),
                        projection_weights[0].address(), projection_weights[1].address(),
                        key.address(), value.address(),
                    ], &[], &{
                        let mut bindings = [(0, 0); 19];
                        bindings[13] = self.bank_port(bank, row as u32, 0);
                        bindings
                    })?;

                }
                Ok(())
            }
            "ple" | "gdn" => {
                let weights = self.model.prompt().weights();
                let g = weights.geometry();
                let bank = self.banks.primary();
                let mut addresses = [0; 16];
                let count = if op == "ple" {
                    let d = u64::from(g.n) * u64::from(g.hc);
                    let (canonical, bytes) = self.model.state().ple_history();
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
                    let (canonical, bytes) = self.model.state().gdn_layer(index);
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
                let mut bindings = [(0, 0); 16];
                bindings[13] = self.bank_port(bank, 0, 0);
                if op == "gdn" { bindings[14] = bindings[13]; }
                self.record_recipe(op, sequence, |name| Ok(i64::from(
                    if name == b"eps" { g.eps.to_bits() } else { rows })),
                    &addresses[..if op == "ple" { 16 } else { 15 }], &[], &bindings)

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
                let bank = self.banks.primary();
                let head_positions = range(15)?;
                let g = self.model.prompt().weights().geometry();
                // Shapes come from this Image's admitted geometry and original
                // kernel registry. Operand extents below are checked against the same
                // state schema and retained mappings, without a model-size whitelist.
                let state = self.model.state().qsa_layer(layer / g.attention_interval);
                let index = state.running;
                let kv = state.pool;
                let cap = g.index_capacity().ok_or(gpu::Error::Bounds)?;
                let steps = self.positions.ok_or(gpu::Error::Missing)?.mapped.head(u64::from(rows) * 16);
                let row = u64::from(rows);
                let qz = g.heads * g.head_dim;
                let kvw = g.kv_heads * g.head_dim;
                let iq = g.idx_heads * g.idx_dim;
                let matrix =
                    |r, cols, bytes| MappedRange::head(r, row * u64::from(cols) * bytes);
                let mixed = matrix(range(0)?, g.n, 2);
                let mixed_bf = matrix(range(1)?, g.n, 2);
                let low = Some(matrix(range(2)?, g.n, 2));
                let kc = matrix(range(3)?, kvw, 4);
                let vc = matrix(range(4)?, kvw, 4);
                let qf = matrix(range(5)?, 2 * qz, 4);
                let q = matrix(range(6)?, qz, 4);
                let idx = matrix(range(7)?, g.idx_dim, 4);
                let qi = matrix(range(8)?, iq, 4);
                let scores = range(9)?
                    .head(256 * u64::from(index.pooled_rows) * 4);
                let ids = matrix(range(10)?, cap, 4);
                let attn = matrix(range(11)?, qz, 4);
                let ah = matrix(range(12)?, qz, 2);
                let out = matrix(range(13)?, g.n, 4);
                let pool_bytes = u64::from(kv.physical_slots) * u64::from(kv.page_size) * u64::from(g.kv_heads) * u64::from(g.head_dim);
                let pool = [
                    bank.range(kv.key, pool_bytes).map_err(|_| gpu::Error::Invalid)?,
                    bank.range(kv.value, pool_bytes).map_err(|_| gpu::Error::Invalid)?,
                    bank.range(kv.key_scale, pool_bytes / 32).map_err(|_| gpu::Error::Invalid)?,
                    bank.range(kv.value_scale, pool_bytes / 32).map_err(|_| gpu::Error::Invalid)?,
                    bank.range(index.dead, u64::from(g.idx_dim) * 4).map_err(|_| gpu::Error::Invalid)?,
                    bank.range(
                        index.pooled,
                        u64::from(index.pooled_rows) * u64::from(g.idx_dim) * 4,
                    ).map_err(|_| gpu::Error::Invalid)?,
                ];
                let pages = bank.range(kv.page_table_va, u64::from(kv.logical_pages) * 4).map_err(|_| gpu::Error::Invalid)?;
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
                let scratch = range(14)?;
                let native = |input| Input::QuantizedF16 {
                    input,
                    scratch,
                };
                let bf = || Input::Bf16 {
                    high: mixed_bf,
                    low,
                };
                for proj in [
                    projection(18, g.n, kvw, native(mixed), kc),
                    projection(19, g.n, kvw, native(mixed), vc),
                    projection(17, g.n, 2 * qz, native(mixed), qf),
                    projection(23, g.n, g.idx_dim, bf(), idx),
                    projection(24, g.n, iq, bf(), qi),
                ] {
                    self.model.projection_calls(self.registry, &proj, &mut sink)?;
                }
                let capacity = head_positions.bytes() / (u64::from(g.heads + g.kv_heads + g.idx_heads) * 4);
                let query_positions = head_positions.head(capacity * u64::from(g.heads) * 4);
                let key_offset = query_positions.bytes();
                let key_positions = head_positions.sub(key_offset, capacity * u64::from(g.kv_heads) * 4);
                let index_positions = head_positions.sub(key_offset + key_positions.bytes(), capacity * u64::from(g.idx_heads) * 4);
                let norm = role(native_qsa::NORM_ROPE_KEY)?;
                let fwht_role = role(native_qsa::FWHT_KEY)?;
                self.model.native_qsa_kv_calls(&native_qsa::KvInput {
                    rows, key: kc, value: vc, positions: key_positions, steps,
                }, kv, self.model.prompt().weights().tensor(layer, 22).map_err(|_| gpu::Error::Invalid)?.data,
                    [BankGroup::new(bank, 0, rows)],
                    [norm, role(native_qsa::KV_APPEND_KEY)?], Some(fwht_role), self.operands, &mut sink)?;
                self.model.native_qsa_query_calls(&native_qsa::QueryInput {
                    layer, rows, query_gate: qf, positions: query_positions, output: q,
                }, [norm, fwht_role], self.operands, &mut sink)?;
                self.model.native_qsa_index_calls(&native_qsa::IndexInput {
                    layer, rows, key: idx, query: qi, steps,
                    positions: index_positions, snapshot: scratch, scores, ids,
                }, [BankGroup::new(bank, 0, rows)],
                    [role(native_qsa::SNAPSHOT_KEY)?, role(native_qsa::INDEX_APPEND_KEY)?, norm], self.operands, &mut sink)?;
                for t0 in (0..rows).step_by(256) {
                    let nq = (rows - t0).min(256);
                    let query = qi.address() + u64::from(t0) * u64::from(iq) * 4;
                    let table = steps.address() + u64::from(t0) * 16;
                    let ids = ids.address() + u64::from(t0) * u64::from(cap) * 4;
                    let reach = index.pooled_rows.min(self.positions.unwrap().score_reach());
                    let shared = (16 * (iq + 4) + 32 * (g.idx_dim + 4)) * 4;
                    let a = Recipe::arguments::<256>([
                        (8, pool[5].address()), (8, query), (8, table), (8, u64::from(nq)),
                        (8, u64::from(index.pooled_rows)), (8, u64::from(reach)), (8, scores.address()),
                    ]);
                    sink(Command::Kernel { role: (self.registry.role(self.model.prompt.program_role(40))?, None, &[(bank, 0, 0, &[0])], &[]), parameters: a.bytes(), grid: [reach.div_ceil(128), nq.div_ceil(16), 1], block: [128, 1, 1], shared })?;
                    let a = Recipe::arguments::<256>([
                        (8, pool[4].address()), (8, query), (8, table), (8, u64::from(index.pooled_rows)),
                        (8, scores.address()),
                    ]);
                    sink(Command::Kernel { role: (self.registry.role(self.model.prompt.program_role(41))?, None, &[(bank, 0, 0, &[0])], &[]), parameters: a.bytes(), grid: [nq, 1, 1], block: [32, 1, 1], shared: 0 })?;
                    let a = Recipe::arguments::<256>([
                        (8, scores.address()), (8, table), (8, u64::from(index.pooled_rows)), (8, u64::from(cap)),
                        (8, ids),
                    ]);
                    sink(Command::Kernel { role: (self.registry.role(self.model.prompt.program_role(42))?, None, &[], &[]), parameters: a.bytes(), grid: [nq, 1, 1], block: [1024, 1, 1], shared: 0 })?;
                }
                let a = Recipe::arguments::<256>([
                    (8, q.address()), (8, 0), (8, 0), (8, pool[0].address()), (8, pool[1].address()),
                    (8, pool[2].address()), (8, pool[3].address()), (8, 0), (8, 0), (8, pages.address()),
                    (8, ids.address()), (8, steps.address()), (4, (g.kv_heads) as u64), (4, (kv.page_size) as u64),
                    (4, (g.attn_scale) as u64), (8, attn.address()), (4, (cap) as u64),
                ]);
                sink(Command::Kernel { role: (self.registry.role(self.model.prompt.program_role(43))?, None, &[(bank, 0, 0, &[24, 32, 40, 48]), (bank, 0, 1, &[72])], &[]), parameters: a.bytes(), grid: [rows, g.kv_heads, 1], block: [128, 1, 1], shared: 25520 })?;
                let fwht = self.model.recipe.launch_frame::<256>(self.model.recipe.entry(b"qsa_fwht")?,
                    &[i64::from(rows * g.heads)], &[attn.address(), attn.address()])?;
                sink(Command::Kernel { role: (fwht_role, None, &[], &[]), parameters: fwht.bytes(), grid: fwht.grid, block: fwht.block, shared: fwht.shared })?;
                let a = Recipe::arguments::<256>([
                    (8, attn.address()), (8, qf.address()), (8, ah.address()), (8, row), (8, u64::from(qz)),
                ]);
                sink(
                    Command::Kernel { role: (self.registry.role(self.model.prompt.program_role(35))?, None, &[], &[]), parameters: a.bytes(), grid: [
                            (row * u64::from(qz))
                                .div_ceil(256)
                                .try_into()
                                .map_err(|_| gpu::Error::Bounds)?,
                            1,
                            1,
                        ], block: [256, 1, 1], shared: 0 },
                )?;
                self.model.projection_calls(self.registry, &projection(20, qz, g.n, native(ah), out), &mut sink)
            }
            "router" => {
                // Strata: `bf16_proj` of `ffn_gate_inp` over the mixed rows
                // into the logits, then `route` for each row's top 10.
                let g = self.model.prompt().weights().geometry();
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
                sink(Command::Kernel { role: (self.registry.role(self.model.prompt.program_role(ROUTE_KERNEL))?, None, &[], &[]), parameters: a.bytes(), grid: [rows.div_ceil(8), 1, 1], block: [256, 1, 1], shared: 0 })
            }
            "route_readback" if self.plans.get(layer as usize).is_some_and(|p| p.device_plan) => Ok(()),
            "route_readback" | "expert_input_readback" => {
                let (source, destination) = (range(0)?, range(1)?);
                sequence.copy(source.address(), destination.address(), source.bytes() as u32,
                    exchange.filter(|_| self.plans[layer as usize].resident && op == "route_readback").map(|_| 3 * layer as usize), None).map(|_| ())
            }

            "expert_groups" => {
                let p = &self.plans[layer as usize];
                use super::native_moe::{ExpertLayout, Grouped, grouped_gu_key, grouped_down_key};
                let f = self.model.experts().format(layer).map_err(|_| gpu::Error::Invalid)?;
                let layout = ExpertLayout::from_format(&f);
                // The staging ring bounds copied blobs, not parallel resident groups.
                // Keep the small verify grid; prompt groups can run independently.
                let grid_y = (rows * self.model.live().top_k).min(
                    if rows <= 8 { super::walk::prompt::GROUP as u32 }
                    else { self.model.experts().experts() });
                let prompt = &self.model.prompt;
                let g = prompt.weights().geometry();
                let wide = super::native_moe::wide(&g);
                let (gu_key, down_key) = if wide {
                    let find = |needle| prompt.find(&[needle]).ok_or(gpu::Error::Missing);
                    (find("native_gu_multi_kernelILi23ELb0ELb0E")?, find("native_down_multi_kernelILi12ELb0E")?)
                } else {
                    (grouped_gu_key(layout.gu_type)?, grouped_down_key(layout.down_type)?)
                };
                let gu_role = self.registry.role(prompt.program_role(gu_key))?;
                let down_role = self.registry.role(prompt.program_role(down_key))?;
                let args = Grouped {
                    pointers: p.groups.pointers.address(),
                    starts: p.groups.starts.address(),
                    counts: p.groups.counts.address(),
                    entries: p.groups.tokens.address(),
                    input: p.mixed.address(),
                    layout,
                    output: p.hidden.address(),
                };
                let hidden = if wide {
                    // gate and up floats, then the Q8_1 rows the down kernel reads.
                    let elements = rows * g.top_k * g.ff;
                    let (gate, up) = (p.hidden.address(), p.hidden.address() + u64::from(elements) * 4);
                    let q81 = up + u64::from(elements) * 4;
                    let parameters = Grouped { output: gate, ..args }.parameters_with(Some(up));
                    sink(Command::Kernel { role: (gu_role, None, &[], &[]), parameters: parameters.bytes(), grid: [(2 * f.ff).div_ceil(8), grid_y, 1], block: [256, 1, 1], shared: 0 })?;
                    let swiglu = Recipe::arguments::<256>([(8, gate), (8, up), (8, q81), (4, u64::from(elements))]);
                    sink(Command::Kernel { role: (self.registry.role(prompt.program_role(super::native_moe::SWIGLU_KEY))?, None, &[], &[]), parameters: swiglu.bytes(), grid: [elements.div_ceil(256), 1, 1], block: [256, 1, 1], shared: 0 })?;
                    q81
                } else {
                    sink(Command::Kernel { role: (gu_role, None, &[], &[]), parameters: args.parameters().bytes(), grid: [f.ff / 32, grid_y, 1], block: [512, 1, 1], shared: 0 })?;
                    p.hidden.address()
                };
                let args = Grouped {
                    entries: p.groups.destinations.address(),
                    input: hidden,
                    output: p.routed.address(),
                    ..args
                };
                let down_rows = if wide { 8 } else if f.down_type == 20 { 32 } else { 16 };
                sink(Command::Kernel { role: (down_role, None, &[], &[]), parameters: args.parameters().bytes(), grid: [f.n.div_ceil(down_rows), grid_y, 1], block: [256, 1, 1], shared: 0 })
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
                    Command::Kernel { role: (registry.role(model.prompt.program_role(20))?, None, &[], &[]), parameters: a.bytes(), grid: [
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
                    sink(Command::Kernel { role: (registry.role(model.prompt.program_role(50 + (best - 32) / 32))?, None, &[], &[]), parameters: a.bytes(), grid: [1, 1, 1], block: [best, 1, 1], shared: 0 })?;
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
                    let scales = next.scales.head(rows * u64::from(g.hc) * 4);
                    let normalized = next.normalized.head(rows * u64::from(d) * 2);

                    let a = Recipe::arguments::<256>([
                        (8, routed.address()), (8, slots.address()), (8, weights.address()), (8, shared.address()),
                        (8, scalar.address()), (8, 0), (8, residual.address()), (8, injection.address()), (8, 8),
                        (8, norm.address()), (4, (g.eps.to_bits()) as u64), (8, scales.address()),
                        (8, normalized.address()), (8, 0), (8, u64::from(d)), (4, (0) as u64),
                    ]);
                    sink(Command::Kernel { role: (registry.role(model.prompt.program_role(22))?, None, &[], &[]), parameters: a.bytes(), grid: [active_rows, 1, 1], block: [256, 1, 1], shared: 0 })
                } else {
                    let out = intermediate.ok_or(gpu::Error::Missing)?.head(rows * u64::from(g.n) * 4);

                    let a = Recipe::arguments::<256>([
                        (8, routed.address()), (8, slots.address()), (8, weights.address()), (8, shared.address()),
                        (8, scalar.address()), (8, out.address()), (8, rows), (8, 0),
                    ]);
                    sink(
                        Command::Kernel { role: (registry.role(model.prompt.program_role(23))?, None, &[], &[]), parameters: a.bytes(), grid: [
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
        }), &addresses[..n], (&|_| (0, 0), &[]), &mut |step, _| {
            let modelos_core::gpu::program::Step::Kernel { role, parameters, grid, block, shared } = step
                else { return Err(gpu::Error::Invalid) };
            sink(Command::Kernel { role: (registry.role(role)?, None, &[], &[]),
                parameters, grid, block, shared })
        })
    }
}

impl Vocabulary<'_, '_, '_> {
    fn bank_port(&self, bank: &BankBinding<'_>, row: u32, index: u32) -> (u16, u64) {
        let schema = self.model.slot_schema(bank.selected());
        if schema.ranges() == 0 { return (0, 0); }
        ((1 + row * (schema.ranges() + 7) + index) as u16, schema.range(index).1)
    }
    fn record_recipe(
        &self, stage: &str, sequence: &mut Sequence<'_>, input: impl Fn(&[u8]) -> gpu::Result<i64>,
        addresses: &[u64], inputs: &[(&str, (u16, u64))], bindings: &[(u16, u64)],
    ) -> gpu::Result<()> {
        self.model.recipe.stage(stage.as_bytes(), 0, input, addresses,
            (&|name| inputs.iter().find(|p| p.0.as_bytes() == name).map_or((0, 0), |p| p.1), bindings),
            &mut |step, bindings| {
                let gpu::program::Step::Kernel { role, parameters, grid, block, shared } = step else { return Err(gpu::Error::Invalid) };
                let prompt = self.model.prompt();
                let entry = self.registry.role(super::native_moe::ple_role(prompt, &prompt.weights().geometry(), role)?)?;
                sequence.kernel(entry.resources(), entry.template(), parameters, grid, block, shared, None, entry.vendor)?;
                for (offset, port, base, scale) in bindings.filter(|p| p.1 != 0) {
                    sequence.argument(offset, port, base, scale)?;
                }
                Ok(())
            })
    }
}
