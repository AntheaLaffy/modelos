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
    expert::{Combine, CpuExchange, Group, Hidden, MixedGroup, ScanBatch, Shared, StreamGroup},
    gdn::{Buffers as GdnBuffers, Gdn},
    hc::{Buffers as HcBuffers, Half, Next, Output, Read, Write},
    linear::{Input, Projection, WeightId},
    mmq::{self, Dense, ProductBuffers, Quantize},
    mtp,
    prelude::{self, Broadcast, Embedding, NativeEmbedding, Ple, PleBuffers},
    program::{self, copy_range, rank_scan, Arguments as Args, Call, Program, Registry},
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
pub const OPERATIONS: [&str; 56] = [
    "native_hc",
    "native_hc_write",
    "native_head_mix",
    "native_greedy",
    "native_gdn_commit",
    "native_qsa_commit",
    "native_ple_commit",
    "native_gdn",
    "native_gdn_phase",
    "native_qsa_index",
    "native_qsa_kv",
    "native_qsa_query",
    "native_qsa_attention",
    "native_qsa_index_projection",
    "native_mmvf",
    "native_router",
    "native_mtp_experts",
    "native_mtp_hc",
    "native_mtp_attention",
    "native_mtp_head_tail",
    "native_shared_swiglu",
    "native_shared_scale",
    "native_combine",
    "native_expert_input",
    "native_expert_quantize",
    "native_quantize",
    "native_interleave",
    "native_mmvq",
    "mtp_identity",
    "mtp_inputs",
    "mtp_hidden",
    "mtp_rms",
    "mtp_projection",
    "mtp_add",
    "mtp_hc",
    "mtp_cache",
    "dense_mmq",
    "mapped_i32",
    "native_embedding",
    "broadcast_streams",
    "embedding",
    "ple",
    "native_ple",
    "hc_read",
    "gdn",
    "qsa",
    "hc_write",
    "hc_output",
    "mtp_prompt",
    "router",
    "route_readback",
    "join_rows",
    "expert_input_readback",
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
/// The captured drafter's Rin_ input, which the owner resolves from the
/// selected template's real bindings; this is not Live.draft.window.
pub const MTP_INPUT: u32 = 2;
/// Prepared next-token / step / position records, in Strata's E-4 layout:
/// tokens[rows], steps[rows][4], positions[rows][draft.heads].
pub const MTP_RECORDS: u32 = 3;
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
pub const JOIN_SEED: u32 = 10;
pub const JOIN_WORKSPACE: u32 = 11;
pub const JOIN_DEVICE_COUNTS: u32 = 12;
pub const JOIN_DEVICE_SLOTS: u32 = 13;
pub const JOIN_DEVICE_SOURCE: u32 = 14;
pub const JOIN_DEVICE_BOUNDS: u32 = 15;
pub const JOIN_COUNTS: u32 = 16;
pub const JOIN_SLOTS: u32 = 17;
pub const JOIN_SOURCE: u32 = 18;
pub const JOIN_BOUNDS: u32 = 19;
pub const JOIN_ORDER: u32 = 20;
/// Original captured router's Live ids, independent of prompt readback.
pub const WINDOW_KEYS: u32 = 21;
/// CPU-written decode input ports, resolved independently of captured QMDs.
pub const WINDOW_TOKENS: u32 = 22;
pub const WINDOW_STEPS: u32 = 23;
pub const WINDOW_POSITIONS: u32 = 24;
/// Owner-prepared slices for one exact E-9 batch, including its tail.
pub const MTP_NEXT_TOKENS: u32 = 25;
pub const MTP_RESIDUAL: u32 = 26;
/// Four integers {0, rows, 0, rows*hc}, in retained coherent storage.
pub const MTP_BOUNDS: u32 = 27;
/// Retained scratch owned by the MMQ context, independent of prompt rows.
pub const MTP_MMQ_FIXUP: u32 = 28;
/// Actual native projection outputs and the solo window's initialized keep word.
pub const GDN_MIXED: u32 = 29;
pub const GDN_QKV: u32 = 30;
pub const GDN_Z: u32 = 31;
pub const GDN_KEEP: u32 = 32;
/// Native index products and published row positions, separate from replay.
pub const QSA_INDEX_KEY: u32 = 33;
pub const QSA_INDEX_QUERY: u32 = 34;
pub const QSA_INDEX_STEPS: u32 = 35;
pub const QSA_INDEX_POSITIONS: u32 = 36;
pub const QSA_KEY: u32 = 37;
pub const QSA_VALUE: u32 = 38;
pub const QSA_QUERY_GATE: u32 = 39;
pub const QSA_KEY_POSITIONS: u32 = 40;
pub const QSA_QUERY_POSITIONS: u32 = 41;
pub const QSA_QUERY: u32 = 42;
pub const QSA_IDS: u32 = 43;
/// Native FFN products and original hit tables, retained by the round owner.
pub const NATIVE_ROUTE_WEIGHTS: u32 = 44;
pub const NATIVE_SHARED: u32 = 45;
pub const NATIVE_HITS: u32 = 46;
pub const NATIVE_HIT_DESTINATIONS: u32 = 47;
pub const NATIVE_HIT_COUNT: u32 = 48;
/// Native residual boundary ports, independently of captured input templates.
pub const NATIVE_RESIDUAL: u32 = 49;
pub const NATIVE_BLOCK_OUTPUT: u32 = 50;
pub const NATIVE_INJECTION: u32 = 51;
/// Native input records are caller-owned; captured WINDOW_* ports keep their
/// existing PlanPlaces binding for the replay path.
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
/// Retained host verdict, device records, and native window Commit inputs.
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
/// Fenced native-head inspection: final-row prefixes, copied without arithmetic.
pub const NATIVE_HEAD_SOURCE: u32 = 72;
pub const NATIVE_HEAD_HOST: u32 = 128;

/// An already-published policy table and its actual coherent GPU aliases.
/// This view is recording metadata; source Mappings remain retained separately.
#[derive(Clone, Copy)]
pub struct JoinPolicy<'a> {
    pub table: modelos_core::model::join::Table<'a>,
    strategy: MappedRange<'a>,
    targets: MappedRange<'a>,
}
impl<'a> JoinPolicy<'a> {
    /// # Safety
    /// The table borrows the exact initialized CPU aliases of these ranges.
    /// Policy publication and MMU fences completed; the owner excludes writers
    /// through recording, and keeps derived row/source tables through drainage.
    pub unsafe fn after_policy(
        table: modelos_core::model::join::Table<'a>,
        strategy: MappedRange<'a>,
        targets: MappedRange<'a>,
    ) -> gpu::Result<Self> {
        if strategy.bytes() < 4 || table.entries() as u64 * 4 > targets.bytes() {
            return Err(gpu::Error::Bounds);
        }
        Ok(Self {
            table,
            strategy,
            targets,
        })
    }
}

/// The captured draft prompt consumes raw final multi-stream residuals.
/// Its metadata records and actual Rin_ mapping are supplied by the owner.
pub struct MtpPrompt<'a> {
    pub rows: u32,
    pub bank: &'a BankBinding<'a>,
    pub residual: MappedRange<'a>,
    pub input: MappedRange<'a>,
    pub records: MappedRange<'a>,
    /// The rows of the chunk this Program drafts, `first..end`, group aligned.
    pub first: u32,
    pub end: u32,
    /// Strata's `first_needed` (`MtpDrafter::prefill`): a group whose cells
    /// all lie at or before it is out of the drafter's window for good, so it
    /// is skipped (`prompt_len - window - 64`; 0 drafts every cell).
    pub first_needed: u64,
}

/// Which rows of a chunk a composed MTP segment drafts (`MtpPrompt`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtpRows {
    pub first: u32,
    pub end: u32,
    pub first_needed: u64,
}

impl MtpRows {
    /// Every row of a `rows`-row chunk, none skipped.
    pub const fn all(rows: u32) -> Self {
        Self {
            first: 0,
            end: rows,
            first_needed: 0,
        }
    }
}

/// Stage the original MtpDrafter::prefill E-4 records, without deriving the
/// next token from this cell's token. The caller supplies each known next
/// token (the final cell may be deferred until the decode window answers).
pub fn write_mtp_records(
    out: &mut [i32],
    next_tokens: &[u32],
    position: u32,
    heads: u32,
) -> gpu::Result<()> {
    let rows = u32::try_from(next_tokens.len()).map_err(|_| gpu::Error::Bounds)?;
    let end = position.checked_add(rows).ok_or(gpu::Error::Bounds)?;
    let count = (heads as usize)
        .checked_add(5)
        .and_then(|n| n.checked_mul(next_tokens.len()))
        .ok_or(gpu::Error::Bounds)?;
    if heads == 0
        || rows == 0
        || end > i32::MAX as u32
        || out.len() != count
        || next_tokens.iter().any(|&t| t > i32::MAX as u32)
    {
        return Err(gpu::Error::Invalid);
    }
    let (tokens, rest) = out.split_at_mut(rows as usize);
    let (steps, positions) = rest.split_at_mut(rows as usize * 4);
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
    Ok(())
}

/// Existing builders in the order the walk planned. The vocabulary does no
/// routing or placement: membership, tables, buffers and transfers are the
/// owner's, retained until the Program drains.
pub enum ExpertOp<'plan, 'a, 'image> {
    Quantize(Quantize<'a>),
    Resident(Group<'plan, 'a, 'image>),
    /// Full contiguous id interval into a held ring. Scan includes unrouted
    /// Experts; a routed Probe group stages each noncontiguous ID separately.
    ScanStage(ScanBatch<'plan, 'a, 'image>),
    /// Original gather/MMQ reading the ring after ScanStage's actual fence.
    ScanGroup(Group<'plan, 'a, 'image>),
    Streamed(StreamGroup<'plan, 'a, 'image>),
    Mixed(MixedGroup<'plan, 'a, 'image>),
    /// Original fused GU/Q81 + down over the owner's already-published tables.
    Native {
        groups: &'plan super::native_moe::PublishedGroups<'plan, 'a, 'image>,
        work: super::native_moe::GroupWork<'a>,
        targets: &'plan [modelos_core::model::join::Target],
    },
    Hidden(Hidden<'a>),
}

/// The plan and its membership arrays may be discarded after recording.
/// Mappings and exchange flags retain their independent Program lifetime.
pub struct GroupPlan<'plan, 'a, 'image> {
    pub layer: u32,
    /// The retained Live table this plan names, not a host pointer in the graph.
    pub table: MappedRange<'a>,
    pub routed: MappedRange<'a>,
    pub slots: MappedRange<'a>,
    pub ops: &'plan [ExpertOp<'plan, 'a, 'image>],
    /// Input download/H before SHARED; X wait before combine.
    pub exchange: Option<CpuExchange<'a>>,
    /// Optional for independent original-builder comparisons. Runtime groups
    /// consume the policy table published at their declared Join point.
    pub join: Option<JoinPolicy<'plan>>,
}

struct PlanPlaces<'p, 'a, 'image> {
    model: &'p Model<'image>,
    places: &'p dyn Places,
    plans: &'p [GroupPlan<'p, 'a, 'image>],
}
impl Places for PlanPlaces<'_, '_, '_> {
    fn weight(&self, layer: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
        self.places.weight(layer, role)
    }
    fn state(&self, group: u32) -> modelos_core::Result<(u64, u64)> {
        self.places.state(group)
    }
    fn live(&self, layer: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
        let input = match role {
            WINDOW_TOKENS => Some(self.model.live().roles.tok),
            WINDOW_STEPS => Some(self.model.live().roles.step),
            WINDOW_POSITIONS => Some(self.model.live().roles.pos),
            _ => None,
        };
        if let Some(port) = input {
            return Ok((port.va, port.bytes));
        }
        if role == MTP_INPUT {
            if let Some(input) = self.model.draft_input()? {
                return Ok((input.va, input.bytes));
            }
        }
        if !matches!(
            role,
            GROUP_PLAN | ROUTED_OUTPUT | EXPERT_SLOTS | JOIN_STRATEGY | JOIN_TABLE
        ) {
            return self.places.live(layer, role);
        }
        let mut plans = self.plans.iter().filter(|p| p.layer == layer);
        let p = match plans.next() {
            Some(plan) => plan,
            None if matches!(role, JOIN_STRATEGY | JOIN_TABLE) => {
                return self.places.live(layer, role)
            }
            None => return Err(modelos_core::Error::Invalid),
        };
        if plans.next().is_some() {
            return Err(modelos_core::Error::Invalid);
        }
        if matches!(role, JOIN_STRATEGY | JOIN_TABLE) {
            return Ok(p.join.map_or((0, 0), |join| {
                let range = if role == JOIN_STRATEGY {
                    join.strategy
                } else {
                    join.targets
                };
                (range.address(), range.bytes())
            }));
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
    ) -> gpu::Result<MappedRange<'a>> {
        let offset = u64::from(self.first)
            .checked_mul(row_bytes)
            .ok_or(gpu::Error::Bounds)?;
        let bytes = u64::from(self.rows)
            .checked_mul(row_bytes)
            .ok_or(gpu::Error::Bounds)?;
        if offset > range.bytes() || bytes > range.bytes() - offset {
            return Err(gpu::Error::Bounds);
        }
        MappedRange::new(
            range.mapping(),
            range.address() - range.mapping().virtual_address() + offset,
            bytes,
        )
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
    /// The row table is borrowed only for recording; its bank leases remain
    /// retained for the Program lifetime, like the existing GroupPlan inputs.
    pub fn new(groups: &'plan [BankGroup<'a>], rows: u32) -> gpu::Result<Self> {
        if groups.is_empty() || rows == 0 {
            return Err(gpu::Error::Invalid);
        }
        let mut next = 0;
        for (index, group) in groups.iter().enumerate() {
            if group.first != next
                || group.rows == 0
                || groups[..index]
                    .iter()
                    .any(|old| old.bank.selected() == group.bank.selected())
            {
                return Err(gpu::Error::Invalid);
            }
            next = next.checked_add(group.rows).ok_or(gpu::Error::Bounds)?;
        }
        if next != rows {
            return Err(gpu::Error::Invalid);
        }
        Ok(Self {
            groups,
            rows,
            commit_stride: None,
        })
    }
    pub fn groups(&self) -> &'plan [BankGroup<'a>] {
        self.groups
    }
    pub fn rows(&self) -> u32 {
        self.rows
    }
    pub(in crate::flash) fn for_commit(mut self, capacity: u32) -> gpu::Result<Self> {
        if self.rows > capacity {
            return Err(gpu::Error::Bounds);
        }
        self.commit_stride = Some(capacity.checked_add(2).ok_or(gpu::Error::Bounds)?);
        Ok(self)
    }
    pub(in crate::flash) fn commit_record<'m>(
        self,
        group: &BankGroup<'_>,
        records: MappedRange<'m>,
    ) -> gpu::Result<MappedRange<'m>> {
        let stride = u64::from(self.commit_stride.ok_or(gpu::Error::Missing)?) * 4;
        let offset = u64::from(group.bank.selected())
            .checked_mul(stride)
            .ok_or(gpu::Error::Bounds)?;
        let bytes = (u64::from(group.rows) + 2) * 4;
        if offset > records.bytes() || bytes > records.bytes() - offset {
            return Err(gpu::Error::Bounds);
        }
        MappedRange::new(
            records.mapping(),
            records.address() - records.mapping().virtual_address() + offset,
            bytes,
        )
    }
}
#[derive(Clone, Copy)]
enum StateBanks<'plan, 'a> {
    One(&'a BankBinding<'a>),
    Groups(BankGroups<'plan, 'a>),
}
impl<'plan, 'a> StateBanks<'plan, 'a> {
    fn primary(self) -> &'a BankBinding<'a> {
        match self {
            Self::One(bank) => bank,
            Self::Groups(g) => g.groups[0].bank,
        }
    }
    fn one(self) -> gpu::Result<&'a BankBinding<'a>> {
        match self {
            Self::One(bank) => Ok(bank),
            Self::Groups(g) if g.groups.len() == 1 => Ok(g.groups[0].bank),
            Self::Groups(_) => Err(gpu::Error::Unsupported),
        }
    }
}

struct Vocabulary<'s, 'record, 'plan, 'a, 'image> {
    model: &'a Model<'image>,
    banks: StateBanks<'plan, 'a>,
    /// Kernel input metadata consumed only while the common recorder runs.
    batch: &'plan [Work],
    operands: &'a [&'a Mapping],
    private: [MappedRange<'a>; 3],
    sequence: RefCell<&'s mut Sequence<'record>>,
    registry: Registry<'a>,
    plans: &'plan [GroupPlan<'plan, 'a, 'image>],
    tokens: &'plan [u32],
    /// The rows the MTP segment drafts in this Program.
    mtp: MtpRows,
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
        let scalar =
            |i| -> gpu::Result<u32> { value(i)?.try_into().map_err(|_| gpu::Error::Bounds) };
        let role = |symbol| -> gpu::Result<u32> {
            self.model
                .prompt()
                .kernel_role(symbol)
                .map_err(|_| gpu::Error::Invalid)?
                .ok_or(gpu::Error::Missing)
        };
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
            "native_mtp_hc" => {
                use super::native_mtp_hc::Phase;
                let phase = match scalar(0)? {
                    0 => Phase::Attention,
                    1 => Phase::Ffn,
                    2 => Phase::Output,
                    _ => return Err(gpu::Error::Invalid),
                };
                self.model.native_mtp_hc_calls(
                    &super::native_mtp_hc::Buffers {
                        phase,
                        read: super::native_hc::ReadBuffers {
                            rows,
                            residual: range(2)?,
                            low: range(3)?,
                            scales: range(4)?,
                            injection: if phase == Phase::Output {
                                None
                            } else {
                                Some(range(5)?)
                            },
                            mixed: range(6)?,
                            scratch: range(7)?,
                            previous: if scalar(1)? != 0 {
                                Some((range(8)?, range(9)?))
                            } else {
                                None
                            },
                        },
                    },
                    private,
                    self.operands,
                    &mut sink,
                )
            }
            "native_mtp_attention" => {
                if rows != 1 {
                    return Err(gpu::Error::Invalid);
                }
                self.model.native_mtp_attention_calls(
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
                    private,
                    self.operands,
                    &mut sink,
                )
            }
            "native_mtp_head_tail" => self.model.native_mtp_head_tail_calls(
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
                private,
                self.operands,
                &mut sink,
            ),
            "native_expert_input" => {
                if let Some(cpu) = &exchange {
                    self.model.exchange_input_download(
                        rows,
                        range(0)?,
                        cpu,
                        self.registry,
                        &self.private,
                        self.operands,
                        &mut sequence,
                    )?;
                }
                Ok(())
            }
            "native_expert_quantize" => self.model.native_expert_quantize_calls(
                &super::native_mmvq::QuantizeInput {
                    rows,
                    inputs: scalar(2)?,
                    input: range(0)?,
                    output: range(1)?,
                },
                private,
                self.operands,
                &mut sink,
            ),
            "native_hc_write" => self.model.native_hc_write_calls(
                &super::native_hc::Write {
                    rows,
                    residual: range(0)?,
                    value: range(1)?,
                    injection: range(2)?,
                },
                private,
                self.operands,
                &mut sink,
            ),
            "native_combine" => {
                let p = super::native_moe::CombineInput {
                    rows,
                    parts: range(0)?,
                    weights: range(1)?,
                    shared: range(2)?,
                    output: range(3)?,
                    hits: if scalar(4)? != 0 {
                        Some(super::native_moe::Hits {
                            output: range(5)?,
                            destinations: range(6)?,
                            count: range(7)?,
                        })
                    } else {
                        None
                    },
                };
                if let Some(cpu) = &exchange {
                    sequence.wait_external(cpu.x)?;
                }
                self.model
                    .native_combine_calls(&p, private, self.operands, &mut |call| {
                        self.model.record_call(self.registry, &mut sequence, call)
                    })
            }
            "native_quantize" => self.model.native_quantize_calls(
                &super::native_mmvq::QuantizeInput {
                    inputs: scalar(2)?,
                    rows,
                    input: range(0)?,
                    output: range(1)?,
                },
                role(super::native_mmvq::QUANTIZE_KEY)?,
                private,
                self.operands,
                &mut sink,
            ),
            // The original single-column path consumes plain Q8_1 blocks.
            "native_interleave" if rows == 1 => Ok(()),
            "native_interleave" => self.model.native_interleave_calls(
                &super::native_mmvq::InterleaveInput {
                    inputs: scalar(2)?,
                    rows,
                    input: range(0)?,
                    output: range(1)?,
                },
                role(super::native_mmvq::INTERLEAVE_KEY)?,
                private,
                self.operands,
                &mut sink,
            ),
            "native_mmvq" => self.model.native_mmvq_calls(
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
                private,
                self.operands,
                &mut sink,
            ),
            "native_greedy" => self.model.native_greedy_calls(
                &super::native_head::Pick {
                    rows,
                    logits: range(0)?,
                    ids: range(1)?,
                    vocabulary: scalar(2)?,
                },
                private,
                self.operands,
                &mut sink,
            ),
            "native_head_mix" => self.model.native_head_mix_calls(
                &super::native_head::Mix {
                    rows,
                    residual: range(0)?,
                    low: range(1)?,
                    scales: range(2)?,
                    mixed: range(3)?,
                    scratch: range(4)?,
                },
                private,
                self.operands,
                &mut sink,
            ),
            "native_hc" => {
                let previous = match scalar(1)? {
                    0 => None,
                    1 => Some((range(8)?, range(9)?)),
                    _ => return Err(gpu::Error::Invalid),
                };
                self.model.native_hc_calls(
                    &super::native_hc::Read {
                        layer,
                        half: half(value(0)?)?,
                        rows,
                        residual: range(2)?,
                        low: range(3)?,
                        scales: range(4)?,
                        injection: range(5)?,
                        mixed: range(6)?,
                        scratch: range(7)?,
                        previous,
                    },
                    [
                        role(super::native_hc::down_key(rows)?)?,
                        role(super::native_hc::up_key(rows)?)?,
                    ],
                    private,
                    self.operands,
                    &mut sink,
                )
            }
            "mtp_identity" => self.model.mtp_identity_calls(
                scalar(0)?,
                range(1)?,
                role(mtp::IOTA)?,
                private,
                self.operands,
                &mut sink,
            ),
            "mtp_inputs" => {
                // Pinned bounds first, then next-token IDs, as E-9 uploads
                // them. The hidden D2D copy follows the embedding branch.
                let lengths = [16, u64::from(rows) * 4];
                let sources = [range(1)?, range(0)?];
                let destinations = [range(3)?, range(2)?];
                mmq::aliases(&sources, &destinations, private, self.operands)?;
                for i in 0..2 {
                    copy_range(
                        mtp::view(sources[i], lengths[i])?,
                        mtp::view(destinations[i], lengths[i])?,
                        self.registry,
                        private,
                        self.operands,
                        &mut sequence,
                    )?;
                }
                Ok(())
            }
            "mtp_hidden" => {
                let g = self
                    .model
                    .prompt()
                    .weights()
                    .geometry()
                    .map_err(|_| gpu::Error::Invalid)?;
                let bytes = u64::from(rows)
                    .checked_mul(u64::from(g.n))
                    .and_then(|v| v.checked_mul(u64::from(g.hc)))
                    .and_then(|v| v.checked_mul(4))
                    .ok_or(gpu::Error::Bounds)?;
                copy_range(
                    mtp::view(range(0)?, bytes)?,
                    mtp::view(range(1)?, bytes)?,
                    self.registry,
                    private,
                    self.operands,
                    &mut sequence,
                )
            }
            "mtp_rms" => {
                let groups = scalar(4)?;
                self.model.mtp_rms_calls(
                    &mtp::Rms {
                        input: range(0)?,
                        weight: range(1)?,
                        columns: scalar(2)?,
                        rows: rows.checked_mul(scalar(3)?).ok_or(gpu::Error::Bounds)?,
                        groups,
                    },
                    if groups > 1 {
                        Some(role(mtp::GROUPED_NORM)?)
                    } else {
                        None
                    },
                    private,
                    self.operands,
                    &mut sink,
                )
            }
            "native_shared_swiglu" => self.model.native_shared_swiglu_calls(
                &super::native_moe::SwigluInput {
                    rows,
                    gate: range(0)?,
                    up: range(1)?,
                    output: range(2)?,
                },
                private,
                self.operands,
                &mut sink,
            ),
            "native_shared_scale" => self.model.native_shared_scale_calls(
                &super::native_moe::ScaleInput {
                    rows,
                    scalar: range(0)?,
                    output: range(1)?,
                },
                private,
                self.operands,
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
                self.model.native_mmvf_calls(
                    &super::native_mmvf::Read {
                        weight,
                        rows,
                        input: range(0)?,
                        output: range(1)?,
                    },
                    private,
                    self.operands,
                    &mut sink,
                )
            }
            "native_mtp_experts" => self.model.native_mtp_experts_calls(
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
                private,
                self.operands,
                &mut sink,
            ),
            "native_router" => self.model.native_router_calls(
                &super::native_moe::RouterInput {
                    rows,
                    logits: range(0)?,
                    ids: range(1)?,
                    weights: range(2)?,
                },
                private,
                self.operands,
                &mut sink,
            ),
            "native_qsa_index_projection" => self.model.native_qsa_index_projection_calls(
                &super::native_qsa::IndexProjectionInput {
                    layer,
                    rows,
                    role: scalar(2)?,
                    input: range(0)?,
                    output: range(1)?,
                },
                private,
                self.operands,
                &mut sink,
            ),
            "native_qsa_attention" => {
                use super::native_qsa as qsa;
                let input = qsa::AttentionInput {
                    layer,
                    rows,
                    bank: self.banks.primary(),
                    query: range(0)?,
                    query_gate: range(1)?,
                    steps: range(2)?,
                    ids: range(3)?,
                    scratch: range(4)?,
                    attention: range(5)?,
                    output: range(6)?,
                };
                let roles = [
                    role(qsa::chunks_key(1)?)?,
                    role(qsa::MERGE_KEY)?,
                    role(qsa::FWHT_KEY)?,
                    role(qsa::GATE_KEY)?,
                ];
                match self.banks {
                    StateBanks::One(_) => self.model.native_qsa_attention_calls(
                        &input,
                        roles,
                        private,
                        self.operands,
                        &mut sink,
                    ),
                    StateBanks::Groups(groups) => self.model.native_qsa_banked_attention_calls(
                        &input,
                        groups,
                        roles,
                        private,
                        self.operands,
                        &mut sink,
                    ),
                }
            }
            "native_qsa_kv" => {
                use super::native_qsa as qsa;
                let input = qsa::KvInput {
                    layer,
                    rows,
                    bank: self.banks.primary(),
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
                match self.banks {
                    StateBanks::One(_) => self.model.native_qsa_kv_calls(
                        &input,
                        roles,
                        private,
                        self.operands,
                        &mut sink,
                    ),
                    StateBanks::Groups(groups) => self.model.native_qsa_banked_kv_calls(
                        &input,
                        groups,
                        roles,
                        private,
                        self.operands,
                        &mut sink,
                    ),
                }
            }
            "native_qsa_query" => {
                use super::native_qsa as qsa;
                self.model.native_qsa_query_calls(
                    &qsa::QueryInput {
                        layer,
                        rows,
                        query_gate: range(0)?,
                        positions: range(1)?,
                        output: range(2)?,
                    },
                    [role(qsa::norm_rope_key(true))?, role(qsa::FWHT_KEY)?],
                    private,
                    self.operands,
                    &mut sink,
                )
            }
            "native_qsa_index" => {
                use super::native_qsa as qsa;
                let input = qsa::IndexInput {
                    layer,
                    rows,
                    bank: self.banks.primary(),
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
                match self.banks {
                    StateBanks::One(_) => self.model.native_qsa_index_calls(
                        &input,
                        roles,
                        private,
                        self.operands,
                        &mut sink,
                    ),
                    StateBanks::Groups(groups) => self.model.native_qsa_banked_index_calls(
                        &input,
                        groups,
                        roles,
                        private,
                        self.operands,
                        &mut sink,
                    ),
                }
            }
            "native_gdn_commit" => {
                use super::native_commit as c;
                let input = c::GdnInput {
                    layer,
                    rows,
                    bank: self.banks.primary(),
                    records: range(0)?,
                    qkv: range(1)?,
                    convolved: range(2)?,
                    gate: range(3)?,
                    beta: range(4)?,
                };
                let roles = [role(c::CONV_KEY)?, role(c::STEP_KEY)?];
                match self.banks {
                    StateBanks::One(_) => self.model.native_gdn_commit_calls(
                        &input,
                        roles,
                        private,
                        self.operands,
                        &mut sink,
                    ),
                    StateBanks::Groups(groups) => self.model.native_gdn_banked_commit_calls(
                        &input,
                        groups,
                        roles,
                        private,
                        self.operands,
                        &mut sink,
                    ),
                }
            }
            "native_qsa_commit" => {
                use super::native_commit as c;
                let input = c::IndexInput {
                    layer,
                    rows,
                    bank: self.banks.primary(),
                    records: range(0)?,
                    key: range(1)?,
                    snapshot: range(2)?,
                };
                let roles = role(c::index_key(true))?;
                match self.banks {
                    StateBanks::One(_) => self.model.native_qsa_commit_calls(
                        &input,
                        roles,
                        private,
                        self.operands,
                        &mut sink,
                    ),
                    StateBanks::Groups(groups) => self.model.native_qsa_banked_commit_calls(
                        &input,
                        groups,
                        roles,
                        private,
                        self.operands,
                        &mut sink,
                    ),
                }
            }
            "native_ple_commit" => {
                use super::native_commit as c;
                let input = c::PleInput {
                    rows,
                    bank: self.banks.primary(),
                    records: range(0)?,
                    snapshots: range(1)?,
                };
                let roles = role(c::COPY_KEY)?;
                match self.banks {
                    StateBanks::One(_) => self.model.native_ple_commit_calls(
                        &input,
                        roles,
                        private,
                        self.operands,
                        &mut sink,
                    ),
                    StateBanks::Groups(groups) => self.model.native_ple_banked_commit_calls(
                        &input,
                        groups,
                        roles,
                        private,
                        self.operands,
                        &mut sink,
                    ),
                }
            }
            "native_gdn" | "native_gdn_phase" => {
                let keep = if o.get(3).ok_or(gpu::Error::Invalid)?.bytes == 0 {
                    None
                } else {
                    Some(range(3)?)
                };
                let roles = [
                    role(super::native_gdn::ab_key(rows)?)?,
                    role(super::native_gdn::CONV_KEY)?,
                    role(super::native_gdn::step_key(keep.is_none(), false))?,
                ];
                let input = super::native_gdn::Read {
                    layer,
                    rows,
                    bank: self.banks.primary(),
                    mixed: range(0)?,
                    qkv: range(1)?,
                    z: range(2)?,
                    keep,
                    convolved: range(4)?,
                    gate: range(5)?,
                    beta: range(6)?,
                    output: range(7)?,
                };
                let phase = if op == "native_gdn" {
                    super::native_gdn::Phase::All
                } else {
                    use super::native_gdn::Phase;
                    match scalar(8)? {
                        0 => Phase::Convolution,
                        1 => Phase::Gates,
                        2 => Phase::Recurrence,
                        _ => return Err(gpu::Error::Invalid),
                    }
                };
                match self.banks {
                    StateBanks::One(_) if phase == super::native_gdn::Phase::All => self
                        .model
                        .native_gdn_calls(&input, roles, private, self.operands, &mut sink),
                    StateBanks::One(_) => self.model.native_gdn_phase_calls(
                        &input,
                        roles,
                        phase,
                        private,
                        self.operands,
                        &mut sink,
                    ),
                    StateBanks::Groups(groups) => self.model.native_gdn_banked_phase_calls(
                        &input,
                        groups,
                        roles,
                        phase,
                        private,
                        self.operands,
                        &mut sink,
                    ),
                }
            }
            "mtp_projection" => {
                let g = self
                    .model
                    .prompt()
                    .weights()
                    .geometry()
                    .map_err(|_| gpu::Error::Invalid)?;
                let factor = scalar(0)?;
                if factor != 1 && factor != g.hc {
                    return Err(gpu::Error::Invalid);
                }
                let bounds = range(7)?;
                let offset = if factor == 1 { 0 } else { 8 };
                if bounds.bytes() < offset + 8 {
                    return Err(gpu::Error::Bounds);
                }
                let bounds = MappedRange::new(
                    bounds.mapping(),
                    bounds.address() - bounds.mapping().virtual_address() + offset,
                    8,
                )?;
                self.model.mtp_projection_calls(
                    &mtp::Projection {
                        rows: rows.checked_mul(factor).ok_or(gpu::Error::Bounds)?,
                        columns: scalar(1)?,
                        units: scalar(2)?,
                        input: range(4)?,
                        buffers: ProductBuffers {
                            weights: range(3)?,
                            output: range(5)?,
                            quantized: range(6)?,
                            bounds,
                            identity: range(8)?,
                            fixup: Some(range(9)?),
                        },
                    },
                    private,
                    self.operands,
                    &mut sink,
                )
            }
            "mtp_add" => self.model.mtp_add_calls(
                rows,
                range(0)?,
                range(1)?,
                range(2)?,
                role(mtp::ADD_STREAMS)?,
                private,
                self.operands,
                &mut sink,
            ),
            "mtp_hc" => self.model.mtp_hc_calls(
                &mtp::Hc {
                    rows,
                    residual: range(0)?,
                    norm: range(1)?,
                    down: range(2)?,
                    up: range(3)?,
                    scales: range(4)?,
                    normalized: range(5)?,
                    low: range(6)?,
                    low_bf16: range(7)?,
                    gated: range(8)?,
                    mixed: range(9)?,
                    mixed_f16: range(10)?,
                },
                private,
                self.operands,
                &mut sink,
            ),
            "mtp_cache" => {
                if self.batch.len() != 1 || self.model.validate_work(self.batch)? != rows {
                    return Err(gpu::Error::Invalid);
                }
                self.model.mtp_cache_calls(
                    rows,
                    self.batch[0].position,
                    scalar(2)? != 0,
                    range(0)?,
                    range(1)?,
                    self.banks.one()?,
                    private,
                    self.operands,
                    &mut sink,
                )
            }
            "dense_mmq" => self.model.dense_calls(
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
                private,
                self.operands,
                &mut sink,
            ),
            "native_embedding" => {
                let role = self
                    .model
                    .prompt()
                    .kernel_role(prelude::NATIVE_EMBEDDING)
                    .map_err(|_| gpu::Error::Invalid)?
                    .ok_or(gpu::Error::Missing)?;
                self.model.native_embedding_calls(
                    &NativeEmbedding {
                        rows,
                        tokens: range(0)?,
                        embeddings: range(1)?,
                    },
                    role,
                    private,
                    self.batch,
                    self.operands,
                    &mut sink,
                )
            }
            "broadcast_streams" => {
                let role = self
                    .model
                    .prompt()
                    .kernel_role(prelude::BROADCAST_STREAMS)
                    .map_err(|_| gpu::Error::Invalid)?
                    .ok_or(gpu::Error::Missing)?;
                self.model.broadcast_calls(
                    &Broadcast {
                        rows,
                        embeddings: range(0)?,
                        residual: range(1)?,
                    },
                    role,
                    private,
                    self.batch,
                    self.operands,
                    &mut sink,
                )
            }
            "mapped_i32" => {
                let destination = range(1)?;
                let bytes = destination.bytes();
                let source = range(0)?;
                if bytes == 0
                    || bytes & 3 != 0
                    || bytes / 4 > i32::MAX as u64
                    || source.bytes() < bytes
                {
                    return Err(gpu::Error::Bounds);
                }
                let source = MappedRange::new(
                    source.mapping(),
                    source.address() - source.mapping().virtual_address(),
                    bytes,
                )?;
                mmq::aliases(&[source], &[destination], private, self.operands)?;
                let (roles, _) = self
                    .model
                    .prompt()
                    .routing_roles()
                    .map_err(|_| gpu::Error::Invalid)?;
                let mut args = Args::new();
                args.wide(destination.address());
                args.wide(source.address());
                args.word((bytes / 4) as u32);
                sink(args.call_with(roles[6], [1, 1, 1], [128, 1, 1], 0))
            }
            "embedding" => {
                let p = Embedding {
                    tokens: self.tokens,
                    embeddings: range(0)?,
                    residual: range(1)?,
                };
                self.model
                    .embedding_calls(&p, private, self.batch, self.operands, &mut sink)
            }
            "native_ple" => {
                if layer != 1 {
                    return Err(gpu::Error::Invalid);
                }
                let input = super::native_ple::Buffers {
                    rows,
                    bank: self.banks.primary(),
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
                match self.banks {
                    StateBanks::One(_) => {
                        self.model
                            .native_ple_calls(&input, private, self.operands, &mut sink)
                    }
                    StateBanks::Groups(groups) => self.model.native_ple_banked_calls(
                        &input,
                        groups,
                        private,
                        self.operands,
                        &mut sink,
                    ),
                }
            }
            "ple" => {
                let p = Ple {
                    rows,
                    bank: self.banks.one()?,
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
            "mtp_prompt" => self.model.mtp_prompt_sequence(
                &MtpPrompt {
                    rows,
                    bank: self.banks.one()?,
                    residual: range(0)?,
                    input: range(1)?,
                    records: range(2)?,
                    first: self.mtp.first,
                    end: self.mtp.end,
                    first_needed: self.mtp.first_needed,
                },
                self.registry,
                private,
                self.batch,
                self.operands,
                &mut sequence,
            ),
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
                    bank: self.banks.one()?,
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
            "join_rows" => {
                use super::decision::{self, ChoiceInput, RowsInput};
                let g = self
                    .model
                    .prompt()
                    .weights()
                    .geometry()
                    .map_err(|_| gpu::Error::Invalid)?;
                let entries = self
                    .model
                    .execution_rows()
                    .checked_mul(g.top_k)
                    .ok_or(gpu::Error::Bounds)?;
                let layout =
                    decision::rows_layout(g.experts, entries).map_err(|_| gpu::Error::Invalid)?;
                let (roles, place_role) = self
                    .model
                    .prompt()
                    .routing_roles()
                    .map_err(|_| gpu::Error::Invalid)?;
                let seed = range(1)?;
                let targets = range(12)?;
                // Publish the policy's first tier vector before any integer
                // operator reads it. The immutable seed suffix is unchanged.
                copy_range(
                    program::locate(self.operands, targets.address(), u64::from(g.experts) * 4)?,
                    program::locate(
                        self.operands,
                        seed.address() + layout.tiers,
                        u64::from(g.experts) * 4,
                    )?,
                    self.registry,
                    private,
                    self.operands,
                    &mut sequence,
                )?;
                let input = ChoiceInput {
                    experts: g.experts,
                    entries,
                    cpu_patches: 0,
                    gpu_patches: 0,
                    host: value(1)?,
                    device: value(2)?,
                    counts: value(3)?,
                    roles,
                };
                let route = RowsInput {
                    ids: value(0)?,
                    slot: value(4)?,
                    src: value(5)?,
                    bounds: value(6)?,
                    rows,
                    top_k: g.top_k,
                    place_role,
                    choice: 0,
                };
                self.model.route_calls(
                    &input,
                    &route,
                    true,
                    private,
                    self.batch,
                    self.operands,
                    &mut |call| self.model.record_call(self.registry, &mut sequence, call),
                )?;
                let pairs = u64::from(rows) * u64::from(g.top_k);
                // Only integer metadata is read back. The Program's tail fence
                // follows all five CE acquires; launch planning sees no partial rows.
                for (source, bytes, destination) in [
                    (value(3)?, u64::from(g.experts) * 4, 7),
                    (value(4)?, pairs * 4, 8),
                    (value(5)?, pairs * 4, 9),
                    (value(6)?, (u64::from(g.experts) + 1) * 4, 10),
                    (value(2)? + layout.order, (u64::from(g.experts) + 3) * 4, 11),
                ] {
                    copy_range(
                        program::locate(self.operands, source, bytes)?,
                        range(destination)?,
                        self.registry,
                        private,
                        self.operands,
                        &mut sequence,
                    )?;
                }
                Ok(())
            }
            "route_readback" | "expert_input_readback" => copy_range(
                range(0)?,
                range(1)?,
                self.registry,
                private,
                self.operands,
                &mut sequence,
            ),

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
                if let Some(join) = p.join {
                    for (i, expected) in [(1, join.strategy), (2, join.targets)] {
                        if (value(i)?, o[i].bytes) != (expected.address(), expected.bytes()) {
                            return Err(gpu::Error::Invalid);
                        }
                    }
                    mmq::aliases(&[join.strategy, join.targets], &[], private, self.operands)?;
                }
                for op in p.ops {
                    if let Some(join) = p.join {
                        use modelos_core::model::join::Target;
                        let target = |expert, expected| {
                            if join.table.target(expert).map_err(|_| gpu::Error::Invalid)?
                                == expected
                            {
                                Ok(())
                            } else {
                                Err(gpu::Error::Invalid)
                            }
                        };
                        match op {
                            ExpertOp::ScanStage(p) => match join.table.strategy {
                                modelos_core::model::join::Strategy::Scan => {}
                                modelos_core::model::join::Strategy::Probe => {
                                    for b in p.sources {
                                        target(b.expert(), Target::Probe)?;
                                    }
                                }
                                modelos_core::model::join::Strategy::Resident => {
                                    return Err(gpu::Error::Invalid);
                                }
                            },
                            ExpertOp::ScanGroup(g) => {
                                if join.table.strategy != modelos_core::model::join::Strategy::Scan
                                {
                                    return Err(gpu::Error::Invalid);
                                }
                                for b in g.gather.blobs {
                                    target(b.expert(), Target::Probe)?;
                                }
                            }
                            ExpertOp::Resident(g) => {
                                for b in g.gather.blobs {
                                    target(b.expert(), Target::Resident)?;
                                }
                            }
                            ExpertOp::Streamed(g) => {
                                for i in g.inputs {
                                    target(i.source.expert(), Target::Probe)?;
                                }
                            }
                            ExpertOp::Mixed(g) => {
                                for i in g.inputs {
                                    match i {
                                        super::expert::GroupInput::Resident(b) => {
                                            target(b.expert(), Target::Resident)?
                                        }
                                        super::expert::GroupInput::Streamed(i) => {
                                            target(i.source.expert(), Target::Probe)?
                                        }
                                    }
                                }
                            }
                            ExpertOp::Native {
                                groups, targets, ..
                            } => {
                                if targets.len() != groups.blobs().len() {
                                    return Err(gpu::Error::Invalid);
                                }
                                for (b, &expected) in groups.blobs().iter().zip(*targets) {
                                    if expected == Target::Cpu {
                                        return Err(gpu::Error::Invalid);
                                    }
                                    target(b.expert(), expected)?;
                                }
                            }
                            _ => {}
                        }
                    }
                    match op {
                        ExpertOp::Native { groups, work, .. }
                            if groups.layer() == layer && groups.rows() == rows =>
                        {
                            self.model.native_grouped_calls(
                                groups,
                                work,
                                private,
                                self.operands,
                                &mut |call| {
                                    self.model.record_call(self.registry, &mut sequence, call)
                                },
                            )?
                        }
                        ExpertOp::ScanStage(p) if p.layer == layer => {
                            self.model.scan_stage_sequence(
                                p,
                                self.registry,
                                private,
                                self.batch,
                                self.operands,
                                &mut sequence,
                            )?
                        }
                        ExpertOp::ScanGroup(p) if p.gather.layer == layer => self
                            .model
                            .group_calls(p, private, self.batch, self.operands, &mut |call| {
                                self.model.record_call(self.registry, &mut sequence, call)
                            })?,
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
                        ExpertOp::Mixed(p) if p.layer == layer => {
                            self.model.mixed_group_sequence(
                                p,
                                self.registry,
                                private,
                                self.batch,
                                self.operands,
                                &mut sequence,
                            )?;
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
    /// Original captured draft-prompt kernels and ordered input copies in
    /// one Program. The caller retains every captured code/constant/data bank
    /// among operands and supplies the actual captured Rin_ through `input`.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_mtp_prompt<'a>(
        &'a self,
        p: &MtpPrompt<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> gpu::Result<Program<'a, 'image>> {
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record_sequence(registry, storage, key, batch, operands, false, |sequence| {
            self.mtp_prompt_sequence(p, registry, &private, batch, operands, sequence)
        })
        .map(|program| program.with_bank(p.bank))
    }

    pub(super) fn mtp_bank_ranges<'a>(
        &self,
        bank: &'a BankBinding<'a>,
    ) -> gpu::Result<[MappedRange<'a>; 5]> {
        let raw = self.state().map_err(|_| gpu::Error::Invalid)?;
        let pool = super::state::draft_pool(raw).map_err(|_| gpu::Error::Invalid)?;
        let bytes = [
            pool.physical_slots,
            pool.page_size,
            pool.kv_heads,
            pool.head_dim,
        ]
        .into_iter()
        .try_fold(1u64, |v, n| {
            v.checked_mul(u64::from(n)).ok_or(gpu::Error::Bounds)
        })?;
        Ok([
            self.bank_operand(bank, pool.key, bytes)?,
            self.bank_operand(bank, pool.value, bytes)?,
            self.bank_operand(bank, pool.key_scale, bytes / 32)?,
            self.bank_operand(bank, pool.value_scale, bytes / 32)?,
            self.bank_operand(bank, pool.page_table_va, u64::from(pool.logical_pages) * 4)?,
        ])
    }

    /// When E-9 is enabled it needs typed draft inputs and pool views.
    /// Ordinary native prompts need no drafter. Captured fallback is unchanged.
    pub(crate) fn prompt_bank_supported(
        &self,
        bank: &BankBinding<'_>,
    ) -> modelos_core::Result<bool> {
        if self.image().graphs.count() != 0 {
            return self.mtp_bank_supported(bank);
        }
        Ok(!self.composed_draft_declared()? || self.mtp_bank_ranges(bank).is_ok())
    }

    /// Source metadata and actual full-span bank assignment are both needed
    /// before a prefix mutates state. Older Images retain captured bank0.
    pub(crate) fn mtp_bank_supported(&self, bank: &BankBinding<'_>) -> modelos_core::Result<bool> {
        if self.mtp_bank_ranges(bank).is_err() {
            return Ok(false);
        }
        let graphs = self.image().graphs;
        let mut found = false;
        for index in 0..graphs.count() {
            let template = graphs
                .get(index)
                .map_err(|_| modelos_core::Error::Invalid)?;
            if template.kind() == modelos_core::image::TEMPLATE_DRAFT_PROMPT
                && template.rows() <= self.live().draft.max_rows
            {
                found = true;
                if bank.selected() != 0
                    && !self
                        .draft_appends()?
                        .any(|site| site.is_ok_and(|site| site.template == index))
                {
                    return Ok(false);
                }
            }
        }
        Ok(found)
    }

    /// The rows of one MTP prompt group: the widest captured draft-prompt
    /// template the drafter's `max_rows` allows (0 with none).
    pub fn mtp_group_rows(&self) -> u32 {
        let d = self.live().draft;
        let graphs = self.image().graphs;
        (0..graphs.count())
            .filter_map(|i| {
                let t = graphs.get(i).ok()?;
                (t.kind() == modelos_core::image::TEMPLATE_DRAFT_PROMPT && t.rows() <= d.max_rows)
                    .then_some(t.rows())
            })
            .max()
            .unwrap_or(0)
    }

    fn mtp_prompt_sequence(
        &self,
        p: &MtpPrompt<'_>,
        registry: Registry<'_>,
        private: &[MappedRange<'_>],
        batch: &[Work],
        operands: &[&Mapping],
        sequence: &mut Sequence<'_>,
    ) -> gpu::Result<()> {
        let d = self.live().draft;
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| gpu::Error::Invalid)?;
        if batch.len() != 1
            || self.validate_work(batch)? != p.rows
            || p.rows == 0
            || p.rows > self.prompt().chunk()
            || d.max_rows == 0
            || (d.hc, d.embedding) != (g.hc, g.n)
            || p.first > p.end
            || p.end > p.rows
        {
            return Err(gpu::Error::Invalid);
        }
        if !self
            .mtp_bank_supported(p.bank)
            .map_err(|_| gpu::Error::Invalid)?
        {
            return Err(gpu::Error::Unsupported);
        }
        let pool = self.mtp_bank_ranges(p.bank)?;
        let row_bytes = u64::from(g.hc)
            .checked_mul(u64::from(g.n))
            .and_then(|n| n.checked_mul(4))
            .ok_or(gpu::Error::Bounds)?;
        let n = u64::from(p.rows);
        let record_bytes = n
            .checked_mul(u64::from(d.heads) + 5)
            .and_then(|v| v.checked_mul(4))
            .ok_or(gpu::Error::Bounds)?;
        let residual = MappedRange::new(
            p.residual.mapping(),
            p.residual.address() - p.residual.mapping().virtual_address(),
            n.checked_mul(row_bytes).ok_or(gpu::Error::Bounds)?,
        )?;
        let records = MappedRange::new(
            p.records.mapping(),
            p.records.address() - p.records.mapping().virtual_address(),
            record_bytes,
        )?;
        if p.residual.bytes() < residual.bytes() || p.records.bytes() < record_bytes {
            return Err(gpu::Error::Bounds);
        }
        let [tok, step, pos, _, _, _] = d.ports;
        let destinations = [
            program::locate(operands, tok.va, tok.bytes)?,
            program::locate(operands, step.va, step.bytes)?,
            program::locate(operands, pos.va, pos.bytes)?,
            p.input,
        ];
        mmq::aliases(&[residual, records], &destinations, private, operands)?;
        mmq::aliases(&[residual, records, p.input], &pool, private, operands)?;
        for range in destinations.into_iter().chain(pool) {
            if registry
                .entries
                .iter()
                .map(|e| e.code())
                .chain(registry.functions.iter().map(|f| f.code()))
                .any(|code| {
                    modelos_core::gpu::program::overlap(
                        range,
                        MappedRange::new(code, 0, code.bytes()).unwrap(),
                    )
                })
            {
                return Err(gpu::Error::Invalid);
            }
        }
        let graphs = self.image().graphs;
        let position = u64::from(batch[0].position);
        let mut first = p.first;
        while first < p.end {
            // The captured drafter limits a group to max_rows. Reuse the
            // widest recorded shape that fits the remaining cells. A
            // capture with fewer widths uses smaller exact groups; it never
            // pads stale rows into the cache. A one-row capture also serves a
            // wide prompt.
            let (index, rows) = (0..graphs.count())
                .filter_map(|i| {
                    let t = graphs.get(i).ok()?;
                    (t.kind() == modelos_core::image::TEMPLATE_DRAFT_PROMPT
                        && t.rows() <= d.max_rows
                        && t.rows() <= p.end - first)
                        .then_some((i, t.rows()))
                })
                .max_by_key(|&(_, rows)| rows)
                .ok_or(gpu::Error::Missing)?;
            if position + u64::from(first) + u64::from(rows) <= p.first_needed {
                first += rows;
                continue;
            }
            let template = graphs.get(index).map_err(|_| gpu::Error::Invalid)?;
            let count = u64::from(rows);
            for (source, destination, bytes) in [
                (records.address() + u64::from(first) * 4, tok.va, count * 4),
                (
                    records.address() + n * 4 + u64::from(first) * 16,
                    step.va,
                    count * 16,
                ),
                (
                    records.address() + n * 20 + u64::from(first) * u64::from(d.heads) * 4,
                    pos.va,
                    count * u64::from(d.heads) * 4,
                ),
                (
                    residual.address() + u64::from(first) * row_bytes,
                    p.input.address(),
                    count * row_bytes,
                ),
            ] {
                let destination_range = program::locate(operands, destination, bytes)?;
                if destination == p.input.address() && bytes > p.input.bytes() {
                    return Err(gpu::Error::Bounds);
                }
                mmq::aliases(
                    &[residual, records],
                    &[destination_range],
                    private,
                    operands,
                )?;
                sequence.copy(
                    source,
                    destination,
                    u32::try_from(bytes).map_err(|_| gpu::Error::Bounds)?,
                )?;
            }
            for rank in 0..template.qmds() {
                let Some(q) = rank_scan(rank, template.qmds())
                    .find(|&q| template.rank(q).is_ok_and(|r| r == rank))
                else {
                    continue;
                };
                let words = template.qmd(q).map_err(|_| gpu::Error::Invalid)?.words;
                if words[39] != 0 && words[40] & 0xffff != 0 && words[41] & 0xffff != 0 {
                    let append = if p.bank.selected() == 0 {
                        None
                    } else {
                        self.draft_appends()
                            .map_err(|_| gpu::Error::Invalid)?
                            .find_map(|site| {
                                site.ok()
                                    .filter(|site| site.template == index && site.qmd == q)
                            })
                    };
                    if let Some(append) = append {
                        sequence.captured_with_constant0(
                            &words,
                            None,
                            append.constants,
                            |bytes| {
                                for (i, range) in pool.iter().enumerate() {
                                    let at = append.parameters as usize + i * 8;
                                    bytes[at..at + 8]
                                        .copy_from_slice(&range.address().to_le_bytes());
                                }
                                Ok(())
                            },
                        )?;
                    } else {
                        sequence.captured(&words, None)?;
                    }
                }
            }
            first += rows;
        }
        Ok(())
    }

    /// A round composed by the OS's one composer from an architecture graph
    /// (`flash::arch`): the `layers` of it and the stages of the `segments`
    /// (a bit a segment) for `rows` rows, its buffers in the
    /// arena at `arena`, recorded into one Program over this Request's state
    /// `bank`, with the round's QSA position records when it has QSA layers.
    /// The arena and every weight the operations read are among `operands`.
    /// `plans` are the walk's layer plans; EXPERTS requires one, even when
    /// there are no GPU groups (all routed rows came from CPU Experts).
    /// PRELUDE takes the exact `tokens` for these rows and the prepared PLE
    /// input through `Places::live` role PLE_INPUT. ROUTE copies ids to
    /// ROUTE_READBACK after the router, before its completion is published.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_graph<'a>(
        &'a self,
        graph: &Graph<'_>,
        layers: core::ops::Range<u32>,
        segments: u32,
        rows: u32,
        arena: u64,
        places: &dyn Places,
        plans: &[GroupPlan<'_, 'a, 'image>],
        tokens: &[u32],
        bank: &'a BankBinding<'a>,
        positions: Option<PositionRows<'a>>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> gpu::Result<Program<'a, 'image>> {
        self.compile_graph_with_copies(
            graph,
            layers,
            segments,
            rows,
            arena,
            places,
            plans,
            tokens,
            bank,
            positions,
            registry,
            storage,
            key,
            batch,
            operands,
            &[],
            MtpRows::all(rows),
        )
    }
    /// Same composer, preceded by the owner's already-planned state copies.
    /// Copy records are borrowed only during recording; their actual mappings
    /// remain in the same Step's operands through every accepted reader.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_graph_with_copies<'a>(
        &'a self,
        graph: &Graph<'_>,
        layers: core::ops::Range<u32>,
        segments: u32,
        rows: u32,
        arena: u64,
        places: &dyn Places,
        plans: &[GroupPlan<'_, 'a, 'image>],
        tokens: &[u32],
        bank: &'a BankBinding<'a>,
        positions: Option<PositionRows<'a>>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
        copies: &[(u64, u64, u64)],
        mtp: MtpRows,
    ) -> gpu::Result<Program<'a, 'image>> {
        self.compile_graph_banks(
            graph,
            layers,
            segments,
            rows,
            arena,
            places,
            plans,
            tokens,
            StateBanks::One(bank),
            positions,
            registry,
            storage,
            key,
            batch,
            batch,
            operands,
            copies,
            mtp,
        )
    }
    /// Same architecture graph and recorder, with an immutable bank-group row
    /// table. The complete engine batch remains the Program's retirement proof.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_graph_banked_with_copies<'a>(
        &'a self,
        graph: &Graph<'_>,
        layers: core::ops::Range<u32>,
        segments: u32,
        rows: u32,
        arena: u64,
        places: &dyn Places,
        plans: &[GroupPlan<'_, 'a, 'image>],
        tokens: &[u32],
        banks: BankGroups<'_, 'a>,
        positions: Option<PositionRows<'a>>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
        copies: &[(u64, u64, u64)],
        mtp: MtpRows,
    ) -> gpu::Result<Program<'a, 'image>> {
        if banks.rows() != rows {
            return Err(gpu::Error::Invalid);
        }
        self.compile_graph_banks(
            graph,
            layers,
            segments,
            rows,
            arena,
            places,
            plans,
            tokens,
            StateBanks::Groups(banks),
            positions,
            registry,
            storage,
            key,
            batch,
            batch,
            operands,
            copies,
            mtp,
        )
    }
    /// Record kernels from explicit input Work metadata while retaining the
    /// complete enclosing Step batch as the Program's retirement proof.
    /// Input Work is consumed during recording; its mapped data and every bank
    /// remain in the retained operands. No completed Program is retagged.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_graph_with_input_work<'a>(
        &'a self,
        graph: &Graph<'_>,
        layers: core::ops::Range<u32>,
        segments: u32,
        rows: u32,
        arena: u64,
        places: &dyn Places,
        plans: &[GroupPlan<'_, 'a, 'image>],
        tokens: &[u32],
        bank: &'a BankBinding<'a>,
        positions: Option<PositionRows<'a>>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        input_work: &[Work],
        operands: &'a [&'a Mapping],
        copies: &[(u64, u64, u64)],
        mtp: MtpRows,
    ) -> gpu::Result<Program<'a, 'image>> {
        self.compile_graph_banks(
            graph,
            layers,
            segments,
            rows,
            arena,
            places,
            plans,
            tokens,
            StateBanks::One(bank),
            positions,
            registry,
            storage,
            key,
            batch,
            input_work,
            operands,
            copies,
            mtp,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn compile_graph_banks<'a>(
        &'a self,
        graph: &Graph<'_>,
        layers: core::ops::Range<u32>,
        segments: u32,
        rows: u32,
        arena: u64,
        places: &dyn Places,
        plans: &[GroupPlan<'_, 'a, 'image>],
        tokens: &[u32],
        banks: StateBanks<'_, 'a>,
        positions: Option<PositionRows<'a>>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        input_work: &[Work],
        operands: &'a [&'a Mapping],
        copies: &[(u64, u64, u64)],
        mtp: MtpRows,
    ) -> gpu::Result<Program<'a, 'image>> {
        let private = [storage.descriptors, storage.push, storage.signal];
        let program = self
            .record_sequence(registry, storage, key, batch, operands, false, |sequence| {
                for &(source, destination, bytes) in copies {
                    let source = program::locate(operands, source, bytes)?;
                    let destination = program::locate(operands, destination, bytes)?;
                    copy_range(source, destination, registry, &private, operands, sequence)?;
                }
                let vocabulary = Vocabulary {
                    model: self,
                    banks,
                    batch: input_work,
                    operands,
                    private,
                    sequence: RefCell::new(sequence),
                    registry,
                    plans,
                    tokens,
                    mtp,
                    positions,
                    failure: Cell::new(None),
                };
                match compose(
                    graph,
                    &vocabulary,
                    &PlanPlaces {
                        model: self,
                        places,
                        plans,
                    },
                    layers,
                    segments,
                    rows,
                    arena,
                ) {
                    Ok(_) => Ok(()),
                    Err(_) => Err(vocabulary.failure.take().unwrap_or(gpu::Error::Invalid)),
                }
            })?
            .with_bank(banks.primary());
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
