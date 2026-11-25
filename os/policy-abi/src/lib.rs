// SPDX-License-Identifier: MIT
//! The interface a run-time policy is built against and the OS loads it
//! through (docs/todo.md item 4a).
//!
//! A policy is an ELF shared object the OS loads into a running Instance
//! between Steps: it reads what a model's mechanism counted and writes the
//! tables the mechanism reads, on no token path. Both sides name the same
//! `#[repr(C)]` records and the same one entry point, so the tables keep one
//! layout whether the policy was compiled into the image or into a shared
//! object the control port attached later.
//!
//! Nothing here allocates or names `std`; a policy is tables and arithmetic.

#![no_std]

/// The ABI's version. A loader refuses a policy built for a different one:
/// the tables' layout is the contract.
pub const VERSION: u32 = 6;

/// OK, and the tables it was handed are the ones the mechanism reads now.
pub const OK: i32 = 0;
/// The tables are inconsistent (a length beyond its array, a zero shape).
pub const INVALID: i32 = 1;
/// A hook this policy does not serve (a table the mechanism does not have).
pub const UNSUPPORTED: i32 = 2;

/// Swap entries an adaptive-tier policy may write: the mechanism's own
/// table size.
pub const SWAPS: usize = 96;
/// Layers times Experts a usage array holds.
pub const USAGE: usize = 64 * 512;
/// The widest draft table a policy reads and writes.
pub const DRAFTS: usize = 8;
/// The history a draft window carries.
pub const HISTORY: usize = 16;

/// Bits of `Context::hooks`: which of the Instance's tables this round asks
/// the policy to write.
pub const HOOK_PLACEMENT: u32 = 1;
pub const HOOK_TIER: u32 = 2;
pub const HOOK_DRAFT: u32 = 4;
pub const HOOK_JOIN: u32 = 8;
pub const HOOK_ROUTE: u32 = 16;
pub const HOOK_PLAN: u32 = 32;

/// One mechanism's counter row: what the model reported of one Object's own
/// accesses, not every access and not an ownership grant.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub notifications: u64,
    pub accesses: u64,
    pub subregions: u32,
}

/// The native KV pool's last observation (`memory::access::Usage`), when the
/// model published one.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvRow {
    pub object_namespace: u64,
    pub object_slot: u32,
    pub object_generation: u32,
    pub version: u64,
    pub epoch: u64,
    pub counts: Counts,
}

/// One physical state view's counter row (`memory::access::StateUsage`): a
/// consecutive interval of one exact Object version and epoch, in physical
/// Object-relative offsets.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StateRow {
    pub object_namespace: u64,
    pub object_slot: u32,
    pub object_generation: u32,
    pub version: u64,
    pub epoch: u64,
    pub offset: u64,
    pub bytes: u64,
    pub bank: u32,
    pub role: u32,
    pub layer: u32,
    pub counts: Counts,
}

/// The name a loader looks the entry up by.
pub const ENTRY: &str = "mos_policy";
/// The symbol a policy exports the ABI version it was built against under.
pub const VERSION_SYMBOL: &str = "mos_policy_version";

/// What a model's placement mechanism counted since its Instance started.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    pub alone_windows: u64,
    pub decode_windows: u64,
    pub pool_ns: u64,
    pub pool_jobs: u64,
    pub blob_bytes: u64,
    pub pcie_image: u32,
}

/// A model's declared bounds, as its Runtime reports them.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shape {
    pub window: u32,
    pub each: u32,
    pub prefill: u32,
    pub slots: u32,
}

/// One tier's measured cost, and the tier a policy routes to.
///
/// `latency_ns` is per token and indexed by variant, so a policy never
/// learns a second order; `choice` is the variant (`-1`: the mechanism's
/// own choice stands). A zero latency is unknown, not free.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Tier {
    pub bytes: u64,
    pub latency_ns: [u64; 4],
    pub bytes_per_second: [u64; 4],
    pub variants: u32,
    pub choice: i32,
}
impl Tier {
    pub const EMPTY: Self = Self {
        bytes: 0,
        latency_ns: [0; 4],
        bytes_per_second: [0; 4],
        variants: 0,
        choice: -1,
    };
}

/// What the queue holds, as the `fill` half of `HOOK_PLAN` sees it: the
/// Requests waiting for the model and the rows they would take, beside the
/// model's own row capacity for one Step.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Queue {
    pub waiting: u32,
    pub rows: u64,
    pub capacity: u64,
}

/// The request being admitted, as the mechanism knows it at that point.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Request {
    pub request: u64,
    pub instance: u64,
    pub deadline: u64,
    pub work: u64,
}

/// The `plan` half's answer: the next Step's rows, its chunk and the tokens
/// it may produce. Zero everywhere means "no plan", which leaves the
/// mechanism's own sizing.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub rows: u32,
    pub chunk: u64,
    pub tokens: u32,
}

/// The placement table a mechanism reads. No `Option`, so a policy writes
/// every field and the record is the whole layout: a share is -1 until it
/// names one.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    /// The RAM tier scans in the walk's order instead of the mechanism's draw.
    pub lru: u32,
    /// The fixed PCIe share, or -1.
    pub pcie_num: i32,
    /// The share `PcieAuto` refined, or -1.
    pub pcie_auto: i32,
    /// The owner may run a Step's prompt rows as the model's prefill.
    pub prefill: u32,
    /// The route rank from which a missed Expert is neither read nor computed.
    pub tail_skip: u32,
    /// The share of the RAM tier's pool the ranked seed may keep, in 256ths.
    pub ram_keep: u32,
}
impl Placement {
    /// A table with no field set: what a fresh policy is handed.
    pub const NONE: Self = Self {
        lru: 0,
        pcie_num: -1,
        pcie_auto: -1,
        prefill: 0,
        tail_skip: 0,
        ram_keep: 0,
    };
    /// The share `pcie_num` names, if it names one.
    pub fn share(self) -> Option<u16> {
        u16::try_from(self.pcie_num).ok()
    }
    /// The share `pcie_auto` refined, if it refined one.
    pub fn automatic(self) -> Option<u16> {
        u16::try_from(self.pcie_auto).ok()
    }
}

/// One adaptive-tier swap, as `policy::adapt::Swap`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Swap {
    pub gain: f32,
    pub layer: u32,
    pub incoming: u32,
    pub outgoing: u32,
}

/// What the last one-Request decode window did, as a draft policy reads it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DraftOutcome {
    /// Bit 0: the window carried a lookup draft. Bit 1: it carried MTP drafts.
    pub flags: u32,
    pub rows: u32,
    pub accepted: u32,
    pub matched: u32,
    /// The window's measured time.
    pub ms: f64,
}
impl DraftOutcome {
    pub const LOOKUP: u32 = 1;
    pub const MTP: u32 = 2;
    pub fn lookup(self) -> bool {
        self.flags & Self::LOOKUP != 0
    }
    pub fn mtp(self) -> bool {
        self.flags & Self::MTP != 0
    }
}

/// The adaptive tier's swap table: `entries` and the mechanism's own
/// `resident`/`at_hand` hold the state a policy reads and writes.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Swaps {
    /// Layers and Experts a layer; `layers * experts` usage counts follow.
    pub layers: u32,
    pub experts: u32,
    /// Per (layer, expert) routing counts, in (layer, Expert) order.
    pub usage: [f32; USAGE],
    /// Whether VRAM holds the Expert in a slot the cache filled.
    pub resident: [u8; USAGE / 8],
    /// Whether a missing Expert can come in now: the GPU maps its blob.
    pub at_hand: [u8; USAGE / 8],
    /// Entry `i`: the swap it holds.
    pub entries: [Swap; SWAPS],
    /// Entry `i`'s writing round; 0 when the entry is free.
    pub rounds: [u32; SWAPS],
    /// The round a policy is writing; the loader's `write` stamps it.
    pub round: u32,
}
impl Swaps {
    pub const EMPTY: Self = Self {
        layers: 0,
        experts: 0,
        usage: [0.0; USAGE],
        resident: [0; USAGE / 8],
        at_hand: [0; USAGE / 8],
        entries: [Swap {
            gain: 0.0,
            layer: 0,
            incoming: 0,
            outgoing: 0,
        }; SWAPS],
        rounds: [0; SWAPS],
        round: 0,
    };
    /// Whether `bits` holds bit `index`.
    pub fn bit(bits: &[u8; USAGE / 8], index: usize) -> bool {
        bits[index / 8] & (1 << (index % 8)) != 0
    }
    /// The usage count of (layer, expert), or 0 beyond the table.
    pub fn usage_at(&self, layer: u32, expert: u32) -> f32 {
        self.index(layer, expert).map_or(0.0, |i| self.usage[i])
    }
    /// Whether (layer, expert) is in the table's own span.
    pub fn index(&self, layer: u32, expert: u32) -> Option<usize> {
        (layer < self.layers && expert < self.experts)
            .then(|| (layer as usize % 64) * 512 + expert as usize)
            .filter(|i| *i < USAGE)
    }
}

/// The next one-Request decode window a draft policy writes, and what the
/// last one did.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Drafts {
    /// What the last window did; the loader fills it once.
    pub outcome: DraftOutcome,
    /// The Request's history through the token the window feeds.
    pub history: [u32; HISTORY],
    pub history_len: u32,
    /// The MTP's own drafts for it, empty when it has none.
    pub mtp: [u32; DRAFTS],
    pub mtp_len: u32,
    /// The most drafts the window carries.
    pub widest: u32,
    /// What a policy writes: the lookup drafts and their match length.
    pub lookup: [u32; DRAFTS],
    pub lookup_len: u32,
    pub matched: u32,
}
impl Drafts {
    pub const EMPTY: Self = Self {
        outcome: DraftOutcome {
            flags: 0,
            rows: 0,
            accepted: 0,
            matched: 0,
            ms: 0.0,
        },
        history: [0; HISTORY],
        history_len: 0,
        mtp: [0; DRAFTS],
        mtp_len: 0,
        widest: 0,
        lookup: [0; DRAFTS],
        lookup_len: 0,
        matched: 0,
    };
}

/// Layers a Join table may carry, and entries a layer may have: the Join
/// bank's own bound (`os/model/join.rs`), one u32 destination per entry.
pub const JOIN_LAYERS: usize = 64;
pub const JOIN_ENTRIES: usize = 512;
/// Bits a facts array holds, one per (layer, entry).
pub const JOIN_BITS: usize = JOIN_LAYERS * JOIN_ENTRIES / 8;

/// The composed prompt's Join table for one publication: what the policy
/// reads (the mechanism's per-key source facts) and what it writes (one
/// strategy per layer and one destination per (layer, key)).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Join {
    pub layers: u32,
    pub entries: u32,
    /// Per layer: the strategy its dispatch follows (a `Strategy` value).
    pub strategy: [u32; JOIN_LAYERS],
    /// Layer-major destinations, one `Target` value per (layer, key).
    pub targets: [u32; JOIN_LAYERS * JOIN_ENTRIES],
    /// Whether (layer, key) is resident in VRAM now.
    pub resident: [u8; JOIN_BITS],
    /// Whether a warm RAM-tier copy of (layer, key) has a retained GPU
    /// alias now.
    pub probe: [u8; JOIN_BITS],
    /// The policy sets this to 1 to publish its tables; 0 leaves the
    /// mechanism's own compatibility writer selected.
    pub publish: u32,
}
impl Join {
    pub const EMPTY: Self = Self {
        layers: 0,
        entries: 0,
        strategy: [0; JOIN_LAYERS],
        targets: [0; JOIN_LAYERS * JOIN_ENTRIES],
        resident: [0; JOIN_BITS],
        probe: [0; JOIN_BITS],
        publish: 0,
    };
    /// Whether `bits` holds (layer, key).
    pub fn fact(bits: &[u8; JOIN_BITS], layer: u32, key: u32) -> bool {
        let at = layer as usize * JOIN_ENTRIES + key as usize;
        at < JOIN_LAYERS * JOIN_ENTRIES && bits[at / 8] & (1 << (at % 8)) != 0
    }
    /// Record that `bits` holds (layer, key).
    pub fn set_fact(bits: &mut [u8; JOIN_BITS], layer: u32, key: u32, held: bool) {
        let at = layer as usize * JOIN_ENTRIES + key as usize;
        if at >= JOIN_LAYERS * JOIN_ENTRIES {
            return;
        }
        let mask = 1 << (at % 8);
        if held {
            bits[at / 8] |= mask;
        } else {
            bits[at / 8] &= !mask;
        }
    }
    /// The destination a policy wrote for (layer, key).
    pub fn target(&self, layer: u32, key: u32) -> Option<u32> {
        let at = layer as usize * JOIN_ENTRIES + key as usize;
        (layer < self.layers && key < self.entries).then(|| self.targets[at])
    }
}

/// What a policy is handed for one round: the tables it may write and what
/// the mechanism measured.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Context {
    /// The ABI this loader speaks; a policy may refuse a different one.
    pub version: u32,
    /// Which hooks this round asks for (the `HOOK_*` bits).
    pub hooks: u32,
    pub shape: Shape,
    pub counters: Counters,
    /// The link's measured rate in bytes a second; 0 while unmeasured.
    pub link: u64,
    /// The placement table the mechanism reads now, and the one it reads next.
    pub placement: Placement,
    pub placement_out: Placement,
    /// The swap table, when the model has one and `HOOK_TIER` is set.
    pub swaps: *mut Swaps,
    /// The draft table, when the model has one and `HOOK_DRAFT` is set.
    pub drafts: *mut Drafts,
    /// The native KV pool's last observation, and whether the model
    /// published one (`kv_present != 0`).
    pub kv: KvRow,
    pub kv_present: u32,
    /// The model's retained state-view counter rows: `state_len` of
    /// `states` are live, the rest zero.
    pub states: *const StateRow,
    pub state_len: u32,
    /// The composed prompt's Join table, when the model has one and
    /// `HOOK_JOIN` is set: the mechanism's facts in, the policy's
    /// destinations out.
    pub join: *mut Join,
    /// The tier costs, when the model measured one and `HOOK_ROUTE` is set:
    /// the numbers in, the chosen variant out.
    pub tier: *mut Tier,
    /// The admission sizing, when `HOOK_PLAN` is set: the queue and the
    /// request in, the Step's plan out.
    pub queue: Queue,
    pub request: Request,
    pub plan: Plan,
}

impl Default for Context {
    fn default() -> Self {
        Self {
            version: VERSION,
            hooks: 0,
            shape: Shape::default(),
            counters: Counters::default(),
            link: 0,
            placement: Placement::NONE,
            placement_out: Placement::NONE,
            swaps: core::ptr::null_mut(),
            drafts: core::ptr::null_mut(),
            kv: KvRow::default(),
            kv_present: 0,
            states: core::ptr::null(),
            state_len: 0,
            join: core::ptr::null_mut(),
            tier: core::ptr::null_mut(),
            queue: Queue::default(),
            request: Request::default(),
            plan: Plan::default(),
        }
    }
}

/// The context a policy is handed for a run, with the tables this side
/// filled: the model's counter inputs and, when the model has one, its Join
/// table. One place fills all three, so a policy reads the same rows
/// whichever hook this round asks for.
impl Context {
    /// Point `states` at this side's staging and `join` at its scratch.
    pub fn with_inputs(mut self, states: &[StateRow], join: Option<&mut Join>) -> Self {
        self.states = states.as_ptr();
        self.state_len = states.len() as u32;
        if let Some(join) = join {
            self.hooks |= HOOK_JOIN;
            self.join = join as *mut Join;
        }
        self
    }
}

/// The one entry a policy exports: `mos_policy`.
///
/// It reads `context` and returns `OK`, `INVALID` or `UNSUPPORTED`. A policy
/// that cannot serve a hook leaves that hook's table as it found it.
pub type Entry = extern "C" fn(context: *mut Context) -> i32;

/// A policy that keeps the tables it is handed: what the mechanism falls
/// back to when no policy is loaded.
pub extern "C" fn keep(context: *mut Context) -> i32 {
    if context.is_null() {
        return INVALID;
    }
    // Safety: the caller hands a live `Context` for the call's duration.
    let context = unsafe { &mut *context };
    context.placement_out = context.placement;
    OK
}
