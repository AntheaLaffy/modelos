// SPDX-License-Identifier: MIT
//! A policy that is an ELF shared object, loaded into a running Instance
//! (docs/todo.md 4a; quote 399).
//!
//! The OS has no dynamic loader of its own (no Linux modules, no user mode),
//! so `elf_loader` maps the object's segments, relocates them and resolves
//! its imports; the mapping, the symbol scope and the ABI are ours. The
//! object is built against `modelos-policy-abi`, exports one entry
//! (`mos_policy`) and the version it was built for (`mos_policy_version`),
//! and imports nothing: the loader resolves a name only against what this
//! module exports, and refuses an object that wants anything else.
//!
//! The object runs between Steps, on the owner core, and only writes the
//! tables it is handed. Nothing here is on a token path.

use crate::engine::policy::abi;
use alloc::boxed::Box;
use core::alloc::Layout;
use core::ffi::c_void;
use core::ptr::NonNull;
use elf_loader::{
    mmap::{MapFlags, Mmap, ProtFlags},
    Loader, RelocatedDylib,
};

/// Page size the loader's own segment arithmetic assumes.
const PAGE: usize = 0x1000;

/// The one page mapping the host and the guest each provide.
///
/// The guest's direct map is writable and executable RAM, so a segment needs
/// no protection change; a host test's heap is not executable, so the test
/// build marks each fresh mapping executable before calling into it. Both
/// cases are the same `Mmap`: allocate the whole segment space, let the
/// loader copy each segment in, and release it when the object drops.
struct Map;

impl Map {
    /// Make `len` bytes at `at` executable. The guest's mapping already is;
    /// a host test's heap pages are not until `mprotect` says so.
    #[cfg(test)]
    unsafe fn executable(at: *mut u8, len: usize) {
        extern "C" {
            fn mprotect(address: *mut c_void, len: usize, prot: i32) -> i32;
        }
        // PROT_READ | PROT_WRITE | PROT_EXEC on a host test's own heap.
        let _ = mprotect(at.cast(), len, 0x1 | 0x2 | 0x4);
    }
    /// A kernel build reaches its own code through the direct map, where the
    /// page-table walk already allows execution; nothing to do.
    #[cfg(not(test))]
    unsafe fn executable(_at: *mut u8, _len: usize) {}
}

impl Mmap for Map {
    unsafe fn mmap(
        addr: Option<usize>,
        len: usize,
        _prot: ProtFlags,
        _flags: MapFlags,
        _offset: usize,
        _fd: Option<i32>,
        need_copy: &mut bool,
    ) -> elf_loader::Result<NonNull<c_void>> {
        *need_copy = true;
        if let Some(addr) = addr {
            // A later segment of the same object: the loader placed the
            // object's whole span at the first call, so this is inside it.
            return Ok(NonNull::new_unchecked(addr as *mut c_void));
        }
        let layout = Layout::from_size_align_unchecked(len, PAGE);
        let memory = alloc::alloc::alloc(layout);
        if memory.is_null() {
            return Err(elf_loader::Error::ParseEhdrError {
                msg: "policy segment space".into(),
            });
        }
        Map::executable(memory, len);
        Ok(NonNull::new_unchecked(memory.cast()))
    }
    unsafe fn mmap_anonymous(
        addr: usize,
        len: usize,
        _prot: ProtFlags,
        _flags: MapFlags,
    ) -> elf_loader::Result<NonNull<c_void>> {
        let at = addr as *mut u8;
        // A `.bss` tail inside the object's own span, already zeroed here by
        // the loader's first mapping; clearing again keeps the contract.
        core::slice::from_raw_parts_mut(at, len).fill(0);
        Ok(NonNull::new_unchecked(at.cast()))
    }
    unsafe fn munmap(addr: NonNull<c_void>, len: usize) -> elf_loader::Result<()> {
        alloc::alloc::dealloc(
            addr.as_ptr().cast(),
            Layout::from_size_align_unchecked(len, PAGE),
        );
        Ok(())
    }
    unsafe fn mprotect(
        _addr: NonNull<c_void>,
        _len: usize,
        _prot: ProtFlags,
    ) -> elf_loader::Result<()> {
        Ok(())
    }
}

/// The object's bytes, read by offset.
///
/// `elf_loader`'s own `ElfBinary` slices its input directly, so an object
/// whose header names a section past the bytes it carries panics inside the
/// loader instead of failing the load. A control port carries whatever a
/// client sent, so the read is bounds-checked here and a short object is a
/// refusal.
struct Bytes<'a> {
    data: &'a [u8],
}

impl elf_loader::object::ElfObject for Bytes<'_> {
    fn file_name(&self) -> &core::ffi::CStr {
        // A name for the loader's own diagnostics; it opens no file.
        c"policy"
    }
    fn read(&mut self, buf: &mut [u8], offset: usize) -> elf_loader::Result<()> {
        let end = offset
            .checked_add(buf.len())
            .filter(|end| *end <= self.data.len())
            .ok_or(elf_loader::Error::ParseEhdrError {
                msg: "policy shorter than its header names".into(),
            })?;
        buf.copy_from_slice(&self.data[offset..end]);
        Ok(())
    }
    fn as_fd(&self) -> Option<i32> {
        None
    }
}

/// Symbols a loaded policy may import. Empty: the ABI is tables and
/// arithmetic, so a policy that names any symbol at all was built against
/// something this OS does not export, and is refused rather than bound to a
/// guess.
fn import(_name: &str) -> Option<*const ()> {
    None
}

/// One loaded policy: its mapped object, its entry, and the ABI it names.
struct Loaded {
    /// Kept, never read: it owns the mapping `entry` points into, and a
    /// policy's code lives in those segments, not in this module's.
    _object: RelocatedDylib<'static>,
    entry: abi::Entry,
    version: u32,
    /// The `HOOK_*` bits the object serves.
    hooks: u32,
    bytes: usize,
}

impl Loaded {
    /// Map, relocate and look up one policy object.
    ///
    /// The object must be `ET_DYN`, export `mos_policy_version` as its ABI
    /// version, `mos_policy_hooks` as the hooks it serves and `mos_policy` as
    /// its one entry. Anything else is `Invalid`;
    /// nothing is retained on a refusal.
    fn new(bytes: &[u8]) -> crate::Result<Self> {
        if bytes.len() < 4 || bytes[..4] != [0x7f, b'E', b'L', b'F'] {
            return Err(crate::Error::Invalid);
        }
        let mut loader = Loader::<Map>::new();
        let input = Bytes { data: bytes };
        let object = loader
            .easy_load_dylib(input)
            .map_err(|_| crate::Error::Invalid)?;
        // Nothing to resolve against: a policy imports nothing, and a shared
        // object scope of one object is this object itself.
        let scope = core::iter::empty::<&'static RelocatedDylib<'static>>();
        let object = object
            .easy_relocate(scope, &import)
            .map_err(|_| crate::Error::Invalid)?;
        // Safety: the object stays mapped in `self` for as long as either
        // symbol is read, and both are the object's own definitions.
        let version = unsafe { object.get::<u32>(abi::VERSION_SYMBOL) }
            .map(|symbol| unsafe { *(symbol.into_raw() as *const u32) })
            .ok_or(crate::Error::Invalid)?;
        if version != abi::VERSION {
            return Err(crate::Error::Invalid);
        }
        let hooks = unsafe { object.get::<u32>(abi::HOOKS_SYMBOL) }
            .map(|symbol| unsafe { *(symbol.into_raw() as *const u32) })
            .ok_or(crate::Error::Invalid)?;
        let entry = unsafe { object.get::<abi::Entry>(abi::ENTRY) }
            .map(|symbol| *symbol)
            .ok_or(crate::Error::Invalid)?;
        let bytes = object.map_len();
        Ok(Self {
            _object: object,
            entry,
            version,
            hooks,
            bytes,
        })
    }
    /// Run the policy for one round. The caller owns every table the context
    /// names and keeps them alive across the call.
    fn run(&self, context: &mut abi::Context) -> i32 {
        (self.entry)(context as *mut abi::Context)
    }
    /// Whether the object serves `hook`.
    fn serves(&self, hook: u32) -> bool {
        self.hooks & hook != 0
    }
}

/// The policy every Instance loads at registration (`os/policy-default`,
/// built by `os/build.rs`): Strata's run-time rules. A control-port attach
/// replaces it.
pub const DEFAULT: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/policy-default/x86_64-unknown-linux-gnu/release/libmodelos_policy_default.so"
));

/// One Instance's policy object and the adaptive tier's scratch table.
///
/// The scratch is the ABI's own `Swaps`, allocated once per attachment and
/// zeroed: a policy reads the mechanism's state from it and writes its next
/// entries into it, and this side copies only the span the model's geometry
/// names, so a policy round costs one segment's copy rather than the whole
/// array.
pub struct Policy {
    object: Loaded,
    /// The object's bytes, to map it again when a new model binds.
    image: Box<[u8]>,
    swaps: Box<abi::Swaps>,
    /// The Join table a round hands the object: the mechanism's facts in,
    /// the policy's destinations out. Boxed because it is the largest table
    /// the ABI carries, and retained because a round runs once a Step.
    join: Box<abi::Join>,
}

impl Policy {
    /// Load an object for an Instance.
    pub fn new(bytes: &[u8]) -> crate::Result<Self> {
        let object = Loaded::new(bytes)?;
        let image = bytes.into();
        let swaps = Box::<abi::Swaps>::new_zeroed();
        let join = Box::<abi::Join>::new_zeroed();
        // Both are plain data, so all-zero is the empty table.
        Ok(Self {
            object,
            image,
            swaps: unsafe { swaps.assume_init() },
            join: unsafe { join.assume_init() },
        })
    }
    /// The ABI version the object was built for.
    pub fn version(&self) -> u32 {
        self.object.version
    }
    /// Bytes the object's segments occupy.
    pub fn bytes(&self) -> usize {
        self.object.bytes
    }
    /// A newly bound model counts from zero, so the object starts over: a
    /// fresh mapping of the same bytes, with nothing it learned.
    pub(crate) fn restart(&mut self) -> crate::Result<()> {
        self.object = Loaded::new(&self.image)?;
        Ok(())
    }
    /// The placement and tier hooks, in one round between Steps.
    ///
    /// The mechanism's counted state fills the ABI tables, the object runs
    /// once, and what it wrote becomes the mechanism's next table. A refusal
    /// (`INVALID`/`UNSUPPORTED` from the object) leaves both as they were.
    pub(crate) fn place(
        &mut self,
        placement: crate::engine::policy::Placement,
        counters: crate::engine::policy::Counters,
        link: u64,
        table: Option<&dyn crate::engine::policy::SwapTable>,
        inputs: &Inputs,
        join: Option<(&dyn Fn(u32, u32) -> crate::Result<crate::model::join::Eligibility>, crate::model::join::Bank<'_>)>,
    ) -> Option<crate::engine::policy::Placement> {
        let mut context = abi::Context {
            placement: to_abi(placement),
            placement_out: to_abi(placement),
            counters: abi::Counters {
                alone_windows: counters.alone_windows,
                decode_windows: counters.decode_windows,
                pool_ns: counters.pool_ns,
                pool_jobs: counters.pool_jobs,
                blob_bytes: counters.blob_bytes,
                pcie_image: counters.pcie_image,
            },
            link,
            hooks: abi::HOOK_PLACEMENT,
            kv: inputs.kv.unwrap_or_default(),
            kv_present: u32::from(inputs.kv.is_some()),
            ..abi::Context::default()
        };
        if !self.object.serves(abi::HOOK_PLACEMENT) {
            return None;
        }
        let table = table.filter(|_| self.object.serves(abi::HOOK_TIER));
        if let Some(table) = table {
            fill(&mut self.swaps, table);
            context.hooks |= abi::HOOK_TIER;
            context.swaps = &mut *self.swaps as *mut abi::Swaps;
        }
        // A model whose Join geometry is wider than the ABI's runs without
        // the hook rather than with a table a policy would read as whole.
        let join = match join {
            Some(join) if self.object.serves(abi::HOOK_JOIN) && self.fill_join(join) => Some(join),
            _ => None,
        };
        context = context.with_inputs(&inputs.states, join.map(|_| &mut *self.join));
        if self.object.run(&mut context) != abi::OK {
            return None;
        }
        if let Some(table) = table {
            apply(&self.swaps, table);
        }
        if let Some(join) = join {
            self.publish_join(join.1);
        }
        let next = from_abi(context.placement_out);
        (next != placement).then_some(next)
    }
    /// Fill the Join scratch with the mechanism's tables and facts.
    ///
    /// Only the span the model names is written: a layer past its geometry
    /// and a key past its dictionary stay zero. `false` means the model's
    /// geometry is larger than the ABI's, so the round runs without the
    /// hook rather than with a table a policy would read as whole.
    fn fill_join(&mut self, (engine, bank): (&dyn Fn(u32, u32) -> crate::Result<crate::model::join::Eligibility>, crate::model::join::Bank<'_>)) -> bool {
        let (layers, entries) = (bank.layers(), bank.entries());
        if layers as usize > abi::JOIN_LAYERS || entries as usize > abi::JOIN_ENTRIES {
            return false;
        }
        let join_out = &mut *self.join;
        join_out.layers = layers;
        join_out.entries = entries;
        join_out.resident = [0; abi::JOIN_BITS];
        join_out.probe = [0; abi::JOIN_BITS];
        join_out.publish = 0;
        for layer in 0..layers as usize {
            join_out.strategy[layer] = unsafe { bank.strategies()[layer].get().read_volatile() };
            // The ABI's targets are layer-major at `JOIN_ENTRIES`, so a
            // model with a narrower dictionary still names its own keys
            // last-layer-first-wins and no stale row survives.
            let at = layer * abi::JOIN_ENTRIES;
            for key in 0..entries as usize {
                let facts = engine(layer as u32, key as u32).unwrap_or_default();
                if facts.resident {
                    abi::Join::set_fact(&mut join_out.resident, layer as u32, key as u32, true);
                }
                if facts.probe {
                    abi::Join::set_fact(&mut join_out.probe, layer as u32, key as u32, true);
                }
                join_out.targets[at + key] = 0;
            }
        }
        true
    }
    /// Publish incoming policy output only as a complete valid bank.
    fn publish_join(&mut self, bank: crate::model::join::Bank<'_>) {
        if self.join.publish == 0
            || self.join.layers != bank.layers() || self.join.entries != bank.entries()
        {
            return;
        }
        // The object is an external input. Bank validates every target and
        // strategy before changing any cell or installing its actual writer.
        unsafe {
            let _ = bank.publish(&self.join.strategy[..bank.layers() as usize],
                &self.join.targets, abi::JOIN_ENTRIES);
        }
    }
    /// The `plan` hook: how much of the queue one Step takes, and how far a
    /// newly admitted Request may run.
    ///
    /// The mechanism's own plan is handed in, so an object that changes
    /// nothing leaves it; it also stands for an object that does not serve
    /// the hook, refuses, or answers a plan of zero rows, which is "no plan",
    /// never a Step that takes nothing.
    pub(crate) fn plan(
        &self,
        queue: &crate::engine::policy::Queue,
        request: &crate::engine::policy::Request,
        budget: u64,
    ) -> crate::engine::policy::Plan {
        let own = crate::engine::policy::plan(queue, request, budget, budget);
        if !self.object.serves(abi::HOOK_PLAN) {
            return own;
        }
        let mut context = abi::Context {
            hooks: abi::HOOK_PLAN,
            queue: abi::Queue {
                waiting: queue.waiting,
                rows: queue.rows,
                capacity: queue.capacity,
            },
            request: abi::Request {
                request: request.request,
                instance: request.instance,
                deadline: request.deadline,
                work: request.work,
            },
            plan: abi::Plan {
                rows: own.rows,
                chunk: own.chunk,
                tokens: own.tokens,
            },
            ..abi::Context::default()
        };
        if self.object.run(&mut context) != abi::OK || context.plan.rows == 0 {
            return own;
        }
        crate::engine::policy::Plan {
            rows: context.plan.rows,
            chunk: context.plan.chunk,
            tokens: context.plan.tokens,
        }
    }
    /// The route hook: the tier costs the mechanism measured, and the
    /// variant this object picks for them.
    ///
    /// `None` (nothing measured, or an object without the hook) leaves the
    /// mechanism's own choice. The record is small, so it is built on this
    /// call's stack: a route runs on activation, not per token.
    pub(crate) fn route(&self, costs: &crate::engine::policy::Costs) -> Option<usize> {
        if !self.object.serves(abi::HOOK_ROUTE) {
            return None;
        }
        let mut tier = abi::Tier {
            bytes: costs.bytes,
            latency_ns: costs.latency_ns,
            bytes_per_second: costs.bytes_per_second,
            variants: costs.variants,
            choice: -1,
        };
        let mut context = abi::Context {
            hooks: abi::HOOK_ROUTE,
            tier: &mut tier as *mut abi::Tier,
            ..abi::Context::default()
        };
        if self.object.run(&mut context) != abi::OK {
            return None;
        }
        let choice = usize::try_from(tier.choice).ok()?;
        (choice < tier.latency_ns.len()).then_some(choice)
    }
    /// The draft hook, after the placement one: what the last window did,
    /// the window the model will run next, and the lookup drafts this object
    /// picks for it. A model with no next window still hands the outcome, so
    /// the object learns from it.
    pub(crate) fn draft(
        &mut self,
        table: &mut dyn crate::engine::policy::DraftTable,
        inputs: &Inputs,
    ) {
        if !self.object.serves(abi::HOOK_DRAFT) {
            return;
        }
        let mut drafts = abi::Drafts::EMPTY;
        drafts.outcome = outcome_of(table.take_outcome());
        let window = table.next_window();
        if let Some((history, mtp, widest)) = window {
            drafts.history = history.as_ptr();
            drafts.history_len = history.len() as u32;
            let m = mtp.len().min(abi::DRAFTS);
            drafts.mtp[..m].copy_from_slice(&mtp[..m]);
            drafts.mtp_len = m as u32;
            drafts.widest = widest as u32;
        }
        let mut context = abi::Context {
            hooks: abi::HOOK_DRAFT,
            drafts: &mut drafts as *mut abi::Drafts,
            ..abi::Context::default()
        }
        .with_inputs(&inputs.states, None);
        context.kv = inputs.kv.unwrap_or_default();
        context.kv_present = u32::from(inputs.kv.is_some());
        let history_len = drafts.history_len as usize;
        if self.object.run(&mut context) != abi::OK || window.is_none() {
            return;
        }
        let len = (drafts.lookup_len as usize).min(abi::DRAFTS);
        if len == 0 || drafts.matched as usize > history_len {
            return;
        }
        table.set_lookup(&drafts.lookup[..len], drafts.matched as usize);
    }
}

fn outcome_of(sum: Option<crate::engine::policy::DraftOutcome>) -> abi::DraftOutcome {
    let Some(o) = sum else {
        return abi::DraftOutcome::default();
    };
    abi::DraftOutcome {
        flags: if o.lookup {
            abi::DraftOutcome::LOOKUP
        } else {
            0
        },
        rows: o.rows as u32,
        accepted: o.accepted as u32,
        matched: o.matched as u32,
        ms: o.ms,
    }
}

/// The ABI form of the placement table.
fn to_abi(p: crate::engine::policy::Placement) -> abi::Placement {
    abi::Placement {
        lru: u32::from(p.lru),
        pcie_num: p.pcie_num.map_or(-1, i32::from),
        pcie_auto: p.pcie_auto.map_or(-1, i32::from),
        prefill: u32::from(p.prefill),
        tail_skip: u32::from(p.tail_skip),
        ram_keep: u32::from(p.ram_keep),
    }
}

/// The engine form of the placement table. A share a policy wrote outside
/// `u16` (or -1) names none, which is the table's own "unset".
fn from_abi(p: abi::Placement) -> crate::engine::policy::Placement {
    crate::engine::policy::Placement {
        lru: p.lru != 0,
        pcie_num: u16::try_from(p.pcie_num).ok(),
        pcie_auto: u16::try_from(p.pcie_auto).ok(),
        prefill: p.prefill != 0,
        tail_skip: p.tail_skip.min(u32::from(u8::MAX)) as u8,
        ram_keep: p.ram_keep.min(u32::from(crate::memory::tier::seed::WHOLE)) as u16,
    }
}

/// The ABI's form of one mechanism counter row.
fn counts(counts: crate::memory::access::AccessCounts) -> abi::Counts {
    abi::Counts {
        notifications: counts.notifications,
        accesses: counts.accesses,
        subregions: counts.subregions,
    }
}

/// The inputs a model kept for its policy hooks: the native KV pool's last
/// observation and every retained state-view row.
///
/// Both are read-only and optional. The rows are copied into ABI records
/// here, once per round, because a model's counters are Rust cells rather
/// than an array a policy may read: the policy sees values, never the
/// mechanism's owns them, and a row names the exact Object/version it
/// was reported for.
pub(crate) struct Inputs {
    pub kv: Option<abi::KvRow>,
    /// Every row the model published, in its own order.
    pub states: alloc::boxed::Box<[abi::StateRow]>,
}

impl Inputs {
    /// No observation.
    #[cfg(test)]
    pub(crate) fn none() -> Self {
        Self {
            kv: None,
            states: alloc::vec::Vec::new().into_boxed_slice(),
        }
    }
    /// Read what the Instance's engine kept for a between-Steps round.
    pub(crate) fn of(kv: Option<crate::memory::access::Usage>, states: Option<crate::memory::access::StateCounters<'_>>) -> Self {
        let kv = kv.map(|usage| {
            abi::KvRow {
                object_namespace: usage.object.namespace,
                object_slot: usage.object.slot,
                version: usage.version,
                counts: counts(usage.counts),
            }
        });
        let states: alloc::vec::Vec<abi::StateRow> = match states {
            Some(rows) => rows
                .observations()
                .map(|usage| {
                    abi::StateRow {
                        object_namespace: usage.object.namespace,
                        object_slot: usage.object.slot,
                        version: usage.version,
                        offset: usage.offset,
                        bytes: usage.bytes,
                        bank: usage.bank,
                        role: usage.role,
                        layer: usage.layer,
                        counts: counts(usage.counts),
                    }
                })
                .collect(),
            None => alloc::vec::Vec::new(),
        };
        Self {
            kv,
            states: states.into_boxed_slice(),
        }
    }
}

/// Copy the mechanism's swap table into the ABI scratch, over the span the
/// model's geometry names.
fn fill(scratch: &mut abi::Swaps, table: &dyn crate::engine::policy::SwapTable) {
    let (layers, experts) = table.geometry();
    scratch.layers = layers;
    scratch.experts = experts;
    let count = (layers.min(64) as usize) * (experts.min(512) as usize);
    if let Some(usage) = table.usage() {
        let n = usage.len().min(count);
        scratch.usage[..n].copy_from_slice(&usage[..n]);
    }
    for layer in 0..layers.min(64) {
        for expert in 0..experts.min(512) {
            let at = layer as usize * 512 + expert as usize;
            let (byte, bit) = (at / 8, 1u8 << (at % 8));
            if table.resident(layer, expert) {
                scratch.resident[byte] |= bit;
            } else {
                scratch.resident[byte] &= !bit;
            }
            if table.at_hand(layer, expert) {
                scratch.at_hand[byte] |= bit;
            } else {
                scratch.at_hand[byte] &= !bit;
            }
        }
    }
    for i in 0..abi::SWAPS {
        match table.entry(i) {
            Some((swap, round)) => {
                scratch.entries[i] = swap;
                scratch.rounds[i] = round;
            }
            None => {
                scratch.entries[i] = abi::Swap::default();
                scratch.rounds[i] = 0;
            }
        }
    }
}

/// Give the mechanism whatever the policy wrote: its entries first, then the
/// routing counts it decayed or grew, so a swap's bookkeeping and the counts
/// it was chosen from land in one round.
fn apply(scratch: &abi::Swaps, table: &dyn crate::engine::policy::SwapTable) {
    let (layers, experts) = table.geometry();
    // Entries the policy dropped, then the ones it holds: a `write` needs the
    // slot free, which is the mechanism's own contract.
    for i in 0..abi::SWAPS {
        let held = table.entry(i);
        if scratch.rounds[i] == 0 {
            if held.is_some() {
                table.clear(i);
            }
            continue;
        }
        let next = scratch.entries[i];
        if held.is_some_and(|(have, _)| have == next) {
            continue;
        }
        if held.is_some() {
            table.clear(i);
        }
        let _ = table.write(i, next, scratch.rounds[i]);
    }
    if layers == scratch.layers && experts == scratch.experts {
        if let Some(usage) = table.usage() {
            let count = (layers.min(64) as usize) * (experts.min(512) as usize);
            let n = usage.len().min(count);
            usage[..n].copy_from_slice(&scratch.usage[..n]);
        }
    }
}

/// A policy object built in the test: `os/policy-sample`, compiled here with
/// the pinned toolchain and the shape a policy is built in (`-nostartfiles`,
/// `panic = "abort"`, `#![no_std]`).
///
/// Built once per test binary, into `OUT_DIR`, so every test that loads a
/// policy loads the same object and no `.so` is checked in.
#[cfg(test)]
extern crate std;

#[cfg(test)]
pub(crate) fn sample() -> &'static [u8] {
    static BYTES: std::sync::OnceLock<std::vec::Vec<u8>> = std::sync::OnceLock::new();
    BYTES.get_or_init(|| {
        let manifest = concat!(env!("CARGO_MANIFEST_DIR"), "/policy-sample/Cargo.toml");
        let target = concat!(env!("OUT_DIR"), "/policy-sample");
        let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
        let output = std::process::Command::new(cargo)
            .args(["build", "--offline", "--release", "--manifest-path"])
            .arg(manifest)
            .args(["--target-dir"])
            .arg(target)
            // The link flag is the build shape; a `RUSTFLAGS` inherited from
            // a kernel build (a different code model, no redzone) would make
            // this object a different one, so it is set here and not passed.
            .env_remove("CARGO_ENCODED_RUSTFLAGS")
            .env("RUSTFLAGS", "-C link-arg=-nostartfiles")
            .output()
            .expect("cargo builds the sample policy");
        assert!(
            output.status.success(),
            "the sample policy builds: {}",
            std::string::String::from_utf8_lossy(&output.stderr)
        );
        let bytes = std::fs::read(concat!(
            env!("OUT_DIR"),
            "/policy-sample/release/libmodelos_policy_sample.so"
        ))
        .expect("the sample's shared object is where cargo put it");
        assert!(!bytes.is_empty());
        bytes
    })
}

#[cfg(test)]
mod tests {
    //! The loader against an object built from `os/policy-sample`.
    //!
    //! The test builds that crate (`cargo build --offline --release` with
    //! `RUSTFLAGS=-C link-arg=-nostartfiles`) and loads its `cdylib`, so the
    //! object under test is this tree's source and not a checked-in binary.
    //! Nothing in the image links it.
    use super::*;

    /// The table the sample writes with no input: LRU walk, share 3, no auto
    /// share, no KV observation and no state row.
    fn sample_table() -> crate::engine::policy::Placement {
        crate::engine::policy::Placement {
            lru: true,
            pcie_num: Some(3),
            pcie_auto: None,
            prefill: false,
            tail_skip: 0,
            ram_keep: 0,
        }
    }

    #[test]
    fn a_policy_built_in_the_test_loads_relocates_and_writes_its_table() {
        let mut policy = Policy::new(sample()).expect("a built object loads");
        assert_eq!(policy.version(), abi::VERSION);
        assert!(policy.bytes() >= sample().len(), "its segments cover it");
        let before = crate::engine::policy::Placement::default();
        let next = policy
            .place(before, Default::default(), 0, None, &Inputs::none(), None)
            .expect("the sample writes a different table");
        assert_eq!(next, sample_table());
        // A round that is handed its own output changes nothing, so a
        // mechanism is not rewritten every pass.
        assert_eq!(
            policy.place(next, Default::default(), 0, None, &Inputs::none(), None),
            None
        );
    }

    #[test]
    fn the_swap_and_draft_scratch_cross_the_boundary_by_value() {
        let mut policy = Policy::new(sample()).expect("a built object loads");
        // The sample writes no swaps and no drafts: what it is handed
        // crosses the call and comes back unchanged, which is what a table
        // with one writer needs from a policy that ignores that hook.
        let table = Table::new();
        let next = policy
            .place(
                crate::engine::policy::Placement::default(),
                Default::default(),
                1024,
                Some(&table),
                &Inputs::none(),
                None,
            )
            .expect("the sample writes a table");
        assert_eq!(next, sample_table());
        assert_eq!(
            table.entries.borrow().len(),
            abi::SWAPS
        );
        assert_eq!(table.usage[1], 0.25, "the mechanism's counts come back");
        let mut drafts = Drafts::new();
        policy.draft(&mut drafts, &Inputs::none());
        assert_eq!(drafts.taken, true, "the outcome is read exactly once");
    }

    #[test]
    fn the_models_counter_inputs_cross_the_abi_boundary() {
        // The sample makes both optional inputs visible: a KV observation
        // sets `prefill`, and the state rows' count is `tail_skip`. With
        // none published the table is the plain one, so absence changes
        // nothing for a policy that ignores them.
        let mut policy = Policy::new(sample()).expect("a built object loads");
        let mut inputs = Inputs::none();
        inputs.kv = Some(abi::KvRow {
            object_namespace: 2,
            object_slot: 7,
            version: 9,
            counts: abi::Counts {
                notifications: 3,
                accesses: 40,
                subregions: 2,
            },
        });
        // More rows than the ABI once carried as a fixed array: a model's
        // declared view table is wider than any constant here, so the stage
        // is model-sized and every row reaches the object.
        let mut states = alloc::vec::Vec::new();
        for at in 0..12 {
            states.push(abi::StateRow {
                object_namespace: 2,
                object_slot: 11 + at as u32,
                version: 1,
                offset: 4096 * at as u64,
                bytes: 65536,
                bank: at as u32,
                role: 1,
                layer: at as u32,
                counts: abi::Counts::default(),
            });
        }
        inputs.states = states.into_boxed_slice();
        let next = policy
            .place(
                crate::engine::policy::Placement::default(),
                Default::default(),
                0,
                None,
                &inputs,
                None,
            )
            .expect("the sample writes a table");
        assert!(next.prefill, "the KV observation reached the object");
        assert_eq!(next.tail_skip, 12, "all twelve state rows reached it");
        // The draft hook carries the same inputs.
        let mut drafts = Drafts::new();
        policy.draft(&mut drafts, &inputs);
        assert!(drafts.taken);
    }

    #[test]
    fn the_plan_hook_narrows_what_the_mechanism_would_write() {
        // The sample takes one row a Step; the compiled-in plan would take
        // four. With no queue it plans nothing, and the mechanism's own
        // sizing stands rather than a Step that takes no work.
        let policy = Policy::new(sample()).expect("a built object loads");
        let queue = crate::engine::policy::Queue {
            waiting: 3,
            rows: 12,
            capacity: 8,
        };
        let request = crate::engine::policy::Request {
            request: 1,
            instance: 1,
            deadline: 0,
            work: 4,
        };
        let compiled = crate::engine::policy::plan(&queue, &request, 16, 16);
        assert!(compiled.rows > 1, "the mechanism would take several");
        let plan = policy.plan(&queue, &request, 16);
        assert_eq!(plan.rows, 1, "the object narrowed it");
        assert_eq!(plan.chunk, compiled.chunk, "the rest is left as handed");
        let empty = crate::engine::policy::Queue::default();
        assert_eq!(
            policy.plan(&empty, &request, 16),
            crate::engine::policy::Plan::default(),
            "no plan"
        );
        // The default object leaves the plan to the mechanism.
        let default = Policy::new(DEFAULT).expect("the default object loads");
        assert_eq!(default.plan(&queue, &request, 16), compiled);
    }

    #[test]
    fn the_route_hook_reads_the_costs_and_writes_the_variant() {
        // The sample picks the cheapest measured tier, and leaves the choice
        // alone when nothing is measured. The compiled-in rule it replaces
        // answers the same, so an attached object changes no scene.
        let policy = Policy::new(sample()).expect("a built object loads");
        let mut costs = crate::engine::policy::Costs::default();
        assert_eq!(policy.route(&costs), None, "nothing measured, no choice");
        costs.latency_ns[crate::engine::policy::SELECT_GPU] = 900;
        costs.latency_ns[crate::engine::policy::SELECT_CPU] = 1200;
        assert_eq!(
            policy.route(&costs),
            Policy::new(DEFAULT).unwrap().route(&costs),
            "the object's choice is the default object's"
        );
        assert_eq!(
            policy.route(&costs),
            Some(crate::engine::policy::SELECT_GPU)
        );
        costs.latency_ns[crate::engine::policy::SELECT_CPU] = 300;
        assert_eq!(
            policy.route(&costs),
            Some(crate::engine::policy::SELECT_CPU)
        );
    }

    #[test]
    fn a_body_that_is_not_a_policy_is_refused() {
        for bytes in [
            &b""[..],
            &b"not an elf at all"[..],
            &sample()[..sample().len() / 3],
        ] {
            assert_eq!(
                Loaded::new(bytes).err(),
                Some(crate::Error::Invalid),
                "{} bytes",
                bytes.len()
            );
        }
    }

    #[test]
    fn the_default_object_learns_drafts_and_writes_the_next_windows_lookup() {
        let mut policy = Policy::new(DEFAULT).expect("the default object loads");
        let mut t = Drafts::new();
        policy.draft(&mut t, &Inputs::none());
        let (first, _, matched) = t.written.expect("the repeat's continuation is drafted");
        assert_eq!(first, 4, "what followed the earlier 1, 2, 3");
        assert!(matched >= 3);
        // The MTP's first guess disagrees: no lookup is written.
        t.mtp = [9];
        t.written = None;
        policy.draft(&mut t, &Inputs::none());
        assert_eq!(t.written, None);
        // A window with no MTP drafts needs no agreement.
        t.with_mtp = false;
        policy.draft(&mut t, &Inputs::none());
        assert!(t.written.is_some());
    }

    #[test]
    fn the_default_object_refines_the_one_request_share_and_a_fixed_share_holds() {
        // Strata's measured case (`pcie.rs`): a 13 GB/s link, 1.5 MB blobs,
        // 35 us a missed Expert, 0.55 refined to 0.15 after 48 windows.
        let run = |table: crate::engine::policy::Placement| {
            let mut policy = Policy::new(DEFAULT).expect("the default object loads");
            let mut seen = crate::engine::policy::Counters {
                alone_windows: 1,
                blob_bytes: 1_500_000,
                pcie_image: 141,
                ..Default::default()
            };
            let link = 13_000_000_000;
            assert_eq!(
                policy.place(table, seen, link, None, &Inputs::none(), None),
                None,
                "the first window starts it"
            );
            let mut changed = None;
            for _ in 0..48 {
                seen.alone_windows += 1;
                seen.pool_ns += 35_000 * 10;
                seen.pool_jobs += 10;
                let next = policy.place(table, seen, link, None, &Inputs::none(), None);
                changed = next.or(changed);
            }
            changed
        };
        let open = crate::engine::policy::Placement::default();
        assert_eq!(run(open).and_then(|t| t.pcie_auto), Some(38), "3/20 of 256");
        let fixed = crate::engine::policy::Placement {
            pcie_num: Some(0),
            ..open
        };
        assert_eq!(run(fixed), None, "a share the table fixes is never refined");
    }

    #[test]
    fn the_default_object_writes_its_swaps_every_four_decode_windows() {
        let mut policy = Policy::new(DEFAULT).expect("the default object loads");
        let mut table = Table::new();
        table.usage = [3.0, 0.5, 5.0, 1.0];
        let open = crate::engine::policy::Placement::default();
        let mut seen = crate::engine::policy::Counters::default();
        for _ in 0..3 {
            seen.decode_windows += 1;
            policy.place(open, seen, 0, Some(&table), &Inputs::none(), None);
        }
        use crate::engine::policy::SwapTable;
        assert_eq!(table.entry(0), None, "no round before the fourth window");
        seen.decode_windows += 1;
        policy.place(open, seen, 0, Some(&table), &Inputs::none(), None);
        let (swap, round) = table.entry(0).expect("Expert 2 takes Expert 1's slot");
        assert_eq!(
            (swap.layer, swap.incoming, swap.outgoing, round),
            (0, 2, 1, 1)
        );
        assert!((table.usage[2] - 3.5).abs() < 1e-6, "the counts decay");
        // Never landed: eight rounds later the entry is dropped.
        seen.decode_windows += 32;
        policy.place(open, seen, 0, Some(&table), &Inputs::none(), None);
        assert_eq!(table.entry(0), None);
        // A restart forgets the counted windows: four more start a round.
        policy.restart().unwrap();
        seen.decode_windows = 4;
        table.usage = [3.0, 0.5, 5.0, 1.0];
        policy.place(open, seen, 0, Some(&table), &Inputs::none(), None);
        assert_eq!(table.entry(0).map(|(_, round)| round), Some(1));
    }

    /// One layer of four Experts with a usage count on each.
    struct Table {
        usage: [f32; 4],
        entries: core::cell::RefCell<
            [Option<(abi::Swap, u32)>;
                abi::SWAPS],
        >,
    }
    impl Table {
        fn new() -> Self {
            Self {
                usage: [0.0, 0.25, 0.5, 0.75],
                entries: core::cell::RefCell::new([None; abi::SWAPS]),
            }
        }
    }
    impl crate::engine::policy::SwapTable for Table {
        fn geometry(&self) -> (u32, u32) {
            (1, 4)
        }
        fn usage(&self) -> Option<&mut [f32]> {
            // Safety: one owner, one round.
            Some(unsafe { &mut *(self.usage.as_ptr() as *mut [f32; 4]) })
        }
        fn resident(&self, _layer: u32, expert: u32) -> bool {
            expert < 2
        }
        fn at_hand(&self, _layer: u32, _expert: u32) -> bool {
            true
        }
        fn entry(&self, i: usize) -> Option<(abi::Swap, u32)> {
            self.entries.borrow()[i]
        }
        fn clear(&self, i: usize) {
            self.entries.borrow_mut()[i] = None;
        }
        fn write(&self, i: usize, swap: abi::Swap, round: u32) -> bool {
            self.entries.borrow_mut()[i] = Some((swap, round));
            true
        }
    }

    /// A window whose history repeats, with a draft already pending.
    struct Drafts {
        history: [u32; 15],
        mtp: [u32; 1],
        with_mtp: bool,
        taken: bool,
        written: Option<(u32, usize, usize)>,
    }
    impl Drafts {
        fn new() -> Self {
            Self {
                history: [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2, 3],
                mtp: [4],
                with_mtp: true,
                taken: false,
                written: None,
            }
        }
    }
    impl crate::engine::policy::DraftTable for Drafts {
        fn take_outcome(&mut self) -> Option<crate::engine::policy::DraftOutcome> {
            self.taken = true;
            Some(crate::engine::policy::DraftOutcome {
                lookup: true,
                rows: 3,
                accepted: 2,
                matched: 8,
                ms: 1.0,
            })
        }
        fn next_window(&self) -> Option<(&[u32], &[u32], usize)> {
            let mtp: &[u32] = if self.with_mtp { &self.mtp } else { &[] };
            Some((&self.history[..], mtp, 7))
        }
        fn set_lookup(&mut self, tokens: &[u32], matched: usize) {
            self.written = Some((tokens[0], tokens.len(), matched));
        }
    }
}
