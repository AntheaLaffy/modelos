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
/// no protection change; a host build's heap is not executable, so it marks
/// each fresh mapping executable before calling into it. Both
/// cases are the same `Mmap`: allocate the whole segment space, let the
/// loader copy each segment in, and release it when the object drops.
struct Map;

impl Map {
    /// Make `len` bytes at `at` executable. The guest's mapping already is;
    /// a host heap's pages are not until `mprotect` says so.
    #[cfg(not(target_os = "none"))]
    unsafe fn executable(at: *mut u8, len: usize) {
        extern "C" {
            fn mprotect(address: *mut c_void, len: usize, prot: i32) -> i32;
        }
        // PROT_READ | PROT_WRITE | PROT_EXEC on the host's own heap.
        let _ = mprotect(at.cast(), len, 0x1 | 0x2 | 0x4);
    }
    /// A kernel build reaches its own code through the direct map, where the
    /// page-table walk already allows execution; nothing to do.
    #[cfg(target_os = "none")]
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
        placement: crate::engine::policy::abi::Placement,
        counters: crate::engine::policy::Counters,
        link: u64,
        table: Option<&dyn crate::engine::policy::SwapTable>,
        inputs: &Inputs,
        join: Option<(&dyn Fn(u32, u32) -> crate::Result<crate::model::join::Eligibility>, crate::model::join::Bank<'_>)>,
    ) -> Option<crate::engine::policy::abi::Placement> {
        let mut context = abi::Context {
            placement,
            placement_out: placement,
            counters,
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
        let next = context.placement_out;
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
        // strategy before changing any cell or marking the table as the policy's.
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
            queue: *queue,
            request: *request,
            plan: own,
            ..abi::Context::default()
        };
        if self.object.run(&mut context) != abi::OK || context.plan.rows == 0 {
            return own;
        }
        context.plan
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
        drafts.outcome = table.take_outcome().unwrap_or_default();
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
#[derive(Default)]
pub(crate) struct Inputs {
    pub kv: Option<abi::KvRow>,
    /// Every row the model published, in its own order.
    pub states: alloc::boxed::Box<[abi::StateRow]>,
}

impl Inputs {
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

#[cfg(test)]
#[path = "loaded_tests.rs"]
pub(crate) mod tests;
