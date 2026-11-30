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
    bytes: usize,
}

impl Loaded {
    /// Map, relocate and look up one policy object.
    ///
    /// The object must be `ET_DYN`, export `mos_policy_version` as its ABI
    /// version and `mos_policy` as its one entry. Anything else is `Invalid`;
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
        let entry = unsafe { object.get::<abi::Entry>(abi::ENTRY) }
            .map(|symbol| *symbol)
            .ok_or(crate::Error::Invalid)?;
        let bytes = object.map_len();
        Ok(Self {
            _object: object,
            entry,
            version,
            bytes,
        })
    }
    /// The ABI version the object was built against.
    fn version(&self) -> u32 {
        self.version
    }
    /// Bytes the object's segments occupy.
    fn bytes(&self) -> usize {
        self.bytes
    }
    /// Run the policy for one round. The caller owns every table the context
    /// names and keeps them alive across the call.
    fn run(&self, context: &mut abi::Context) -> i32 {
        (self.entry)(context as *mut abi::Context)
    }
}

/// One Instance's attached object and the adaptive tier's scratch table.
///
/// The scratch is the ABI's own `Swaps`, allocated once per attachment and
/// zeroed: a policy reads the mechanism's state from it and writes its next
/// entries into it, and this side copies only the span the model's geometry
/// names, so a policy round costs one segment's copy rather than the whole
/// array.
pub struct Policy {
    object: Loaded,
    swaps: Box<abi::Swaps>,
    /// The Join table a round hands the object: the mechanism's facts in,
    /// the policy's destinations out. Boxed because it is the largest table
    /// the ABI carries, and retained because a round runs once a Step.
    join: Box<abi::Join>,
    /// The next version a published Join table is given; identity only, so a
    /// reader can tell one publication from the next.
    join_version: u64,
}

impl Policy {
    /// Load an object for an Instance.
    pub fn new(bytes: &[u8]) -> crate::Result<Self> {
        let object = Loaded::new(bytes)?;
        let swaps = Box::<abi::Swaps>::new_zeroed();
        let join = Box::<abi::Join>::new_zeroed();
        // Both are plain data, so all-zero is the empty table.
        Ok(Self {
            object,
            swaps: unsafe { swaps.assume_init() },
            join: unsafe { join.assume_init() },
            join_version: 0,
        })
    }
    /// The ABI version the object was built for.
    pub fn version(&self) -> u32 {
        self.object.version()
    }
    /// Bytes the object's segments occupy.
    pub fn bytes(&self) -> usize {
        self.object.bytes()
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
        join: Option<&dyn JoinTable>,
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
        if let Some(table) = table {
            fill(&mut self.swaps, table);
            context.hooks |= abi::HOOK_TIER;
            context.swaps = &mut *self.swaps as *mut abi::Swaps;
        }
        // A model whose Join geometry is wider than the ABI's runs without
        // the hook rather than with a table a policy would read as whole.
        let join = match join {
            Some(join) if self.fill_join(join) => Some(join),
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
            self.publish_join(join);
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
    fn fill_join(&mut self, join: &dyn JoinTable) -> bool {
        let (layers, entries) = join.geometry();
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
            join_out.strategy[layer] = join.strategy(layer as u32);
            // The ABI's targets are layer-major at `JOIN_ENTRIES`, so a
            // model with a narrower dictionary still names its own keys
            // last-layer-first-wins and no stale row survives.
            let at = layer * abi::JOIN_ENTRIES;
            for key in 0..entries as usize {
                if join.resident(layer as u32, key as u32) {
                    abi::Join::set_fact(&mut join_out.resident, layer as u32, key as u32, true);
                }
                if join.probe(layer as u32, key as u32) {
                    abi::Join::set_fact(&mut join_out.probe, layer as u32, key as u32, true);
                }
                join_out.targets[at + key] = 0;
            }
        }
        true
    }
    /// Publish what the object wrote at the Join hook, once.
    ///
    /// A round that leaves `publish` at 0 changes nothing: the model's own
    /// compatibility writer stays in charge, exactly as an object with no
    /// Join hook. A published table is one version, and its strategies are
    /// the object's (a value outside `Resident/Probe/Scan` refuses the whole
    /// publication, which `Bank::publish` does after clearing).
    fn publish_join(&mut self, join: &dyn JoinTable) {
        if self.join.publish == 0 {
            return;
        }
        let (layers, entries) = (self.join.layers as usize, self.join.entries as usize);
        if layers == 0
            || layers > abi::JOIN_LAYERS
            || entries > abi::JOIN_ENTRIES
            || self.join.strategy[..layers]
                .iter()
                .any(|s| crate::model::join::Strategy::try_from(*s).is_err())
        {
            return;
        }
        let version = join.version().max(self.join_version) + 1;
        let targets = &self.join.targets;
        if join
            .publish(version, &self.join.strategy[..layers], targets)
            .is_ok()
        {
            self.join_version = version;
        }
    }
    /// The `plan` hook: how much of the queue one Step takes, and how far a
    /// newly admitted Request may run.
    ///
    /// `None` leaves the mechanism's compiled-in sizing, which is what an
    /// object that answers `Plan::default()` gets too: a plan of zero rows
    /// is "no plan", never a Step that takes nothing.
    pub(crate) fn plan(
        &self,
        queue: &crate::engine::policy::Queue,
        request: &crate::engine::policy::Request,
        budget: u64,
    ) -> Option<crate::engine::policy::Plan> {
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
            ..abi::Context::default()
        };
        // The plan the mechanism would write is what the object refines: it
        // is handed in as the queue's own answer, so a policy that changes
        // nothing leaves it.
        let fallback = crate::engine::policy::plan(queue, request, budget, budget);
        context.plan = abi::Plan {
            rows: fallback.rows,
            chunk: fallback.chunk,
            tokens: fallback.tokens,
        };
        if self.object.run(&mut context) != abi::OK {
            return None;
        }
        let plan = crate::engine::policy::Plan {
            rows: context.plan.rows,
            chunk: context.plan.chunk,
            tokens: context.plan.tokens,
        };
        (plan.rows != 0).then_some(plan)
    }
    /// The route hook: the tier costs the mechanism measured, and the
    /// variant this object picks for them.
    ///
    /// `None` (what the compiled-in rule answers when nothing is measured)
    /// leaves the mechanism's own choice. The record is small, so it is
    /// built on this call's stack: a route runs on activation, not per token.
    pub(crate) fn route(&self, costs: &crate::engine::policy::Costs) -> Option<usize> {
        let mut tier = abi::Tier {
            bytes: costs.bytes,
            latency_ns: costs.latency_ns,
            bytes_per_second: costs.bytes_per_second,
            variants: costs.variants,
            choice: -1,
        };
        let mut context = abi::Context {
            link: 0,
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
    /// The draft hook, after the placement one: the window the model will run
    /// next, and the lookup drafts this object picks for it.
    pub(crate) fn draft(
        &mut self,
        table: &mut dyn crate::engine::policy::DraftTable,
        inputs: &Inputs,
    ) {
        let outcome = table.take_outcome();
        let Some((history, mtp, widest)) = table.next_window() else {
            // A model with no next window still learns from this one; a
            // policy that only writes windows does nothing here.
            let mut drafts = abi::Drafts::EMPTY;
            drafts.outcome = outcome_of(outcome);
            let mut context = abi::Context {
                hooks: abi::HOOK_DRAFT,
                drafts: &mut drafts as *mut abi::Drafts,
                kv: inputs.kv.unwrap_or_default(),
                kv_present: u32::from(inputs.kv.is_some()),
                states: inputs.states.as_ptr(),
                state_len: inputs.states.len() as u32,
                ..abi::Context::default()
            };
            self.object.run(&mut context);
            return;
        };
        let mut drafts = abi::Drafts::EMPTY;
        drafts.outcome = outcome_of(outcome);
        let n = history.len().min(abi::HISTORY);
        drafts.history[..n].copy_from_slice(&history[..n]);
        drafts.history_len = n as u32;
        let m = mtp.len().min(abi::DRAFTS);
        drafts.mtp[..m].copy_from_slice(&mtp[..m]);
        drafts.mtp_len = m as u32;
        drafts.widest = widest as u32;
        let mut context = abi::Context {
            hooks: abi::HOOK_DRAFT,
            drafts: &mut drafts as *mut abi::Drafts,
            kv: inputs.kv.unwrap_or_default(),
            kv_present: u32::from(inputs.kv.is_some()),
            states: inputs.states.as_ptr(),
            state_len: inputs.states.len() as u32,
            ..abi::Context::default()
        };
        if self.object.run(&mut context) != abi::OK {
            return;
        }
        let len = (drafts.lookup_len as usize).min(abi::DRAFTS);
        if len == 0 || drafts.matched as usize > n {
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

/// The ABI's view of an Object's identity, from the registry's own record.
fn object_id(object: crate::memory::ObjectId) -> (u64, u32, u32) {
    (object.namespace, object.slot, object.generation)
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
/// mechanism's owns them, and a row names the exact Object/version/epoch it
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
    pub(crate) fn of<E: crate::Engine>(instance: &crate::engine::objects::Instance<E>) -> Self {
        let kv = instance.kv_usage().map(|usage| {
            let (namespace, slot, generation) = object_id(usage.object);
            abi::KvRow {
                object_namespace: namespace,
                object_slot: slot,
                object_generation: generation,
                version: usage.version,
                epoch: usage.epoch,
                counts: counts(usage.counts),
            }
        });
        let states: alloc::vec::Vec<abi::StateRow> = match instance.state_counts() {
            Some(rows) => rows
                .observations()
                .map(|usage| {
                    let (namespace, slot, generation) = object_id(usage.object);
                    abi::StateRow {
                        object_namespace: namespace,
                        object_slot: slot,
                        object_generation: generation,
                        version: usage.version,
                        epoch: usage.epoch,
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

/// The facts a Join round reads for one key, and where its destinations go.
///
/// This is the mechanism's own bank (`model::join::Bank`) plus its current
/// per-key source facts (`Instance::join_source`); the loader copies the
/// facts in, runs the object, and publishes what it wrote.
pub(crate) trait JoinTable {
    /// Layers, and entries a layer.
    fn geometry(&self) -> (u32, u32);
    /// The strategy each layer's dispatch follows now.
    fn strategy(&self, layer: u32) -> u32;
    /// The version of the tables published now; 0 means the model's own
    /// compatibility writer is in charge and no policy table is live.
    fn version(&self) -> u64;
    /// Whether the key is in VRAM now.
    fn resident(&self, layer: u32, key: u32) -> bool;
    /// Whether a warm RAM-tier copy of the key has a retained GPU alias now.
    fn probe(&self, layer: u32, key: u32) -> bool;
    /// Publish the policy's tables as one version: one strategy per layer
    /// and one destination per (layer, key), in the ABI's own layer-major
    /// layout (`targets[layer * JOIN_ENTRIES + key]`). A version of 0
    /// selects the model's own compatibility writer, so it is never
    /// published here.
    fn publish(&self, version: u64, strategy: &[u32], targets: &[u32]) -> crate::Result<()>;
}

/// The mechanism's Join bank and its per-key source facts, as one
/// `JoinTable` for a policy round.
///
/// The bank is the Instance's own charged coherent frame; the facts come
/// from `Engine::join_source`, which reads the model's current cache and
/// RAM-tier views. Neither grants a policy a source: what it publishes is
/// destinations, and a consumer still claims the real one.
pub(crate) struct BankJoin<'a, E: crate::Engine + ?Sized> {
    engine: &'a E,
    bank: crate::model::join::Bank<'a>,
}

impl<'a, E: crate::Engine + ?Sized> BankJoin<'a, E> {
    pub(crate) fn new(engine: &'a E, bank: crate::model::join::Bank<'a>) -> Self {
        Self { engine, bank }
    }
}

impl<E: crate::Engine + ?Sized> JoinTable for BankJoin<'_, E> {
    fn geometry(&self) -> (u32, u32) {
        (self.bank.layers(), self.bank.entries())
    }
    fn strategy(&self, layer: u32) -> u32 {
        match self.bank.strategies().get(layer as usize) {
            // Safety: a between-Steps round, every accepted reader drained.
            Some(cell) => unsafe { cell.get().read_volatile() },
            None => 0,
        }
    }
    fn version(&self) -> u64 {
        // Safety: a between-Steps round, with every accepted reader drained.
        unsafe { self.bank.version() }
    }
    fn resident(&self, layer: u32, key: u32) -> bool {
        self.engine
            .join_source(layer, key)
            .is_ok_and(|facts| facts.resident)
    }
    fn probe(&self, layer: u32, key: u32) -> bool {
        self.engine
            .join_source(layer, key)
            .is_ok_and(|facts| facts.probe)
    }
    fn publish(&self, version: u64, strategy: &[u32], targets: &[u32]) -> crate::Result<()> {
        let layers = self.bank.layers() as usize;
        let entries = self.bank.entries() as usize;
        if strategy.len() < layers || targets.len() < layers * abi::JOIN_ENTRIES {
            return Err(crate::Error::Invalid);
        }
        // Safety: the caller of a between-Steps round holds the bank's
        // exclusive publication slot, every accepted reader drained.
        unsafe {
            self.bank.publish(version, |layer, out| {
                let at = layer as usize * abi::JOIN_ENTRIES;
                out.copy_from_slice(&targets[at..at + entries]);
                crate::model::join::Strategy::try_from(strategy[layer as usize])
            })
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
                scratch.entries[i] = abi::Swap {
                    gain: swap.gain,
                    layer: swap.layer,
                    incoming: swap.incoming,
                    outgoing: swap.outgoing,
                };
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
        let swap = &scratch.entries[i];
        let next = crate::engine::policy::adapt::Swap {
            gain: swap.gain,
            layer: swap.layer,
            incoming: swap.incoming,
            outgoing: swap.outgoing,
        };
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
            crate::engine::policy::adapt::SWAPS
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
            object_generation: 3,
            version: 9,
            epoch: 4,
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
                object_generation: 1,
                version: 1,
                epoch: 5,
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
        let plan = policy.plan(&queue, &request, 16).expect("the object plans");
        assert_eq!(plan.rows, 1, "the object narrowed it");
        assert_eq!(plan.chunk, compiled.chunk, "the rest is left as handed");
        let empty = crate::engine::policy::Queue::default();
        assert_eq!(policy.plan(&empty, &request, 16), None, "no plan");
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
            crate::engine::policy::route_cheapest(Some(&costs)),
            "the object's choice is the compiled-in rule's"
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

    /// One layer of four Experts with a usage count on each.
    struct Table {
        usage: [f32; 4],
        entries: core::cell::RefCell<
            [Option<(crate::engine::policy::adapt::Swap, u32)>;
                crate::engine::policy::adapt::SWAPS],
        >,
    }
    impl Table {
        fn new() -> Self {
            Self {
                usage: [0.0, 0.25, 0.5, 0.75],
                entries: core::cell::RefCell::new([None; crate::engine::policy::adapt::SWAPS]),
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
        fn entry(&self, i: usize) -> Option<(crate::engine::policy::adapt::Swap, u32)> {
            self.entries.borrow()[i]
        }
        fn clear(&self, i: usize) {
            self.entries.borrow_mut()[i] = None;
        }
        fn write(&self, i: usize, swap: crate::engine::policy::adapt::Swap, round: u32) -> bool {
            self.entries.borrow_mut()[i] = Some((swap, round));
            true
        }
    }

    /// A window whose history repeats, with a draft already pending.
    struct Drafts {
        history: [u32; 15],
        mtp: [u32; 1],
        taken: bool,
    }
    impl Drafts {
        fn new() -> Self {
            Self {
                history: [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2, 3],
                mtp: [4],
                taken: false,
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
            Some((&self.history[..], &self.mtp[..], 7))
        }
        fn set_lookup(&mut self, _tokens: &[u32], _matched: usize) {}
    }
}
