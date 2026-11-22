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
pub struct Map;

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
pub struct Loaded {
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
    pub fn new(bytes: &[u8]) -> crate::Result<Self> {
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
    pub fn version(&self) -> u32 {
        self.version
    }
    /// Bytes the object's segments occupy.
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    /// Run the policy for one round. The caller owns every table the context
    /// names and keeps them alive across the call.
    pub fn run(&self, context: &mut abi::Context) -> i32 {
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
}

impl Policy {
    /// Load an object for an Instance.
    pub fn new(bytes: &[u8]) -> crate::Result<Self> {
        let object = Loaded::new(bytes)?;
        let swaps = Box::<abi::Swaps>::new_zeroed();
        // `Swaps` is plain data, so all-zero is its empty table.
        Ok(Self {
            object,
            swaps: unsafe { swaps.assume_init() },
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
    pub fn place(
        &mut self,
        placement: crate::engine::policy::Placement,
        counters: crate::engine::policy::Counters,
        link: u64,
        table: Option<&dyn crate::engine::policy::SwapTable>,
        inputs: &Inputs,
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
            states: inputs.states,
            state_len: inputs.state_len,
            ..abi::Context::default()
        };
        if let Some(table) = table {
            fill(&mut self.swaps, table);
            context.hooks |= abi::HOOK_TIER;
            context.swaps = &mut *self.swaps as *mut abi::Swaps;
        }
        if self.object.run(&mut context) != abi::OK {
            return None;
        }
        if let Some(table) = table {
            apply(&self.swaps, table);
        }
        let next = from_abi(context.placement_out);
        (next != placement).then_some(next)
    }
    /// The draft hook, after the placement one: the window the model will run
    /// next, and the lookup drafts this object picks for it.
    pub fn draft(&mut self, table: &mut dyn crate::engine::policy::DraftTable, inputs: &Inputs) {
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
                states: inputs.states,
                state_len: inputs.state_len,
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
            states: inputs.states,
            state_len: inputs.state_len,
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
pub fn to_abi(p: crate::engine::policy::Placement) -> abi::Placement {
    abi::Placement {
        lru: u32::from(p.lru),
        pcie_num: p.pcie_num.map_or(-1, i32::from),
        pcie_auto: p.pcie_auto.map_or(-1, i32::from),
        prefill: u32::from(p.prefill),
        tail_skip: u32::from(p.tail_skip),
    }
}

/// The engine form of the placement table. A share a policy wrote outside
/// `u16` (or -1) names none, which is the table's own "unset".
pub fn from_abi(p: abi::Placement) -> crate::engine::policy::Placement {
    crate::engine::policy::Placement {
        lru: p.lru != 0,
        pcie_num: u16::try_from(p.pcie_num).ok(),
        pcie_auto: u16::try_from(p.pcie_auto).ok(),
        prefill: p.prefill != 0,
        tail_skip: p.tail_skip.min(u32::from(u8::MAX)) as u8,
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
/// observation and its retained state-view rows. Both are read-only and
/// optional; a model that publishes none leaves them empty, which is what a
/// policy sees as "no observation".
pub struct Inputs {
    pub kv: Option<abi::KvRow>,
    pub states: [abi::StateRow; abi::STATE_ROWS],
    pub state_len: u32,
}

impl Inputs {
    /// No observation: what a model publishes none of.
    pub fn none() -> Self {
        Self {
            kv: None,
            states: [abi::StateRow::default(); abi::STATE_ROWS],
            state_len: 0,
        }
    }
    /// Read what the Instance's engine kept for a between-Steps round.
    pub fn of<E: crate::Engine>(instance: &crate::engine::objects::Instance<E>) -> Self {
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
        let mut states = [abi::StateRow::default(); abi::STATE_ROWS];
        let mut state_len = 0u32;
        if let Some(rows) = instance.state_counts() {
            for usage in rows.observations().take(abi::STATE_ROWS) {
                let (namespace, slot, generation) = object_id(usage.object);
                states[state_len as usize] = abi::StateRow {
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
                };
                state_len += 1;
            }
        }
        Self {
            kv,
            states,
            state_len,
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
    //! `fixture.elf` is that crate's output, built with the pinned
    //! toolchain and `RUSTFLAGS=-C link-arg=-nostartfiles` (a `.so` is a
    //! Git-ignored name): rebuild it with
    //! `(cd os/policy-sample && RUSTFLAGS="-C link-arg=-nostartfiles" cargo
    //! build --offline --release)` and copy the `cdylib` over the fixture.
    //! The test that reads it is the loader's own; nothing in the image links
    //! the object.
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
        }
    }

    #[test]
    fn a_policy_built_in_the_test_loads_relocates_and_writes_its_table() {
        let mut policy = Policy::new(sample()).expect("a built object loads");
        assert_eq!(policy.version(), abi::VERSION);
        assert!(policy.bytes() >= sample().len(), "its segments cover it");
        let before = crate::engine::policy::Placement::default();
        let next = policy
            .place(before, Default::default(), 0, None, &Inputs::none())
            .expect("the sample writes a different table");
        assert_eq!(next, sample_table());
        // A round that is handed its own output changes nothing, so a
        // mechanism is not rewritten every pass.
        assert_eq!(
            policy.place(next, Default::default(), 0, None, &Inputs::none()),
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
        inputs.state_len = 3;
        for at in 0..3 {
            inputs.states[at] = abi::StateRow {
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
            };
        }
        let next = policy
            .place(
                crate::engine::policy::Placement::default(),
                Default::default(),
                0,
                None,
                &inputs,
            )
            .expect("the sample writes a table");
        assert!(next.prefill, "the KV observation reached the object");
        assert_eq!(next.tail_skip, 3, "all three state rows reached it");
        // The draft hook carries the same inputs.
        let mut drafts = Drafts::new();
        policy.draft(&mut drafts, &inputs);
        assert!(drafts.taken);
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
