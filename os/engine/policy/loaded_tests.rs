//! The loader against an object built from `os/policy-sample`.
//!
//! The test builds that crate (`cargo build --offline --release` with
//! `RUSTFLAGS=-C link-arg=-nostartfiles`) and loads its `cdylib`, so the
//! object under test is this tree's source and not a checked-in binary.
//! Nothing in the image links it.
extern crate std;
use super::*;

/// A policy object built in the test: `os/policy-sample`, compiled here with
/// the pinned toolchain and the shape a policy is built in (`-nostartfiles`,
/// `panic = "abort"`, `#![no_std]`).
///
/// Built once per test binary, into `OUT_DIR`, so every test that loads a
/// policy loads the same object and no `.so` is checked in.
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

/// The table the sample writes with no input: LRU walk, share 3, no auto
/// share, no KV observation and no state row.
fn sample_table() -> crate::engine::policy::abi::Placement {
    crate::engine::policy::abi::Placement {
        lru: 1,
        pcie_num: 3,
        ..crate::engine::policy::abi::Placement::NONE
    }
}

#[test]
fn a_policy_built_in_the_test_loads_relocates_and_writes_its_table() {
    let mut policy = Policy::new(sample()).expect("a built object loads");
    assert_eq!(policy.version(), abi::VERSION);
    assert!(policy.bytes() >= sample().len(), "its segments cover it");
    let before = crate::engine::policy::abi::Placement::NONE;
    let next = policy
        .place(before, Default::default(), 0, None, &Inputs::default(), None)
        .expect("the sample writes a different table");
    assert_eq!(next, sample_table());
    // A round that is handed its own output changes nothing, so a
    // mechanism is not rewritten every pass.
    assert_eq!(
        policy.place(next, Default::default(), 0, None, &Inputs::default(), None),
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
            crate::engine::policy::abi::Placement::NONE,
            Default::default(),
            1024,
            Some(&table),
            &Inputs::default(),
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
    policy.draft(&mut drafts, &Inputs::default());
    assert_eq!(drafts.taken, true, "the outcome is read exactly once");
}

#[test]
fn the_models_counter_inputs_cross_the_abi_boundary() {
    // The sample makes both optional inputs visible: a KV observation
    // sets `prefill`, and the state rows' count is `tail_skip`. With
    // none published the table is the plain one, so absence changes
    // nothing for a policy that ignores them.
    let mut policy = Policy::new(sample()).expect("a built object loads");
    let mut inputs = Inputs::default();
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
            crate::engine::policy::abi::Placement::NONE,
            Default::default(),
            0,
            None,
            &inputs,
            None,
        )
        .expect("the sample writes a table");
    assert!(next.prefill != 0, "the KV observation reached the object");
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
    policy.draft(&mut t, &Inputs::default());
    let (first, _, matched) = t.written.expect("the repeat's continuation is drafted");
    assert_eq!(first, 4, "what followed the earlier 1, 2, 3");
    assert!(matched >= 3);
    // The MTP's first guess disagrees: no lookup is written.
    t.mtp = [9];
    t.written = None;
    policy.draft(&mut t, &Inputs::default());
    assert_eq!(t.written, None);
    // A window with no MTP drafts needs no agreement.
    t.with_mtp = false;
    policy.draft(&mut t, &Inputs::default());
    assert!(t.written.is_some());
}

#[test]
fn the_default_object_refines_the_one_request_share_and_a_fixed_share_holds() {
    // Strata's measured case (`pcie.rs`): a 13 GB/s link, 1.5 MB blobs,
    // 35 us a missed Expert, 0.55 refined to 0.15 after 48 windows.
    let run = |table: crate::engine::policy::abi::Placement| {
        let mut policy = Policy::new(DEFAULT).expect("the default object loads");
        let mut seen = crate::engine::policy::Counters {
            alone_windows: 1,
            blob_bytes: 1_500_000,
            pcie_image: 141,
            ..Default::default()
        };
        let link = 13_000_000_000;
        assert_eq!(
            policy.place(table, seen, link, None, &Inputs::default(), None),
            None,
            "the first window starts it"
        );
        let mut changed = None;
        for _ in 0..48 {
            seen.alone_windows += 1;
            seen.pool_ns += 35_000 * 10;
            seen.pool_jobs += 10;
            let next = policy.place(table, seen, link, None, &Inputs::default(), None);
            changed = next.or(changed);
        }
        changed
    };
    let open = crate::engine::policy::abi::Placement::NONE;
    assert_eq!(run(open).and_then(|t| t.automatic()), Some(38), "3/20 of 256");
    let fixed = crate::engine::policy::abi::Placement {
        pcie_num: 0,
        ..open
    };
    assert_eq!(run(fixed), None, "a share the table fixes is never refined");
}

#[test]
fn the_default_object_writes_its_swaps_every_four_decode_windows() {
    let mut policy = Policy::new(DEFAULT).expect("the default object loads");
    let mut table = Table::new();
    table.usage = [3.0, 0.5, 5.0, 1.0];
    let open = crate::engine::policy::abi::Placement::NONE;
    let mut seen = crate::engine::policy::Counters::default();
    for _ in 0..3 {
        seen.decode_windows += 1;
        policy.place(open, seen, 0, Some(&table), &Inputs::default(), None);
    }
    use crate::engine::policy::SwapTable;
    assert_eq!(table.entry(0), None, "no round before the fourth window");
    seen.decode_windows += 1;
    policy.place(open, seen, 0, Some(&table), &Inputs::default(), None);
    let (swap, round) = table.entry(0).expect("Expert 2 takes Expert 1's slot");
    assert_eq!(
        (swap.layer, swap.incoming, swap.outgoing, round),
        (0, 2, 1, 1)
    );
    assert!((table.usage[2] - 3.5).abs() < 1e-6, "the counts decay");
    // Never landed: eight rounds later the entry is dropped.
    seen.decode_windows += 32;
    policy.place(open, seen, 0, Some(&table), &Inputs::default(), None);
    assert_eq!(table.entry(0), None);
    // A restart forgets the counted windows: four more start a round.
    policy.restart().unwrap();
    seen.decode_windows = 4;
    table.usage = [3.0, 0.5, 5.0, 1.0];
    policy.place(open, seen, 0, Some(&table), &Inputs::default(), None);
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
            flags: crate::engine::policy::DraftOutcome::LOOKUP,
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
