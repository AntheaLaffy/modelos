# ModelOS todo

One ordered list. A step starts only when the step before it is done.

- **Step 1:** the design's gaps.
- **Step 2:** the algorithms match the best frameworks'.
- **Step 3:** one verification run, then the ten numbers with receipts.
- **Step 4:** optimization.

Nothing is measured before steps 1 and 2 are done. Step 2's GPU work (items 9
and 12) checks function only: does the round fence, is the text right.

Where things are: the operator's words in the operator's instruction log (private) (the raw
record), the design in `docs/design.md`, the code against the design in
`docs/design-status.md`, the algorithm comparison in `docs/algorithms.md`,
numbers and receipts in `docs/numbers.md`, the notes this file held until 11-22
in `docs/history/todo-to-2026-11-22.md`.

## Who works on what (quote 404)

Two lanes in this Workspace carry the list, so work goes on while the
coordinator's computer is off. The cluster keeper `modelos-lane-keeper`
restarts a lane whose loop is gone (every 10 minutes); a STOP file in the lane
directory keeps it off.

| Lane | Agent | Items | Files it owns |
|---|---|---|---|
| `dev` | a lane, local model | 4, 5, 6, 7, then step 2 | `os/model/graph*`, `models/src/flash/{arch,vocabulary,expert,walk,runtime}.rs`, `os/memory/tier*`, `os/image/activation/`, `tests/flash_program.rs` |
| `flash` | aux, fleet/local-large | 4a, 4b | `os/engine/policy*`, the policy loader, `os/server/http.rs`, `os/gpu/cubin.rs`, crate manifests |

A lane that needs a change in the other lane's files writes it into the other
lane's `resume-msg.md` and goes on with its own work.

How a lane works:

- One tree, `/workspaces/repository` on `main`: no branch, worktree, clone or
  stash; no revert or history rewrite (restoring old code from Git as a new
  commit is allowed).
- One increment a commit, with `git commit --only <paths>`, then
  `bash /workspaces/.agent-state/lanes/push.sh`. The item's progress lines in
  this file change in the same commit. No `Co-Authored-By` or other agent line.
- Host checks before each commit, from the tree's root:
  `(cd os && cargo fmt) && (cd models && cargo fmt)`;
  `cd os && cargo test -q --lib --features kernel && cargo test -q --lib`;
  `cd os && cargo test -q --test gpu_access --test gpu_demand`;
  `cd models && cargo test -q --lib --test flash_binding`;
  `cd models && cargo test -q --test flash_program -- --nocapture`; and the
  freestanding check of `models` with `--features kernel --target
  x86_64-unknown-none -Zbuild-std=core,alloc,compiler_builtins` (the flags are
  in `/workspaces/.agent-state/lanes/freestanding.sh`), with no warning.
- Use a library for computation and parsing; write none of our own
  (quote 403). No WebAssembly (quotes 401, 402).
- Never delete raw data or results. Kill only the exact pids you started.
- A choice is made by `docs/design.md` and the operator's words, written as one
  line in the lane's `cont.md`, and the work goes on.

## Step 1: the design's gaps (`docs/design-status.md` parts 1 to 8)

Done: 1. PcieAuto and the adaptive tier in the `observe` hook (`75ab6430`).
2. The draft policy in the `observe` hook (`af442f77`). 3. Step shape in the
`batch` hook, cancel on disconnect (`609aea1a`, `c83d8ce0`).
4. Flash/hybrid/dense composition is wired through the one OS composer
(host command/ownership checks; hardware verification stays below).
4a/4b. The runtime policy loader and library adoption have host coverage.
5. Declared Join publication/consumption, 6. the unified tier and 7. the remaining
hardware mechanisms have runtime callers and host checks. 8. The documents
agree (quotes 395, 396).

Step 1's implementation wiring is closed on host evidence (2026-11-22,
`step1-closure` receipts in the dev lane directory; freestanding rc=0,
warnings=0, `/tmp/freestanding-C91O4h.log`). Step 2 starts at item 9. This
does not qualify GPU arithmetic, notification DMA, MMU visibility or served
text; those checks remain in their ordered steps below. The coordinator's
older implementation assessment in `docs/design-status.md` needs its targeted
update from these commits; no design thesis or claim changes here.

### 4. An architecture graph and one generic composer (part 3; design.md §5 "Per-model code"). Lane `dev`. Done.

- Goal: a Step runs a Program the composer built from a graph, and a model
  whose kernels are registered needs only a catalogue entry and a graph.
- There now:
  - `os/model/graph.rs`: the graph format (facts, buffers sized from rows,
    stages with layer ranges, residues and a segment) and `compose`, which
    records the stages of a range of layers and a set of segments.
    Its bounded `Writer` now also owns graph serialization, moved from
    Flash's private writer without changing the wire format. Flash and the
    27B supply their geometry, buffers and stages to the same writer and
    composer. Existing full host command comparisons still pass.
  - `models/src/flash/arch.rs` builds Flash's prompt pass from the Image's
    geometry; `models/src/flash/vocabulary.rs` registers Flash's stage
    builders (`hc_read`, `gdn`, `qsa`, `hc_write`, `router`, `shared`,
    `expert_groups`, `combine`, `embedding`, `ple`, `hc_output`, `mtp_prompt`) by name.
  - Composed so far, checked in `tests/flash_program.rs` against the builders
    compiled one by one for 1 to 512 rows: every layer's attention half
    (segment ATTENTION) and the feed-forward read with the router (segment
    ROUTE), `a1b4439a`, `0fced235`, `a05e9af1`, `3ad8daeb`.
  - SHARED now runs `shared_calls`; EXPERTS's fixed tail runs `combine_calls`,
    fusing the next attention norm except at the final layer, which sums and
    writes through `hc_write`. The host check maps shared roles 28 to 31 and
    layer 1's norm, and compares every kernel and argument with the individual
    builders for both state slots and 1, 64, 65, 127, 128 and 512 rows. The
    final-layer tail is checked too; each composed Program posts and drains
    on the emulated GPU device. No GPU run or performance measurement.
  - GROUPS now resolves a LIVE group plan for its own layer; the fixed
    EXPERTS tail uses that layer's routed output and inverse slots. Its quantize,
    resident gather/MMQ, streamed CE copies plus gather/MMQ, and hidden stages
    use the existing builders inside the graph's sequence recorder. Host
    checks compare full resident and streamed groups plus combine with the
    individual builders, including every kernel argument and the three
    streamed phase copies, on the same slots and row shapes above. Empty GPU
    plans are explicit; a missing plan is not an empty plan. Runtime creation
    of these plans remains below.
    Plan arrays, membership and blob-proof records now borrow only through
    recording; mappings and CPU flags have the independent Program lifetime.
    The host test drops those temporary arrays before posting/draining both
    resident and streamed Programs, with unchanged arguments and copies.
  - A plan's optional CPU exchange now records the input download/H before
    SHARED and the X wait before combine, through the same exchange helpers
    as `compile_expert_exchange`. Host checks compare every push word, kernel
    argument and recording extent with that builder, then run the CPU worker
    gate and drain the Step for success, failure and cancellation, for both
    state slots and all six row shapes above (CPU emulation only).
  - PRELUDE now runs embedding and PLE once before layer 0. Embedding takes
    the Step's exact token slice; PLE reads its prepared rows through LIVE.
    Host checks map the global embedding, layer 1's PLE weights and convolution,
    then compare every kernel and argument with `compile_embedding` plus
    `compile_ple` for both slots/all six row shapes; one root posts and drains.
    Preparing the PLE rows remains the existing CPU work, outside this Program.
  - The output hyper-connection is registered in the separate HEAD segment,
    after the final layer: global norm/down/up weights, no injection. It
    shares the layer-read recorder and is checked against its builder for both
    slots/all six row shapes. Strata's `Prefill::run_impl` ends with raw R;
    `draft_kv`/`MtpDrafter::prefill` read those residuals directly. HEAD is for
    the decode head (`lm_head_mix`), and is not selected by the prompt/MTP path.
  - MTP now has a graph segment over the captured draft-prompt kernels. The
    caller supplies the actual `Rin_` binding and prepared next-token/step/
    position records via LIVE; ordered CE copies precede each group. The
    available recorded widths cover the requested cells without padding. Host
    checks cover 1, 64, 65, 127, 128 and 512 cells: the one-row commands match
    `compile_template`, code and CB0 stay captured, and graph/builder bytes
    match before a Step posts and drains. Upload values are emulated; v5's
    declared original `Rin_` is retained, as described below.
  - The owner's runtime port now supports an open round: after its current
    nodes successfully fence, `continue_round` can append more Ops to that
    same Step or seal it. Static runtimes use sealed Steps by default. Host
    tests drive the actual owner with delayed completions and pending work,
    then check final publication, cancellation, prefix failure and a failed
    continuation. Flash's per-layer continuation now supports the prefix subset below;
    the other rounds keep their captured Programs.
  - Activation now charges Flash's composition workspace and coherent argument
    frame. The same frame's RAM Object gets an MMU-fenced GPU alias, retained
    with the normal mappings and unmapped before its backing is freed. Scratch
    uses the Image's row/Expert geometry, production Q8 sizes, registered MMQ
    tiles and actual compute-unit count. The bound FlashSlot retains these
    views. Host checks exercise the factory callbacks, exact CPU/GPU backing,
    buffer separation and MMQ capacities across layers. The shipped v5 prefix
    controller is described below; v4 keeps its captured Programs.
  - The routed-output rows and inverse slots are now explicit LIVE operands
    of combine, supplied by the per-layer plan. Their unused VRAM buffers
    are removed from the graph. Host checks bind both to coherent RAM and
    compare resident/streamed/CPU-exchange Programs with the individual
    builders for both state slots and all six row shapes.
  - Prompt grouping now materializes Strata's single-GPU tables in the
    charged coherent frame: GPU Experts in id order, CPU rows at the end,
    stable rows within each Expert, absolute gate/up bounds and relative
    down bounds for groups of sixteen. Placement supplies the CPU selection.
    The down MMQ and hidden quantization now use each group's actual row
    count and can record exact-sized output/Q8 subviews. Host checks cover
    a second partial group, empty GPU groups, frame-backed row maps for all
    six shapes, and the original down/quantize argument strides.
  - ROUTE now declares a readback into its LIVE coherent id buffer after
    top-k. The generic recorder can end after a copy: its final SYS release
    follows the copy acquire, with descriptor upload and optional timestamps
    retained. Composition resolves the frame's prepared PLE, MTP records and
    route-readback views. Required host checks now pass, including the final
    copy/acquire/SYS-release ordering, descriptor upload and timestamp cases.
    The per-layer runtime continuation is described below.
  - The captured MTP protocol already declares `Rin_` as field 16
    (`capture_frames.input_views`); field 15 is `window_R_`. Packaging now
    preserves field 16 in an optional v5 Live extension, leaving existing
    roles and slot rows in place. The graph resolves MTP_INPUT from that
    declared role; v4 remains readable with no declared input. The current
    parts disk was rebuilt for this extension (receipt below). Python parts
    and required Rust host checks pass, including v4 absence and v5 role extents
    with unchanged slot geometry.
  - Composition now binds each planned group's operands from its charged
    buffers: global gate/up rows, that group's GU/hidden interval, local Q8
    hidden rows and relative down bounds, and its exact coherent output
    interval. Input quantization uses the prepared inverse slots once per
    layer. The host fixture records/posts the registered quantize, hidden
    and MMQ builders on these views, including partial groups and CPU-tail
    layouts. All required host checks pass.
  - The composed prompt now has a nonblocking source request/status/blob
    port on the existing Filler. It serves up to 512 missed Experts through
    the same disk reader and RAM tier, resolves their MMU-fenced pool aliases,
    and holds the request until its CPU/GPU readers and disk lanes drain.
    Captured walks use the same generation channel; stale, failed and empty
    requests remain distinct. Tier fill indexes now use `usize`, preserving
    ordinals above 255. Host checks cover the channel and all 512 assignment
    ordinals, failed-fill cleanup, and existing window behavior; freestanding
    passes with no warning. The per-layer continuation below calls this port.
  - One Expert group can now mix retained cache blobs with streamed misses
    in its original membership order. The same recorder serves all-streamed
    groups and emits phase copies only for misses before the original gather
    and MMQ. Host checks compare mixed gather/MMQ arguments with their
    individual builders, exact CAB5 copies/acquires for the missed member,
    graph composition and temporary-plan drainage on all six shapes/both
    slots, and a physical alias that would overwrite the retained cache hit.
  - Open Steps now reuse a fully successful, fenced descriptor prefix when
    more work would exhaust the node storage. Ticket indices remain cumulative
    within the same Step, so old completions cannot complete a reused slot;
    dependencies on the retired prefix remain satisfied. Host tests run 1,600
    nodes through both a two-slot Step and the actual owner, and exercise
    stale tickets plus cancellation, failure and quarantine after reuse.
  - Activation now binds the current cache residency table, its initialized
    prefix and immutable packed slot offsets into FlashSlot. A frozen resident
    blob is resolved through the retained mappings for that current slot.
    Host checks use coherent table cells, nonuniform offsets, a partly filled
    prefix and a post-fence table replacement; the resolved blob records and
    drains the original gather/MMQ Program. Table values and weight uploads
    remain emulated in that host fixture.
  - Prompt source preparation is now an accepted CPU Op on the existing
    walk ring. Staging starts no I/O; the Op publishes the existing fill
    request and completes only at the reader's quiet generation, including
    failed reads with other lanes still writing. The owner then claims the
    frozen sources or abandons a drained/cancelled descriptor. Captured walks
    share the same quiet wait. Host tests use the real CPU queue and Step for
    success, failure and accepted cancellation, plus unposted cancellation
    and stale descriptor generations; disk completion reports are emulated.
  - A composed CPU Expert now has an accepted Op on the existing walk ring,
    borrowing its claimed RAM-tier source and charged input/output tables.
    The production wrapper batches wide prompts through the existing eight-row
    worker scratch and scatters through inverse slots. It preserves the whole
    Expert's singleton/multi-token choice even for a one-row final batch.
    Source release refuses a staged/running/unretired compute descriptor.
    Host checks cover grouped and original row destinations through 512 rows,
    real CPU-queue/Step completion, cancellation, failure and stale descriptors;
    the control fixture dispatches no substitute arithmetic. Runtime wiring
    of these per-layer Ops remains below.
  - Activation now retains selected state-bank bindings in its charged
    context for the composer. They borrow the existing MMU-fenced mappings'
    actual Object-generation leases, with the owner's explicit assignment
    and retention contract; contained ranges keep their mapping offsets.
    Host checks cover binding the runtime, missing/ambiguous ranges, the
    mapping's own pin with no extra lease, and the composed Programs on these
    bindings for both state slots/all six shapes. No state allocation or
    second mapping is introduced.
  - The prompt input adapter now stages QSA positions, MTP records using
    known next tokens, and original PLE row ids in the charged coherent frame.
    It uses the existing serializers and PLE helper, with history before the
    chunk (including EOS), and leaves PLE output for the disk reader. Host
    checks cover positions 0/3/17 and all six shapes through 512 rows, exact
    frame aliases and next-token offsets, and a final cell without a known
    next token. Preparation starts no I/O; controller submission remains below.
  - PLE preparation now uses the existing accepted source CPU Op and reader.
    Staged row ids enable no read until that worker runs. Its completion waits
    for PLE's quiet generation, including error with a remaining disk writer;
    abandoning an unposted descriptor clears pending rows before service resumes.
    Host checks drive the real CPU queue/Step for success/failure/cancel and
    stage the coherent input adapter's rows without changing its output.
  - Flash now implements `round_open`/`continue_round` for a composed prompt
    prefix on the same owner Step: accepted PLE input Op; graph PRELUDE once;
    each layer's ATTENTION/ROUTE/INPUT/SHARED; actual route grouping; bounded
    source Ops and GROUPS; original CPU Expert Ops; EXPERTS combine; then MTP.
    Only real successful prefix fences recycle Program staging or source slots.
    The initial supported selection follows the batch hook's Prefill choice,
    starts or resumes a slot-0 bank, has a known next token and requires v5
    Rin_. Other-bank captured MTP bindings and the sampled final prompt cell
    remain captured. Warm streamed sources use the actual
    RAM-tier mappings frozen into the Step, as described below. The current parts
    disk is now v5 (offline packaging below); no served composed request or
    GPU result is claimed.
    Host tests cover real input-Op/Step drainage, unposted/accepted cancellation,
    foreign-Step refusal and a failed continuation with no frontier publication.
    Groups recorded without combine match original arguments/copies on both
    slots/all six shapes. The CPU input-copy segment checks exact copy/acquire
    words and posts/drains; copy-only sequences now finish at the final SYS
    release, with the empty-recording refusal retained.
  - The lifecycle now publishes the RAM-tier Residency's actual fenced
    mapping slice with its aliases and clears it after readers drain, before
    unmapping. The model context holds a shared publication cell; the callback
    never borrows the owner's Runtime mutably. Each composed Step copies base
    and current pool references into a charged operand snapshot, with duplicate
    pointers stored once. Late publications affect later Steps. Source lookup,
    graph recording and submission all retain that same snapshot, enabling
    table-selected warm streams without a new mapping/upload/I/O path or a
    recording-time allocation. Host checks cover exact reference retention,
    late publication while a Runtime port is borrowed, snapshot reuse after
    real drainage, and input-copy Programs posted/drained on those snapshots.
  - Initial composed prefixes reuse `round_copies`, preserved captured tables
    and in-place RAM reset. Their VRAM state copies precede PRELUDE in the same
    Sequence and use its existing CE release/acquire. Sources and destinations
    use the Step's frozen mappings; temporary copy records do not escape
    recording. The initial bank becomes the Request's only on successful full
    retirement; uploaded state is acknowledged after the first GPU prefix
    fence. An unposted PLE can cancel while the independent startup probe is
    still in flight without touching its output or cancelling its read.
    Host checks cover exact reset-copy ordering/acquires followed by the graph
    readback at all six row shapes, snapshot retention/post/drain, PLE staged
    cancellation, and the exact one-row window at the final sampled cell.
    All required host checks now pass, including the earlier reset increment
    after the concurrent formatting-library dependencies were completed.
    Full composed execution remains unmeasured.
  - The sole Flash parts disk now declares the original MTP Rin_ (v5 Live
    role), read directly from field16 of all six retained draft protocols.
    Existing `live.encode`, `flash_descriptor.encode` and `flash_parts.prepare`
    replaced the same initializer/disk under existing build locks. The original
    weight pack and 636527344-byte payload prefix stay unchanged. Re-encoding
    the old v4 directory produced 0 differing bytes over 6253840 bytes.
    Receipt: `results/flash-composer/v5-parts.json`. The MTP host fixture now
    retains the declared view, including its actual page offset; legacy v4
    fixtures still supply an explicit emulated view. Python parts checks pass
    (3 tests), and all required Rust checks now pass against this v5 disk.
    Packaging used no GPU.
  - A v5 Image's admission rows now include its prompt module's chunk, and
    runtime Shape offers that charged width only for an eligible single-Request
    context. The owner still picks the round through its existing policy.
    Native Work normalization now runs before the owner records the Flight's
    quantum, using the same charged Work storage; the accepted Step is then
    normalized with that quantum. Deferring the final sampled input therefore
    advances the Request only through the known prefix. A real owner/Runtime/
    Step regression covers five input cells consuming four and leaving the
    scheduler's Work unchanged. The v5 MTP fixture reuses Rin_'s existing state
    mapping and offset rather than map the same VA twice; the full original
    command comparison passes again, including both slots/all six row shapes.
    All mandatory host checks pass; freestanding reports rc=0, warnings=0.
  - The host controller fixture now runs the complete initial composed prefix
    through all 48 layers: accepted input CPU Op, graph routing, two resident
    Expert groups (16 and 4 members), source CPU Ops, GPU group/tail Programs,
    then MTP in one open Step. It shares the original module relocation/entry
    fixture with `flash_program`; actual Image bank aliases, separate staging
    and selected Objects, coherent command/frame backing and current cache
    assignments remain retained through the accepted readers. Cancellation at
    routing, a GPU group and MTP drains first and publishes no bank/frontier;
    the following round can reuse those resources. Success publishes only the
    known prefix and leaves one cell for the exact captured one-row window.
    Route ids, uploads and GPU releases are emulated; no arithmetic or sampled
    output is supplied, and no GPU execution or served-text claim is made.
  - The deferred cell's original one-row sampled WINDOW also records,
    posts and drains on the prefix's same bank/mappings, reusing its fenced
    command storage. Cancelling that accepted Program keeps staging until
    its GPU completion, with the known-prefix frontier unchanged. This is a
    command/lifetime check; its CPU walks, sampler values and text are not
    executed. The unused `compile_qsa_half` wrapper and `QsaHalf` bundle are
    removed; individual QSA/HC builders remain for the required independent
    command comparisons, and the vocabulary calls their same stage lowerers.
  - The 27B now declares its native decode/prompt architecture in
    `qwen3_5/arch.rs`: all 51 workspace buffers in actual allocation order,
    shape-class byte extents and row count, embedding/state initialization,
    input norm, Image-declared GDN/full-attention masks, feed-forward, final
    norm and optional sampling. The vocabulary calls the unchanged original
    stage builders through the OS composer; Scratch uses graph-derived offsets
    and keeps the existing external zero/token aliases as LIVE operands. The
    existing native compiler's build entry points now use that graph and the
    same Sequence/Compiled/Submission/Step path. The former layer walk is
    host-only command-reference code, absent from the freestanding runtime.
    Host comparisons on the sole published Image match every copy, kernel
    parameter and grid/block/shared value for decode 1/16 and prompt 128/2048
    shapes, sampled and hidden-only. Original module activation and the native
    compiler/descriptor upload/Submission/Step checks pass for both decode
    widths and prompt shapes, including cold-state initialization. Diagnostic
    observation copies/layouts also pass in all four shapes. Existing
    diagnostic-only variable-name references and a stale capacity-as-stride
    assertion were corrected while running that confirmation. All mandatory
    host checks pass; freestanding reports rc=0, warnings=0. These are host
    encoding/lifetime checks; no GPU arithmetic, initialized device data or
    served text is claimed.
  - Native owner Runtime checks also pass: known-input commits for B1/B16,
    failed in-place GDN retention on cancellation, and whole/chunked parallel
    prompts (2048 rows, 16 Requests of 128 rows, and 256 rows in 128-row
    chunks), followed by decode through the same owner. The old Runtime
    fixtures now call the scheduler's `plan_step` before selecting a prompt
    quantum, after reserving the Requests. No owner validation was relaxed.
  - The dense owner suite exposed a ragged-prompt budget bug: normalizing a
    17-row tail and a 65-row prefix capped both at 17. The Flight now lowers
    its common quantum only when the model defers rows beyond a Request's
    ordinary remaining-tail limit. A short tail keeps its own count while
    other Requests retain their budget; the deferred sampled-cell case stays
    covered by the owner test.
  - The common Sequence can now retain an explicitly rebound full captured
    CB0 in its own descriptor storage. The architecture supplies the operand
    changes; the recorder keeps the original code, other constant banks and
    geometry, and uses the same chain/release. Host coverage overwrites the
    caller's scratch after recording, mixes original and rebound launches in
    one run, and checks failed extents leave the preceding chain unchanged.
    This is the recording primitive for projecting Flash's declared MTP
    append operands, now used by the selected-bank stage below.
  - The sole Flash parts disk now carries Live v6 declarations for the
    original MTP Q8 append in each prompt template (widths 1/6/8). The existing
    source decoder retains the exact QMD identity, argument layout and full
    immutable CB0; the existing encoders publish that data beside Rin_. No
    arbitrary constant is classified as a pointer. The same state-schema
    decoder exposes the drafter's own positional pool; host checks match all
    five declared pointers and project their complete extents through every
    Image-declared slot. Legacy v4/v5 remain readable. Packaging reused the
    unchanged cold prefix and original modules, and reproduced the previous
    suffix byte-for-byte before replacing the same initializer/disk. Receipt:
    `results/flash-composer/v6-parts.json`. Runtime use of the projected
    append is next; other-bank selection is still captured.
  - MTP now binds its five persistent draft-cache ranges through the actual
    selected BankBinding, retained by the Program. For v6 other-bank prompts,
    only the declared append's CB0 is cloned into the same recorder; its five
    cache pointers change to the selected owner, with original code, geometry,
    scalar arguments and other constants preserved. Canonical Rin_/front
    scratch remain separate. Eligibility checks the declared append coverage
    and full bank assignment before a prefix writes state; older Images keep
    their supported captured selection. Host checks compare all bytes against
    the original CB0 with those five explicit pointer edits for banks 0/3 and
    rows 1/64/65/127/128/512. The complete prefix controller also runs on a
    resumed bank, through all layers and MTP, including route/group/MTP
    cancellation; only known-prefix commits are claimed, with GPU arithmetic
    and prior initialized values emulated.
  - Dense Qwen now declares its embedding/metadata, nine layer operations,
    final norm and optional output tail through the same Writer/composer.
    Its existing owner-charged workspace and per-layer weight/KV bindings are
    explicit LIVE/WEIGHT ports; there is no new arena or placement path. The
    original lowerers, LoRA/tape copies, counter-clear prelude, selected aliases
    and native compiler/Sequence/owner remain in use. The former private walk
    is host-only reference code. Complete command snapshots match for rows
    1/5/16/64/128/257/4097, sample/hidden-only and LoRA/tape paths, including
    every parameter, grid, block, shared-memory value and copy/write record.
    All 41 dense operator tests and 16 original 0.6B/8B Image/owner tests
    pass, including mixed/ragged requests, native automatic rounds, pressure,
    checkpoints and the same compiled submission lifecycle. All mandatory
    checks pass; freestanding reports rc=0, warnings=0. GPU data, MMU
    visibility, arithmetic and completion remain host emulation here.
- Why segments: Strata reads the routing back to the host after every layer
  ("Only the router needs to finish before readback", `src/prefill/prefill.cpp`)
  and plans the Expert groups on the host. The shared Expert does not need the
  routing and overlaps the host's grouping.
- Next, in order:
  1. Item 5 (declared Join). Flash, hybrid and dense production builds now
     call the same OS composer; their former full walks are host references.
  2. GPU arithmetic/text checks stay in steps 2/3 in the operator's order.

### 4a. Policies added at run time (quote 399; quotes 401, 402). Lane `flash`.

- Now: the policies (`round-robin`, `deadline`, `lru`, PcieAuto, the adaptive
  tier, the draft policy) are compiled into the OS image; the control port
  only switches among them.
- Change: a policy is a Rust shared object (ELF `ET_DYN`), built with the
  pinned toolchain (`rust-toolchain.toml`) against a small interface crate of
  `#[repr(C)]` tables (`Counters`, `Shape`, the swap and draft tables) and one
  `extern "C"` entry. The OS has no dynamic loader (no Linux modules, no user
  mode), so the `elf_loader` crate (no `std`; mapping and symbol lookup are
  the caller's) loads and relocates it into a running Instance, which resolves
  its imports only against what the OS exports and attaches it to its hooks.
  It runs between Steps and only writes tables, never on a token path.
- Done when: a policy loaded through the control port changes a running
  Instance's tables, with no rebuild, and a host test loads one built in the
  test.
- Progress (2026-11-22): the interface crate `os/policy-abi`
  (`modelos-policy-abi`, `#![no_std]`, no dependencies) holds the
  `#[repr(C)]` tables (`Counters`, `Shape`, `Placement`, `Swap`,
  `DraftOutcome`, `Swaps`, `Drafts`, `Context`), the one entry
  `mos_policy`, the version symbol `mos_policy_version`, and the
  `keep` policy. The loader is `engine::policy::loaded`: `elf_loader` 0.9.3
  with this OS's own `Mmap` (segment space from the allocator; the guest's
  direct map is executable, a host test's heap gets `mprotect`), a
  bounds-checked object reader (the crate's `ElfBinary` panics on a short
  object), an empty import resolver, and a refusal of a non-ELF body, a short
  object, or an ABI version other than 1. `Instance::attach_policy` takes a
  loaded object between Steps (refused while a Flight holds the tables) and
  replaces the compiled-in placement, adaptive-tier and draft rounds with the
  object's own hook; `Route::PolicyObject { instance }`
  (`POST /modelos/control/policy-object/<i>`) carries the `.so` as its body,
  waits for every declared byte, and answers
  `{"accepted":…,"instance":…,"bytes":…,"version":…,"placement":…,"error":…}`.
  The policy build shape is proven: `#![no_std]`, `panic = "abort"`,
  `-C link-arg=-nostartfiles` (otherwise `__gmon_start__`, `_ITM_*` and
  `__cxa_finalize` remain undefined and relocation fails). `os/policy-sample`
  is that shape; the host test builds it with `cargo` in the test and loads
  it. Exit code zero and zero warnings in the freestanding check.
- Progress (2026-11-22): item 5's policy writer is
  `engine::policy::join_split` (the destinations `prompt.rs`'s
  `cpu_assignment` chose, as `join::Target` values, returning
  `Strategy::Probe`), handed to dev through its `resume-msg.md`.
- Progress (2026-11-22): the ABI is at version 3 and carries every hook
  `Instance::observe` runs, plus the model's counter inputs.
  `engine::policy::loaded::Inputs` copies the native KV pool's last
  observation and every retained state-view row (a pointer and a length into
  model-sized staging: a composed Flash frame charges
  `access_region_count(schema) × slots` rows) into `#[repr(C)]` records, so a
  policy reads values, never the mechanism's cells. `HOOK_JOIN` hands the
  object `Context.join`: the bank's per-layer strategy and per-key source
  facts (`resident`, warm `probe` from `Engine::join_source`) in, one strategy
  per layer and one destination per (layer, key) out. A round publishes only
  when the object sets `join.publish`: `Bank::publish` then writes the whole
  table as one new version, and a round that leaves it zero changes nothing,
  so the model's own writer stays in charge exactly as with no hook. The
  loader refuses an object built for another ABI version, and an object's
  import of anything at all: the ABI is tables and arithmetic.
- Progress (2026-11-22): design part 7's hooks all cross the ABI, so
  "every policy goes through a table" holds for a loaded object as it does for
  the compiled-in one. `HOOK_ROUTE` (`Context.tier`: per-variant per-token
  latency and bytes a second in, the chosen variant out) replaces
  `Instance::route`'s direct read of its cost table; `HOOK_PLAN`
  (`Context.queue`/`request`/`plan`) replaces the admission's direct call to
  `policy::fill`/`plan`, with a plan of zero rows meaning "the mechanism's own
  sizing". `batch` (`step_plan`) already reads the placement table and the
  model's declared shape; `observe` is the placement, tier, draft and Join
  rounds. An Instance with no object attached keeps every compiled-in rule, and
  the sample's answers are those rules', so attaching an object changes no
  route or admission by itself.

### 4b. Libraries for what is not ours (quotes 400, 403). Lane `flash`.

- Kept: `tokenizers` and `serde_json` (`os/server/text`), `smoltcp`, ggml's and
  Strata's CPU Expert functions (`os/engine/cpu`), every GPU kernel from
  Strata, vLLM and SGLang.
- Change:
  - HTTP request heads: done, `httparse` in `os/server/http.rs` (no `std`,
    no allocation; a head carries at most 64 headers). Routes, limits
    (`HEAD_BYTES`, `BODY_BYTES`) and its tests are unchanged, and `head`
    parses a head once and reads its framing from that parse.
  - The cubin ELF reader: done, `object` 0.37.3 (`read_core`, `elf`,
    `unaligned`; no `std`) in `os/gpu/cubin.rs` reads the file header, section
    names, symbol tables and relocations. Only CUDA's own `.nv.info`
    attribute records, section placement and the relocation kinds stay
    ours. Every public name and field is unchanged.
  - The audit of `os/` and `models/`: done. What a `no_std` crate writes
    the same way now comes from it, with every format and the checked
    overflow behaviour unchanged:
    - `atoi` parses the `/generate` ordinal and the request's
      `Content-Length`; `itoa` writes the response length and the panic
      line; `hex` writes the SSE chunk size and the serial log's digits;
      `half` converts the PLE rows' f16 scales (all 65,536 encodings give
      the same bits; only a signaling NaN comes back quieted); `time` turns
      the CMOS calendar fields into an epoch.
    - Kept as ours because they are the original's own algorithms, not a
      format a crate defines: the PLE n-gram hash, the `IQ4_NL` table and
      its dequantization, the `.nv.info` attribute records, the
      `MOSG`/`MOSF8P01`/`MOSFP8B1` Image records, and the GPU's fault and
      access event decoding. The control port's JSON is `write!` over a
      fixed buffer, so `serde_json` is not needed there. No bf16
      conversion, hashing, base64, CRC or argument parsing exists to
      replace.
  - The new crates are in `os/Cargo.toml` (and `half` in
    `models/Cargo.toml`); all are `default-features = false` and pass the
    freestanding check with no warning.
- Not adopted: the Rust engines mistral.rs, vLLM-lite, ferrum, kyro and
  spec-stream (`std`, async runtimes, Candle; their schedulers and caches are
  their own algorithms, and ours must be Strata's, vLLM's and SGLang's,
  quote 387); Rust quantization crates (the CPU Experts call ggml's own).
- Done when: the audit's list is empty and every replacement passes the host
  checks.

### 5. The Image declares its Join (part 4). Lane `dev`. Done (host wiring).

- Progress: the OS now has a data-only Join declaration and borrowed policy
  split-table reader (`os/model/join.rs`). Flash's architecture declares its
  routed Expert group, route keys, strategy and table ports in a separate
  JOIN segment, resolved by the same OS composer. Activation charges the two
  coherent policy ports in the existing Composition frame. Host checks resolve
  the actual first/last-layer declarations and read explicit policy targets for
  all routed keys, including repeats, without selecting a strategy or acquiring
  a source. Resident/probe/scan here are metadata, not claimed execution paths.
  The existing private `cpu_assignment` and captured walk still choose the
  split at this increment. The policy writer API has been handed to `flash`
  through its `resume-msg.md`; runtime consumption and resident/scan dispatch
  remain next.
- The composed Probe runtime now publishes and reads the declared policy
  table in the same charged frame. A registered Join writer receives the
  routed keys and actual resident/probe eligibility; the old helper is the
  compatibility writer until the policy writer is bound. CPU masks, claimed
  tier sources and resident/streamed group inputs now come from table targets.
  GROUPS resolves the strategy/table ports and consumes those targets during
  recording, retaining the existing source mappings through the Program. The
  table's recording view can be discarded with the temporary plan; it grants
  no source ownership. The full prefix controller checks compatibility and
  registered writers on initial/resumed banks, including cancellation and
  publication at each layer. Resident-on-device, whole-layer Scan and the
  captured walk's table transport are still open; no GPU arithmetic is claimed.

- Resident's device-row mechanism is now a separate `join_rows` graph segment.
  It copies the published policy destinations into the original tier vector,
  then runs the registered count/order/place operators and reads back counts,
  inverse slots, source rows, bounds and Expert order behind CE acquires. The
  seed, device scratch and output tables are charged through Composition.
  Standalone and graph recording use the same lowerer; host checks compare
  every kernel argument and launch geometry at all six prompt shapes, and
  exercise the Program's normal post/cancel/drain. The existing integer
  operator emulator checks explicit resident/probe/CPU targets with repeated
  keys. Runtime Resident selection and whole-layer Scan remain next; no
  hardware result is claimed.

- Composed Resident now selects that device-row segment as another GPU Op
  in the same open Step. After its actual fence, the host reads the device's
  order/counts/bounds for launch geometry and preserves its inverse slots and
  source rows. The existing group-relative down views are shared with Probe.
  Resident requires the entire returned routed set to have owned resident
  weights; it does not silently dispatch a different strategy. The complete
  initial/resumed prefix fixture includes a Resident writer that supplies only
  residency eligibility, all 48 device-row continuations, and cancellation
  during that new GPU Op. Readback values and completions are emulated; no
  arithmetic or text is claimed. Whole-layer Scan, captured-walk transport and
  binding the policy-owned writer remain open.

- Scan now has a bounded id-ordered CE stage over the existing sixteen-blob
  ring. It transfers each complete Expert blob, including unrouted members,
  and publishes an independent fence before the RAM fill can be released.
  Its later gather/MMQ path accepts only already-fenced ring sources. The
  standalone builder and GROUPS vocabulary share the same copy recorder.
  A host check stages every interval of a complete layer, compares all DMA
  packets and acquires, drops temporary proof arrays before post, and drains
  cancellation with the actual retained mappings. Runtime pipelining of those
  intervals remains next; this is command/lifetime evidence, not GPU data.

- The actual Scan source fixture exposed a RAM-tier ownership bug: a bounded
  victim draw could miss free slots and evict an Expert pinned earlier in the
  same assignment. Both existing eviction modes now exclude those live pins;
  the random mode falls back to a search of free/released slots before declaring
  exhaustion. A regression covers a partial chunk, successive pinned choices,
  exhaustion and reuse after release. The actual tier-backed Scan controller
  also completes after this fix; payloads and GPU execution remain emulated.

- Composed Scan now walks complete sixteen-id intervals in layer order,
  including intervals with no routed members. After each full CE stage fences,
  it releases that RAM fill and posts the next fill alongside original
  gather/MMQ/hidden compute on the held VRAM ring. The next copy cannot overwrite
  the ring before those compute readers drain. Active rows intersect the same
  stable routing tables; interval-relative down bounds use the charged frame.
  Scan currently requires all routed destinations to be GPU streaming targets.
  Host coverage uses actual RAM-tier slot assignment and accepted CPU queues,
  with disk payloads/CE writes/GPU arithmetic emulated, and cancellation at
  source, staging and overlapped compute. Captured-walk transport and binding
  the policy-owned writer remain open; item 5 is not complete.

- Captured windows now declare a separate Join key port over their original
  Live routing ids. Activation resolves it through the same graph and binds
  the actual coherent key/strategy/target aliases before publishing the Walk.
  The captured resident-group materializer reads those targets and keeps its
  original pair order and output-zeroing rules; cache assignment still proves
  each source. Its compatibility writer publishes placement eligibility and
  the existing PCIe/swap choices into that frame. Tail skipping, pending swap
  order and semaphore publication retain their existing behavior. Host checks
  cover real mapped key/frame aliases, first/last layers and short/full windows,
  plus a published CPU destination overriding an available cache hit.
  The compatibility writers and policy binding still need consolidation;
  no GPU execution or completed item 5 is claimed.

- The charged Join frame now holds a dictionary for every layer and one
  publication version. An owner can publish the whole policy bank between
  Steps without reading routed keys. Both prompt and captured consumers select
  that bank and skip their compatibility writers inside the accepted Step.
  Captured Probe membership follows the published destinations while retaining
  actual RAM/cache source checks, tail behavior and pending swap destinations.
  Host coverage uses different first/last-layer dictionaries, rejects late
  compatibility calls, and runs prepared Probe/Resident/Scan banks through the
  complete controller and cancellation paths. Every dictionary remains unchanged
  after retirement. The generic owner/policy-loader port is next; no dynamic
  policy invocation is added to the token path.

- `os/model/join.rs::Bank` is now the shared coherent policy-bank port, exposed
  by the retained `Runtime`/`Binding`. Flash supplies its already charged spans;
  it no longer implements its own bank publisher. The port publishes every
  layer between Steps and gives the policy loader borrowed strategy/target/
  version cells for its ABI adapter. Models without Joins return no bank.
  The complete prepared-bank controller checks now publish through the generic
  Runtime port. Dynamic loader attachment remains item 4a's work; default
  compatibility producers are still present until their policy adapter publishes.

- The same Runtime/Binding/Instance ports now expose per-key source eligibility
  for a policy's dictionary: current resident assignment and a warm RAM-tier
  copy with a retained GPU alias. Reading these facts acquires no source,
  starts no fill and reads no routing keys. Prepared controller dictionaries
  are now produced from these generic facts before the Step. Host coverage
  checks cold/resident/warm sources and unchanged fill/pin counters. Accepted
  consumers still claim the actual sources and verify their mappings; a fact
  does not grant a source lease. The policy-loader hook receives both concrete
  ports through the cross-lane handoff.

- Captured Probe's original group materialization now has a direct host check
  over its table consumer. Prepared membership can differ from the legacy
  suffix; adaptive swaps still emit first with their original VRAM destinations,
  while source claims keep first routed-occurrence order. A selected Probe
  target without a warm mapped source is not silently changed to CPU. The
  compatibility recipe, pending publication and semaphore timing remain in the
  same accepted Walk; this change supplies command/data coverage, not GPU math.

- Progress (2026-11-22): Flash activation now binds the Core policy owner's
  `join_split` to the composed Join writer. An unbound composed runtime uses
  the same producer; its former private `cpu_assignment` is a host-test
  reference only. Effective placement share, room, source facts and prepared
  bank bypass remain unchanged. The host reference compares actual policy
  output consumed through `Table.cpu_mask` across shares, room limits, cold
  sources and repeated routed keys. The full initial/resumed prefix controller
  also calls the actual writer, retaining prepared Probe/Resident/Scan and
  cancellation coverage. Unrouted dictionary defaults grant no source lease.
  Version-zero compatibility publication is still routing-dependent; prepared
  bank hook adoption remains open and no ELF entry runs inside the Step.
  All mandatory host checks pass, including the full controller; freestanding
  reports rc=0, warnings=0 (`/tmp/freestanding-3mu3rW.log`). The counter ABI's
  eight-row truncation is recorded with the policy lane for correction.

- Closure (2026-11-22): `5d4653df` adds the actual between-Step Join hook.
  The retained Instance supplies its original bank and per-key source facts;
  the loaded policy writes strategies/destinations, and `Bank::publish` makes
  one version visible before accepted readers. No publication leaves existing
  behavior unchanged. Together with the Core writer binding (`5e145f22`) and
  the prepared Probe/Resident/Scan consumers above, the declared table now has
  both its runtime producer and consumers. The actual loaded-object/Instance
  hook tests and full model controller checks pass in the fresh closure run.
  Default compatibility materialization remains for a bank a policy has not
  published; no ELF entry runs inside its accepted Step.

- Original gap: the strategy for each group was the walk's own code.
- Change: the Image declares `Join(group, keys, strategy, table)`; the policy
  picks `resident`, `probe` or `scan` and writes the split table. Item 4's
  EXPERTS segment reads that table.
- Done when: the walk reads the strategy and the split from the table.

### 6. One tier (part 6). Lane `dev`. Done (host wiring).

- Progress (2026-11-22): the resident tier now owns the chunk transfer cursor,
  landed reads, pending copy node and staging reuse. Activation lends its
  existing disk reader, stable Move storage and open Step; the RAM suffix
  still needs no upload, and retained payload starts no transfer. The exact
  successful copy node must fence before the next chunk can refill staging;
  failure or cancellation retains the transfer owners for drainage. Host
  tests use actual Memory Move plans and Step completion, with emulated device
  completions.
- Progress (2026-11-22): resident chunk copy planning also lives under the
  tier. It resolves the layout's cache alias and whole staging map, then
  borrows both actual Mapping pins for the original Memory `copy_range`.
  Activation only lends mappings and appends the returned Move to its Step.
  Host coverage uses real page-table map/unmap owners, nonzero destination
  Object offsets, bounds failures and unchanged allocation/pin accounting.
  At this increment the owner's VRAM chunk selection and mapping assembly
  still remained outside the tier; the following increment closes that gap.
- Progress (2026-11-22): the original common VRAM admission and bank grouping
  recipes now live under `memory/tier/placement.rs`. Banks, program backing
  and resident chunks all call that same budget. Resident owns chunk prefix
  selection, extent rounding and its chunk/staging mapping parts. The graph
  owner supplies remaining Code/Resource demand, retains the original Object
  IDs and passes those parts to its existing Residency/MMU lifecycle.
  Tests cover reserve and fragmented remaining-demand accounting, a stopped
  VRAM prefix with RAM suffix, exact layout aliases and three-part reads into
  actual retained RAM buffers, followed by complete retirement. Layout, fill,
  transfer ordering and resident copy planning are now under the tier. Device
  completion in these host checks remains emulated; item 5's peer policy-hook
  handoff is still open, and Step 1 is not declared complete.

- Now: the expert cache has its own chunk layout and fill
  (`os/image/activation/body.rs`) and upload (`upload.rs`), beside
  `os/memory/tier.rs`.
- Change: the cache becomes a tier group; layout, fill and upload go through the
  tier and `Move`.
- Done when: tier logic lives only under `os/memory/tier*`.

### 7. The remaining hardware mechanisms (part 8). Lane `dev`. Done (host wiring).

- Progress (2026-11-22): the original bootstrap already posts both compute
  channels' CTA controls. Executor now observes those accepted requests and
  their matching live acknowledgements, retaining modes by actual RM channel
  identity. Booted projects them onto the same context order/engine roles;
  the activation turn supplies that table to the owner before dispatch.
  Missing acknowledgements supply no CTA claim and do not add a boot gate.
  The full original bootstrap corpus test checks both CTA compute channels
  and both copy roles, with explicit simulated GSP/MMIO replies. Tests also
  cover absent, failed, mismatched and changing modes and the owner-table
  handoff. The control encoder now emits the original flags/policy words and
  sets CILP_SET even when selecting WFI. The offline input receipt is in
  `results/item7-bootstrap-inputs.json`; it qualifies no live hardware.
  Mixed-mode review also corrected the owner's interruption predicate: the
  running channel's acknowledged mode decides whether it can be preempted.
  Ranked dispatch preserves Ready/Running eligibility and requires every
  conflicting holder to be preemptible; an unranked captured holder still
  occupies its channel set. Host cases cover a fence-only incoming channel,
  a fence-only holder, non-postable Instances and multiple conflicting holders.
  Access-count policy publication remains open: these inspected inputs carry
  neither a fault/INST binding nor a counter CONFIG observation. Runtime must
  obtain actual identity/granularity and preserve notification epochs before
  attributing a count to a current KV Object. Item 7 is not complete.

- Progress (2026-11-22): programming counter 0 now retains the actual CONFIG
  readback in its Buffer and the existing Events service result. The published
  MIMC/MOMC fields decode independently to their sampling extents; a failed
  read or a legacy inherited buffer leaves the configuration absent. It does
  not change notify programming, choose a granule by GPU name or establish a
  channel/clear epoch. Host checks cover distinct fields and absent readback.
  Per-KV count transport into the policy table is still next.

- Progress (2026-11-22): Executor also retains native channel INST descriptors
  and allocation flags from actual accepted channel-allocation RPCs and their
  matching live success replies. Space keeps those optional facts in its
  charged frame and reads the INST's primary PDB over its existing MMU port.
  A rooted Binding is exposed only for matching address/aperture/replay flags;
  metadata alone supplies none. No SYS coherence is inferred from CPU cache
  attributes. Host coverage includes the full original four-channel corpus,
  failed/alien/short/unaligned allocation observations, and matching, foreign,
  non-replayable or failed PDB readbacks. Replies/MMU data are simulated.
  `results/item7-channel-inputs.json` records the inspected input facts. The
  actual clear/drain epoch and per-KV policy-table consumer remain next.

- Progress (2026-11-22): the existing owner now drives the original counter
  clear as one host-control Program/Step on another available inherited copy
  context. Its acknowledged flags must allow the methods; command, signal,
  mapping and FIFO-sized flight metadata stay in one charged retained frame.
  The original clear-all, WFI, SYS membar and host semaphore release complete
  before notification DMA storage resets and re-arms. KV map/unmap changes
  invalidate the domain's sampling version; an older clear cannot arm it.
  The original prefix copy context and its accepted work stay with their owner.
  Host tests reuse actual Mapping pins, Channel and GpuDevice with emulated
  releases, including cancellation, DMA drainage, stale versions and uncertain
  re-enable ownership. Per-KV publication to the policy table remains next;
  no clear or access counter is qualified on hardware by these host checks.

- Progress (2026-11-22): active-epoch notifications now travel from the
  original Events/Space service to each retained Resources owner's actual KV
  Mapping. `KvUsage` verifies the canonical Mapping pin/Object version and
  accumulates reported notifications/counts/subregions. The Instance stages
  those observations beside accepted work and publishes a read-only `kv_usage`
  row at its existing between-Step observe hook. The row names the exact
  Object, placement version and sampling epoch; it grants no source or current
  placement ownership. Host tests cover foreign identities/namespaces, zero
  epochs, changed placement versions and publication timing. The policy loader
  can read this generic Instance input; its ABI integration remains the other
  lane's item 4a. Preemption and 2 MiB mappings already have runtime callers and
  host checks. Mechanism wiring is covered on the host; counter/clear hardware
  qualification remains the ordered verification work. This consumer covers
  Resources' native KV pool. Flash's captured session banks are separate from
  its token-bookkeeping pool; observing those declared state views is still
  open. Step 1 also stays open for the shared policy-hook integration.

- Progress (2026-11-22): Flash now supplies sampled physical state views from
  its existing checkpoint schema and selected retained BankBinding. The owner
  transports active-epoch events through the generic Runtime/Engine port;
  `Instance.state_usage` publishes the latest view observation at the same
  between-Step hook. Its identity includes Object/version, Object offset/bytes,
  slot, role, layer and epoch. Counts cover a consecutive interval for that
  exact view, not every state view or every memory access. Tensor-backed state
  mappings now invalidate sampling epochs too; their enclosing mixed Objects
  keep their Tensor Kind. Full granules crossing state views/padding have no
  attribution. Host checks use the actual Image schema, both selected slots,
  retained ObjectMemory/PTE owners, GDN/PLE/main and draft Q8 roles, epoch
  changes, foreign identities and Object subrange offsets. The read-only input
  inspection is in `results/item7-flash-state-inputs.json`; declared addresses
  fall within the original slot families. No live-map/data initialization or
  hardware qualification is inferred. The shared policy ABI must still consume
  these optional view/native-pool inputs; item 7 stays open for that integration.
  At `cf2c865b`, the geometry/retained-view subset passed before the concurrent
  loader edit; the full increment's required checks were blocked by that edit's
  unresolved `engine::policy_abi` import in `policy/loaded.rs`. The new runtime
  transport was not qualified by those suites. A subsequent rerun passes the
  model/Program, native-owner and GPU host suites; OS lib tests initially hit
  the loader owner's concurrent control-reply signature transition. The final
  state-row run passes both OS lib modes and the 16 native-owner cases too.
  Its input API and diagnostics are in the lane handoff.

- Progress (2026-11-22): the existing Flash composition frame now charges
  one counter row for every schema-declared physical state view and slot.
  Each retained StateView links its own row, so notifications interleaved
  across views retain independent counts rather than replacing the latest
  Instance input. `Runtime`/`Binding.state_counts` exposes read-only rows to
  the between-Step adapter; the latest-row Instance API remains available.
  The same state-geometry walk supplies view indices and exact row capacity;
  no second state decoder, allocation path or policy choice is added. A host
  check binds the actual Image/charged frame/Mapping owners and interleaves
  GDN/Q8/GDN notifications across three epochs, preserving both views' counts.
  All mandatory host test suites now pass, including both OS lib modes. A
  separate freestanding check compiles (rc=0), with the loader owner's retained
  `Loaded.object` field producing its remaining warning; the whole build is not
  yet warning-free. All 16 additional native-owner cases pass as well. Shared
  Engine/loader consumption remains the peer integration; no physical counter
  or arithmetic is qualified here.

- Progress (2026-11-22): native KV-pool observations now reset their reported
  counts when the domain's cleared sampling epoch changes even if the KV
  Object and Mapping have not moved. Previously old counts survived with a
  new epoch label. The actual ObjectMemory/PageTables fixture checks that
  unchanged Mapping/version case, accumulation within one epoch, unchanged
  earlier snapshots and subsequent retirement/move/remap. Flash's independent
  view rows already reset by epoch. The public input fields and policy choices
  are unchanged; shared ABI consumption remains open. All mandatory host test
  suites pass; freestanding compiles with the same retained loader-field warning
  above. All 16 extra native-owner cases also pass (`item7-native-epoch`
  receipts in the lane directory). The remaining Step 1 work is the shared
  policy integration; this host confirmation does not qualify live counters.

- Progress (2026-11-22): the per-view table now delegates through the retained
  Native and ModelGpu adapters and the generic Engine port to
  `Instance.state_counts`. The policy loader can borrow all independently
  accumulated rows through that public Instance input; legacy engines return
  None. This is the same model-owned table, with no copy, allocation, source
  acquisition or policy decision. `a05cf8f9` publishes the policy loader and
  resolves its retained-owner warning; its current ABI still needs the Join
  producer and these/native KV inputs. Those peer-owned changes remain open.
  All mandatory host checks pass; freestanding reports rc=0, warnings=0
  (`/tmp/freestanding-2DdGCj.log`). No physical counter or GPU math is claimed.

- Closure (2026-11-22): `02972d3d`/`5d4653df` carry the native KV input and
  every observed state-view row through the actual between-Step policy hook.
  ABI v3 uses model-sized owned staging and a read-only pointer/length, removing
  the earlier eight-row truncation. A loaded-object test carries twelve rows;
  actual model tests cover independent interleaved view counts and the native
  mapping/version/epoch path. With acknowledged runtime preemption modes and
  the existing large-page callers, all three mechanisms have runtime callers
  and host checks. Fresh mandatory suites pass; freestanding rc=0, warnings=0
  (`/tmp/freestanding-C91O4h.log`). Hardware qualification remains below.

- Access counter counts (`os/memory/access.rs`, `KvUsage`) reach a policy
  table; the owner uses compute preemption (`os/gpu/runlist.rs`); large
  mappings use 2 MiB GPU pages.
- Done when: each has a caller in the runtime and a host test.

## Step 2: the algorithms match (`docs/algorithms.md`). Lane `dev`.

- 9. F7/F8, Flash's prefill round: the G2 template never fences, so prompts
  read 8 rows a round. Find why, capture at Strata's automatic chunk (up to
  8192). Done when a Flash prompt runs as prefill Steps with coherent text.
  Progress: the sole image was rebuilt with debug symbols using the existing
  Flash build inputs. `graph-prefill` reuses the offload functional guest and
  original 128-token prompt, retaining 64 output tokens and serial fences
  without the unrelated native request or placement cycle. Its dry-run
  succeeds. The first GPU run reaches composed 127-row prefill, then returns
  `Invalid` and retires without publishing rows. Added error-only continuation,
  compiler, submission/preparation and Join diagnostics to distinguish the
  failing layer/phase and routed endpoints. Required host checks pass on
  `a5414108`/`726a7023`, including zero-warning freestanding. No GPU prefill
  or automatic-chunk qualification yet.
  The diagnostic GPU run reaches layer 1's CPU-source continuation. The
  rejected comparison equated the catalogue's generic 680-byte Q8_0 hidden
  activation with the optimized Q2 backend's 7,424-byte `ActQ`. The packed
  weights agree exactly (1,510,400 bytes). Removed that scratch equality;
  backend layout and `Expert::new` still size/check CPU buffers, and packed
  row/blob validation remains. An untimed check linked the existing original
  CPU object: layer 1 fails before the fix, all 48 layers admit afterward.
  The GPU rerun completes all 48 attention/Expert layers and reaches the
  final MTP prompt-K/V segment, whose compilation still fails; it publishes
  no prefix and produces no text. While tracing this, fixed the common
  Program overlap helper to include each Mapping's physical Object offset.
  Previously it treated disjoint packed banks as aliases and missed actual
  aliases through unequal submapping offsets. Real Mapping regressions and
  the controller with packed class banks exercise both directions. Compiler
  error logging now preserves the underlying GPU error class. All required
  host suites, the packed-bank controller cases and GPU-execution tests pass;
  freestanding rc=0, warnings=0 (`/tmp/freestanding-2hygoW.log`).
  The next functional run (`item9-flash-prefill-offset-20261122`) completes
  and publishes the 127-row prefix, including MTP, then returns 64 readable
  output tokens. Its IDs differ from the retained Strata reference; the raw
  stream and reference remain in the receipt. No performance number was taken.
  F7 capture preparation now defaults to original `--prefill auto`, with
  one slot unless explicitly set, and shares the source/engine/observer
  read-only. It uses the sole kernel/initrd under the build's read leases.
  The canonical Linux capture build and actual automatic-chunk capture are
  still needed; the former legacy bundle's other kernel is not selected.
  The standard Linux capture build exposed a dangling include left when the
  old kexec snapshot implementation was retired. Removed that unused include
  in the sole kernel source; `kernel/capture-kexec-include.patch` retains the
  targeted fix. The affected kexec object builds. NVIDIA's old in-source
  module products were cleaned with Kbuild so the new module build can use
  the canonical output directory. Fresh required host checks pass, with
  freestanding rc=0, warnings=0 (`/tmp/freestanding-M2pfp6.log`). No old
  kernel or private source copy is used.
  The canonical Linux and matching original NVIDIA modules now build.
  Old generated NVIDIA probe headers in its source directory had overridden
  the new output's correct probes; removed those obsolete build products and
  selected the output include directory through Kbuild. Kbuild installs the
  matching modules into the sole initrd staging root; the capture init uses
  the baseline's built-in storage/network drivers and original BusyBox and
  firmware. The adapter reads the existing root and Strata installation
  directly because the retired runtime bundle no longer exists. Actual
  `auto` capture remains the next functional check.
  The first automatic capture boots the matching kernel/modules and loads
  Strata. Its original executable selects a 32,768-token chunk, differing
  from the documented 8,192 ceiling; no cap is imposed on that choice.
  Linux kills the engine for guest OOM during the bootstrap request in the
  32 GiB capture guest. The diagnostic capture can now name its RAM through
  the existing launcher parameter, with the same amount charged by the job
  supervisor. A 48 GiB capture retry preserves the original engine choices;
  automatic-chunk publication and coherent output are still unqualified.
  The 48 GiB retry completes bootstrap 1/1 and the original request 128/128.
  The existing state/Program/frame/link tools index it without observation
  gaps, but find zero prefill transactions: the selected older observer had
  no prefill exports, and the worker omitted its prefill flag. Its windows
  remain raw evidence; they do not qualify F7. `observer-prefill.patch`
  copies the already-published segmented observer's prefill hooks unchanged
  into the selected observer, rebuilt in its existing output. The worker
  now enables the original prefill-capture flag and records the observer
  path in its receipt. The next diagnostic uses an untruncated real
  SWE-smith turn longer than the selected auto chunk, with the original
  tokenizer and trace producer; no serving corpus or settings change.
  That real-agent capture reaches prefill boundary publication, then the
  observer exits at its historical 8 GiB byte cap while writing a checkpoint.
  This is a truncated recording, not a GPU-fence failure or F7 qualification.
  The observer patch removes that artificial byte threshold, retaining the
  existing writer's actual I/O error handling and all partial raw data. The
  retry keeps the same 34,291-token request and original engine choices.
  The capped trace also fails the existing decoder's complete-record read;
  it remains partial evidence. The cap removal builds in the same observer
  output. Fresh required host checks and the 26 capture tests pass;
  freestanding rc=0, warnings=0 (`/tmp/freestanding-81Iqt9.log`).
  The uncapped retry stops at the older observer's unjournaled-write check
  on a non-file-backed host page. The existing segmented observer already
  records those changed bytes as payload; only a stale file-backed reference
  needs that stop. The patch now reuses that published behavior. The failed
  recording remains evidence; the next run keeps the same request and engine.
  This observer update builds in place. Fresh required host suites and all
  26 capture tests pass; freestanding rc=0, warnings=0
  (`/tmp/freestanding-Mt4tKZ.log`). F7 remains open pending a complete capture
  with its prefill geometry and the subsequent ModelOS functional check.
  The next recording passes the previous observer failures and reaches
  additional decode windows, then exhausts the observer's fixed store buffer
  (exit 121). The existing tools are inspecting its retained prefix. The
  diagnostic request can now name its output count; the next source reference
  uses 64 outputs, matching the existing ModelOS functional check, with the
  full real-agent prompt and original auto choice. The completed bootstrap
  is saved before the main request, including when that request later fails.
  Prefix indexing finds a truncated payload, so it is not promoted. The
  bootstrap-failure regression and all 27 capture tests pass, as do the 10
  pipeline tests and required host suites; freestanding rc=0, warnings=0
  (`/tmp/freestanding-oaiLCM.log`). The next reference is 34,291 input tokens
  and 64 output tokens; the runtime bound is still unchanged.
  The 64-output run also reaches the observer's lifetime store limit. The
  journal now reuses flushed slots, with separate completion sequences that
  preserve its existing record format and in-flight capacity. A host check
  over the actual fault/trap path fails with exit 121 before the change;
  afterward, two writers produce and retire 1,048,610 records across multiple
  wraps, with zero mismatches reported by the existing decoder. Required host
  suites and all 27 capture tests pass; freestanding rc=0, warnings=0
  (`/tmp/freestanding-RvuBwb.log`). The same real-agent reference is retried;
  F7 still needs its complete geometry and ModelOS functional check.
  The journal-reuse run completes the full real-agent request (34,291/64).
  Its typed index has 34 checkpoints, no observation gaps, and prefill spans
  of 32,768 and 1,515 rows. The original tokenizer decodes a coherent agent
  continuation. Corrected the prefill boundary's phase field (header `b`,
  with no graph handle), with a failing-before/passing-after regression.
  State and submission indexing complete. Frame recovery next encounters an
  MTP input-transfer publication containing driver control QMDs; its original
  command bytes and source are retained while that dependency is resolved.
  This qualifies source capture, not ModelOS wide-prefill execution or F8.
  Frame recovery now accepts explicit caller-owned input-transfer declarations.
  The source MTP copy call and its recorded arguments identify the residual
  move into `Rin_`, which the existing graph supplies with an ordered CE copy.
  Its original publication, completion and journal writes stay external;
  private driver QMDs are not imported as model compute. All 15 frame/link
  transactions now complete, including both prefill shapes and MTP. A host
  regression preserves the external commands and completion and applies its
  journal to the following compute publication. All 29 capture tests and
  required host suites pass; freestanding rc=0, warnings=0
  (`/tmp/freestanding-JRpaO8.log`). Same-capture code-bank and initializer
  production is running; the model parts and runtime bound are unchanged.
- 10. F9, conversation checkpoints: Strata's prompt cache (six checkpoints and
  a root of at least 2048 tokens, one every 16K tokens and one at each turn's
  start) in place of the one `CHECKPOINT_BANK`. Done when the F9 row reads
  "same".
- 11. F3: the profile's rank goes into the catalogue's `Initial.preferred`;
  the parts disk is rebuilt. Done when the F3 row reads "same".
- 12. Q1, the 27B's MTP verify round, as vLLM does it: draft 2 tokens, verify
  1 + 2 rows, keep the matching prefix with `Commit(n_keep)`. Done when the Q1
  row reads "same" and a GPU check shows accepted drafts with correct text.
- 13. Q2, the 27B's prefix granularity: SGLang's rule for hybrid models (now a
  save keeps only the exact GDN state: 57 `no_prefix_layout` skips, 29.6%
  reuse against Flash's 80.6% in
  `bench-agent-swesmith-27b-modelos-1795335304935766882`). Done when the Q2 row
  reads "same".
- 14. Q3 (the 27B's prompt chunk), Q4 (scheduling several Requests), F11: each
  compared with its source, its row filled in.

## Step 3: one verification run, then the ten numbers

- 15. The verification run (`docs/design-status.md` part 12), with F2's GPU
  check: `swapped` rises and the answers stay coherent. Progress (2026-11-22,
  host prep for dev, no new setting): the F2 check reads one field of one
  existing line, `ROLE_GRAPH_ROUND checks ... swapped=` in the run's guest log,
  and "coherent" is part 12 step 1's own reading, the streams' text against
  `…1795132715328585839`. The chain the field counts is now host-tested end to
  end: `observe` chooses every 4 decode windows, the probe fetches a swap into
  its slot and marks it landed, and the round lands it in the residency table
  (`a_landed_swap_moves_the_expert_and_a_decode_round_counts_a_window`, whose
  one new fact is that a prompt round counts no window). So the GPU check is a
  reading, not a debugging session: if `swapped` stays 0 across a scene whose
  log shows decode rounds accumulating (`ROLE_GRAPH_ROUND checks` lines), the
  cause is the GPU path's, not the three host links'. The scenes are
  unchanged; every one of them dry-runs today except the 27B's, which waits
  on dev's canonical rebuild.
  Progress (2026-11-23, host): the field that check reads was being cut in
  half. `note` wrote each log line into a 320-byte buffer, and the widest
  line, `ROLE_GRAPH_ROUND checks` with its twelve fields, needs 327 bytes
  plus the newline. Since `swapped=` became its twelfth field (`1eca46ba`,
  11-22), the value kept 9 of its 16 digits and the newline was lost, so
  the next line's text was glued on: a run's log reads
  `swapped=000000000ROLE_GRAPH_DECODE serial=...`, one line where there are
  two. `item9-flash-prefill-offset-20261122` is the only run since that
  commit and shows it in all 26 of its `checks` lines. The buffer is now
  `NOTE_LINE` (352) and a line that still does not fit ends with its
  newline instead of losing it; `note_lines_fit_the_buffer_they_are_written_into`
  holds the widest call to that size and fails on 320. No GPU run has
  recorded `swapped` uncut yet, so until one does, F2's reading is the
  digits before the glued `ROLE_`. `eval/replay/events.py` splits on newlines,
  so the damage is exact and narrow: `parse_line` on a glued line returns
  `swapped='000000000ROLE_GRAPH_DECODE'` as a string and the `DECODE` line is
  gone, while every line the replay reads whole (`prepared`, `fenced`,
  `token`) is short enough to have been unaffected. No code in the tree reads
  `swapped` yet, so nothing consumed the truncated value.
- 16. Numbers 1 to 10, each with its receipt in `docs/numbers.md`: Flash and
  the 27B, one configuration and shape each; recorded SWE-smith agent sessions
  (`eval/traces/agent_swesmith.py`); baselines Strata for Flash, vLLM with MTP
  and SGLang with MTP for the 27B (SGLang starts at 0.92 static and 8 running
  requests, `2647de49`).

| # | Number | # | Number |
|---|---|---|---|
| 1 | Models a GPU holds at the SLO | 6 | Flash's first token |
| 2 | Cold start to first token | 7 | Two models on one GPU |
| 3 | Wake to ready | 8 | Prefix reuse across turns |
| 4 | Throughput under many clients | 9 | The gain only an OS policy gives |
| 5 | First token and time a token | 10 | Free VRAM before a model loads |

- 17. `eval/bench/tables/numbers.toml`, so `./modelos bench report numbers`
  builds the table from the receipts. Progress (2026-11-22): the table exists
  with one row per number and one cell per system; a cell is a receipt field
  (`field`), a sequence of fields and read-between text (`parts`), a quotient
  of two of the receipt's own numbers (`over`: the 27B's aggregate rate is
  its output tokens over its arrival window), or the sentence the receipts
  cannot supply. Numbers 1, 2, 3, 7 and 9 print "no receipt" as
  `docs/numbers.md` says; none is invented. Its cells read receipts [1]-[4]
  through `results/index.jsonl`, so a rerun moves the numbers and the table
  follows.
  Progress: `bench index` now writes the same row as `bench run`; before,
  a recovered job lost its `strata_baseline`/`lifecycle`/`offload_oracle` and
  capability blocks, so every gpu number recovered from a job directory was
  numberless. `values_of` is that one writer for both. The recovered Strata
  row now carries `strata_baseline.agent` (`reused_fraction` 0.817049, first
  token p50 584.77 ms, 4.64 ms a token).
  Progress (2026-11-23, host): `bench report single-model-floor` printed `-`
  for the 4-client throughput although receipts measured it. A pairs row read
  one line per case -- the newest line that measures *anything* -- and then
  read its field from it; the newest 4-client receipt (11-21) carries
  per-request numbers but not `whole_span_output_tok_s`, which only the 45
  rows `13e26cd7` derived have, so the cell blanked. Each side now resolves
  from the newest line that carries the field the row names, falling back to
  the case's newest measuring line. All 15 tables rendered before and after:
  exactly one cell changes, 100.83 / 138.83 / `0.73x` where `-` was.
  The same pass read what that cell and the 1-client cell now say: the
  1-client cell is 2837.19 ms (`bench-flash-sharegpt-1client-1795323243055384228`,
  11-22, `round-robin`), the newest receipt for a scene identical to the
  frozen one. The 360.22 ms two tests pinned was measured 11-14 under
  `Policy::Strata`, removed in `3691ca30`; between them the 11-21 rows of
  the same case read 6.5 to 41.2 s. So this one cell's receipts span 360 ms
  to 41 s and the table shows the newest. `docs/osdi/single-model-floor.md`
  already marks its 681.67 ms row OLD; which receipt the cell should carry is
  the paper's call, so both tests now assert the *selection rule* on
  synthetic rows instead of pinning whichever receipt is newest.

## Step 4: optimization

- 18. Each key scene to its hardware ceiling (`docs/design-status.md` part 11):
  Flash's first token, the 27B at B1 and B16, activation.
- 18 progress (2026-11-23, host, from receipts only; no setting changed): part
  11's activation row says "Activation, 0.6B from RAM ... 0.593 s", but 0.593 s
  is a **disk** activation: `bench-activation-modelos-qwen-1795089229817740298`
  records `storage: disk` and each sample's inactive state is `unloaded`, not
  `retained`. No job has ever run `activation_storage: ram` (every
  `activation-cost.json` in the jobs tree says `disk`). The same model's RAM
  path is measured elsewhere: `bench-headline-qwen4-parkwake-1794615686394645174`
  parks to `retained` in 63.10/67.77 ms and wakes `retained`->`ready` in
  45.62/45.54 ms, 4/4 Requests per wake, against the row's "about 19 ms of
  PCIe". Read on that receipt the RAM row is about 2.4x its floor, not 31x.
  The disk figure that row should carry, at the strongest recorded sample on
  today's activation path, is the 0.625 s median of
  `bench-activation-modelos-qwen-head-r1` (the receipt the 0.593 s predates,
  `docs/history/todo-to-2026-11-22.md`: F2).
  Also re-derived number 8's Flash figures from raw
  `requests-observed.jsonl` rather than the table: 61 requests in 8
  `prefix_group`s, 53 resumed, 291,027 prompt tokens with 234,650 reused =
  80.6%, which is what `docs/numbers.md` prints. Part 11 is coordinator-only, so
  this is the record; the row is not edited here.
  18 progress (2026-11-23, host, receipts only): Flash **decode** itself is
  slower than its last recorded figure, not only the first token. The same
  scene (`Qwen3.8-Flash-Next`, 5 Requests, 640 output tokens, 41 s window,
  `unload_models: Qwen3-0.6B`, `idle: false`) read 8.05 ms a token
  (`bench-flash-full-r2-c1`, 11-14, `b4d4f739`) and reads 29.82 ms
  (`bench-flash-sharegpt-1client-1795323243055384228`, 11-22, `45173fbb`).
  It is not the policy: `strata` itself reads 291-335 ms a token in every
  11-20/11-21 receipt, 36-41x the 11-14 figure, then falls to 104 ms
  (11-21 08:49) and 29.4-31.4 ms (11-22) as the same day's commits land.
  Nor is it the corpus: the 11-14 and 11-22 receipts run the same 61-turn
  SWE-smith set, 5 Requests each, 640 tokens each. Draft acceptance is not
  it: the 11-22 run accepts at least one draft in 203 of 298 decode rounds
  (68%), against 57 of 212 (27%) in the 11-21 28.4 s receipt, so acceptance
  improved while decode got slower. A fenced decode round on 11-22 costs
  93.34 ms median (p90 160.19) for 8 rows, about 12 ms a row plus the fence,
  against part 11's "13.2 ms a 6-token window" for the 11-14 receipt. The
  11-14 log has no `ROLE_GRAPH_ROUND fenced` line at all; the round contract
  between rows and fences was rewritten in the same window
  (`6db640a7`, `6edc3938`, `240d2ae1`, `b7adc096`), as was the Image and
  activation path (`5c2e4fee`, `d56ee0e3`, `9dd030df`, `284f63ec`). Which of
  those costs the time is a GPU question; the fact for part 11 and the paper
  is that the Flash decode row's "last record" is 29.8 ms a token, not 8.05.
  The 27B's decode is unchanged across the same window, so the regression is
  Flash's: `bench-qwen38-27b-nvfp4-modelos-native-r4` (11-19), `-fixed-r1`
  (11-20), `-prefix-large-r1` (11-20) and `1795310631820095057` (11-22) all
  read 14.27 ms a token except `prefix-large-r1`'s 14.45. So whatever costs
  Flash the extra 21.8 ms a token is on Flash's decode path, and the 27B
  scene is the control that rules out the machine, the PCIe link and the
  harness.
  18 progress (2026-11-23, host): the two receipts' decode paths differ in
  structure, and the difference is in the logs, not only in a GPU counter.
  The 11-14 receipt emits `ROLE_FLASH_DECODE` summaries (247 windows, 2.59
  tokens a window, 19.51 ms a window) whose stages **overlap**: `device_ns`
  alone is 10.15 ms and all stages sum to 181% of the window, so the GPU half
  runs under the router and CPU halves. The 11-22 receipt runs the round
  contract instead (212 decode rounds, 80.88 ms a round, 2.71 tokens a
  round), and tokens a round are level, so it is the round that grew:
  19.5 -> 80.9 ms for the same ~2.6 tokens. The round is **CPU-bound and
  serial**: per layer of its 40, `fill_us` + `compute_us` is 1.19 ms and
  `gpu_us` only 0.61 ms, so a round spends 47.7 ms of CPU work and 24.4 ms
  of device time inside 80.9 ms, and the GPU is idle 70% of it. The shape
  allows more: `walk_round` (`walk.rs:1868`) waits for step k's doorbell,
  runs the step, raises `flag`, and only then starts step k+1, and
  `walk::fill` (`walk.rs:1746`) spins in `wait_quiet` (`walk.rs:265`) until
  the read completes, so step k+1's 22.8 ms of fill never overlaps step k's
  device work. Pipelining a step ahead would put the round at the CPU's
  47.7 ms floor, 1.7x faster, and on the fill's terms alone 0.58 ms a layer
  of read against 0.61 ms of device. That is a design change and not mine to
  make; the numbers are here for it. The 27B is the control for the machine
  and the harness only: it logs `ROLE_NATIVE_ROUND` and zero
  `ROLE_GRAPH_ROUND` lines, so it never exercises this path.
  Correcting the row above: the 291-335 ms receipts are not the same code
  state as 29.8 ms. The like-for-like series falls monotonically
  295.66 (11-20 21:24, `64c01d4b`), 333.20 (11-21 08:19), 153.96 (08:32),
  104.02 (08:49), 78.41 (11-22 00:32), 31.41 (04:19, the first on the
  shipped Image), 29.44 (04:50), 29.82 ms (04:54) as that day's commits
  land, which is a path being finished, not one regression at one commit.
  The 22.8 ms `fill_us` is real transfer: the `reads` delta is 144 a decode
  round, and `reads()` is one per **part** (`weights.rs:274`; the filler
  issues `need_count * 3` of them, `walk.rs:1263`, which
  `ROLE_GRAPH_FILL_TIMING` confirms as `parts = 3 x blobs`), so it is 48
  distinct Expert blobs a round (a pool slot is the largest blob any layer
  has, `ROLE_GRAPH_RAM_TIER stride=0x28a000` = 2.66 MB, so 22.8 ms is at
  most 5.6 GB/s and a fill of one such blob 475 us). The tier holds all
  5,632 slots it wanted (`slots=0x1600`, and `slots()` is `used x 256`
  chunks, 22 of them; the `free=` on that line is what RAM was left, not
  what bounded the size), so the pool's capacity is not what makes these
  48 misses:
  18 progress (2026-11-23, host): against part 11's own floors the decode
  round is 11.5x off (80.88 ms against the 2.45 + 8 x 0.57 = 7.01 ms a
  window the row allows), and the stage furthest past its own floor is the
  fill. Part 11 prices a 2 MB miss at 38 us on a CPU worker, 105 us read by
  the GPU over PCIe (19 GB/s) and 215 us from the disk. The measured fill
  is 475 us a blob, 3.4x the PCIe figure scaled to the 2.66 MB slot and
  4.5x the 2 MB one, so the round's fill costs more than even a cold-disk
  miss of the same size. It is 22.8 of the 47.7 ms of CPU work that makes
  the round CPU-bound; `compute_us` (24.5 ms) and the `gpu_us` wait
  (24.4 ms) make up the rest of the 80.9. Two causes are visible in the
  same log and neither is settled on the host: whether the tier's 5,632
  slots ever hold the (layer, Expert) pairs a round routes to, and
  18 progress (2026-11-23, host): part 11 (d) is **stale**, and this is
  the fact to correct it with. It says "nothing maps the RAM tier's pool for
  the GPU ... so `Placement::pcie_share` reads nothing". The code does map
  it: `map_pool` (`os/engine/image_activation/lifecycle.rs:429`) polls the
  pool's residency and calls `publish_ram_tier_mappings`, which reaches
  `Fills::set_gpu_chunk` through `models/src/activation.rs:499`; this
  receipt's log shows the map landing (`ROLE_GRAPH_RAM_TIER_MAP
  chunks=0x16` = 22 chunks = the 5,632 slots the tier wanted, not the 671 a
  first reading of `free=0x6a7dfc00` suggested) and the share being used
  (`gpu_share` is nonzero in 211 of 212 decode rounds, median 50, max 361).
  `gpu_share` accumulates per layer over the round's 40, so 50 a round is a
  share of one or two per layer, not 50 of the round's 48 blobs; the two
  counters measure different things and must not be subtracted. What remains
  against the ceiling is therefore neither a missing map nor a zero share:
  the fill's 475 us a blob, whether the tier's slots hold the pairs a round
  routes, and the round's serial structure are the candidates, and choosing
  among them needs the GPU. Facts recorded for dev, whose files these are.
  18 progress (2026-11-23, host): the permanent miss rate is by design, and
  the code says so. `RamTier::release` (`os/memory/tier.rs:506`) sets a
  served slot's clock to 1 (released) and `choose_victim` draws from
  unused(0) then released(1), so a landed Expert is a replacement candidate
  as soon as it has been used once; only a current assignment's pins (2) are
  excluded. The comment at `choose_victim` records the measurement this
  replaced: against 1,024 slots a round touched about 980 distinct keys and
  re-read about 2,900 parts every round; this receipt re-reads 144 parts a
  round with 5,632 slots, 4% of that. So the fill is 28% of the round
  because the round is short and the tier keeps what it has just served,
  not because the pool is too small or unmapped. What the row still needs
  from a GPU is only whether a larger share, a bigger pool or a pipelined
  step moves it, and each is a dev file and a real run.
  18 progress (2026-11-23, host, the other four rows of part 11): the 27B's
  two rows are close to their floor and the B1 cell is 1.18x it, not 1.6x.
  Part 11's floor is 21 GB a Step at the measured 1704.9 GB/s, which is
  12.32 ms (the row says 12.3). The receipts: B1 at 128 tokens is 14.59
  (`native-r4`, 68.52 tok/s), 15.45 (`fixed-r1`), 14.95 (`prefix-large-r1`)
  and 14.70 ms the token (11-22, `1795310631820095057`), so 1.19-1.25x the
  floor against the row's 14.56 ms / 66.8 tok/s, which matches no receipt
  (`prefix-large-r1`'s 66.91 tok/s is the nearest, and it is 14.95 ms).
  B16 verifies as written: first token 577.61-579.37 ms (median 578.12)
  and 610.07-612.53 tok/s over five repeats in `prefix-large-r1`, i.e.
  21.78-21.86 ms a Step for 16 rows, 1.77x the floor, which is what
  "21.84 ms a token, 611 tok/s" means: 21.84 x 16 = 349 ms a Step, and
  611 tok/s is the aggregate of the 16 rows. What keeps B1 off the floor is
  not bandwidth: vLLM's MTP at 7.44 ms reads the same 21 GB for more than
  one token a Step, which is under the one-row floor by construction, so
  the gap is item 12's verify wave. And item 12 is not in place in any
  recorded 27B run: every `ROLE_NATIVE_ROUND prepared` in the 27B receipts
  carries `logical_rows` 1 for its decode rounds (`prefix-large-r1` 239 of
  269 rounds are one row; `1795310631820095057` 244 of 277), no receipt
  logs a draft, proposal or verify line, and the only wider rounds are the
  prompt's. So part 11's B1 row is 1.18x a floor the model reaches only
  through the draft round Q1, which is step 2's work and dev's.
  Activation's 0.6B row is 2.4-3.6x its floor: "about 19 ms of PCIe"
  against a recorded park to retained of 63.10 and 67.77 ms and a wake to
  ready of 45.62 and 45.54 ms
  (`bench-headline-qwen4-parkwake-1794615686394645174`, two samples each,
  both exact). Part 11's 600.9 ms and its Code 343.7 / Resources 209 ms
  also verify, and more precisely: the stage log of
  `bench-activation-modelos-qwen-head-r1` gives code 344.36 ms and state
  208.98, with upload 40.32, acceptance 7.12, prepare 1.92 and bind 1.53,
  summing to 604.24 ms against a 625.22 ms `activate_to_ready` median, and
  that receipt is `storage: disk` with the 1.213 GB upload at 15.0 GB/s
  cold and about 45 GB/s (27-28 ms spans) warm, which is part 11's own 45.
  **The 8B row has no receipt in the jobs tree**: every activation cost
  file there is the 0.6B (ready medians 0.30 to 0.63 s), so part 11's
  "3.4 s, of which the disk read is 1.86 s" and its "96% of the host's
  bandwidth" are the only record of it, and nothing on this host can
  re-derive them. That row needs its own activation run before it can be
  compared with its floor.
  18 progress (2026-11-23, host): that run now has a scene.
  `eval/bench/experiments/activation/activation-modelos-8b.json` (registered
  in `eval/bench/manifest.toml`) freezes and dry-runs ok, and
  `kernels/capture/image/inputs-qwen3-8b.json` names the existing
  qwen3-8b-native-image-runtime-v3-r1 (16.57 GB, catalog key 3, 36 layers,
  hidden 4096) and `models/catalog/qwen3-8b.toml`, so no new Image is
  produced, only the carrier's disk replaced. Its corpus is the 0.6B's
  park-wake 128/1 because the two checkpoints share one tokenizer (151,643
  entries, same order, verified), and an activation scene returns early from
  closed-reference validation, so the 0.6B `references` are not consumed.
  `expected_model` names catalog key 3 and hidden 4096, so a run against the
  0.6B carrier fails loudly rather than measuring the wrong model, which is
  what it does today: `/workspaces/core/mtp-build/build-done.json` is
  `mode=source-capture-linux`, `pass_=true`, no `model_disks`, so
  `validate_expected_model` raises "carrier has None; rebuild the canonical
  Image". The one command that closes that is
  `./modelos build --inputs kernels/capture/image/inputs-qwen3-8b.json`,
  whose dry-run resolves exactly the 16.57 GB disk above; then
  `./modelos bench run activation-modelos-8b`. Both are dev's, since the
  carrier is one build and one Image at a time and swapping it changes what
  every other scene measures.
  18 progress (2026-11-23, host, correction): part 11's 0.6B activation row
  reads "about 19 ms of PCIe" beside "0.593 s", but those are two different
  mechanisms and no single receipt holds both. The ROM/RAM row's own receipt
  is `bench-headline-qwen4-parkwake-1794615686394645174`, whose
  instance profiles carry `accounted_host_bytes` 1,214,251,008, the 0.6B's
  1.213 GB, so it is the 0.6B parked to RAM: wake to ready 45.62 and 45.54
  ms, which is 2.37x the 19.3 ms the same 1.213 GB takes at PCIe's 63 GB/s,
  and that is the row's real ceiling gap. The 0.593 s is a disk run
  (`bench-activation-modelos-qwen-1795089229817740298`, `storage: disk`,
  five samples, ready median 0.593 s), and against the disk's floor it is
  4.55x (1.213 GB at the measured 9.3 GB/s is 130.4 ms); the PCIe floor
  above is a different storage path. Every `activation-cost.json` in the tree is
  `storage: disk` (19 of 19), so the RAM figure is only in the parkwake
  receipt's `parking` block, not in an activation cost file. The 0.6B row
  should therefore read as two: a RAM park-and-wake at 2.37x PCIe and a
  disk activation at 4.55x its own bandwidth. The identity of the parkwake
  job as the 0.6B is now proved rather than assumed: its
  `measurements.instance_profiles` carry `accounted_host_bytes`
  1,214,251,008, which is exactly the 0.6B's weight bytes, so 45.62 ms is
  the 0.6B's wake. The disk ratio 4.55x (1.213 GB at the measured 9.3 GB/s
  is 130.4 ms) is the number the row has never been compared with. That is
  the coordinator's file to change; the facts are here.

  18 progress (2026-11-23, host, numbers 4, 5 and 8 re-derived from the raw
  job directories rather than from `results/index.jsonl`): every cell in
  `docs/numbers.md`'s rows 4, 5 and 8 for the three agent receipts matches its
  receipt. Number 4's 27B cell: 6,710 output tokens over a 631 s arrival
  window in `bench-agent-swesmith-27b-modelos-1795335304935766882`, 61 of 61
  turns complete, 10.63 tok/s. Number 5: Flash `1795333657552395065` ttft
  p50 9.00 s / p99 107.6 s, 25.4 ms a token p50 / 31.0 p99; Strata
  `1795332917434832902` 585 ms / 9.77 s, 4.64 ms; 27B `1795335304935766882`
  399 ms / 1.19 s, 21.3 ms p50 / 36.3 p99. Number 8: Strata reused 234,279
  of 286,738 prompt tokens = 81.7%; the 27B's per-request log sums 291,027
  input tokens, and its guest log shows exactly 57
  `ROLE_PREFIX_PLAN skipped reason=no_prefix_layout` against 78 plans, which
  is what its 29.6% cell says. So the three rows' divergence is the design's,
  not a transcription's. Number 10's Flash cell likewise: that receipt's
  `ROLE_MEMORY before_models` reads `vram_total=7dc000000 vram_free=7dc000000
  ram_total=7fe158000 ram_free=74bcaaf28`, which is 31.44 GiB of 31.44 free
  and 29.18 of 31.97 GiB of RAM, the numbers `docs/numbers.md` prints, and
  the same line the 27B's boot prints. Number 2's QEMU cold start likewise:
  `bench-cold-start-modelos-1794492219203349097`'s five samples read 6.97,
  6.98, 7.00, 7.02 and 7.06 s from QEMU start to first exact token (median
  7.00), which is the cell's "6.97-7.06 s (median 7.00, n=5)". With these,
  every host-readable cell of `docs/numbers.md` has now been read against
  the receipt it names, and none diverged; what remains unverified is what
  no receipt exists for (numbers 1, 3, 7 and 9's scenes, which are the GPU
  runs).

- 19. Number 1 (models a GPU holds at the SLO) and number 9 (the gain only an
  OS policy gives). Progress (2026-11-22): numbers 1, 7 and 9 name one scene
  ("Flash and the 27B on one GPU"), which existed in no manifest entry. It
  exists now: `agent-27b-flash-modelos`
  (`eval/bench/experiments/result1-two-models/agent-27b-flash-modelos.json`),
  with build inputs `kernels/capture/image/inputs-27b-and-flash.json` (the 27B
  NVFP4 as the default native source on vda, Flash's Image on vdb/vdc), and a
  corpus of the same 61 recorded SWE-smith turns sent to both Images
  (`eval/bench/corpora/agent-swesmith-27b-flash.jsonl`, 122 rows). The graph
  Instance is activated from Flash's device by `source_copies`, the mechanism
  `headline-azure6-modelos` already uses. `./modelos bench run
  agent-27b-flash-modelos --dry-run` passes; the build dry run plans both
  Images from one carrier. The run itself is a GPU job and the build that
  carries both Images replaces the canonical one, so both are dev's to take:
  its rebuild was mid-flight when this was written.

- 16 progress (2026-11-23, host prep, no new setting): number 3's Flash cell
  had no scene at all — the only park/wake receipt is the 0.6B's, whose
  weights are two orders smaller, and the Flash figures on disk are cold
  activation (26.86 s), not a wake. `flash-parkwake` now exists
  (`eval/bench/experiments/headline/flash-parkwake.json`): one Flash
  Instance, two park/wake cycles, each wake proved by completing one recorded
  SWE-smith turn (`bench/corpora/agent-swesmith-flash-wake.jsonl`), rendered
  as the second row of `many-model-parkwake` once the run exists. It unloads
  the carrier's 0.6B first, as `activation-modelos-flash` does, so Flash is
  alone for the cycle and the two scenes' numbers are the same host state.
  Dry run passes. The run is a GPU job, so it goes with 15/18/19 to dev.

- 16 progress (2026-11-23, host prep): number 2's 27B cell had no scene
  either — the 0.6B's 7 s cold start is 1.2 GB of weights, and the 27B is
  21 GB, so it cannot stand for the column. `cold-start-27b-modelos`
  (`eval/bench/experiments/cold-start/cold-start-27b-modelos.json`) is the
  same five-fresh-guest boundary on the 27B: the canonical 27B carrier
  (`models/qwen3_5/boot.json`, vda), `cold.py`'s existing 128/1 first
  request, and `bench/corpora/qwen35-nvfp4/short.jsonl` (17 rows of exactly
  128 tokens, the same corpus the 27B floor scene uses). Rendering is the
  second row of `bench report cold-start`. Dry run passes. The run needs the
  27B carrier built first (`models/qwen3_5/boot.json`), so it goes with the
  two-model scene to dev's rebuild.

## Coordinator

- Every hour: read both lanes' commits and notes, check each claim against
  the code and tests, correct a lane through its `resume-msg.md`, report the
  design's gaps, and add a line to `C:\Users\10678\modelos-control\supervise.md`.
- Every 8 hours: a review of the direction.
