# ModelOS todo

One ordered list. A step starts only when the step before it is done.

- **Step 1:** the design's gaps.
- **Step 2:** the algorithms match the best frameworks'.
- **Step 3:** one verification run, then the ten numbers with receipts.
- **Step 4:** optimization.

Nothing is measured before steps 1 and 2 are done. Step 2's GPU work (items 9 and 12)
checks function only: does the round fence, is the text right. No performance number
is taken before step 3.

Where things are:

- The operator's words: `docs/user-instruction.md`, the raw record.
- The design: `docs/design.md`.
- Where the code stands against the design: `docs/design-status.md`.
- The algorithm comparison: `docs/algorithms.md`.
- Numbers and their receipts: `docs/numbers.md`.
- The dispatch notes this file held until 11-22: `docs/history/todo-to-2026-11-22.md`, unchanged.

Each item says what is there now, what changes, and when it is done.

## Step 1: the design's gaps (`docs/design-status.md` parts 1 to 8)

### 1. PcieAuto and the adaptive tier into the `observe` hook (part 7). Done in `75ab6430`.

- Now: both are policy decisions made in Flash's code.
  - Strata's `PcieAuto` runs in `models/src/flash/runtime.rs` `retire`.
  - The adaptive tier chooses its swaps in `models/src/flash/walk.rs`
    `Filler::adapt_window`.
- Change:
  - `pcie.rs` and `adapt.rs` move to `os/engine/policy/`.
  - `PlacementState::observe` runs after every Step from `Instance::observe`
    (`os/engine/objects.rs`). It reads what the model counted (`Counters`) and writes
    `Placement::pcie_auto` and the swap table (`SwapTable`).
  - The walk keeps only the mechanism: it fetches a swap's Expert into its slot
    (`dst2`) and lands it after the round (`land_swaps`).
- Done when:
  - Neither decision is left in `models/src/flash/`.
  - The host tests and the freestanding build pass.
  - The F2 and F4 rows of `docs/algorithms.md` name the new place.

### 2. The draft policy into the `observe` hook (part 7). Done in `af442f77`.

- Now: `models/src/flash/spec.rs` `DraftPolicy` chooses each round's draft in
  `prepare` and learns from it in `retire`.
- Change: its state lives in the OS. After a Step it reads the round's lookup and
  accepted counts, and it writes the next round's draft choice as a table the model
  reads.
- Done when: Flash reads its draft choice from the table, and Strata's tests move with
  the policy.

### 3. Step shape into the `batch` hook; cancel on disconnect (part 2). Done in `609aea1a` and `c83d8ce0`.

- Now:
  - Flash narrows a Step by its own rules (`models/src/flash/runtime.rs`):
    `prompt_rows`, `normalize`, the lone-Request rule, the slot window.
  - A client that disconnects leaves its Request running.
- Change:
  - The `batch` hook writes the row and chunk plan from the model's declared bounds
    (window rows, prefill rows, slots). Flash runs that plan.
  - The server cancels the Request of a client that disconnects (done in `c83d8ce0`).
- Done when: Flash has no rule that changes a Step's rows, and a disconnect frees its
  Request.

### 4. An architecture graph and one generic composer (part 3; design.md §5 "Per-model code"). In progress.

- Now:
  - Each model is hand-written code: `models/src/flash` and `models/src/qwen3*`
    build their own rounds. There is no architecture graph, so a new model is a
    new crate and a new OS image. A Flash-only composer would add one more
    (171, 399), so it is not written.
  - Flash's composition pieces are the prompt pass's stage builders (`*_calls`
    in `models/src/flash`: hyper-connections, GDN, QSA, route, the expert
    stages, MMQ, embedding, PLE), compiled stage by stage in host tests.
  - `kernels/capture/offload/window_map.py` names the captured 1-row window's
    1,933 launches as 52 decode kernels (mmvq products, Strata's verify
    kernels, decode attention, the greedy sampler): the decode window is
    another graph over other kernels.
- Change, in order:
  1. The architecture graph as Image data: layers, each stage's kernel role and
     buffers, Join points, state groups and commit rules, over a kernel
     vocabulary.
  2. The kernel vocabulary as a registry: each stage builder registered by name
     with its operand contract (Flash's `*_calls`, Qwen's native launches).
  3. One composer in `os/` that walks a graph and records one Program for a
     Step's rows, with one arena of intermediate buffers sized from the graph.
  4. Flash's prompt pass as the first graph; it also serves the first half of
     item 9, since prompts read 8 rows a window round today. Then the 27B's
     round.
  5. Host tests: each composed pass compiles against its Image.
  6. The GPU check in step 3's verification run.
- Done when: a Step runs a Program the composer built from a graph, and a model
  whose kernels are registered needs only a catalogue entry and a graph.
- Progress on 11-22:
  - The graph format and the composer, `os/model/graph.rs` (`a1b4439a`).
  - Every layer's attention half from Flash's graph: hyper-connection read,
    GDN or QSA, fused write (`0fced235`, `a05e9af1`). Host checks show the
    same launches as the stage builders compiled one by one, for 1 to 512 rows.
    QSA had no host check before this.
  - Next, the feed-forward half, which is item 5's Join. Strata's prompt pass
    reads the routing back to the host after every layer ("Only the router
    needs to finish before readback", `src/prefill/prefill.cpp`). The host then
    plans the Expert groups (resident, streamed through the ring, or on the
    CPU) and launches each group's MMQ. The expert stage builders take frozen
    group membership for the same reason.
  - So a composed prompt pass runs each layer as two segments:
    - the first segment (attention half, feed-forward read, route) is composed
      ahead;
    - after the routing lands, the CPU walk decides the groups (the `probe`
      Join), and the owner composes the second segment: shared Expert,
      resident and streamed groups, the CPU Experts' exchange, and the combine
      with the next layer's norm.
    `compose` over a range of layers and a set of segments is how each segment
    is composed.
  - The feed-forward read and the router (gate projection over the mixed rows,
    then the 512-Expert top-k) as the graph's ROUTE segment: the composed
    launches equal the hyper-connection read, the projection and the top-k
    compiled one by one, for 1 to 512 rows.
  - Next, the Experts' segment (item 5's Join), then the embedding, PLE and
    the output hyper-connection, then the MTP draft prompt. The prompt pass
    has no LM head or sampler: the Image's globals hold no `output.weight`,
    and the decode window produces the first token.

### 4a. Policies and kernels added at run time (quote 399)

- Now: the three policies (`round-robin`, `deadline`, `lru`) and every kernel
  are compiled into the OS image; the control port only switches among the
  policies.
- Change: a policy is loaded through the control port into a running Instance
  and attached to its hooks. It runs between Steps and only writes tables, so
  it never sits on a token path. Kernels arrive with an Image and its graph.
  The loaded form is chosen against the design's limits: ring 0, no
  processes, no token path.
- Done when: a policy loaded into a running Instance changes its tables, with
  no rebuild.

### 4b. Existing Rust code for what is not ours (quote 400)

- Already upstream, kept: Hugging Face `tokenizers` and `serde_json` in the
  text crate (`os/server/text`), `smoltcp` for TCP, ggml's and Strata's own CPU
  Expert functions (`os/engine/cpu`), and every GPU kernel from Strata, vLLM and
  SGLang.
- Adopted:
  - Item 4a's loaded policies run in `wasmi`, a WebAssembly interpreter that
    builds without `std` and meters each call with fuel, so a policy is a
    module loaded at run time and bounded between Steps. No loader format of
    our own.
  - HTTP request heads are parsed by `httparse` (no `std`, no allocation) in
    place of `os/server/http.rs`'s own head parser.
- Read, not imported: the Rust engines mistral.rs, vLLM-lite, ferrum, kyro
  and spec-stream build on `std`, async runtimes and Candle, and their
  schedulers, prefix caches and drafters are their own algorithms. The
  algorithms here must be Strata's, vLLM's and SGLang's (quote 387), so their
  code is read where a piece is the same algorithm.
- Not adopted: Rust quantization crates (oxillama-quant has IQ3_S). The CPU
  Experts already call ggml's own functions, and a second implementation would
  differ from Strata's.
- Done when: `wasmi` runs item 4a's policies, `httparse` parses every head,
  and an audit of `os/` and `models/` lists no other hand-written piece a
  `no_std` crate does the same way (bf16 conversion, hashing, JSON).

### 5. The Image declares its Join (part 4)

- Now: the strategy for each group is the walk's own code.
- Change: the Image declares `Join(group, keys, strategy, table)`. The policy picks
  `resident`, `probe` or `scan` and writes the split table.
- Done when: the walk reads the strategy and the split from the table.

### 6. One tier (part 6)

- Now: the activation's expert cache has its own chunk layout and fill
  (`os/image/activation/body.rs`) and its own upload (`upload.rs`), beside the tiers
  in `os/memory/tier.rs`.
- Change: the cache becomes a tier group. Its layout, fill and upload go through the
  tier and `Move`.
- Done when: tier logic lives only under `os/memory/tier*`.

### 7. The remaining hardware mechanisms (part 8)

- Access counter counts (`os/memory/access.rs`, `KvUsage`) reach a policy table.
- The owner uses compute preemption (`os/gpu/runlist.rs`).
- Large mappings use 2 MiB GPU pages.
- Done when: each has a caller in the runtime and a host test.

### 8. The documents agree. Done (quotes 395, 396).

- `docs/design-status.md`: part 0 and parts 1 to 8 say the same thing. Today part 0 (e)
  says "done" while part 7 names a gap.
- `docs/README.md` names one current document for each question (the list at the top
  of this file). Superseded documents move unchanged under `docs/history/`.
- Done when: no two current documents disagree.

## Step 2: the algorithms match (`docs/algorithms.md`)

### 9. F7/F8: Flash's prefill round

- Now: the G2 prefill template never fences, so prompts read 8 rows a round. This is
  most of Flash's first-token gap to Strata, which reads thousands of tokens a round.
- Change: find why it does not fence, then capture it at Strata's automatic chunk
  (up to 8192).
- Done when: a Flash prompt runs as prefill Steps, with coherent text.

### 10. F9: conversation checkpoints

- Now: one checkpoint bank (`CHECKPOINT_BANK`), saved on the first decode round of a
  lone Request.
- Change: Strata's prompt cache. It keeps six checkpoints and a root (at least 2048
  tokens), and saves one every 16K tokens and one at each turn's start.
- Done when: the F9 row reads "same".

### 11. F3: the profile's residency rank

- Change: the profile's rank goes into the catalogue's `Initial.preferred`, and the
  parts disk is rebuilt.
- Done when: the F3 row reads "same".

### 12. Q1: the 27B's MTP verify round (`docs/design-status.md` part 13)

- Now: MTP weights and programs are bound and the draft recipe is in, but no round
  drafts, verifies and commits.
- Change, as vLLM does it:
  - draft 2 tokens;
  - verify 1 + 2 rows;
  - keep the matching prefix with `Commit(n_keep)`, then answer it.
- Done when: the Q1 row reads "same", and a GPU check shows accepted drafts with
  correct text.

### 13. Q2: the 27B's prefix granularity

- Now: a save keeps only the exact current GDN state. When the save point is the
  prompt's last token but one, the save gives up:
  - 57 `no_prefix_layout` skips in
    `bench-agent-swesmith-27b-modelos-1795335304935766882`;
  - so 29.6% of the 27B's prompt tokens were reused, against Flash's 80.6%.
- Change: follow SGLang's rule for hybrid models.
- Done when: the Q2 row reads "same".

### 14. Q3, Q4 and F11

- Q3 is the 27B's prompt chunk. Q4 is the scheduling of several Requests.
- Done when: each is compared with its source and its row is filled in.

## Step 3: one verification run, then the ten numbers

### 15. The verification run (`docs/design-status.md` part 12)

- It includes F2's GPU check: `swapped` rises and the answers stay coherent.

### 16. Numbers 1 to 10, each with its receipt in `docs/numbers.md`

- Models: Flash and the 27B only, one configuration and shape each.
- Traffic: recorded SWE-smith agent sessions (`eval/traces/agent_swesmith.py`).
- Baselines:
  - Strata for Flash;
  - vLLM with MTP and SGLang with MTP for the 27B. SGLang's 27B MTP scene starts at
    0.92 static and 8 running requests (`2647de49`); at 0.85 it does not start.

| # | Number |
|---|---|
| 1 | Models a GPU holds at the SLO |
| 2 | Cold start to first token |
| 3 | Wake to ready |
| 4 | Throughput under many clients |
| 5 | First token and time a token |
| 6 | Flash's first token |
| 7 | Two models on one GPU |
| 8 | Prefix reuse across turns |
| 9 | The gain only an OS policy gives |
| 10 | Free VRAM before a model loads |

### 17. The table from the receipts

- Add `eval/bench/tables/numbers.toml`, so that `./modelos bench report numbers`
  builds the table from the receipts.

## Step 4: optimization

### 18. Each key scene to its hardware ceiling (`docs/design-status.md` part 11)

- The scenes: Flash's first token, the 27B at B1 and B16, activation.

### 19. Number 1 and number 9

- Models a GPU holds at the SLO, the paper's title result.
- The gain only an OS policy gives.

## Always

- Every hour: a report of the current design and its gaps, and a line in
  `C:\Users\10678\modelos-control\supervise.md`.
- Every 8 hours: a review of the direction.
- No lanes: omp and Codex stay stopped, and their STOP files stay.
