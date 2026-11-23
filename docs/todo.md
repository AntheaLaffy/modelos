# ModelOS todo

One ordered list. A step starts only when the step before it is done.

- **Step 1:** the design's gaps. Done on host evidence (11-22).
- **Step 2:** the algorithms match the best frameworks'. Now.
- **Step 3:** one verification run, then the ten numbers with receipts.
- **Step 4:** optimization.

Nothing is measured before steps 1 and 2 are done. Step 2's GPU work (items 9
and 12) checks function only: does the round fence, is the text right. No lane
works on an item of a later step while an earlier step is open (quote 394).

Where things are: the operator's words in `docs/user-instruction.md` (the raw
record), the design in `docs/design.md`, the code against the design in
`docs/design-status.md`, the algorithm comparison in `docs/algorithms.md`,
numbers and receipts in `docs/numbers.md`. Older notes, unchanged:
`docs/history/todo-to-2026-11-22.md`, and the lanes' full progress text of
11-22 and 11-23 in `docs/history/todo-lane-log-2026-11-23.md`.

## Who works (quotes 406, 408)

The coordinator develops in the one tree (quote 406); two Codex lanes take parts
(quote 408); the omp lane stays off. The GPU takes one guest at a time,
settled through this file.

| Who | Items | Files |
|---|---|---|
| coordinator | 13, F11 of 14, direction and review | `os/memory/tier/prefix.rs`, `docs/algorithms.md`, this file's structure |
| `codex` | 4c, 9, 9b, then 10 and 11 (Flash end to end) | `models/src/flash/`, `os/model/graph*`, `kernels/capture/`, `tests/flash_program.rs`, parts and Role builds |
| `q27` | 12, Q3 and Q4 of 14 | `models/src/qwen3*` |

How work is done:

- One tree, `/workspaces/repository` on `main`: no branch, worktree, clone or
  stash; no revert or history rewrite (restoring old code from Git as a new
  commit is allowed).
- One increment a commit, with `git commit --only <paths>`, then
  `bash /workspaces/.agent-state/lanes/push.sh`. No `Co-Authored-By` or other
  agent line.
- This file stays about 200 lines (quotes 395 to 397): an item's progress here
  is at most five lines, what is done (commits) and what is next. Everything
  else goes into the lane's `cont.md`.
- When a lane's items are done, it takes the next open item of this file in
  order, never one of a later step while an earlier step is open.
- Host checks before each commit, from the tree's root:
  `(cd os && cargo fmt) && (cd models && cargo fmt)`;
  `cd os && cargo test -q --lib --features kernel && cargo test -q --lib`;
  `cd os && cargo test -q --test gpu_access --test gpu_demand`;
  `cd models && cargo test -q --lib --test flash_binding`;
  `cd models && cargo test -q --test flash_program -- --nocapture`; and
  `bash /workspaces/.agent-state/lanes/freestanding.sh`, with no warning.
- Use a library for computation and parsing; write none of our own
  (quote 403). No WebAssembly (quotes 401, 402).
- Never delete raw data or results. Kill only the exact pids you started.
- A choice is made by `docs/design.md` and the operator's words, written as one
  line in the lane's `cont.md`, and the work goes on.

## Quotes 349 and 350: where the effort goes (review 2026-11-23 11:40 UTC)

- Effort: correctness first. Flash's composed prompt round runs Strata's whole
  chunk but 63 of 64 tokens differ (item 9); the 27B's MTP verification
  diverges at output 7 (item 12). Then 9b, 4c's decode rounds, 13's second
  half, then step 3, whose first result is number 1 (quote 308).
- Stop: captures (the 8K one is the last); step 3 and 4 preparation; the 0.6B;
  multi-GB writes while g485's root is above 90% (it evicted us at 10:38 UTC).
- Quotes 410 to 412 (11:48 UTC): no token-by-token comparison with Strata, ordinary decode or any reference; a GPU check reads only whether the text is coherent, once an item's function is complete, on a recorded agent session. No more tests on the 125-token MTP case. Items 9 and 12 are done on coherent text.

## Step 1: the design's gaps (`docs/design-status.md` parts 1 to 8). Done.

Closed on host evidence on 11-22; the GPU checks of each piece are part of
step 3's verification run.

| # | Item | Commits |
|---|---|---|
| 1 | PcieAuto and the adaptive tier in the `observe` hook | `75ab6430` |
| 2 | The draft policy in the `observe` hook | `af442f77` |
| 3 | Step shape in the `batch` hook; cancel on disconnect | `609aea1a`, `c83d8ce0` |
| 4 | One architecture graph and composer for Flash, hybrid and dense models | `a1b4439a` to `a4b0284e`, `2be23c36`, `7083ea8a`, `4d18624b` |
| 4a | Policies as Rust shared objects loaded by `elf_loader` into a running Instance | `a05cf8f9`, `0f656257`, `5d4653df`, `8a495659`, `a5414108` |
| 4b | `httparse`, `object` for cubin ELF, crates for decimal, hex, f16 and calendar text | `2cf1dc50`, `d30d37c8`, `3fbaa674`, `7d37986e` |
| 5 | The Image declares its Join; a policy writes the split | `684eeefc` to `5d2f76f9` |
| 6 | One tier: the expert cache's layout, fill and upload under `os/memory/tier*` | `41ad6f17`, `7da8af5e`, `49ef131b` |
| 7 | Access counters to a policy table, compute preemption, 2 MiB pages | `fcadfed4` to `6c2e9a43` |
| 8 | The documents agree | quotes 395, 396 |

Coordinator: `docs/design-status.md` parts 3 to 8 are updated from these
commits.

### 4c. Flash deploys without a capture (quote 408). Lane `codex`.

- Inventory: decode/MTP templates, chunk, context, slots and Live/initializer configuration dependencies: `cont.md`.
- `65eb62d6` E-9, `85b58985` solo checkpoint, `521dd8f4` PLE boundary; r7 prompt function checked; no further token-identity pursuit (410,411).
- `49e00dfa` fused-HC ABI, `3ca50f14` initial native decode HC graph; widths1..8 use original ordinary-v4 calls.
- Source checks:13 GDN +55 QSA +6 FFN shared launches; injection stride4/8 is declared scratch geometry.
- `a79dc8f4` GDN ABI/12 entries; retained-bank GDN graph suffix now lowers original AB/conv/step at widths1..8. Next native projections, full decode/9b; serving still captured.

## Step 2: the algorithms match (`docs/algorithms.md`)

### 9. F7/F8: Flash's prefill round. Lane `codex`. Function checked.

- Canonical baseline:8K context/one slot,2,957 input tokens; existing `item9-flash-agent-8k-20261123` capture.
- `65eb62d6` composes2,949+7 prompt chunks/E-9; `85b58985` fixes solo checkpoint; `521dd8f4` restores PLE before layer1.
- GPU r7 fences both chunks and64 outputs with coherent prose; empty tool command is retained in the receipt, with no claim of reference identity.
- Shared launch ABI checks:13 GDN +55 QSA +6 FFN; scalar-gate/dense/Expert variants remain documented differences.
- Quotes410/411 forbid further token-identity pursuit; continue4c/9b. No benchmark, new capture or multi-GB file.
- Done (quotes 410, 411): r7 answers coherent prose through prompt Steps at Strata's chunk; the token comparison with Strata is dropped.

### 9b. Flash's decode round overlaps fill and compute. Lane `codex`.

- Now: 29.8 ms a token on 11-22 against 8.05 on 11-14 and Strata's 4.64. The
  round serializes: `walk_round` raises a step's flag before starting the
  next step's fill, so the GPU idles 70% of an 80.9 ms round (`71ecd030`,
  `89f639a2`). On 11-14 the stages overlapped, as Strata's streamed walk does.
- Done when: step k+1's fill overlaps step k's device work, as in Strata, and
  a GPU check shows the overlap with coherent text (no timing before step 3).

### 10. F9: conversation checkpoints.

- Change: Strata's prompt cache (six checkpoints and a root of at least 2048
  tokens, one every 16K tokens and one at each turn's start) in place of the
  one `CHECKPOINT_BANK`.
- Done when: the F9 row reads "same".

### 11. F3: the profile's residency rank.

- Change: the profile's rank goes into the catalogue's `Initial.preferred`, and
  the parts disk is rebuilt.
- Done when: the F3 row reads "same".

### 12. Q1: the 27B's MTP verify round. Lane `q27`.

- Live draft2/verify1+2/Commit and cached Steps: `da62b967`, `47832910`; Image/capacity `e110286c`, `f84f885c`; causal split `e2f42a80`, gate precision `7ea1d2aa`.
- Correct125-input ordinary baseline matches128/128; MTP completes and accepts Commit1/2/3, but text still differs at7 (120 mismatches after gate correction).
- First verifier at125: convolution history30720/30720 and normalized GDN output6144/6144 match torch; FP32 state rms2.43e-8, proving its original recurrence convention.
- Ordinary SG rounds beta to BF16; original vLLM MTP keeps FP32. Attention matches its own operands; numeric differences are retained, exact text equality remains unresolved.
- Done: Q1 same (`afeaf889`); quotes410–412 end reference-token pursuit and the125/128 case. Functional GPU checks use recorded agent traffic and coherent text.

### 13. Q2: the 27B's prefix granularity. Lane `q27`.

- `9f0f1c7c` saves recurrent state at its consumed position; finished-request saving now includes consumed generated inputs, as SGLang's finished-request checkpoint.
- Qwen exposes its retained token bank through `Runtime::consumed`; save validates committed history against that sequence, restore against the next prompt.
- The final decode publishes with the original Flight/ticket/fence before its terminal answer can release state; fixed-prefix/other-model defaults retained.
- MTP windows stop before the final unconsumed sample; host tests cover a three-output budget, checkpoint history, and final-answer release ordering.
- `061b6707` required/focused host checks pass, freestanding0 warnings0. First agent build hit a Flash lifetime error (owner corrected); recorded-agent retry runs, no reuse figure before step3.

### 14. Q3, Q4 and F11

- Q3 is the 27B's prompt chunk, Q4 the scheduling of several Requests, F11
  Flash's row of the same name.
- Done when: each is compared with its source and its row is filled in.
- Q3 compared: Image:2048 rows/Step, B16; prompt quantum=min(requested, per-request bound, floor((rows-decodes)/prompts)), remaining-tail cap and64-token recurrent checkpoint boundaries; vLLM schedule() and SGLang chunked_prefill_size likewise budget tokens per Step. Coordinator: Q3 same (budgeted chunking).
- Q4 compared: admission/retirement is continuous, but hybrid mixed()=false and MTP requires one phase; engine alternates prefill/decode batches. vLLM runs existing Requests first then admits prefills into the remaining token budget; SGLang mixed-chunk is configurable. Coordinator: Q4 different on decode/prefill mixing; backend mixed MTP/extend support remains.
- Next (`q27`, after Q4's mixing): the 27B's prompt budget at 8192 rows a Step, as both baselines ran; the metadata layout accepts 128 and 2048 rows today.
- Next (`q27`, after the 8192 budget): the 0.6B's garbled text when it shares the GPU with another model (number 7, since 11-20); a function bug, checked by coherent text only.

## Step 3: one verification run, then the ten numbers

Waits for step 2. What the `flash` lane prepared ahead of order on 11-22 and
11-23 (receipts checked against raw job directories, scenes for numbers 1, 2,
3, 7 and 9, the table built from receipts, `eval/bench/tables/numbers.toml`)
stays in the tree; its notes are in the lane log. None of it is a
measurement.

- 15. The verification run (`docs/design-status.md` part 12): every step 1
  piece on the GPU, and F2's check (`swapped` rises and the answers stay
  coherent).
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

- 17. `./modelos bench report numbers` builds this table from the receipts.

## Step 4: optimization

Waits for step 3. The `flash` lane's item 18 notes of 11-23 (Flash's decode
round is CPU-bound and serial; the fill is 3.4x its PCIe floor; the 27B rows
against their floors) are in the lane log as input for this step.

- 18. Each key scene to its hardware ceiling (`docs/design-status.md` part 11):
  Flash's first token, the 27B at B1 and B16, activation.
- 19. Number 1 (models a GPU holds at the SLO) and number 9 (the gain only an
  OS policy gives).

## Coordinator

- Every hour: read both lanes' commits and notes, check each claim against
  the code and tests, correct a lane through its `resume-msg.md`, report the
  design's gaps, and add a line to `C:\Users\10678\modelos-control\supervise.md`.
- Every 8 hours: a review of the direction.
