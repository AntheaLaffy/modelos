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

## Who works on what (quote 404)

Two lanes in this Workspace carry the list, so work goes on while the
coordinator's computer is off. The cluster keeper `modelos-lane-keeper`
restarts a lane whose loop is gone (every 10 minutes); a STOP file in the lane
directory keeps it off.

| Lane | Agent | Items | Files it owns |
|---|---|---|---|
| `codex` | Codex, gpt-6.1-sol | 9, 10, 11 and F11 of 14 (Flash) | `models/src/flash/`, `os/model/graph*`, `os/memory/tier*`, `os/image/activation/`, `kernels/capture/`, `tests/flash_program.rs` |
| `flash` | omp, fleet/local-large | 12, 13, and Q3 and Q4 of 14 (the 27B) | `models/src/qwen3*`, `os/engine/policy*`, `os/policy-*`, `os/server/`, `os/gpu/cubin.rs`, crate manifests |

A lane that needs a change in the other lane's files writes it into the other
lane's `resume-msg.md` and goes on with its own work. The GPU takes one guest
at a time: before starting one, a lane checks that no other guest runs, and
the two lanes settle the order through each other's `resume-msg.md`.

How a lane works:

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

## Step 2: the algorithms match (`docs/algorithms.md`)

### 9. F7/F8: Flash's prefill round. Lane `codex`.

- Was: the G2 prefill template never fenced, so prompts read 8 rows a round.
- Progress: the composed 127-row GPU prefix and MTP publish and emit 64
  readable tokens, differing from Strata's. The coherent source capture is
  34,291/64; all 15 families, banks, checkpoints and cold inputs now build.
  Auto width is 32,768, with charged token/PLE metadata; host checks pass.
- Next: publish the sole parts, rebuild the carrier and run that same prompt.
- Done when: a Flash prompt runs as prefill Steps at Strata's chunk with
  coherent text, and its tokens are compared with Strata's on the same prompt.

### 10. F9: conversation checkpoints. Lane `codex`.

- Change: Strata's prompt cache (six checkpoints and a root of at least 2048
  tokens, one every 16K tokens and one at each turn's start) in place of the
  one `CHECKPOINT_BANK`.
- Done when: the F9 row reads "same".

### 11. F3: the profile's residency rank. Lane `codex`.

- Change: the profile's rank goes into the catalogue's `Initial.preferred`, and
  the parts disk is rebuilt.
- Done when: the F3 row reads "same".

### 12. Q1: the 27B's MTP verify round. Lane `flash`.

- Now: MTP weights and programs are bound and the draft recipe is in, but no
  round drafts, verifies and commits.
- Change, as vLLM does it: draft 2 tokens, verify 1 + 2 rows, keep the matching
  prefix with `Commit(n_keep)`, then answer it.
- Done when: the Q1 row reads "same", and a GPU check shows accepted drafts
  with correct text.

### 13. Q2: the 27B's prefix granularity. Lane `flash`.

- Now: a save keeps only the exact current GDN state, and gives up when the
  save point is the prompt's last token but one: 57 `no_prefix_layout` skips,
  29.6% of the prompt tokens reused against Flash's 80.6%
  (`bench-agent-swesmith-27b-modelos-1795335304935766882`).
- Change: SGLang's rule for hybrid models.
- Done when: the Q2 row reads "same".

### 14. Q3, Q4 and F11. Lanes `flash` (Q3, Q4) and `codex` (F11).

- Q3 is the 27B's prompt chunk, Q4 the scheduling of several Requests, F11
  Flash's row of the same name.
- Done when: each is compared with its source and its row is filled in.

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

- Host suites, `flash` lane, 11-23: `./modelos test unit` is green (98
  Python tests, 116 s) once `os/build.rs` links the `cpu-expert-check`
  example against `offload/cpu-production/production.o` (`-no-pie`,
  `-lstdc++`); before that the example's undefined `strata::kernels::cpu::*`
  and `mos_cpu_*` symbols failed the whole run. `tests/gpu_rendezvous.rs`
  follows `7b857101`'s `finish` guard (`kernels == 0`): a kernel run that
  `publish`, `wait_external` or a final `copy_publish` terminated does
  finish, so cases 0, 1 and 3 now assert `Ok` and 2 and 4 still error.
  Still red, all data rather than code: `os --features kernel` 1
  (`the_shipped_modules_are_elf_bodies_one_constant_past_their_offsets`
  pins 636,209,824 while `/local-nvme/model-disks/flash-parts.raw` was
  rebuilt on 11-23 04:54 to 941,002,752 B) and `models --lib` 4
  (`several_requests_share_one_slot_round` and three others read that same
  shipped Image). Codex's to re-pin, since the image is codex's.

## Coordinator

- Every hour: read both lanes' commits and notes, check each claim against
  the code and tests, correct a lane through its `resume-msg.md`, report the
  design's gaps, and add a line to `C:\Users\10678\modelos-control\supervise.md`.
- Every 8 hours: a review of the direction.
