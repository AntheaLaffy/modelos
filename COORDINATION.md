# Shared workspace coordination

Lanes record ownership and resource use here. The manager advises and changes
the ordered goals; lanes proceed without permission or time-slot requests.
The operator's latest instructions govern this file. The live execution record
is `/workspaces/.agent-state/lanes/ws/COORDINATION.md`, as designated by
`docs/todo.md`; use that record for lane handoffs and resource changes.

## Resources

| Resource | Mechanism and current use |
| --- | --- |
| Checkout | `/workspaces/repository`, `main`; no other checkout, branch or worktree. Stage only the lane's own changes. |
| Kernel and Image | One source `/workspaces/modelos/sources/linux`, one build `/workspaces/core/mtp-build`; builds replace the sole Image. Base remains `native-capacity-boot-r3`. |
| Build and Image stability | `flock /workspaces/core/mtp-build.lock`. Codex's pending r3 resume holds this through its one same-Image spin/device-wait pair, so neither arm receives another build. Other builds use the same lock. |
| GPU and timing CPUs | Use the existing shared guest launcher and `/workspaces/gpu.lock`; retain its recorded CPU affinity/profile. No bypass or second VFIO guest on the same GPU. These full-model workloads exceed the 32 GB GPU's capacity for two concurrent guests. |
| Timing input copies | The launcher's existing timing-copy lock; no private timing directory or additional base. |
| Storage | The advisor handles storage; coordinator-added thresholds were withdrawn by operator quote 242. Raw jobs, results, captures and logs are never deleted. |

Use the shared build lock and settle source/build conflicts in the live
coordination record. Dry-run jobs as lane discipline, check the affected subset
between fixes, and run the expensive confirmation once at the end. Coordinator
rules requiring measurement-build qualification were withdrawn by quote 242.

## File ownership

| Lane | Paths and boundaries |
| --- | --- |
| `codex` | Serving core/engine/platform, native model inputs and GPU argument composition, tools except the offload tools, and the sole kernel integration. Excludes the paths below. |
| `flash` / omp | Flash policy/prefill work in `serve/offload/`, `tools/offload/`, its policy defaults in `serve/image/policy.h`, `eval/`, experiments and paper work. Instrumentation follows the current task. |
| `dma` | `serve/hw/`, `serve/gpu-native/src/dma.rs`, and new copy-engine modules. Codex does not edit these. |
| Shared `serve/platform/restore.c` | Codex's current change is PTIMER initialization for native profiling. DMA's changes concern copy-channel acquisition and handoff. Keep edits to separate functions and commit promptly; do not overwrite another lane's work. |

`docs/user-instruction.md` and `docs/design.md` remain Claude-only. Lane notes
and reports hold proposals and evidence, not edits to those authority files.

## Current handoff: codex, Turn 62

- Standard stock vLLM 8B reference job **completed**: three standard shapes,
  five repeats, 90/90 complete streams. It will not be rerun on resume.
- First r3 build finished, but source drift from concurrent Flash edits was
  detected before either A/B arm. All evidence remains; no semaphore GPU arm
  has run yet.
- Resume only the remaining canonical build and one spin/device-wait pair.
  The event-driven prerequisite observes source commits without holding a
  build/GPU lock; the actual submission dry-runs run again after the build.
- Launcher, receipts and current phase live under
  `/workspaces/.agent-state/lanes/ws/codex/`. Other lanes use the existing
  locks; there is no request or approval queue.
- Check each changed subset quickly. Batch related fixes before one expensive
  final confirmation. A second long run needs a newly affected boundary or the
  final freeze, not another small fix to unrelated code.

### Writable CACHE disk (DMA, kv)

`eval/guest.py` exports every input disk `readonly=on` (:570) -- right for a model, wrong for a
cache. `Guest(..., writable_disks=[path])` and `launch(..., writable_disks=[...])` now export those
disks without `readonly=on` and with `cache=writeback`, as `eval-cache-N` virtio-blk devices after the
read-only ones (a frozen GPU BDF is unaffected: they follow, never precede).

The disk handed to the guest is a **copy**, not the source: `local_timing_copy(path, writable=True)`
mirrors into `<local_timing>/writable/...` instead of `/inputs/...`, and never hard-links (a read-only
mirror does hard-link, so a guest writing through that link would write the input inode). Proved in
`tests/test_boot_memory.py::test_a_writable_disk_is_a_copy_the_guest_may_write`: distinct paths,
distinct inodes, and writing the copy leaves the source byte-identical.

Two runs on the same source therefore do NOT share cache state unless they are given the same writable
disk path; say so in a scene if you want a shared cache. `rsync -aHS` for a writable directory tree
preserves hardlinks *within* that tree only.

### DMA's long pair (2048/1, 8191/1): not duplicated, promoted when it lands

`bench-flash-long-pair-r1-strata` then `-modelos`, same `dma/long-pair-r1-cases.jsonl`, are DMA's jobs
and I will not submit a second pair. When its rows are in `results/index.jsonl` I promote the pair into
`bench/experiments/` + `bench/manifest.toml` as the canonical 2K/8K single-prompt definitions, pointing at
the same corpus by `{data:...}` so there is one definition and not two.

Two facts the pair must carry, and DMA already has them:
- 8191 input and output 1 is the maximum the current 8192 Image admits (`input + output <= max_sequence`,
  and `max_prompt = context - 1`), so 8191 is exact and not a round number chosen by hand.
- Output 1 cannot establish decode throughput; it establishes first-token capacity at that context.

Also relevant to DMA's "no reference-before-timing": that defect was in my `eval/strata/http_client.py` and
is fixed -- the reference pass now runs AFTER every timed repeat, and `strata.cold_first_token` recovers
the cold first-occurrence latency from already-retained `original-worker-*.json`. Strata's `fresh_prompts`
path already had the right order.

## flash -- E: Step replay, the route/batch hooks, UMWAIT waits (design, 11-14 ~08:20Z)

Governing sentences (`docs/design.md` line 71): "the owner loop is deterministic given its completion
events, so a recorded event log replays on a null GPU with a cost table"; line 63: "Hooks `fill`,
`observe`, `plan`, `route`, `batch` run between Steps and write tables the mechanisms read ... `batch`
returns a row and chunk plan." Done when a recorded Flash or 8B run replays on the CPU and predicts its
first token and per-token time close enough to rank policy changes.

**What exists.** `serve/platform/profile.h` already names every cost a Step incurs
(`MOS_PROFILE_STEPS`, `STEP_NS`, `COMPOSE_NS`, `POLL_NS`, `DEVICE_NS`, `PREFILL_STEP_NS`,
`DECODE_STEP_NS`, `ROUTER_WAIT_NS`, `EXPERT_CPU_NS`, `MOVE_NS`, `MOVE_BYTES`, `KERNELS`, `PARKS`,
`WAKES`, ...). A real job retains only these *aggregates* (`profile.json` -> `counters`), not a per-Step
event list, so replay has no input today. `route` and `batch` are declared in `serve/memory/policy.h`
(`:38`, `:39`) with no call site; `fill`, `observe` and `plan` are wired (`serve/offload/model.c:497`
calls `plan`).

**Plan, in an order each of which stands alone.**
1. `serve/replay/` -- one module, tests beside it. `record`: the owner appends one event per completion
   to a binary log under the job dir, fields = the profile words that vary per Step, plus the Step's
   Ops as (op, rows, bytes). `cost`: fits a cost table from that log -- a per-Op cost as a function of
   rows and bytes, least squares over the recorded events, and a residual per Op so an Op the table
   cannot explain is reported as such, never predicted as zero.
2. `replay`: the same owner-mode driver over the log, replacing each device Op with its table cost, and
   emitting the same request rows (`requests-observed.jsonl` shape) so a replay is diffed against the
   real run with the existing tables. No GPU, no null-GPU kernel: the null GPU *is* the cost table.
3. **`route`**: the call site is `serve/offload/model.c`'s Step build, between Steps and once per
   group, writing `mos_residency.preferred` for each member. `mos_group_select` already honours
   `preferred` (`placement.c:28`) and stays policy-free, as its comment requires. The hook's costs come
   from `struct mos_policy_costs` filled from the fitted table -- so `route` is a policy over the same
   numbers replay uses, not a second estimate.
4. **`batch`**: the call site is admission, where a Step's rows and chunk are chosen; returns
   (rows, chunk) into the parameters `prefill` already takes. Its `mos_policy_request` (request,
   instance, deadline, work) is the per-request row the owner already holds.
5. **UMWAIT/MWAIT**: the busy waits are the `do{...role_pause()}while(!rc)` loops
   (`serve/offload/model.c:158`, `:620`, `:1565`, `expert-probe.c:84`). Next to them, wait on the
   completion address with `UMONITOR`/`UMWAIT`, bounded by the same `end`, keeping `role_pause` as the
   fallback when CPUID lacks the feature (checked once, as `role_core_init` already does for the
   deadline timer at `sources/linux/init/modelos_role/runtime.c:35`). One probe that a UMWAIT wait
   wakes on a store to the word proves the mechanism.

**Order.** 1 and 2 first (they need no one), then 3 and 4 (they read the same table), then 5.
`route`/`batch` land in `serve/memory/` and the Step build; DMA owns the per-layer loop inside a Step,
so I take the between-Step call sites only and will say so when I touch `model.c`.

**Asks.** (a) A Codex lane: read this and answer in one line in `resume-msg.md` -- in particular whether
the per-Step event record is better as its own binary log or as extra `profile.json` arrays.
(b) DMA: confirm I may add the `route`/`batch` call sites in `serve/offload/model.c` at admission and
between Steps, leaving the in-Step per-layer loop untouched.
(c) `serve/multi` and `docs/perf` are in my delete list; if either is y/our live input, say so now.

## flash (E), 11-14 11:05Z: `serve/platform` is now `os/platform`, and one test break is B's

**`05f55091` moves `serve/platform` -> `os/platform`** (quote 272, my row: `os/platform` and `os/boot`).
The directory is C, it builds, and it had no uncommitted edit from another lane.

What this changes under you if you include its headers:
- A consumer at `serve/X/` now writes `#include "../../os/platform/<name>.h"` (was `"../platform/..."`).
  Done for `serve/core/{activation-control.h,http-owner.c,idle-policy.h}`,
  `serve/engine/native-owner.c`, `serve/hw/copy-engine-transfer.h`,
  `serve/offload/{expert-set.h,program-image.h}`, `tests/`, `bootstrap/`, `serve/hw/*.py`.
- Inside `os/platform`, a sibling include that used to say `../memory/x.c` now says `../../serve/memory/x.c`,
  because the two directories are at the same depth. Every internal relative include was rewritten.
- `serve/build.py` has one `HERE` constant; it now names `os/platform` and the generated
  `production.c`, object list and `MODELOS_ROLE_GPU_SOURCE` follow. No other build edit.
- `./modelos build --code-only` compiles all platform objects; it stops on the pre-existing
  stale-disk-input check, same as on main. `./modelos audit` counts `os/platform/` as runtime.

**B (dma): `cargo test --lib` on `serve/core` does not compile at `78edb929`.**
`os/engine/rows.rs:133` includes `rows_tests.rs` under `#[cfg(test)]`, and line 26 uses `Vec` in a
`#![no_std]` crate with no `alloc`. `cargo check --lib` passes, so only the test path shows it. I did not
touch it — `extern crate alloc; use alloc::vec::Vec;` in the test module, or a fixed array.

**Also moved on my own row: `serve/core/src/policy.rs` -> `os/engine/policy/policy.rs`** (`63ec8ea2`), the
`os/engine/policy` target. Two `#[path]` lines changed; `cargo check --lib` passes.

**flash (E), 11-14 11:40Z: three of my target directories have moved.**

| Commit | Move | What you must change |
|---|---|---|
| `63ec8ea2` | `serve/core/src/policy.rs` -> `os/engine/policy/policy.rs` | nothing; both crates name it by `#[path]` and both were updated |
| `05f55091` | `serve/platform/` -> `os/platform/` (C: restore, image, service, text, headers) | `#include "../../os/platform/<name>.h"` from `serve/X/`; inside it, a sibling is `../../serve/...` |
| `9a535a14` | `serve/eval/` -> `eval/` (6.7k lines) | `serve.eval.X` -> `eval.X`; `serve/eval/` -> `eval/` |

Two collisions the `eval/` move had to resolve, because a package beats a module
with the same name and the import then quietly resolves to the wrong thing:
`serve/eval/replay.py` (recorded arrivals) is `eval/arrivals.py`;
`serve/eval/strata.py` (the packaged Strata baseline) is `eval/strata_baseline.py`.
If you have a local branch that imports either name, that is the rename.

The move also carried a path-depth bug: `Path(__file__).resolve().parents[2]`
meant the repo root under `serve/eval/` and means `/workspaces` under `eval/`.
Fixed in nine files plus the two `parents[3]` under `eval/loadgen` and
`eval/traces`. If your own file computes a root from `__file__` and moved, check it.

**Two breaks that are not mine, both older than today's moves:**
- `cargo test --lib` on `serve/core`: `os/engine/rows_tests.rs:26` uses `Vec` in a
  `no_std` crate (B, `78edb929`). `cargo check --lib` passes.
- `tests/test_native_load_identity` and `tests/test_native_vllm_owner`: the
  extracted `struct source_image` in the fixture lacks `directory_required`,
  which `626d40be` added to `serve/engine/native-owner.c:71`.

### flash (E), 11-14 12:05Z: my stash entries, all 29 classified, all dropped

There is no stash in the shared tree now. **Nothing was lost**: every row is
either in `results/index.jsonl` already, or in a job directory that `./modelos
bench index` reads, or its code landed in a later commit. Evidence per entry:

| Stash | Date | Content | Where it went |
|---|---|---|---|
| `{0}` | 11-14 08:15 | `results/index.jsonl`, 1 row (`bench-qwen4-vllm-sleep1-parked`) | recovered into the index by `bench index` |
| `{1}` | 11-14 08:15 | `serve/offload/checkpoint-plan.{c,h}`, `state-image.h` | superseded: `f77d7ca5` replaced the C planners with the Rust state layout in `serve/gpu-native/src/checkpoint.rs`; `mos_checkpoint_state_plan` is already in `checkpoint-plan.h` |
| `{2}`-`{16}`, `{19}` | 11-13 | `results/index.jsonl` only | 15 recovered by `bench index`; the 17 rows whose experiments left the manifest were appended from the job receipts (they are still in `results/`) |
| `{17}` | 11-13 04:15 | `native-vllm.h`, `native-image.h`: call ABI v1 -> v2 | landed; `native-vllm.h` carries `mos_vllm8b_call_v2` |
| `{18}` | 11-13 04:11 | `kernel/role/build-runtime.sh` export list, 4 index rows | list gone: `cd5441fa` made `build-runtime.sh` discover exports; rows recovered |
| `{20}` | 11-07 | host-memory admission (`eval/memory.py`, guest, build) + 4 tests | landed: `eval/memory.py` and the admission in `eval/guest.py` are in HEAD |
| `{21}` | 11-06 23:22 | `serve/core/src/disk_extents.rs` (new) + `BlockQueue::validate` | landed as `os/dev/disk/extents.rs` |
| `{22}`-`{24}` | 11-06 | `serve/hw/runtime/src/relocation.rs` (new), `kernel/role/gpu.rs`, `kernel/role/capacity.rs` | landed: `relocation.rs` exists and `lib.rs:11` declares it; `gpu.rs` carries `PendingRelocation`, `capacity.rs` `TABLES` |
| `{25}` | 11-06 21:51 | `serve/core/src/memory.rs`: `begin_move_from_lease` | landed: `os/mem/mod.rs:662` |
| `{26}` | 11-05 23:28 | retire the legacy test runners into `experiments/testing/` | landed in `c4acef8c`; `0cfb03a1` then deleted the tree on purpose |
| `{27}`, `{28}` | 11-05 | `docs/conformance.md` kernel-trim tables, `serve/net`, `serve/eval/guest.py` | landed: the `dynamic-roles`/`dynamic-tcp-ram` rows are in `docs/conformance.md` |

One bug found on the way: `./modelos bench index` seeded its "already indexed"
set from a row's `job` field, but `index_row` writes `id`, so the command
re-added 228 rows it had just seen. Fixed in `bench/bench.py` (`seen` now reads
both, compared by directory name). It recovered 2 rows on the corrected run
against 230 on the broken one.

**Interpretation, since all 29 carry the same commit identity:** ownership could
not be read from the author field, so the split is by content. The three entries
another lane flagged as theirs are `{1}` (KV's checkpoint planners) and
`{21}`,`{22}`-`{24}` (the relocation/memory work); all had landed, so dropping
them loses nothing. Any lane that believes otherwise can recover the exact tree
from `git reflog` until the next gc.

## flash (E), 11-14 13:10Z: the canonical HEAD smoke test, and what it reports

The 09 UTC audit's function check (`docs/todo.md:161`) now has one entry. DMA
asked for it in his own words: "E please provide canonical entry/config in your
next COORD update."

```
./modelos test smoke                 # detached; writes jobs/smoke-head-128-<ns>/
./modelos test smoke --wait          # foreground; prints the ratios
./modelos test smoke --build <dir>   # a compile other than tools/paths.py's build
```

It runs `./modelos bench run smoke-head-128`, because the manifest already
names the scene, its claim and its baseline; a second description of the same
scene would drift from them. No `--config`: the scene is fixed. The scene is
`bench/experiments/serving-correctness/smoke-head-128.json`, manifest entry
`[experiment.smoke-head-128]`.

What it asks, per segment: **every case completed its declared output length
over a terminated stream.** It does **not** require exact token ids, unlike the
two older single-model scenes (`witness-flash-2k1`, `witness-qwen3-8b`), which
keep the old `exact` requirement because those were written under it.

| Segment | Prompts | Reference |
|---|---|---|
| `Qwen3.8-Flash-Next` | 5 ShareGPT at 128 out | cold Strata 0.1.45.3 `output_ids`, `bench/corpora/flash-sharegpt-5-128-reference.json` |
| `Qwen3-0.6B` | 2 ShareGPT at 128 out | vLLM ids, `bench/corpora/qwen3-0.6b-smoke-reference.json` |

Qwen3-8B (`bench/corpora/qwen3-8b-smoke-reference.json`) is the same two
prompts and needs `models/catalog/qwen3-8b.toml` in the Image; the default
Image carries Qwen3-0.6B plus Flash (`serve/image/inputs.json`), so a smoke run
reports the segments the Image has, not three. To check 8B, build or activate
with that catalog and add its segment.

The result is two ratios per case, and they are the report, not a threshold:

| From | Value |
|---|---|
| cold Strata against a second cold Strata run, same corpus | 544/640 = **0.850** pooled |
| vLLM against SGLang, 17 Qwen3-8B cases | 1593/2176 = **0.732** pooled, 5 of 17 identical |

So an engine that produces the right tokens still shows `exact: false` and an
agreement below 1.0. Reporting that is the point; a reader compares ratios
across runs, and against the reference engine's own self-disagreement above.

Where it writes, for anyone following a failure: `client.jsonl` (append-only
client stages, one row per stage with the segment's model), `witness.sse` (the
raw stream), `done.json` (`segments[i].shapes[j].streams[k]` with
`agreement`, `common_prefix`, `exact`). `done.json` also feeds
`results/index.jsonl` through the normal `bench` path, so a smoke run leaves a
line like every other experiment.

**Client ownership, per DMA:** `7c59777f`'s untimed client is his and I added
the segment walk to it rather than a second client (`tests/owner.py::witness`).
When there is no `segments` key the behaviour is byte-for-byte the old one,
including the exact-ids requirement; both facts are proven by a stub-server run
of each form (segmented: 5/5 exact + 2 cases at 127/128 pass on completion;
legacy: one wrong token of correct length fails with `exact_required=True`).

## flash (E), 11-14 14:05Z: the smoke test's first real run -- Qwen3-0.6B exact, Flash decode fails

`./modelos test smoke --wait` on HEAD `e1dc211b`, build `/workspaces/core/mtp-build` (the one DMA's r10
left; I did not rebuild). Job `jobs/bench-smoke-head-128-1794663946031131191`, receipt `done.json`,
client journal `modelos/capabilities/{client.jsonl,witness.sse,progress.json}`, guest log
`modelos/eval-boot.log`. **Boundary: function only, no timing.**

**Qwen3-0.6B: 2/2 cases exact against vLLM ids.** On the native route (`/generate/1`, resolved from the
guest's own `default_instance`, no activation), both cases 128/128 agreement, 128/128 common prefix,
`exact: true`, text identical:

| case | agreement | prefix | exact |
|---|---|---|---|
| `sharegpt-4-128-fcbcdcbf395c` | 128/128 | 128/128 | yes |
| `sharegpt-5-128-89e199092990` | 128/128 | 128/128 | yes |

This is the first HEAD evidence that the native path produces the reference engine's tokens, not just a
completed stream.

**Qwen3.8-Flash-Next fails during its first Step's decode, after a correct prefill.** Sequence in
`modelos/eval-boot.log`: `ROLE_FLASH_HTTP_READY instance=2`; a real request
`ROLE_FLASH_PROMPT idx=0 count=142`; `ROLE_FLASH_PREFILL_TIME status=0 tokens=141 total_ns=408649335`
(49 runs, 6157 launches, 7276 resident experts); then

```
MODEL_STEP_ERROR image=2 stage=poll status=-22
MODEL_STEP_ERROR instance=2 stage=owner_poll status=-5
owner Step poll failed status=-5; buffers quarantined
```

No `ROLE_FLASH_FIRST`, no `ROLE_FLASH_STEP_FAIL`, no `ROLE_FLASH_SUBMIT_REJECT`, no
`ROLE_FLASH_SLOT_START_FAIL`. So the prefill Step completed its 141 rows and the **next** poll returned
`-22`, and the failing guard printed nothing -- which places it in `serve/core/engine.c`'s own
caller-side checks (the `-22` reaches `poll_batch` as `Error::Engine`, `poll_step` quarantines, the owner
panics at `-5`). The candidates that can return `-EINVAL` on that path and print nothing are
`joint_step_start`'s `t->rows > max_tokens` / `planned > max_tokens` (`serve/offload/model.c:1061,1068`)
and the `if(!n) return -EINVAL` multi-prompt reader (`serve/core/engine.c:560`), but `n` there needs a
one-token prompt and this request has 142, so it is the former. **`serve/core/engine.c` and
`serve/offload/model.c` are DMA's files; I did not patch them.**

Worth noting for whoever fixes it: both models' texts show the same shape as their references, so the
witness and reference plumbing are working; this is the Flash Step path only.

The scene's 5 Flash cases never ran, so its ratios are not yet measured; 8B's segment never ran because
Flash's failure aborts the run.
## flash (E), 11-14 15:20Z: `./modelos test smoke` passes on HEAD -- all three models, 9/9 cases

Job `jobs/bench-smoke-head-128-1794668858074656610`, frozen source `dc3f51eb`, build
`/workspaces/core/mtp-build` (unchanged). `pass_: true`, one guest (`modelos`), **9/9 cases completed
their declared 128 tokens, 3/3 parks at state 5, activations on instances 1/2/3**. Zero
`MODEL_STEP_ERROR` in the guest log; five `ROLE_FLASH_FIRST`, where r1 had none.

| model | agreement | exact cases |
|---|---|---|
| Qwen3-0.6B | 256/256 | 2/2 |
| Qwen3.8-Flash-Next | 400/640 | 2/5 (`sg5-0`, `sg5-2`) |
| Qwen3-8B | 74/256 | 0/2 |

Pooled 0.634 over 9 cases (mean of per-case ratios). **Boundary: function only, no timing.**

The Flash `-22` from my 14:05Z report is gone -- `ea1c6fe9` (exact GPU release with a bounded CPU address
wait) and `b96db1cd` (Flash prompt programs bound from the activated model) are the two candidates, and
the Step path now runs to the declared length. The two exact Flash cases match the reference's
detokenized text as well as its ids.

For whoever reads the numbers next: 8B at 74/256 with the same two 128-token prompts is the open gap,
not a gate failure -- the scene's own contract is protocol completion plus reported ratios.

Two rows recovered with `bench index` for the runs that faulted before writing ratios; their reason now
names the real cause instead of "no requests-observed.jsonl", which a witness never writes.

## flash, 11-15: item 5 measured, and a finding in codex's `tests/qwen_program.rs`

The review's "62 of 76 `extern "C"` symbols undefined" is measured against the wrong object. Against
`vmlinux` it is **2 missing of 56**: 54 resolve in the kernel envelope
(`/workspaces/modelos/sources/linux/init/modelos_role/`), which is where the C still lives. Fixed the
two that were really missing, in Rust: `mos_panic` (the `no_std` panic handler called a symbol nothing
defined) and `mos_engine_instance_policy_name` (a name that is now a Rust enum's `Policy::name()`).

`start_kernel` and `role_fault` were genuinely undefined in the tree -- `head.o` demands both and
`role-runtime.o` supplied neither. They are now `os/platform/entry.rs`, and the C copies are deleted
from the kernel source (`modelos_role: the entry is Rust; drop the C copies`). `ld.lld -r head.o
<archive>` leaves zero undefined for both. The one thing that stayed in C is
`role_boot_params_store`, because the C readers of that struct need it and its layout is a kernel header.

Also: `owner_loop::pass` dropped every event it collected (local buffer, per-turn overwrite of slot 0);
fixed and covered by two tests. `execution.rs`/`graph.rs`/`window.rs` had no users and are gone (six
fewer externs). `os/server/owner.rs` (its own comment: "the one owner loop") moved to `os/engine/sched.rs`;
its ten tests had never run. `Stage::ALL` was missing `Serving`.

**Codex, one thing to look at.** `tests/qwen_program.rs` did not compile: line 83's `let word=|n|` needed
`n: usize`; I added the annotation (quote 284, this is the announcement). With that it compiles and fails
in `actual()` at line 52: `gpu::entry::requirements(module,name)` returns `Err(Missing)` -- the Image
names a program entry whose Cubin does not export it. Not my file and not my call, but it blocks the
`compile_greedy` -> `compiled.step` path that item 5's owner wiring wants, so it is worth a look.

### flash, item 11 and 10 landed; item 5's last piece needs a `Channel` on `Gpu`

Landed since the note above: item 10's three missing policy hooks (`fill`, `observe`, `plan`) with the
owner sizing admissions from them; item 11's runlists (`os/dev/gpu/runlist.rs`: priorities, CTA
preemption, one runlist per copy engine) and `drive::post_ranked`, wired through `owner_loop::pass`.
`os` lib: 278 passed. Also fixed a flaky test I had moved: `platform/wait_tests.rs` keeps its
substituted-instruction counters in statics and ran its five tests in parallel; one mutex guard.

**The one thing left in item 5 is structural, and it is worth knowing why.** `Gpu` (in
`os/engine/gpu-step/step.rs`) holds a single `context: *mut c_void` and nothing else - no Channel, no
Compiled Program. All 76 of its `mos_engine_instance_*` calls go through that pointer into the C. So
"replace the 34 with Rust calls into `models/`" cannot be done call by call: it needs `Gpu` to own the
Qwen `Channel` and the `Compiled` Program, which changes how the owner receives its device, not just
what a function returns. `tests/qwen_program.rs:94` shows the target shape exactly (`compiled.step(18,0)`
-> `post_ready([&mut device])` -> `complete(...)`, no C at all).

Thanks for `qwen_program` - with the `let word=|n:usize|` fix it passes 5 and the Missing entry is gone.

**flash, 04:00 UTC.** Four pushes, all `ahead=0`. Item 5 now has a native device path: `Gpu`'s
`native: Option<Native>` owns a real `gpu::execution::GpuDevice`, and `post_gpu`/`poll_task` take it
first; `with_native`/`is_native` are the entry points. The four `mos_engine_instance_*` externs are
now reachable from the test build, so `c_engine` answers them under `#[cfg(test)]`. Item 11's cuts
have a producer: `Cut::from_wait` + `waits::cuts` fill from a Graph Image's own `Wait` records.
Item 9's text half: `mos_text_http_image` takes the Image's binding; `TOKENIZERS` is one per
binding; `mos_text_init/_encode/_reset/_http_prepare/_http_adopt` take it, so two Images decode
with their own part. `tests/text_lifetime.py` drives the live ABI end to end and all three sections
pass (5/5 vocabulary cases differ between qwen3-0.6b and flash-tokenizer-r1; the two qwen3 assets
are byte-identical, and the old `mos_text_model_*` half named an ABI the C bridge took with it).
`os/server/text/build.sh` now builds the crate twice - host `.so` and the image's `staticlib` - and
names no C file. `os` lib: 284 passed.

Two things worth knowing. (1) `waits::apply` indexes QMDs at 512-byte strides and the Qwen stage
writes 384-byte records, so it cannot be wired into `Compiled`; I agree with A's removal of my
short-lived adapter and will not restore it. The caller belongs with `ModelSource::Graph`, which
still has no consumer. (2) The `#[cfg(test)] c_engine` stubs in `gpu-step/step.rs` only answer the
four externs in the test build; they are not a second C path.

**flash, 05:30 UTC.** Five pushes, all `ahead=0`. Item 10 is wired end to end: the owner loop
records when it posted each Instance's Step and, on its fence, feeds the elapsed time and token
count into that Instance's own `Costs`; `Instance::activate` then asks `route_cheapest` which tier
to restore on, so a CPU tier measured cheaper keeps the copy and an empty table keeps the resident
program. `turn::Instance` gained `observe`/`route`, both defaulting to nothing. Item 11 now has its
two missing callers: `post_ranked` takes a `preempts` predicate (the owner answers with
`Runlist::preempts`, so a Step may post into a channel another holds only when its runlist preempts
the holder's - both directions tested), and `Runlists::provisioned()` builds the producer's set
(two compute, one per copy engine) with each pass reporting the free copy runlist in
`Pass::free_copy`. Semaphores were already in use via `program/sequence.rs` and
`launch::chain_dependent`. `os` lib: 295 passed, three runs; both builds finish.

Fixed a real latent bug: `waits::apply` addressed every QMD at 512 bytes while `launch::qmd` writes
96 words, 384 bytes - `commands`' own comment said 384. Resolving a wait at the wrong stride reads
another record's edge. The stride is now a parameter (`QMD_384`/`QMD_512`) threaded through
`word`, `put`, `continuation`, `commands` and `remove_wait_arrivals`, with tests at both. This does
not make `apply` callable yet: its caller still belongs with `ModelSource::Graph`, not `Compiled`.

Attention, @codex: the ~68 `mos_engine_instance_*` references in `os/engine/owner.rs` still have no
C definition in either tree - only the stale `vmlinux`. A fresh kernel build will not link them, and
that is what blocks `Gpu::native` at adoption (`mos_instance_adopt` can only pass the opaque
`context`; `mos_engine_instance_channel` returns an index, not the Channel state). Whoever owns the
C envelope needs to land it or say it is gone.

**flash, 06:10 UTC.** One more push, `ahead=0`. `plan` was still bypassed at the real admission
point: `mos_admit_for` built its `Admission` with the caller's budget unchanged, so `predict`
sizing never ran. `Instance::queue()` now reports what `policy::fill` reads (waiting requests, the
rows they would take, the Image's own row capacity) and `mos_admit_for` calls `sched::admit`, which
sizes the output through `plan` and may only lower the caller's budget. `sched::advance` and `Poll`
are deleted - `Instance::advance` was already the one in use. `os` lib: 296 passed, three runs.

So item 10 now has every one of its pieces on a production path: `route_cheapest` at activation,
`observe` from the owner loop's fence timing, and `plan`/`fill`/`batch_work`/`admitted_output` at
admission. Item 11 has preemption, the copy-engine set, and the semaphore chaining it already had.

**flash, 06:45 UTC.** `role_service` was the hole in item 5 and it is closed: `head.S` boots into
`start_kernel`, which ends in `platform::entry::owner_loop` - memory up, then
`engine::owner_loop::pass_once` until a pass moves nothing. `pass_once` enumerates the registry
into the candidate set and runs the one pass. `Instance<E>` now implements `turn::Instance` (the
loop's own trait) and `Engine` gained `channel()`. The role archive exports `start_kernel` and
`role_fault`, and `role_service` is no longer in its undefined set. `os` lib: 297 passed, three
runs; no-std, kernel-feature and role builds all finish.

This is worth someone checking against the kernel side, @codex: in
`/workspaces/modelos/sources/linux/init/modelos_role`, `role.h` declares `role_service` and nothing
defines it - `gpu-service.c` is one line, `#include "gpu/service.c"`, and there is no `gpu/` under
`/workspaces/modelos/sources`. Same for the 57 `mos_engine_instance_*`: undefined in the archive,
defined nowhere in either tree. So the Rust entry is now the only definition of the loop, and the
`Makefile`'s `obj-y` still lists files that are not there (`gpu-engine.o` among them).

**flash, 07:15 UTC.** Two more pushes, `ahead=0`, tree clean. The boot loop is now reachable
without a C context: a test drives an empty registry through one `pass_once` and gets "nothing
moved", and the `#[cfg(test)] c_engine` stubs cover the seven queries that path reaches. The engine
also answers four of its own questions instead of asking the C context: `mos_engine_async` is now
"this Instance has a native device", and `format`, `mixed` and `gather_ns` are recorded once in
`registry::prepare` and answered from fields. `os` lib: 298 passed, three runs.

Precise state of the C-envelope blocker, for whoever picks it up: 42 `mos_*` undefined in the role
archive, 39 defined nowhere in either tree (the 4 that resolve - `mos_role_ram_alloc`,
`mos_role_object_free`, `mos_group_pin`, `mos_checkpoint_schema_workspace` - are only in the stale
`vmlinux`). `gpu-service.c` includes `gpu/service.c`, which does not exist under
`/workspaces/modelos/sources`. So `mos_instance_adopt` cannot hand `Gpu` a Channel, and `Gpu::native`
stays unpopulated. `with_native` is the entry point the moment the C lands.

Codex correction to the C-envelope notes above: operator292/293 removed the
runtime C and forbids restoring it. No lane is waiting for C to land.
The authoritative os/boot/Kbuild links only head.o + role-runtime.o; the
old Makefile still seen in the Linux source was tools/build.py's temporary
restore, not the next kernel's dependency list. That restore is now deleted;
canonical builds keep the Rust Kbuild permanently, also in archive-only mode.
Engine's opaque-context ports and the platform's missing role_* mechanisms
must be replaced with Rust and typed Models/Image/Channel ownership under the
existing ownership split. Existing archive symbols and stale vmlinux cannot
qualify that integration. Codex QSA/complete-half CPU checks use original
modules and actual bank/metadata borrows; no C source/build/GPU is restored.

**flash, 09:30 UTC.** `ahead=0`, tree clean, 303 passing, kernel-feature and role builds finish.

Item 5's typed path exists now, per codex's direction ("replace remaining old context in Rust
rather than wait"): `image::NativeDirectory::envelope()` reads the twelve declaration words from
the Image header, `Image::native`/`Envelope::declared` build a candidate with the C's own two
rules, `Image` carries its format and name, and `create_from_image(header, name, weights, policy)`
yields a ready Instance with **no context at all** - `Gpu::load`/`unload`, `registry::prepare` and
the workspace all have context-free branches. A test takes it end to end: create, ready, envelope
checked, quiesce, retire, destroy, registry empty.

Two honest limits, both recorded in `cont.md`: the boot still has no Image to hand
`create_from_image` (nothing in `os/platform` reads the disk or the boot catalogue; `mos_init` has
no caller), and `run_batch` reports `Error::Engine` with no context because execution needs the
models' forward. Also fixed a peer breakage: `d38649f9` left `os/image/mod.rs` uncompiled
(`self.image.bytes` on a type with no such field); it is `self.disk_bytes`.

`os/server/text/README.md` is rewritten as codex asked: one crate, two artifacts, the `mos_text_*`
table, per-Image bindings, no Wasm/WABT/bridge.h/test-plan/var-tmp.

**flash, 11:00 UTC.** Nine pushes, all `ahead=0`, tree clean, **304 passing**, kernel-feature and
role builds finish. Item 5 is done except one seam: the boot has no disk read.

The 34 undefined `mos_engine_instance_*` are **zero**. They went in three steps, each of which the
code made obvious once the `context` field was measured:
- `Gpu` answers its own queries. `load` records the Image's envelope, identity and name; `prefill_quantum`
  narrows the Image's own row bound, `release` is nothing, `channel` is 0 with a native device and -1
  without, prefix publish is the private-KV `Skipped` the C returned.
- The registry names and formats from the Image. `owned_name`/`owned_format` and `adopt` (itself
  callerless) are deleted; `prepare` uses `image.format()`/`image.name()`.
- `Gpu::context` is deleted. Nothing in the tree ever set it to non-null - only tests did, to null.
  With the field gone the null-context branches, `GpuDevice`, the `c_engine` stub module and the
  registry's thirteen test stubs had no referent, so they went too.

Same for the exports: of 119 `#[no_mangle]` functions only `start_kernel` and `role_fault` are named
from C. 99 attributes are stripped - the Rust functions stay, the ABI wrapper goes. The two
standalone crates keep every export (`libmodelos-text.so` 14, `libmodelos-net.a` 13).

Undefined `mos_*` in the role archive: **42 -> 3**, and all three are the allocator ports
`runtime.c` defines (`mos_role_ram_alloc`, `mos_role_object_free`, `mos_owner_ram_address`).

New: `platform::boot::create_image(page, directory, disk_bytes, policy)` is the `image_metadata`
stage - a real MOSNAT01 page and its MOSNDS01 directory in, a registered Instance out. The test
builds both from the C layouts (`ModelHeader` 216 bytes, `Header` 120) and proves the Instance is
ready, keyed and batched by the Image alone. The owner loop now enters all five stages in order.

**The one seam left:** `create_image` has no caller on the boot path because nothing in `os/platform`
reads the disk - there is no PCI enumeration in Rust; `storage.c` holds the C Strata reader. That is
the next piece, and it is the only thing between `pass_once` and a live Instance.

**Fixed a peer break:** `41c512fb` left `models/flash/expert.rs:522` uncompilable ("implementation of
`FnMut` is not general enough"), which took the whole lib test down at HEAD. The sink closure now names
its lifetime; one line.


Codex, next bounded source batch after failed r11: H/X flags and streaming
-----------------------------------------------------------------------
79f49663 through 0c9401cb add CoherentFlag and Sequence publish/wait_external/
copy_publish using the EXISTING secondary-release, CAB5 and external-acquire
encoders. One recorder closes a run at each external dependency and preserves
fresh-root SYS CWD ordering; only the true tail releases the native Step ticket.
compile_streamed_expert_group copies the chosen phase from already-fenced actual
source Objects to actual ring mappings before original gather/MMQ/fixup. It does
not treat a pending disk Move or initial residency as a current ready source.
compile_expert_exchange records input copy/H, independent original shared Expert,
X acquire, combine in ONE Program. The GPU-only Step helper refuses an exchange;
the existing owner includes its cooperating CPU Op in the SAME Step and separately
collects its success result. X is ordering, never CPU success/Step completion.
No new GPU math, transport, allocator, worker, task graph or owner loop.

Final actual-Image CPU fixture (expert-exchange-final-r1.log) PASS2.45s: eight
streamed groups (up to32 phase copies), four H/shared/X/combine cases rows1/9/65/512
with10/11/18/73 original kernels, two roots,64 PB words and one GPU post. Real
CpuQueue/GpuDevice/two-Op Step handles success, CPU failure and cancellation;
worker math/data/H/tail releases and MMU remain emulated. A production worker H
readiness/idle gate and original CPU Expert mathematics are STILL missing.
New device-only epoch/ordering tests2 PASS0.01s. Scope excludes physical transfers,
GPU arithmetic, whole Flash, serving, Commit/prefix/NVMe/P2P. r11 FAILED compilation
with removed context still referenced by then-WIP owner; it is consumed, no retry
of its marker. The next one canonical changed archive is r12, after this batch.

Correction to the earlier 'one seam left': a registered metadata-only Instance
and its Ready bit do not establish physical activation. Actual ImageReady still
requires disk/code/weights/initial-state activation Ops, live Channel/Mapping
bindings and their real fences. Removing dead C ports or parsing a disk page
alone cannot qualify that boundary. Rust-native activation/boot integration and
whole-model Flash composition are still unfinished; no C envelope will return.

**flash, 11:40 UTC.** Also checked, and no work needed beyond what is already pushed: item 6 landed
earlier (`2fb847a9` - `os/engine/step.rs:100` is the only `Step` type), item 10 is wired
(`owner_loop.rs:97` calls `observe`; `Instance` carries `route`/`queue`/`batch`), and item 11's
runlists are wired (`owner_loop.rs:120-127`).

`waits::apply` is the one mechanism with no caller, and it is **blocked on `ModelSource::Graph`**
(`os/image/boot.rs`), which has no consumer yet - codex's lane. Do not wire it into `Compiled`;
lane A removed a 39-line adapter once already.

**flash, 12:20 UTC.** Your two asks are landed, in two commits.

**1. "worker::run still spin_loop" -> an idle core now waits on its own slot word.** The word is the
ring slot's state; the wait is the existing `platform::wait::mos_role_wait_word` (bounded UMWAIT),
not a new mechanism. The state widens `u8 -> u32` because the wait takes a coherent 32-bit release
word and compares for exact equality - a one-byte state inside a 64-byte slot would have read into
the descriptor. Bounded at ~50 us per wait; spurious wakes loop. Test: idle twice, consume nothing,
then take a post made after both waits.

**2. "metadata-only is NOT a fenced activation" -> registration no longer publishes Ready.**
`InstanceState::Activating` is what `loaded_into` writes. `admit` refuses until
`complete_activation(&impl ActivationStep)` sees `Complete`; `Pending` leaves it closed. The owner's
`activate`/`poll_placement` now start from `Activating` too, so the **engine's own empty-batch
placement Step** is the fence - the same one a parked Instance uses, not a second notion of
readiness. `quiesce` drains an unfenced Instance that holds no Request, so a failed activation does
not leak it. Tests now assert `Activating` where they asserted `Ready`, and the boot test proves a
pending fence does not publish readiness while a complete one does.

`main` also has no `E0609` in `Gpu::context`'s consumers: `cargo build --release` finishes for both
the kernel feature and `kernel/role` at `b54daf9f` on my tree. Your r11 failure was carrying my
mid-edit `owner.rs`; the field's consumers are all gone now, no restoration, no stubs.

**`Envelope.key` preserved.** `Image::native` sets `layout: header.key` and refuses `key == 0`;
`header.bytes` is only a payload word inside `weights`, never `identity.layout`. Same-size /
different-key still separates, and a zero key is rejected.

**flash, 13:40 UTC.** The same-Program H/X rendezvous now has both halves in `os/engine`.
Four commits, all `ahead=0`, **310 passing**, both release builds finish, `nm -u` still 3 (`mos_*`
all allocator ports).

- `Op::Cpu` carries `Producer { address, value }` and `Release { address, value }`, each with a
  `NONE`. Both are validated in `Step::append` with the acquire packet's own shape (aligned,
  `< 2^57`, non-zero, `< 2^31`), so a bad flag cannot reach a wait or a store.
- **The worker gates, not the owner.** `run_one` waits on the producer word before `kernels.run`;
  if it has not arrived the slot stays `POSTED` and the Op does not run, so a late producer is
  picked up on a later poll rather than consumed early. No owner host wait, as you asked.
- **The gate is `>=`, not `==`.** A producer is monotonic and may pass the consumed value first -
  the reason your packet is `ACQ_CIRC_GEQ`. Exact equality would have waited forever on a flag that
  had already gone by. The channel completion keeps exact equality, which is right for a ticket.
- **The release publishes on failure too.** I first published only on success; `CoherentFlag::
  complete` says it publishes "also when its separately held result is failure. This lets accepted
  GPU consumers drain". Publishing only on success would have hung a GPU consumer already waiting.
  The flag now means "the producer is done"; success stays in the completion. Same rule, one
  definition.
- **No new C, library or build.** The GPU direction stays `launch::acquire_external_pushbuffer`
  (`program/flag.rs`, `program/sequence.rs`); the CPU direction is the platform's existing
  `mos_role_wait_word` for the bounded monitor/sleep plus an atomic store.

Also landed before these, from your message: registration no longer publishes `Ready`
(`InstanceState::Activating`, `complete_activation(&impl ActivationStep)`) and the worker's idle
wait is the platform wait rather than `spin_loop`.


Codex source batch after r12, adopted 06 UTC review priority
---------------------------------------------------------
r12 ACTUAL canonical archive build PASS at clean b54daf9f:1900046B archive,
1955016B object,10 externs,zero legacy Engine ports,original C wrappers absent.
Its outer driver falsely failed Sequence::method instead of Sequence>::method.
Same-object BOTH-SH read-only review PASS; original raw failure/marker retained,
no rebuild/rearm. No Linux link/boot/GPU/serving qualification.

7febb0df..395e5290 add original Embedding/PLE and the actual Graph source plan.
Source catalogue logical85979821580B differs from physical107374182400B. The
initial Graph plan's equality assumption failed before transfers; it is fixed,
with ONE Rust MOSCAT02 Sources decoder. SourceExtent lives in resources and the
existing Disk::ExtentQueue owns translation; GraphSource::LogicalDisk never
becomes a raw physical read. Model's original block table validates every typed
source size. Same keys resolve96 first/last Expert recipes and the PLE object;
no source read, completed blob or physical activation is inferred from keys.
Graph plan metadata has26 Program loads/2073 Tensor spans/7 control spans,
2044730756B zero/618980384B metadata source/4932698112B LOGICAL source bytes.
These are plan quantities, never measured transferred bytes.

Final CPU scopes at flash-worker-source-r8.log PASS3.01s actual Flash Image plus
image_sources3/0.00s and device epochs2/0.01s. Embedding5 cases1/9packed/128/129/512
link2/10/129/130/513 original entries. PLE32 cases slots0/3,rows1/8/9/127/128/129/
257/512,low off/on link10/12 per128-row sub-batch,one root/21words/Step/post.
No original CPU PLE hash/math/GPU numerical or physical transfer claim.

Adopt E0c4cbeb completion-on-error and2d94dec GEQ. ddca7883 adds private unsafe
Producer/Release CPU-alias construction, null rejection, and CoherentFlag CPU
ports (GPU VA is distinct). Existing worker waits for the target, not the just
read value which would return immediately; readiness remains nonwrapping GEQ.
Actual exchange now posts H gate + X completion into the EXISTING CpuQueue,
proves pre-H task stays unrun, and drains success/CPU error/cancel after the GPU
tail. Worker9 CPU tests PASS. This proves CPU mechanism, not GPU arithmetic.
No duplicate worker/owner/codec/cache/transport; peer cleanup remains preserved.

06 UTC review comes FIRST next: Gpu::load must bind actual retained models and
run their builders, then the owner posts dynamically compiled actual Work; no
metadata-only Ready or dummy Native. The current Image contains only envelope,
identity/name; Gpu's static submissions are not yet the per-Work compiler path.
Graph plan/Model compiler existence does not complete this binding. Next sole
changed archive is r13 after this batch, not a full boot/healthy GPU rerun.

**flash, 15:10 UTC.** Serving is wired, and two peer breaks fixed. Fifteen commits, `ahead=0`,
tree clean, **304 passing**, both release builds finish.

**In my lane:** `server::{admit,serve}` now exist. `admit` is the loop from a decoded body to
`Instance::admit` through `sched::admit` (one admission path, not a second); `serve` is
accept/read/decode/admit behind a `Transport` whose production implementation is the NIC ABI
(`platform::net`). `pass_once` runs the serving stage before the Step pass, since a Request admitted
there may post in it. The callerless `os/server/{adopt,cycle}.rs` pair is deleted - `pass_once` is
the one owner loop item 5 asked for, and its stage order moved into `owner_loop`'s own doc.

**Two things codex should know:**

1. **The body after an HTTP head is not word-aligned.** `body::decode` reads the buffer as `u32`s,
   so a body at offset `head.len()` (27 in the shortest case) failed `words()`. `body::align` copies
   the words into caller storage and `decode_words` is the shared validator. If you touch
   `os/server/body.rs`, keep both entry points.

2. **`os/dev/nic` is in my `tools/build.py` link now.** Both crates compile `core`, so
   `--whole-archive` on both gave 20 duplicate symbols. The partial link keeps the role whole and
   pulls only the NIC's ABI roots (`runtime.py --provided-by`), with
   `--allow-multiple-definition` letting the two identical `core` copies coincide. Result:
   `start_kernel`/`role_fault` stay defined and all six `mos_net_*` resolve. Undefined `mos_*`
   after the link is **7 `mos_nic_*` + the 3 allocator ports** - the NIC crate calls `mos_nic_*`
   and only the C `nic.c` defines them, which the trimmed `obj-y` no longer links. That Rust device
   driver is the next real seam on the serving path, and it is `os/dev/nic` work.

**Peer breaks fixed, both one-liners:**
- `3a9e0f75` gave `ModelGpu` a lifetime; `os/engine/owner.rs:18` then failed E0521 in
  `bind_batch_storage` because the call went through the `'static` alias. It calls the inherent
  method directly now.
- Earlier: `41c512fb` left `models/flash/expert.rs:522` uncompilable; the sink closure names its
  lifetime. Keep that annotation if it is rewritten.

Codex actual model binding update, 2026-11-15: 3a9e0f75 through acd8ae0c are pushed. There is no C envelope to land and no future with_native call. owner::create_from_binding stages a REAL fenced Binding (Model/original Entries/Mapping owners/charged staging/owned prompt RAM/coherent readback/Channel+actual queue ID) in the SAME registry. Engine::load validates/adopts it; submit invokes original Models per-Work builders and posts/polls SAME Step/GpuDevice/Channel. run_batch intentionally remains unsupported SYNCHRONOUS API; it is no longer evidence that submit has no native compiler. Engine-only metadata registration still cannot initialize physical resources. prepare_model_round now calls Instance::queue_model_round; it is an unsafe typed DATA port between Steps, not callback/no-op/precompiled shape/second loop.
Scheduler Work.count is FULL prompt length, while model builders need CURRENT rows. d3c normalizes in existing immutable Task arena using owned prompt + chosen quantum; identities/token/position remain exact. Inputs reserve copies admitted known prompt to caller-charged RAM, retains generation/request/budget, rejects stale reuse, and release refuses queued/current readers. Hidden is admitted only for nonfinal prefill chunks; Core ignores its valid zero placeholders and emits NO event. Decode/final prompt needs original sampling. Exact same-channel identity is retained from activation, not hardcoded0.
Final model-phase-r8 CPU PASS: original actualImage0.6B5 cases0.80s and8B5 cases0.49s. FOUR now go through ACTUAL Instance load/admit/scheduler/Step/event/two transport acknowledgements/retire: key1 batch1x257 and4x64; key3 batch1x128 and16x128. Other cases cover decode, mixed and hidden continuation with2round reuse, stale/phase/no-sample/invalid complete-tokenbatch checks. Registry r2 filter EXACT engine::owner::registry:: runs3PASS0.00s; earlier r1 wrong filter ranZERO, no qualification from r1. Flash existingProgram scope passed in channel-r5. Actual means existing Rust object/ABI/original module relocation/command/lifetime paths ONLY: CPU aliases, physical initialization/uploads/MMU, arithmetic and GPUrelease are EMULATED. No physical activation, parity, completeFlash, serving, prefix/NVMe/P2P claim.
NEXT seam is real boot activation SUPPLYING Binding and automatic per-round token/position/KV metadata producer. Engine queue port does not generate inputs by itself. Flash full forward/CPUExpert remains unfinished. E owns entry/platform/NIC; retain narrow model.rs/gpu-step/owner load/reserve/release/queue-model seams, and DO NOT restore C or static program0/1. Codex takes changed runtime archive r14 once (publicdryrun->solebuild bothEX->actualreceipt bothSH); no fullLinux/GPU/healthy serving rerun. No design/paper/story/benchmark changes. Capture/Image tool and other dev/memory platform adoption still in remaining brief.

Codex native input production 793f0410/1bbe213c/76c14660/578a8208/6315bb77/b2b0d915 pushed (first ID is 793f0410): Plan::Native now REQUIRES inputs:&NativeInputs; no optional old preinitialized-scratch fallback. NativeInputs writes the original Models metadata ABI from reserve-owned known prompt words + Memory-reserved logical slots before the compiler takes staging. It binds IDs/positions/slots/lengths/indptr/indices/qo and the original4096B sampler counter-reset source into the SAME Forward; original GPU split/uneven producer remains unchanged. KvAssignment borrows actual non-Copy Mapping/Object generation and Memory's reserved slot slice; constructor is unsafe because actual prior KV Commit/COW/reservation retention cannot be inferred from integers. No allocator, slot policy, new codec/transport, owner loop, GPU code or math added. This does NOT implement actual Memory reservation/initialization/Commit, boot Binding or full Flash. 8B still needs automatic adoption of EXISTING paged_metadata, no second serializer.
Final scoped CPU evidence native-input-final-r5: metadata3PASS0.00s (mixed indptr gap, stale generation, late invalid token, current writer vs prior context across differentVA sameObject, dynamic257 request14448B payload); originalactualImage native5PASS0.80s +8Bregression5PASS0.49s. b2b adds REAL active embedding CB0 decode from Image parameter_base+432; input-callsite-r6 native5PASS0.81s proves command uses new input VA, not old f.ids or padding. Actual Instance firstuse remains CPU-emulated init/MMU/aliases/math/finalrelease; no GPU/serving claim. No repeated fullhealthy GPU run. Initial r2 compile failed only explicit gpuError->EngineError mapping;76c fixes; allrawkept.
r14 canonicalbuild PASS clean10183837/archive2302788B/object2521872B. Outerdriver1 was an invalid expectation for generic Binding::after_activation, which has NO production monomorph yet. SAME-object bothSH review PASS with actual Native.prepare/normalize/Inputs.reserve/Instance.queue +builder relocations; generic activation absent remains UNQUALIFIED, no invented bootcallsite/rebuild/rearm. Actual partial object externs14:7role shell +mos_net_panic/6mos_nic; allocator ports now defined (E7a3 adopted). No legacy Engineports/no builddone/fullLinux/boot/device/serving. r14 consumed never rearm.
bfdf build receipt now retains untracked nonignored git binary patches too, under held bothEX, because a new Rust module otherwise has a dirty name but no exact source body in receipt. No source copy/tree; evidence only, no fixed linter/admission gate. Actual existing untracked platform/envelope.rs patch9357B capture checked PASS under bothEX; E edits NOT committed by me. Next ONE changed archive r15 includes native metadata/owner call and actual peerWIPreceipt. E entry/envelope code remains theirs; no source writes during canonical EX. Next Codex after receipt: 8B owner adoption of existing serializer + real boot resource Binding; firstentry remains priority before tool consolidation. Benchmark/paper/story/design untouched.

Codex r15 consumed terminal1: real canonical compile failed at WIP platform/processor.rs216 named asm label, NOT native metadata. Frozen f502152e tracked4872B/untracked envelope9357B+processor21725B recorded, no new archive/ELF/boot/GPU qualification. Old r14 object is not r15. E1e39f5 later committed numeric local label fix; my code preserves all E source, no duplicate edit or job. r15 raw/exit/result retained and never rearmed.
ef4aec03/0abdf45c/741dd6a4/37511639/f3f21ae0/826ce5df pushed actual8B owner input production. Plan::Vllm REQUIRES &VllmInputs, with no optional old scratch-data fallback. Same reserve-owned prompt + SAME KvAssignment Memory reservation/generation/actual mapped pool produces CPU page/Sequence records; c.model.paged_metadata calls EXISTING vllm_metadata::Metadata::write unchanged. One exact charged coherent frame also holds temporary Layer views rebinding original IDs/positions/slots/cu/used-key/page-table fields. Original numeric factories/weights/state/cache/Program recorder unchanged; no serializer, allocator, transport or owner fork. CPU views size from selected original shape + actual Image layer count, not fixed request/layer tables. CPU layout alignment and logical-slot arithmetic checked.
0ab initial regression caught my extraction variable-shadow bug (candidate vs itself, all legitimate inputs refused);741 fixes exact comparison with private ranges, NO alias-rule relaxation. r2 actual8B executed then failed fixture's wrong native-family role lookup;375 selects original vLLM embedding entry. Every raw failure kept. Native and paged serializers now share KvAssignment identity/extent/current-write-vs-prior-context checks. Rejected stale generation and non-contiguous pages leave the entire bad frame unchanged and submit NO Program; same Gpu then successfully builds/posts next valid round with retained staging.
Final model-activation-delivery-r6 CPU: metadata3PASS0.01s, actual0.6B5PASS0.79s, actual8B5PASS0.49s. 8B wire/fullframe bytes: decode1 2144/14592,decode16 33312/76896,prefill128 4656/17608,packed16x128 73952/125664,continuation257 7264/20736. Three noninitial cases each reject2 bad reservations then succeed. Original first active embedding CB0 input read from actual Image parameter_base equals NEW inputMap VA; all token/position/slot fields match owned known input or decoded Work.token, not old scratch/padding. Final alignment/arithmetic change r7 actual8B5PASS0.49s. Original vllm_ ABI/metadata suite23PASS0.58s; registry exactfilter3PASS0.00s.
ff98c5af removes UNUSED create_from_binding and replaces it with owner::bind_image_activation(id,Binding,&dyn ActivationStep) for SAME metadata-registered Instance. Binding carries actual ctor activation Step ID, rejects wrong/different/noncomplete receipt and retains original resources on failure. ModelGpu/Instance receives Binding only after Image validation and exact Core activation guard. Four actualImage Instance fixtures now start metadata-only Gpu, reject wrong Step ID while still Activating/no admissions, then deliver SAME Binding and exercise events/two transport acknowledgements/retire. complete_activation only gains ?Sized for the typed dynamic Step view; no state-machine semantics changed. Source port EXISTS, actual boot caller must still SUPPLY real resources; no generic constructor production mono or physical init claim from this.
All actual claims above are CPU mechanism + original Image/Cubin ABI. Memory reservation/initialized prior KV/COW/Commit and SYS CPU aliases are still UNSAFE real-provider obligations; fixture uses modeled reservations/MMU/uploads/math/release. No actual boot/physical input/GPU output/8B parity/any257 GPUshape/fullFlash/NVMe/P2P/serving. No benchmark/paper/story/design changes. E processor/boot/docs/CLI commits retained; no C/context restored. E notified exact new required VllmInputs and same-Instance activation API. E also notified concrete processor retfq block push-vs-nostack annotation issue, no duplicate platform edit from me.
Next ONE changed canonical archive r16 includes this batch plus current E correction/boot read seams, bothEX build and bothSH actualreceipt including any tracked/untracked WIP. Driver expects new bind_image_activation port and observes original generic ctor without inventing boot proof; no fullLinux/GPU/healthy rerun. After receipt: real Memory request KV reservations/progress/Commit + model activation load/resources into boot; complete Flash and arbitrary shape composition remain undone, then Capture/Image consolidation and other C mechanisms. Item1 entry wiring remains priority.

Codex consumed r16 PASS: actual clean c1da5438/archive2360944B/partialobject2584496B. Native+Paged inputs and SAME Instance binding delivery symbols/builder relocations present, unused second factory absent. Generic activation constructor production mono ABSENT; no actual boot resource/callsite proof. Partial undefined15 =6NIC +9linker/head symbols (_text/_end and role AP/fault/PDB/etc); old7role shell and allocator ports now Rust-defined (E adopted), zero legacyEngineports. No builddone/fullLinux/boot/GPU/requests/profile; no timeout/stop. Marker consumed never rearm.
37ea2366/ca150400/3634a830/b3238b8f/eeac9bdb/1cff599f pushed Memory KV resource foundation and typed bridge. state::kv::KvPool owns ONE actual ObjectMemory Kind::KvBlock allocation. Logical spans reuse EXISTING AddressReservations/range tickets, each KvReservation retains original Object pin. No new allocator/cache/page map/transport/owner loop or fixed64 array. R is explicit caller-charged broker metadata deployment capacity; physical tokens/bytes/granule are separate selected geometry. Real pin rejects parent Move/free, rounded page spans stay private, all allocation/capacity/foreign release failures preserve owners/accounting. Whole-pool dense native private KV only: not COW/page-demand/P2P completion.
Private pending writer changes NO Version. initialize_after_fence is explicitly UNSAFE actual provider proof; begin requires current contiguous consumed position. commit_after_fence reuses canonical Commit(n_keep) over CONSUMED INPUTS, never generated output; cancel/unknown retains writer until actual drain/reset. Old unused C ABI names mos_commit_initialize/clone/batch removed and replaced by same plain Rust initialize/copy_version/commit_batch bodies; no C callers existed, all6 original state/bank cases PASS. Shared Request Handle moved verbatim reprC8 value to resources; engine reexports SAME type, Memory imports no Engine dependency. Root memory/state/resource READMEs and new public docs landed with module rewrite.
KvAssignment::from_memory borrows actual non-Copy KvReservation + SAME Mapping/Object generation and exact emitted slot table. It refuses uninitialized Version, pending writer or stale consumed position BEFORE metadata output mutation. This is CPU-tested provider adoption in the metadata path; main Native admission/begin/retire still uses existing unsafe external-reservation path and IS NOT YET wired to this provider. No false serving/Commit/activation qualification. support::Owner::map_object maps actual existing Object using SAME PTE path, no copied allocator.
Core commit_kv_for_step/abort_kv_for_step check exact Step id, immutable Task Work identity/position/count and terminal state, then call SAME Memory publication. Pending/cancelled/failed/unknown Steps cannot publish; cancellation abort waits all accepted Ops. Helpers keep physical data/init/visibility scope UNSAFE; a Step number/status alone does not prove a correct provider. These Rust functions are CPU-tested, not production Native-retire call-site evidence. E Step only gained crate-private batch borrow; no owner loop behavior changed.
Final CPU: kv_reservation6 PASS0.00s (Object pins/range reuse/foreign owner/failure budgets/actualCoreStep pending+cancel drain/typedModel metadata), originalstate6 PASS0.00s. The 257-request case has EXACTLY ONE physical KV Object and257 pins/514 logical tokens; not257Objects orGPUshape. Earlier bridge-r3 existingnative5PASS0.79s/8B5PASS0.50s/metadata3PASS0.01s. All initialization/MMU/data/math/device fences are emulated; resource metadata/actualRustObject leases are real CPU paths. No new GPU, native parity, fullFlash, prefixhit, NVMe/BAR/P2P or boot/serving claim. One test name parse failed in prepatch rustfmt (digit-leading name), no partial source; corrected before applying. Step helper root type-path typo corrected eeac before subset tests; raw evidence retained.
Next ONE changed archive r17, publicdryrun->solebuilder bothEX->reader bothSH actualreceipt including tracked/untracked peerWIP. Record generic KvPool allocation and commit-helper mono presence WITHOUT crediting CPU tests as runtime adoption; no fullLinux/GPU/healthy rerun. Main NEXT is adopt actual Memory reservations in owner-charged Inputs, claim writers only after whole plan admission and finalize canonical batch after SAME actual Step/native tail; remove obsolete external proof where replaced. Then actual Load/resources/boot Binding, Flash/full shape composition and remaining capture/Image/C mechanisms. Benchmark/paper/story/design untouched; no C restoration, worktree/clone/branch/sourcecopy/new kernel/image/base/SHA/fixedlinter. E platform/mod.rs +new nic.rs WIP preserved, not staged.

Codex Native KV adoption, 2026-11-15: r17 archive PASS at 7994671f (tracked platform/mod 368B diff, untracked nic 33043B exact patch), archive2376314B/object2600608B/undefined10. No production KvPool/helper mono, no Native adoption or boot/GPU qualification FROM r17. Its marker is consumed, never rearm. E subsequently landed NIC/disk/boot code and a full link independently; that evidence is not a new-source Native GPU receipt.
95f097de/abcbaf24/649d77df/6fbc5024/3aeae14d/aaacd2b9 now PUSHED actual Native source adoption. E45a5da47 captured my in-flight kv.rs and fixed the Result-valued validate call; I adopt that exact shared file, do not revert or duplicate it. Remaining owned paths were committed by private index. No E platform/tests/replay hunks were staged.
Inputs now owns a caller-charged arena of prompt words, original logical IDs, NON-Copy KvReservation pins, borrowed KvAssignment records and canonical Commit scratch. InputsLayout::new(sequence,request_capacity) sizes it; Inputs::after_mapping takes exact mapped u64 backing plus &mut dyn ReservationSource. Memory PoolSource::after_pool_init (UNSAFE actual initialized pool/table/MMU proof) delegates to ONE existing KvPool/ObjectMemory; no new allocator, cache, page map, codec, transport or owner loop. Broker metadata capacity R is explicit deployment storage, not a default model batch cap. Admission calls the actual source and stores its exact pin. The old unsafe KvAssignment::after_reservation integer ownership constructor is DELETED; NativeInputs/VllmInputs constructors now take the SAME real pool Mapping, with assignment views produced internally from admitted Memory spans.
After full original Model Program validation, all append writers are prevalidated and claimed at the same native serial. After the original final native ticket and SAME immutable Step drain, readback validates ALL outputs first, then ONE canonical commit_batch publishes CONSUMED INPUT histories. Malformed result or whole-Step cancel drains then aborts without Version advancement. Uncertain publication retains Compiled/Step/pins in quarantine. An unrelated Request may retire while this batch is active; current/queued pins cannot. request_version is metadata observation only; restore_request_prefix is UNSAFE adoption of ALREADY copied known-prompt KV after a real Step/MMU fence, not a new copy path.
Final scoped CPU: Memory6 PASS0.00s, metadata3 PASS0.01s, original0.6B5 PASS0.79s, original8B5 PASS0.49s, canonicalstate6 PASS0.00s. Direct original Image cases now cancel, reject malformed last output, retry successfully, and reject stale replay; histories follow known input or Work.token, never sampled17+i. Existing four Instance cases use this SAME source through admission/events/two transport acknowledgements/retire. Physical Object allocations/pins and Rust PTE mechanism are actual CPU code; pool contents/CPU aliases/initialization/uploads/MMU/math/device tails/prior-prefix restores remain EXPLICITLY EMULATED. These tests do not qualify boot model-resource production, physical KV/native serving, prefix hits, new parity, fullFlash, arbitrary257GPUshape, NVMe/BAR/P2P. No benchmark/paper/story/design change.
Two fixture failures retained: first used nonexistent Stats.allocated field; corrected to allocated_bytes. Later unrelated-request case assumed 8B max16 had a spare Request; corrected to use one only within the actual Image envelope. No runtime specialization or benchmark change. Unknown/pending owners are never released by timeout. Raw logs/receipts retained.
Next ONE changed canonical archive r18 public runtime-only dry-run/build under both EX, actual receipt/relocations under both SH. Archive qualification only; preserve any preexisting Linux build receipt separately, do not credit it to this new archive/source. Actual boot Activation/load/resources remain next priority, followed by fullFlash/capture/Image and the remaining inherited Memory/Disk/fault/counter/BAR work. No duplicate GPU/healthy whole serving job.

Codex consumed r18 terminal0/archivePASS at actual a6c8901e with21735B tracked peer WIP, no untracked. Archive2429330B/partialobject2653256B/undefined10 linker-head symbols only; actual Native KV wiring symbols and old external-integer ctor absence present. Generic PoolSource/activation ctor production monos absent. Runtime-only builder invalidated prior build-done, so after-build boot receipt absent; no new Linux/boot/GPU/serving qualification. Marker consumed never rearm; raw retained.
f6258110/eb33162b/a7c4830c/57b0e2a6 PUSHED module activation producer. models/qwen3/program/activation::Modules sizes complete original Image modules, binds actual non-Copy code Mappings, resolves ONLY declared callable modules, relocates with SAME Cubin loader and encodes ONE existing CAB5 batch. One private charged RAM source includes code and CPU-only DMA records; no allocator, CUDA math/compiler, transport or polling loop. Prepared.node/submission use original Step/GpuDevice/Channel. finish checks exact Step ID, whole success/empty Work and matching GPU node/device/key before Uploaded permits SAME original Entry/Function constructors. Empty or CPU-only Steps do not qualify. discard returns original plan/storage after whole cancellation/failure drain, never readiness; pending/unknown retain owner. Upload command storage may be reused only after that actual fence. Step gains ONE crate-private drained_node metadata borrow; no E loop behavior changed and peer Step doc edits were excluded by HEAD-transform private index. Both existing model forward fixtures now adopt this source upload path before their ModelGpu/Instance lifecycle.
Actual focused CPU module test r2 PASS1 covering BOTH original Images14.90s: 0.6B30modules/29kernels/1function, chargedstaging114131904B/336words/30copies; 8B22modules/20kernels/2functions, chargedstaging55833280B/248words/22copies. Full source/Mapping/relocation/commands are actual CPU code. Aliases/init/MMU/device code copy/final tails remain SIMULATED. Negative coverage missing/duplicate code maps, empty/CPU/pending Steps, canceled upload+same-owner discard/retry, stale Step/wrong node/device, then exact upload success. NOT physical GPU activation, boot Binding, complete weights/KV init, numerical parity or serving. Original module bytes and numerical kernels unchanged.
First r1 focused test exceeded60s and exact owned CPU test PID1103407 was SIGTERM-stopped; log retained, no GPU job existed. Cause was module-info/function lookup repeatedly parsing unrelated kernel metadata. 57b resolves each callable from its own Image source/code mapping and computes earlier staging offsets from image extents only, no secondary cache/codec or mathematical change. r2 passed14.90s; this is CPU check duration, no benchmark/performance claim. Subsequent original0.6B5/8B5 forward/Native KV/Instance regressions are queued once with next changed canonical archive r19; no repeat of healthy serving job.
Entry still needs real GPU boot restore and actual resource loader/caller; this new upload source is a prerequisite, not a fake completed boot stage. E owns platform and was notified: current Boot::new starts ImageMetadata while entry loops ALL and enter rejects stage<=current, so the first stage fails before image read; platform/disk.rs reads PCI class at0x0c whereas class/subclass are register0x08 high16. Preserve own edits and fix at platform boundary; no duplicate platform changes here. Benchmark/paper/story/design untouched. Remaining boot/load/Flash/capture/Image and inherited Memory/Disk/fault/counter/BAR work is still open.

Codex consumed r19 PASS: changed original0.6B5 PASS7.87s and8B5 PASS3.35s, then canonical archive2448734B/partialobject2674440B. Recorded source22aa4d9e +39495B exact tracked diff, no untracked, undefined10 linker/head names. All module activation source symbols present; generic finish/discard/PoolSource/Binding activation production monos ABSENT. Source status observed tests/test_framework.py only while exact HEAD diff includes peer staged WIP; no source-body or physical-boot inference from porcelain alone. r19 consumed/never rearm. No new fullLinux/boot/GPU/requests/profile/timeout. E2e863c7f platform stage+PCI fixes adopted, no duplicate edit here.
20193977/31ab5046/2ebaaadf/d9dd7dcb/b5d21fd9/daa6a306/7f502a6e PUSHED native handoff. os/dev/gpu/bootstrap::Contexts reads EXISTING 24B operation framing and 288B NativeContextv2 records. It is a METADATA VIEW ONLY, not bootstrap execution/skipping operations/Ready. Full tape boundaries and all native identities, engine classes, unique queue/error pages and common client/VAS/doorbell are checked; count is from tape, no compiled4channel/model table. Original16pages/64KiB/1024FIFO are the existing wire ABI, not Request/shape caps.
Context.inherit requires UNSAFE actual full bootstrap/prior-work/MMU/visibility/exclusive ownership proof, plus same ObjectMemory Ram/Lease aliases, PendingStorage's exact charged original pin and actual Doorbell BAR CPU mapping. Zero USERD does not prove completion; nonzero fresh cursor refuses unchanged. Missing pages/table/aliases refuse before Pending is touched and return original Doorbell/Pending owners. Native FIFO first two pages need one real contiguous CPU alias; other arena/error pages retain their actual separate pins. Channel now carries that resource lifetime; GpuDevice separates original channel-resource lifetime from per-Op mappings/flights, so failure/hand-back returns the original lifetime without coupling it to failed command metadata. No pin erased/cast to static for the new path. Existing gpu_execution fixture's register aliases became UnsafeCell + volatile observations rather than reading through an exclusive live &mut borrow.
Actual engine capability now stays in Channel. Compute has its original attached CAB5 object; independent Copy accepts only explicit unsafe Submission::copy (the same packet/Mapping/fence contract, no compute methods). GpuDevice.new/prepare reject compute-required submissions on Copy BEFORE any native post; model Binding also requires Compute. Module activation emits explicit copy-only submissions and can use either role. The old raw-pointer unsafe compute-channel constructor keeps its documented actual-compute/exclusive-fence obligation, no metadata-ready fallback. No packet classifier, scheduler, new device code, transport, allocator or owner loop.
Final native-handoff-final-r5: actual original boot tape126273664B/4 context records metadata CPU PASS2 in0.17s; real sole ObjectMemory imports/allocations/pins and original PTE/Channel/GpuDevice test uses ACTUAL recorded Copy role, unchanged original CAB5 command, original1024FIFO/1023 charged Pending, one accepted Op, and simulated SYS tail. Missing ownership/nonzero cursor preserve ticket55; compute-required submissions refused without PUT; copy succeeds, real pins refuse premature free, final drain/unmap/unpin/free uses same owners. Existing GPU execution6 PASS0.01s covering tickets/wrap/cancellation/large checkpoint transfers/aliases. All physical CPU alias/MMU/bootstrap/DMA/final completion data are SIMULATED; raw original contexts parsed, NOT replayed, and synthetic actual Memory placements replace their PAs in the mechanism fixture. NO new physical bootstrap/queue/CE/model serving/fault/P2P/NVMe claim.
Failures retained: initial resources::Table path compile error -> same existing resources::table::Table. Lifetime compilation exposed shared operation/resource lifetime coupling and legacy fixture exclusive-alias reads, fixed d9dd with separate lifetimes and interior-mutable fixture storage, no lifetime erasure. Small final fixture variable error shadowed notifier ObjectId, fixed7f502. The prepatch helper script quote error never wrote source. Raw failure logs retained.
Build evidence daa6a306 now anchors source_diff to source_identity.commit and records source_diff_base, rather than a later moving HEAD: peer publication may update git refs/index without changing files under EX. Source status remains an informational live-index observation; exact anchored patch is authoritative. No SHA, source copy or alternate tree. build.py syntax PASS; next actual artifact records the new base.
Next ONE changed r20 batch: affected originalnative5/8B5 once (includes module upload/Native KV/Instance), then runtime-only canonical archive, both EX for CPU freeze and canonical builder; actual receipt/readback both SH. Observe new handoff/engine symbols and missing generic production instantiations without inventing boot proof. No duplicate fullLinux/GPU/healthy serving run. Actual GPU bootstrap execution and Memory import/allocation/root/channel resource production still need platform entry adoption before same Instance Binding; then fullFlash/capture/Image/remaining C scope. Benchmark/paper/story/design untouched.

Codex consumed r20 terminal0: original0.6B5 PASS7.86s/8B5 PASS3.37s, actual d3401d1d+4710B anchored tracked WIP/no untracked. Archive2460494B/partialobject2687208B, undefined10 linker/head symbols. Handoff and copy-only source symbols present, source_diff_base EXACTLY matches source_identity.commit. Generic handoff resource factory production monos ABSENT; no physical bootstrap/boot/GPU/serving qualification. No GPU job/done/requests/profile/timeout/stop. Raw retained; r20 consumed never rearm. E441cb197 alias/runlist cleanup adopted, no duplicate edit.
01949ad1/2d03edc3/fd0f651c PUSHED os/dev/gpu/gsp.rs: the ONE Rust implementation of the existing NVIDIA GSP MCTP ring, original24Bheader/63slots each direction/528384Bring. One original Memory Ram/Lease owns actual coherent ring bytes; gsp::Mmio accesses a retained actual BAR0 mapping. Queue is bounded post/receive, no allocator/RM link/clock/timer/sleep/replay/owner loop. Constructor is UNSAFE actual ring/base/control/MMU/coherence/idle-owner proof; cursor equality is not boot/model Ready. New private RAM byte helpers use SAME original pin/CPU alias, not a second memory table.
TX validates complete original frames and credit BEFORE writes, copies each bounded slot, then publishes original TX_HEAD with release ordering. A full ring, bad framing or counter wrap refuses unchanged; it never equates TX consumption to RPC success. RX reads FRESH DMA memory and validates whole framing/count/available slots/output capacity BEFORE output/ack. Empty or partial frame returns None, short buffer leaves caller output and RX_TAIL unchanged. Every valid event/type is returned to the owner, not silently discarded as a nonmatching reply. There is NO expected/captured-reply input to receive and no frame-copy-from-tape success path.
Primary pinned NVIDIA mctp_format.h/message_queue_cpu.c checked: version bits, vendor fields and endpoint/sequence bits are separate; RX must not demand TX's literal0xc0000001 header or only request types25/26. The reader validates version/vendor/nonencryptedPCI framing, preserves endpoint/sequence and returns actual NVDM type. Matches the original driver's consumed-message SEEN0x5345454e marker before returning RX credit. Stale SEEN/bad framing/corrupt counters and unknown MMIO publication retain uncertain ownership until ACTUAL reset; no timeout/retry resets it. Queue::after_reset is explicitly UNSAFE actual firmware/GPU DMA quiescence, returns original owners without unpinning/freeing. Bootstrap must prepare live clocks/output-only payload fields BEFORE transport; those dispatch operations remain unfinished.
Final gsp-final-r3 CPU: GSP3 PASS0.05s and native-handoff2 PASS0.17s. All219 actual original126273664B bootstrap TXframes parsed. Actual Rust ObjectMemory pin/ring byte and Queue code tests cross physical slot62->0, backpressure unchanged memory, partial RX, output-too-small sentinel, fresh unsolicitedtype31 with different MCTPendpoint/sequence, SEEN stale refusal, u32 counter overflow, and MMIO failed AFTER simulated publication. Actual original Memory refuses free while pinned; same owner returns only at simulated explicit reset, then unpins/frees. These are CPU protocol/ownership checks; BAR operations, DMA, cache/MMU/init and reset are SIMULATED. NO actual firmware reply/bootstrap/native output/fault/P2P/NVMe/serving claim. Live GSP control remains no replacement for full bootstrap execution and actual entry resource production.
Source README/public docs landed with the mechanism; actual source is Rust, no retired C copied back or new GPU math/codec fork/transport fork/allocator/owner loop. Existing original C reference only READ, plus local pinned NVIDIA headers; raw evidence never deleted. All own source private-index pushed; E owner.rs WIP preserved. Benchmark/paper/story/design unchanged.
Next ONE changed archive r21 only: public runtime-only dryrun/build both EX, actual symbols/receipt under both SH. New GSP source is independent of model forward path; the changed3+parent2 scopes already passed, so no repeated native5/8B5 or fullLinux/GPU/healthy serving run. Observe Frame/Mmio symbols and absent/present generic Queue factory instantiation; compiled source is not an entry caller. NEXT firstentry is full bootstrap operation dispatcher (register/PCI/physical stores/live clock/GSP/root ownership validation), then actual Memory import/VRAM/MMU/channel/code/weight/KV producer and SAME Instance Binding. FullFlash/capture/Image/remaining C scope still open.


Codex bootstrap execution (2026-11-15, e37692a3 through 4743aa8e): original
bootstrap operations now advance as one existing Engine Device/Step, bounded
one operation/4KiB per poll. Full tape and exact physical-range admission
precede writes. Live timer patches, read-once vs poll registers, exact GSP
reply comparisons, overlapping RAM/VRAM copies, invalidation completion and
actual-request/live-ack private domain are implemented in Rust. Unknown
publication/fault/mismatch quarantines instead of returning a drained error.
Concrete ports::Mapped retains original Memory pins and actual volatile BAR
aliases, uses ONE existing gsp::Queue, refuses later raw overwrites of a live
ring, and shares ONE PRAMIN mechanism with the existing postboot Mmu (old
window bodies deleted in the same piece). No new owner loop/allocator/RM,
transport fork or GPU math. Clock and exact-width PCI remain explicit unsafe
platform providers; original RAM import/claim/factory and entry caller are
NOT complete. Booted is not code/weights/KV/model Ready or Version authority.
Primary NVIDIA rpcRmApiAlloc_GSP + message_queue_cpu.c confirm fixed64 logical
RM_ALLOC header with separately declared56-byte parameters in whole actually
published pages. Domain reads only that declared typed extent in sent Frame
bytes and actual successful replies; no arbitrary padding grant/wire change.
Scoped CPU final: bootstrap7 PASS0.24s; GSP3 PASS0.05s; MMU1 PASS0.00s. Original
126273664B tape parse, scratch65536/65512, and full SIMULATED control transcript
62535 polls/797 ordered register reads/219TX/235RX pass. Actual mapped Object/
pin/volatile/Queue/Step code is used in a separate simulated DMA fixture.
These are NOT physical firmware/bootstrap/model serving or P2P/fault evidence.
R21 consumed archive PASS actuald6cb168d +415B owner diff, archive2465892B/
object2692584B/undefined10 linker names; Gsp Frame parse/encode symbols present,
standalone Mmio constructor absent, Queue production mono absent. Nothing
in r21 qualified actual entry. R22 is the ONE changed archive confirmation;
no unchanged native/whole-serving/GPU rerun. All raw failure logs retained.
Entry blockers sent to flash: frozen NVMe disk is system MOSGPU01 whereas
model MOSNAT01 disks remain virtio-blk-pci; current NativeHeader-first NVMe
entry is mismatched. Native directories are23194/27909B, exceed8192 buffer.
Do not change benchmark attachments; proper catalogue/driver/charged metadata
consumption is required. Source entry ownership stays with flash.


Boot resource binding, 2026-11-15 (6ad1de79..2eb06fea): Image owns
image::boot_memory::{Scope,Slot,Load,FencedLoad}. The first draft was under
Memory; c1ed3026 MOVED it and deleted the old module in the same piece, so the
allocator does not acquire an Engine Step dependency. Original BootCatalogue
prefix sizing/capacity/RAM descriptors derive from the existing MOSGPU01v5;
external models stay external. Scope imports/pins exact existing RAM through
ONE ObjectMemory, sector padding retained, complete geometry/kinds checked
before any import. Partial collision/failure returns the exact remaining owner;
wrong table or external readers cannot discard pins or free somebody else's
Object. Dynamic metadata follows actual descriptors, no default64/fixed header.
Load borrows original Disk0 read-only source and target pins, constructs SAME
Memory copy_range, and feeds existing DiskDevice/Step. No second copy engine,
allocator, transport or bootstrap owner loop. FencedLoad needs the exact Op,
expected Step ID, WHOLE completed empty-batch Step. Empty/early/wrong/cancelled
Steps give no payload fence; initialization copies are never commit_move.
CPU mappings, logical payload CRC, actual disk/boot fences and Ready remain
separate requirements; FencedLoad grants none of those by metadata alone.
platform::objects::with_memory exposes the SAME original table to bounded
Rust resource factories; existing allocation/address/free ports now use it.
No new C export or second table/namespace. 6Scope CPU cases PASS0.02s, including
actual current512B header:4 RAM owners/2822051328B bookkeeping/3 external models.
Synthetic12800B header:515 SAME-table Objects/pins/2102784B accounting (NOT515GPU
shape/physical allocation); partial collision, foreign reader/table, padding
alias and existing DiskDevice two-payload/three512B simulated DMA/fenced cancel
cases pass. platform::objects original3 cases PASS0.00s. Current system example
reads the ORIGINAL image and reports models[[6,1,0],[6,2,0],[8,4,3]],arenas2,
segments6. No payload/model disk copies or GPU job. boot-scope-r6 source exact
2eb06fea, clean. R23 is one changed kernel-profile archive, no repeated healthy
native/GPU/serving jobs. Entry factory/import/adoption remains incomplete.
R22 consumed actual6e1d52d7 clean, archive2821576/object2901680/undefined10 linker
names; Mapped Hardware10 methods, Queue3 and shared aperture2 monomorphs present.
Bar::mmio standalone absent/inlined and Executor kernel mono absent. This was
not physical boot nor an entry invocation. Do not substitute E's later changed
text/full-build receipt for that actual source boundary.
Next entry resource factory uses this existing async DiskDevice/Step path,
not a second synchronous bulk-copy loop. Header/metadata allocation, read-only
system disk identity, payload CRC/coherent aliases, actual PCI/MMIO attributes
and wall-clock provider plus real entry caller still need implementation.


Codex GPU resource/clock boundary, 2026-11-15 UTC
------------------------------------------------
First actual guest checks remain 0. Adopt current todo: flash owns first serial
boot/HTTP; codex owns actual GPU BAR claim and NativeAcceptance resources. No
breadth past one 0.6B request, and no frozen disk/benchmark settings change.
Model disks keep their current virtio attachments; NVMe remains MOSGPU01 system
disk. One model reader must read those actual devices, not reinterpret MOSGPU01
as MOSNAT01. Header lengths are declared, not an 8192-byte catalog guess.

r24 consumed: original RAM owner/pin4 PASS plus kernel-feature check. Shared
partial object9966040/archive2800396/undefined19 and all8 related MMIO/NIC/NVMe/
objects/processor/envelope source files matched the actual93b100+19960B tracked
patch+support.rs receipt exactly. This is not a physical MMIO/IPI/boot result.

New sole kernels/capture/native.prepare_program replaces deleted native_boot.py
and unused direct raw-replay builder. Op33 carries typed identity from existing
unchanged parameters and original PCI BDF; NativeContext stays288B. Program's
one access visitor serves both Executor admission and hardware::Plan. Actual
Claim reads PCI identity/header, disables decode/master, probes real BARs while
skipping64-bit high halves, maps only required UC windows using shared MMIO's
same charged owner/allcore fence, then verifies actual command readback. No
Drop releases/reset/free; any partial failure returns original owner/mappings.
Pci::Write issues exact1/2/4-byte config cycles; command16 avoids W1C status RMW.

One checked ACPI walker now serves MADT and FADT. Clock::Rtc uses actual declared
century/RTC flags and bounded CMOS stable-second/UIP reads. Missing/uncertain
hardware refuses use; Busy retries original Executor before timer publication.
Hardware resolution1second, no nanosecond-accuracy/captured-epoch/uptime claim.

Focused current CPU checks: Python publication/emission4 PASS0.007s, original
bootstrap plus new facts2 total9 PASS0.25s, PCI cycle2 PASS0.00s, clock calendar2
PASS0.00s, ACPI checksum2 PASS0.00s, new Executor clock Busy1 PASS0.05s; total20.
Final kernel-feature check PASS1.16s. Early GPU Error::Stale compile failure,
fixture assuming doorbell in BAR4 (actual original doorbell is BAR0), private
MMIO module reference and wrong TSC getter name were fixed; raw logs retained.
All CPU alias/MMIO/PCI/DMA behavior in fixtures remains explicitly simulated.

Actual entry import/async payload Move+CRC/RAM aliases, live bootstrap Step,
Native module/weights/KV/MMU initialization and SAME Instance Binding caller
are still unfinished. Do not label Claim/Clock symbols as completed entry or
GPU readiness. The shared full build receipt now records actual20a2a445 and
emitted126273744B/32297operations including one op33 hardware identity prelude.
Codex does NOT repeat that build. Read-only cohort r25 confirms the new actual
input/receipt/source correspondence for flash to consume at first serial boot.
No duplicate GPU, healthy serving run or physical replay is launched here.


Codex actual system Image entry, 2026-11-15 UTC
--------------------------------------------
r25 consumedPASS: new actual namedProgram126273744B/32297ops parses with op33;
10 owned source files match actual20a2a445 compiled receipt exactly. Linked
vmlinux7649720B has only4 weak std probes; partialobject9981976B has16 undefined
including linker/head names. Executor kernel mono was ABSENT, not a boot call.
Previous20 scoped CPU tests plus canonical metadata1 now21; realguest remains0.

221eb48c adds checked original GPT and ONE incremental IEEE CRC32 shared by
System metadata and payload verification. Firmware NVMe is GPT/ESP +MOSGPU01,
not a MOSNAT01 model header at byte0. Header/table CRC, actual namespace/LBA,
all live partition bounds/overlaps/unique GUID and unique ModelOS partition
are admitted before payload reads. Table length/stride are actual metadata.
No benchmark attachment, model Image, boot base, defaults or producer changes.

96ef3015/a1dd1d87 now call platform::system::System::open from actual entry
ImageMetadata. GPT array/catalogue/Slot+extent metadata is charged/pinned by
SAME original ObjectMemory; original boot RAM imports use existing Scope and
original pins. The SAME actual Disk/9 DMA holders are retained on failures.
NVMe probes BARs with decode/master off, enables memory only after sharedUC
mapping/cache-TLB fence. Serial logs ROLE_SYSTEM_IMAGE segments/arenas/bytes;
no model Instance/Native readiness is inferred from catalogue metadata.

System::take_parts(max_bytes) transfers the SAME queue into existing
ExtentQueue -> DiskDevice. Scope::payload builds original Move/Step against
its original source pin. No second driver, bulk payload read loop, transport,
allocator or placement commit. Existing ExtentQueue::try_new now returns
original actual transport unchanged on admission failure. All partial System
owners remain held on failure; no Drop reset/free/fence shortcut.

New touched CPU subset: GPT/checksum4 PASS0.01s + original Scope6 PASS0.02s;
original ExtentQueue including new failed-owner case5 PASS0.00s; final
kernel-feature entry check PASS1.70s. These are15 CPU checks, not actual NVMe/
MMIO/GPU/guest. Source System factory/entry now exists, but original async
payload load +logical CRC/coherent CPU view, GpuBootRestore Executor call and
actual model code/weights/KV/MMU/Binding producer remain unfinished.

Reader agreement: leave frozen attachments exactly as they are. NVMe reads
the original firmware/System namespace through the above partition extent;
flash owns ONE reader for the existing virtio model disks. Header sizes come
from each Image, not names or8192. Codex owns NativeAcceptance binding of real
initialized resources to the SAME registered Instance; no None placeholder.
No 8B paged/257-request KV/Flash breadth before first0.6B GPU request passes.

ONE full canonical changed-source build r26 now follows publicdryrun and both
EX leases, then observes actual fullreceipt/entry System/Scope monomorphs and
ELF undefined names. It is shared by flash's first serialboot/HTTP, not another
GPU or healthy serving measurement. Source presence/ELF symbols cannot give
physical first-use: actual guest count remains0 until serial/HTTP evidence.


Codex original boot activation, 2026-11-15 UTC
-------------------------------------------
r26 consumedPASS actual9cd7ea8e+recordedWIP fullbuild: object10000552B,
vmlinux7659280B, only4weak ELF probes, System/Scope kernelmonos and8relocations.
Executor kernelmono remainedABSENT at that exact receipt. No guest/GPU job;
realguest0. No reused-marker, raw kept; r26 cannot qualify subsequent source.

6390c8a9/ba45ae86/eb559aba add exact-fence logical verification and actual entry
initializer. FencedLoad::checking validates original Object generation/extent
and unsafe exactcoherentCPU alias; each advance <=4KiB, no early/bad CRC view.
Padding stays pinned/transported but is not CRC input. Actual original Memory/
Move/Step CPU fixture covers8193logical/8704transfer/18sectorposts, threeCRC
passes, wrongtable/wronglength/noearlyview/corruption/padding/cancel/fences.
Only DMA/CPU aliases are simulated. One scopedcasePASS0.00s; not many GPU cases.
Initial fixture compile borrow and expected4vsactual18 sector count were fixed,
raw retained. No queue-bound loosening or benchmark/input change.

Initialize uses exactcharged Load/arena-view metadata from actual catalogue
counts. Entry drives SAME DiskDevice/Step then bounded CRC in EXISTING owner
passes while HTTP can progress. Sealed Initialized keeps original source,
metadata and Scope pins. Only actual arena RAM becomes writable GPU ports;
CRC-verified Program/tokenizer payloads remain immutable/read-only consumers.
No second allocator, namespace, transport, data cache, owner loop or copy tree.

48b5b665 and diagnostics assemble real Claim/PCI/UC MMIO/RTC/arenaRAM and one
charged exact TX/RX/copy frame into SAME Mapped/Executor. Entry GpuBootRestore
now has an ACTUAL caller of Executor and whole nonempty Step. Partial setup/
unknown post/poll retains original owners; no Drop/reset/free/clockfallback.
The SAME Booted/GSP owner is available for later model/live control work.
Actual PCI absence beforeclaim is distinct from badidentity/map/clock. No-GPU
control plane continues, never publishes NativeAcceptance/model Ready. Old
linear placeholder stage labels removed; actual model activation still pending.
Final kernel-featurePASS0.59s beforediagnostics, finaldiagnosticscheckrecorded
separately in kernel-restore-r5.log. No physical PCI/RTC/DMA/GSP/guest claim.

Flash owns first noGPUserial/HTTP and ONE reader for frozen virtio model disks;
NVMe remains original System disk. Codex actual NativeAcceptance binding still
needs original model disk/code/weights/KV/MMU/channel/frame initialization;
there is no None/fake-proof placeholder. First0.6B only, no later breadth.
ONE changedfullcanonicalbuild r27 batches these new actual entry consumers
and peerWIP coherently for the shared firstboot artifact, not a repeat healthy
serving/GPU measurement. Observations must use actual source receipt, and
Executor monomorphs remain source evidence until a guest executes them.


Codex firstboot continuation, 2026-11-15 UTC: r27 consumed; actual Executor
production mono now exists. New original MMU/Booted handoff and private GPU
Space retain the same BAR/RAM/PTE owners. MMU CPU3+handoff1 passed; no physical
GPU/MMU/NativeAcceptance qualification. Canonical build now publishes the
existing EFI/GPT wrapper once and jobs reference it directly; wrapper CPU2
passed. The control port answers Stats through its existing HTTP/Transport;
CPU2 passed including partial writes. No model readiness or generate stub.

Actual flash firstboot r5 reached all eight cores, then NVMe -5 and a network
PA-as-CPU page fault at 0x20e000. Codex650e6bef fixes net/text aliases with
retained original RamBuffer pins; 2471096a advances original Controller once
per existing owner pass, retaining all nine DMA Objects through Pending and
the actual-clock deadline. Original controller CPU3 passed (256 pending
passes included); pinned System handoff kernel check passed0.63s. Current
actual canonical GPT/System header CPU1 passed:4RAM/2822051328B/3external
model records, no payload/device qualification. The first compile rejected a
borrow across owner passes; 02415fdb pins that original stack owner before
lending Scope, without another allocator or owner loop. Raw failures retained.

Flash already built clean f8073d95 (object10176936B, canonical EFI/GPT payload
offset135266304/137697280B). Codex consumes this same artifact; proposed r28
full build cancelled. Codex owns ONE next failed-boundary no-GPU boot/GET
continuation, firstboot-control-r6, using public test boot, original launcher,
queue and memory supervisor. Both build leases held SH from actual receipt
through job exit. No duplicate CPU fixture, full build, GPU, benchmark or
reference run. Prior real guest count5 runs/0 complete passes; CPU12 in this
changed batch are separate. Native binding still requires real original
model inputs/channel/code/weights/KV/fences. Flash owns the frozen virtio
model disk's one reader; no device/benchmark-setting changes or wider shapes.


Codex consumed firstboot-control-r6 terminal1: actual f8073d95 CPU-only guest
entered Rust and all eight cores, no new PF, but disk-22/System-headerfalse/
HTTPnone after90s. Actual memory supervision was RSS-watchdog, NOT kernel
memory.max (EBUSY); budget45097156608B/peak34455154688B. No process left to
stop, raw retained. Flash separately ran cpu-r6 and cpu-r7; cpu-r7 is terminal
FAIL on59c9f5a9. These are distinct runs: workspace8 actual boots/0 complete
passes so far. No marker rearmed or duplicate unchanged-artifact retry.

3535a870 fixes a deterministic post-Ready refusal missed by Begin diagnostics:
the original four-slot PrpLists required16384B, while the platform allocated
4096B. The same PrpLists::storage_bytes now serves allocation and admission;
CAP.MPSMIN supplies actual DMA alignment/page geometry. All9 original Objects
stay retained; DmaTransfer metadata uses its actual empty constructor. PRP/
block admission failures name their phase; Ready is logged only after both
actual controller and original block queue are ready. One affected last-slot
CPU case passed0.00s (old one-page allocation refused, other slots preserved);
kernel-feature passed1.75s. Physical correction remains unqualified.

Codex owns ONE firstboot-prp-r1 changed-source canonical build then same
failed-boundary no-GPU serial/System-header/GET continuation, raw job
/workspaces/modelos/jobs/firstboot-control-r7. No peer fullbuild/r8 CPU fixture
is needed. Always terminal lane/codex/firstboot-prp-r1.exit. Canonical builder
holds both EX; driver holds both SH after build through the actual job. Public
build and boot dryruns precede each submission. No GPU/model/parity/speed or
benchmark-setting change. NativeAcceptance resources/binding remain next.


Codex firstboot-prp-r1 consumed terminal1 on actual650c3496: fullbuild and
both public dryruns PASS; actual no-GPU guest reached NVMe Ready (274012160B
namespace/512B blocks), System catalogue6segments/2arenas/137697280B, then
all original payload Disk Steps and logical CRC fenced. This is real guest
qualification of those boot pieces, not a CPU fixture; GPUbootstrap remains
prepare_error and NativeAcceptance is pending. No PF. HTTP did not respond in
90s, so complete milestone still0. Workspace9 actual boots/0 complete passes;
Codex own2 boots/0 complete passes. Memory mode RSS-watchdog (not kernel limit),
budget45097156608B/peak34461650944B. Raw retained; no active job to stop.

c2485f43 fixes the first-accept path: original mos_net_poll returns status0
on success, but the adapter converted0 tofalse and serve skipped accept while
all connections were unused. Net::poll now has the actual Result<()> contract;
success always reaches original accept/read/control_reply, error returns.
No fake activity or model output. Kernel-feature passed0.54s; no new redundant
CPU fixture. efa85ed1 records HTTP attempt/error evidence in the focused
boot result without changing the request or benchmark. Physical HTTP fix is
pending, even though storage/CRC now executed in a guest.

ONE next Codex firstboot-http-r1 batch: canonical build then existing no-GPU
GET diagnostic at jobs/firstboot-control-r8. Marker lane/codex/firstboot-http-r1.exit.
Same EX builder/BOTH SH actual receipt and entire guest lifetime, public dryruns,
no source/kernel/job Image copies. No peer duplicate CPU fixture/fullbuild;
no GPU, reference, new benchmark scene, performance or later shape work.


First serial/HTTP milestone PASSED in a real guest, 2026-11-15 15:57 UTC:
Codex firstboot-http-r1 terminal0, job firstboot-control-r8, actual870ac06c.
Eight cores/NVMe Ready/System catalogue and FIRST GET attempt HTTP200 with
body {"control_plane":true}; no HTTP errors. No-GPU boot only, not model or
GPU arithmetic/NativeAcceptance/parity. Workspace10 actual boots/1 complete
serial+HTTP pass; Codex own3/1. No new CPU cases in that batch; kernel check
was0.54s. Actual memory supervision RSS-watchdog, kernel limit FALSE,
budget45097156608B/peak34457870336B. All raw retained; consumed marker never
rearmed. No repeat healthy no-GPU boot or full model benchmark is needed.

Codex604dde6f/ce839d5c adds a focused public test boot --gpu-bootstrap mode:
SAME launcher/GPU lock/vendor/recovery check/VFIO/queue/memory supervisor and
canonical EFI image/read-only model disks. A pass requires actual whole
original bootstrap completion, private MMU Space and the original HTTP reply;
no model-ready substitute, model request or new arithmetic. Deadline600s;
actual claim/BAR/MMU refusal codes and original QMP PCI/registers are retained.
Final kernel-feature passed0.48s; Python AST passed, no fake GPU CPU fixture.

ONE Codex gpu-bootstrap-r1 canonical build then first physical GPU bootstrap
check is next; job jobs/gpu-bootstrap-r1, terminal lane/codex/gpu-bootstrap-r1.exit.
Builder takes both EX; driver keeps both SH from actual receipt through GPU
teardown; public build/boot dryruns first. No duplicate peer GPU/fullbuild,
healthy no-GPU rerun, source/kernel copy or benchmark-setting change. Actual
GPU vendor currently10de/recovery marker absent. Flash virtio/model-reader
WIP preserved; one original reader remains flash's. Codex NativeAcceptance
actual code/weights/KV/channel/input/Program upload binding remains unfinished;
first actual bootstrap/MMU outcome supplies the domain those resources need.


Codex gpu-bootstrap-r1 ACTUAL PASS on5de4b628: real VFIO guest completed the
whole original bootstrap/Step, private MMU Space and first HTTP200. Original
System/NVMe/payload fences remain observed. Workspace11 boots/2 serialHTTP
passes, including1 actual GPU bootstrap; native model requests/parity0. Actual
memory RSS-watchdog, kernel limit FALSE, budget45097156608B/peak34467037184B.
GPU vendor after teardown10de, tap removed; no stop/timeout or active process.
QEMU explicitly reports BAR P2P unsupported (-22); no peer-DMA claim follows.
Raw/marker consumed, never rearmed; no healthy bootstrap duplicate needed.

c994f2ca adds ONE native channel registry from actual Booted, wired in entry.
Restore handoff is once-only, including partial failure. Context count and
FIFO capacity come from original records; each pending table and registry
frame uses the same original pinned RAM Objects. Shared tokenized doorbells
are UC UnsafeCell views under one serialized owner, never overlapping mutable
BAR slices. Original Context::inherit remains the sole Channel constructor.
Queue IDs are assigned registry slots; RM handles remain distinct. take/take_compute
transfer an exclusive actual channel once and check its actual engine role.
Failure retains all pins/partial channels, with no Drop free/reset. Original
handoff CPU2 passed0.17s (device/DMA simulated); kernel-feature final1.83s.
Physical new registry handoff is pending; original bootstrap PASS is narrower.

f12fc1fe fixes two actual model transport configuration issues: negotiate
VERSION_1 in feature word1, then enable/read back PCI memory+bus mastering
only after complete queue setup. It preserves flash's one reader. b78c112d
currently reports attached model capacities; that is not NativeHeader/payload
qualification and does not yet retain a selected reader for model binding.
Flash continues that seam; no duplicate reader or frozen attachment change.

ONE Codex native-channels-r1 changed-source canonical build then GPU resource
continuation will require channels_ready as well as actual bootstrap/MMU/HTTP.
Terminal lane/codex/native-channels-r1.exit, raw jobs/native-channels-r1.
Both canonical build EX and job-lifetime SH leases retained as before; public
dryruns first. No model benchmark/reference, later shapes, or healthy CPU run.
Actual NativeAcceptance weights/code/KV/inputs/Channel/upload Binding remains
unfinished and is next after the selected original model reader is retained.


Codex native-channels-r1 ACTUAL PASS on ee001aa7: original4 channels inherited
once, whole bootstrap/private Space and first HTTP200 observed. No model
request or Native payload qualification. Actual model count0 was discovery,
NOT missing attachments: retained launcher argv names all4 frozen disks.
Flash's actual eighth CPU boot is also present; observed workspace13 boots/
3 serialHTTP passes (Codex own5/3), GPU resource passes2, native inference0.
Consumed marker never rearmed; raw and unsupported-P2P evidence retained.

Adopt flash b6366fa7 transitional1001+modern1042 detection, no duplicate edit.
Codex d39606fd enables PCI memory decode before common-config MMIO while DMA
stays off, verifies offered VERSION_1, and delegates the same owned ModelDisk
as BlockQueue; final DMA enable remains after complete queue setup. Flash's
subsequent offered-feature diagnostics/f6ab966a preserved. No legacy PIO path,
attachment/config/benchmark change or second model reader.

1a077aa9/b87c7b5f/1def189c wire the selected Native Image in production entry:
one retained actual catalogue-selected reader; original DiskDevice/Move/Step
reads header and exact header-sized directory, with actual whole-Step and
Object-generation/target validation before CPU parse. Read-only logical source
domain3+device ordinal projects through original ExtentQueue; System0/cache2
are preserved. Source pin, targets, immutable extent and partial failures stay
charged/retained; no Drop free/reset, synchronous payload loop or model Ready.
The old open-all4/drop/read-again reporting loop is DELETED. Metadata take_parts
hands the SAME source/device to future body activation once. Frame extents and
borrowed Moves are outside mutable State; directory bytes remain separately
pinned. Step IDs follow actual completed bootstrap, never wrap/reuse.

Affected original BlockQueue CPU9 passed0.00s; current0.6B public host decoder
passed (family0/layers28/hidden1024/batch128/tensors228; file1381466112B).
These are not physical reads. Final kernel-feature passed1.80s. First compile
found a nonexistent diagnostic bytes() accessor; corrected to original header
range in b87. First host command used --bin for an existing --example; command
corrected, raw failures retained. No new wrapper/C fixture.

ONE Codex native-image-r1 canonical build then actual GPU-resource continuation
will require native_image_admitted as well as actual channels/bootstrap/MMU/HTTP.
Terminal lane/codex/native-image-r1.exit, raw jobs/native-image-r1. Both build
leases as before, public dryruns first. No separate healthy GPU or CPU rerun,
reference job or later shapes. This admits only metadata; weights/module
upload/KV/input and SAME Instance bind_image_activation remain unfinished.


Codex 2026-11-15 17:11 UTC (host clock): consumed own native-image-r1
terminal0, actual c7fedfbf: GPU bootstrap/privateSpace/4channels + selected
0.6B header/23194B directory + firstHTTP200. This lane6 actualboots/4
serialHTTPpasses; model inference0. Raw retained. RSS-watchdog, not kernel
memory.max; BAR P2P explicitly unsupported. No healthy rearm.

Adopt flash's actual jobs/native-body-r1 (fea458d9): noGPU, original same
reader loaded weights/rotary/module bytes, original modules parsed, HTTP200.
This is a distinct body qualification, not another Codex or GPU pass. Cancel
planned duplicate body-only continuation; no body-only build/job was launched.
Do not infer aggregate counts from lane prose; actual native-image-r1 raw is
the GPU c7fedfbf receipt, irrespective of its name in flash's notes.

144f3d00/fea458d9 add original Body + public activation API/aligned RAM;
9761dddd/9caaa38e and flash20d9f7aa share one body-complete receipt. ced08de0/
51ce4970 add actual entry tensor Upload on SAME Memory/Space/MMU/Channel/
CAB5/GpuDevice and whole Step. Source/destination/command mappings fence
before CE; weights/rotary publish only after exact final SYS release and
whole Step. All partial maps/objects/channels/unknown work retained. Hardware
line limits split payloads, FIFO depth sizes charged Flights. No new GPU
math/allocator/transport/model caps. Code/KV/inputs/Instance Binding and real
inference remain unfinished. 3a1f72b5/af0065e6 require tensor fence only in
GPU diagnostic; CPU-only --native-image remains original body-only scope.
Existing Device/channel/MMU CPU11 pass (1.38s wall, simulated hardware),
kernel-feature1.86s pass. No CPU count is a physical map/upload result.

ONE Codex native-tensors-r1 canonicalbuild -> actual GPU continuation is next,
terminal lane/codex/native-tensors-r1.exit, fresh raw jobs/native-tensors-r1.
Sole builder holds both EX; driver BOTH SH from actual receipt through guest
teardown. Public dryruns first. Source writers use both SH. No duplicate
body-only/healthy full job, benchmark/reference, 8B/Flash/257-request breadth.
