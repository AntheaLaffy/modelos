# todo sections superseded by 11-15

Moved out of `docs/todo.md` at 14:00 UTC on 11-15 (quote 304: old things that mislead are taken out). Later sections of the todo and the architecture reviews replace them. Kept for reference only.

## Lanes since 19:10 UTC on 11-14
- The local Codex login reached 96%, so `dma` stops after its running turn (operator: "本地可以用到剩下 5%"). **B passes to `flash` (omp)**, together with dma's part of the code. It starts from the handover at the end of `ws/dma/cont.md`. The first target is the prompt pass in `prefill.c`: its per-layer host posts and waits (see "After the 21 UTC audit").
- `codex` and `kv` run in the Workspace on the cluster Codex login (yusen356) since 18:25 and 18:37, in fresh sessions from `ws/<lane>/brief.md`.

## Merging lanes and the repository layout (10:15 UTC on 11-14, quote 272)
The operator: "我觉得要不要合并一下? 另外代码库的组织结构要不要整理?"

**No merge.** The four pieces A/D, B, C and E land in four different parts of the target layout below. Lanes touched each other's work in three spots only: `serve/offload/model.c`, `serve/core/engine.c` and the build. They meet there because the Flash code was laid out by model (`serve/offload`), while the rest of the repository is laid out by lane history. The two C files get split by function, and the build learns to find modules by itself. After that, the coordinator checks the commits each hour. If `kv` and `dma` still keep changing the same files, `kv` merges into `dma`.

**Yes, the layout is reorganized**, to the target layout in `docs/engineering.md`, where every part is named for what it is. Each lane moves its own code into the directories below:

| Lane | Target directories |
|---|---|
| `codex` | `os/image` (Image, Programs, activation, binding); `models/<architecture>` and `models/catalog/`; `kernels/`; in `os/dev/gpu`, page tables and large pages; the build |
| `dma` | `os/engine` (Request, Job, Step, Op, Instance registry, the owner loop), except `os/engine/policy`; in `os/dev/gpu`, semaphores, copy engines, runlists and doorbells |
| `kv` | `os/mem` (model objects, versioned state, Commit, the prefix cache, tiers, placement, `Move`); `os/dev/disk` (NVMe, BAR with peer-to-peer); in `os/dev/gpu`, replayable faults and access counters |
| `flash` | `os/engine/policy`; `os/platform` and `os/boot` (cores, UMWAIT); `os/server`; `eval/` (bench, baselines, Step replay, tables); the test framework in `tests/`; READMEs and `docs/` except the coordinator's files |

How the moves happen:
- **One directory per commit**, with `git mv` so that history follows. A directory moves only after its code is committed and builds (`docs/engineering.md`: "No big-bang rename while three lanes share the tree").
- **A lane moves its own code**, at the time it lands that code in Rust. So the move costs no extra round.
- **The first move belongs to `dma`.** It splits `serve/offload/model.c` and `serve/core/engine.c` by function:
  - the owner loop and the Step go to `os/engine` (`dma`);
  - state and checkpoints go to `os/mem` (`kv`);
  - Image and Program parts go to `os/image` (`codex`);
  - policy calls go to `os/engine/policy` (`flash`).

  It writes the new paths in COORDINATION.md. Other lanes keep changing those two files as they need.
- **`codex` makes the build find modules by directory**, so that a move needs no edit to a build script.
- **The ownership table above names today's paths.** It follows the files as they move.

**Clutter and duplicated modules (quotes 281 and 282: "代码文件夹组织和低耦合也要做, 减少无意义的代码混乱或者模块重复, 确保设计良好合理").** Each lane cuts its code to the coupling rules in `docs/engineering.md` ("Low coupling, one module per function") as it moves it. The table lists the duplicates found in the tree on 11-14, from file names and line counts. The owning lane checks each one, and merges or deletes:

| Duplicate or clutter | Where it is today | Becomes | Lane |
|---|---|---|---|
| Four owner loops, where the design has one owner core | `serve/core/engine.c`, `serve/offload/model.c`, `serve/engine/native-owner.c`, `serve/engine/native-vllm-owner.c` | One owner loop in `os/engine`. The native Qwen path moves onto it | `dma` (the loop), `codex` (the native Qwen path) |
| Three memory and placement modules | `serve/memory/` (C), `serve/core/src/memory.rs` and `objects.rs`, `os/mem` | `os/mem` | `kv` |
| Three policy places | `serve/memory/policy.c`, `serve/core/idle-policy.h`, `os/engine/policy` | `os/engine/policy` | `flash` |
| Image code in four places | `os/image` (Rust), `serve/engine/native-image*`, `serve/core/image.h` and `strata-image.c`, `serve/image/*.py` | `os/image` at run time, one build-time tool | `codex` |
| Runtime files named after another engine | `serve/core/strata-*.c` (about ten files), `serve/engine/native-vllm-*` | Named for what each does, in its module | Each file's owner |
| GPU code over four directories | `serve/gpu-native`, `serve/gpu-l1`, `serve/hw`, `serve/engine` | `os/dev/gpu` plus `kernels/` | `dma`, `codex`, `kv` by mechanism |
| Two HTTP and tokenizer paths | `os/server/http-owner.c`, `os/server/text/` | `os/server` | `flash` |
| Old bench scripts beside the one entry point | `serve/perf/` (13 files, now `eval/workers/`) | `eval/`; evidence that `results/` cites is kept | `flash` |
| Capture tools in three places | `serve/kernels/`, `serve/gpu-l1/production` and `generic`, `bootstrap/` | One capture tool | `codex` |


## Landing the architecture (08:00 UTC on 11-14, quote 265)
The operator: "你去吧这些架构都落地, 我们说的这些也都用上, 所有 lane 转去落地, 确保只有一个 代码. 按照良好的开源项目的形态去做. 速度先不测试. 旧的不合理的删掉, 确保完整符合设计先."

Every lane now builds its pieces of the design until the code matches `docs/design.md`.
- **One codebase.** Each piece replaces the old path in its area, and the old path is deleted in the same change. Git history keeps it. Raw data (`results/`, jobs, captures, logs) is never deleted.
- **Open-source form.** Clear module boundaries, a README per top-level directory, tests next to the code, no dead code, no copies, no ad hoc scripts in the tree.
- **The runtime core is Rust wherever possible** (quote 268: "运行时核心是 Rust 尽可能 rust"). Each piece is written in Rust and deletes the C it replaces in its area. Today the runtime in `serve/` is about 30k lines of Rust and 27k of C: `serve/offload` 7.8k C, `serve/core` 6.5k, `serve/hw` 3.6k, `serve/engine` 3.5k, `serve/platform` 2.3k, `serve/memory` 0.5k. C stays only at the Linux early-boot interface and for vendor ABI headers. Code carried from Linux unchanged, such as drivers, may stay in C, and the abstractions it brings that the design does not need are removed (quote 269). Python is for build-time tools and evaluation only.
- **No speed tests for now.** A piece is checked for function: it runs, and the output matches the reference engine. Timing waits until the design is complete.
- **Every hardware mechanism in `docs/osdi/story.md` §3.4 is supported** ("这些都要支持"). Each gets one probe that it works, then its use in the piece that owns it.

| Lane | Pieces (governing sentences in "Architecture first" below) | Mechanisms | Old code to delete in its area |
|---|---|---|---|
| `codex` (local Codex) | **A.** Models bound at activation: one build serves Qwen3-0.6B, Qwen3-8B and Flash. **D.** Any batch and prompt length through native composition | GPU large pages for weights, in the OS's GPU page tables | Compile-time model constants and per-family build paths in `serve/build.py`, `serve/image` and `serve/gpu-native`; fixed-shape compositions |
| `dma` (local Codex) | **B.** A device-driven Step: decisions and the hit and CPU split on the device, no per-layer host wait, rows as data, Programs with patch points | Device semaphores at every rendezvous; several copy engines, each on its own runlist; runlist priorities and compute preemption, so a latency-sensitive model goes ahead of batch work; direct GPFIFO doorbells | Spin waits, per-layer host loops and the probe hooks in `serve/offload` and `serve/hw` |
| `kv` (local Codex) | **C.** Versioned state and tiers: `Commit(n_keep)`, prefix reuse, checkpoints and parking across VRAM, RAM and NVMe, `Move` as a batched Op at its fence, Experts streamed from NVMe | GPU replayable page faults (KV first touch, n-gram rows); GPU access counters (KV hotness); full-VRAM BAR with NVMe peer-to-peer | Whole-state resets per request, and any second cache or offload path |
| `flash` (omp, Workspace) | **E.** Step replay on a null GPU with a cost table; the `route` and `batch` policy hooks wired; the repository in open-source form | CPU wait on a memory address (UMWAIT/MWAIT) for the owner and workers in place of interrupts and busy waits | Superseded code in `docs/perf` (195k lines), `experiments/pre-one-system`, `experiments/archive`, `serve/multi` (the design names it for removal) and other paths the design replaces. Keep evidence that `results/` cites, moved under `results/` if needed |

Designs and cross-lane changes go through COORDINATION.md. The omp lane asks a Codex lane to review a design with one line in that lane's `resume-msg.md`.

**After the 21 UTC audit on 11-14** (`audits/detour-2026-11-14T21.md`, checked by the coordinator against `os/dev/gpu/waits.rs` lines 209 to 231):
- **The "83 to 89% idle" figure was read the wrong way round.**
  - A patch-point record starts when the producer kernel's QMD release lands, and ends after the front end has taken the host's flag, just before the consumer kernel starts. So a record's length is the device waiting for the host. The gap between two records is the GPU executing kernels.
  - In `dma-head-smoke-r7` that makes 2.80 ms of 18.80 ms per decode Step (15%) device waiting for the host, and 16.00 ms (85%) execution.
  - Every record has `publication=0`, so a decode Step is one pushbuffer. Posting ahead (the ticket ring in `os/engine/graph.rs`) cannot change decode.
  - Rename `events.idle` to "execution between points", and call a point's length "device waiting for the host".
- **B starts with the prompt pass.** `prefill.c` posts and waits once per layer per prompt (49 times). That is what the design rules out ("rules out posting work per layer from the owner"), and its GPU busy share has never been measured. Put one `timestamp_pushbuffer` before and one after each prompt-pass run; `waits.rs` already uses that mechanism. One smoke job then gives the real busy share. Device-side decisions in decode come after. Owner: `flash`.
- **E's cost table** prices the execution between points, grouped by producer, consumer and rows. The records in `dma-head-smoke-r7` already hold this, at no GPU cost. Owner: `flash`.
- **A Flash reference that can catch a regression.** Run the fixed share table twice on one binary. The first run becomes the reference, and the second is compared with it. If they agree 640/640, every later HEAD is compared with that reference. If they disagree, first find the other source of nondeterminism. Two jobs. Owner: `flash`.
- **8B is reported beside vLLM's own spread.** Under the same chunking, vLLM against its own reference reaches 46/128 and 117/128 (`codex-8b-split-r3`). The split at token 11 is a tie: the top-2 logit gap is 0.0. The smoke report shows vLLM's self-agreement beside the 74/256. Token 53 counts as within the reference's own spread, unless one job that records its top-2 gap says otherwise. Owner: `codex`.
- **No new C around the owner loops that are going away.** Since 07:25, 83 of 293 commits changed `model.c`, `engine.c`, `native-owner.c` or `prefill.c`, and the runtime's C grew from 22.7k to 24.6k lines. New bindings are written on the Rust side, with C keeping only the call; no new C fixtures for `native-owner.c`. Moving the owner loop into `os/engine` is B's first item, starting with the prompt-pass loop.
- The architecture review of 21 UTC repeats the idle reading in its B section; the next review reads this paragraph.

**After the 15 UTC audit on 11-14 (`audits/detour-2026-11-14T15.md`, checked by the coordinator):**
- **Read the smoke by model.** Job `bench-smoke-head-128-1794668858074656610` (HEAD `dc3f51eb`) gave three results:
  - Qwen3-0.6B: 256/256.
  - Qwen3-8B: 74/256. Both cases split from vLLM at the same tokens in every run: token 53 (54/128) and token 11 (20/128). That is deterministic, so it is a real gap, and the 8B speed rows so far carry no output check.
  - Flash: 400/640 in this job and 569/640 in `dma-head-smoke-r7` on the same binary. The CPU and GPU Expert split follows run-time timing, so Flash moves from run to run. Strata against its own second worker reaches 352/640 (`bench/corpora/flash-sharegpt-5-128-reference.json`).

  So a smoke report gives each model's ratio and calls 9/9 "completed". In the smoke, Flash also runs once with a fixed share table (policy as data), against the previous HEAD's ModelOS output; there, a changed token points at a commit. Strata's self-agreement is shown beside its ratio. These are reports, never gates (quote 157). Owner: `flash`.
- **The 8B split, in one job.** Record the top-2 logit gap at the split tokens, or run vLLM with ModelOS's prefill chunking. Either one tells numeric noise from a bug in composition. Owner: `codex` (piece D).
- **What B can win, at no GPU cost.** Done in `51694d26`, but its idle figure was read the wrong way round; see "After the 21 UTC audit". `docs/osdi/single-model-floor.md` still shows the old 681.67 ms and the 7.65 GB copy; mark those as old. Owner: `flash`.
- **Moves and the Codex lanes.** Announce a directory move in COORDINATION.md before it happens. Skip directories where another lane has uncommitted edits. After the move, start one canonical build, so that the `.o.cmd` include paths the other lanes read are fresh again.
- **Before the local Codex quota runs out (84% at 17:10 UTC, about 95% near 19:00):**
  - each Codex lane commits its piece in a state that builds, or returns it to the last commit that builds;
  - each Codex lane ends its `cont.md` with a short handover in plain sentences: where the piece stands, and the next step.
- **Editing the Workspace tree from this machine.** A unified diff applied with `git apply --check`, then `git apply`, either lands whole or leaves the tree untouched. A string-replacing script can stop halfway. A `./modelos` subcommand that compiles one file with the canonical flags would replace the lanes' own `.o.cmd` parsers; it is a build target, not a check (owner `codex`). Both are advice.

**After the 09 UTC audit on 11-14 (`audits/detour-2026-11-14T09.md`, checked by the coordinator):**
- **One function check on HEAD.** The last ModelOS run with correct model output was at 07:08 (`bench-flash-kv-disk24-r2`). The three function jobs after the audit, `dma-kv-flash-function-r1` to `r3`, failed, and no complete canonical build has finished since 08:46. So the landing's check, "the output matches the reference engine" (quote 265), becomes one smoke test in `./modelos test`. It checks Flash on the five ShareGPT prompts at 128 tokens against cold Strata `output_ids`, and Qwen3-0.6B and Qwen3-8B on one or two requests each against vLLM. It reports the common prefix and the agreement as ratios (quote 157). It runs on HEAD whenever a piece lands. `flash` owns it, and the joint function job of `dma` and `kv` moves onto it. A one-token oracle catches too little: the 47 garbled jobs of 11-13 shared 0 to 3 tokens with Strata.
- **No git stash in the shared tree.** The tree held 29 stash entries on 11-14 and holds none now; each lane keeps what it needs as commits.
- **B deletes what it replaces.** Host-side code that the device-driven Step removes, such as the per-layer GPU-ready and CPU-finished handshake, is deleted when B lands, rather than translated to Rust first. A hardware probe runs together with its first use, in the same job. B's Programs record a start and an end time at each patch point; E's replay takes its cost table from those times instead of fitting the old records.
- **E takes its cost table from B's patch points (done).** `events.patchpoints` and `replay.patches` price one Op per `kind:rows:point` from the device's own intervals; `valid=0` is counted as a gap, never averaged. `./modelos replay <job> --log modelos/eval-boot.log` prints the table. On `dma-head-smoke-r7` (36 720 records, all valid, `kind=0`, 255 Steps of 144 points): the fenced point is 0.594 ms at 1 row and 1.480 ms at 6, the other 143 points sum to 1.17 and 1.51 ms of owner handshake. The `ROLE_FLASH_KERNEL` aggregation and its completion-spacing fit are deleted. Boundary: one job, one `ProgramKind`, function only.
- **The audit's one function check at HEAD passed (function only).** Job `flash-head-smoke-r11`, frozen source `066a8ccf`, build 16:41 (`pass_: true`, kernel #357, two model disks from `--inputs /workspaces/core/mtp-many-inputs.json`), 9 cases, all three models. Qwen3-0.6B 256/256 prefix and agreement, 2/2 exact. Flash 392/640 = 0.613 prefix, 401/640 = 0.627 agreement, 2/5 exact (`sg5-0`, `sg5-2`); `sg5-1` 24/128, `sg5-3` 63/128, `sg5-4` 49/128 diverge at a token. Qwen3-8B 64/256 = 0.250 prefix, 74/256 = 0.289 agreement, 0/2 exact (`sharegpt-4` 53/128, `sharegpt-5` 11/128), matching DMA's independent r7 numbers. Pooled 712/1152 = 0.618 prefix, 731/1152 = 0.635 agreement, 4/9 exact. The run before it (`r10`) froze a one-disk build and could not activate the 8B: `serve/image/inputs.json` names the singular `native_model` and `catalog_inputs` reads the list `native_models`, so only a build given the many-model manifest emits both. `tests/owner.py` exits 1 after a complete `capabilities/done.json`, and `bench index` recovers no row from either — a non-zero exit is not "no measurement". Scoring note: the corpora share case ids across models; score each segment against its own reference path.
- **Quota.** The local Codex login was at 43% at 10:46 UTC and rises about 8 points an hour, so it reaches 95% near 17:00 UTC. Before then each lane commits its piece in a state that builds.
- **Notes.** COORDINATION.md sections before the 07:25 restart moved to `COORDINATION-archive-to-20261114T0725.md`. Each lane keeps the end of its `cont.md` and moves older parts to a dated archive file beside it.


## Where the code departs from `docs/design.md` (07:10 UTC on 11-14, quote 260: "我们的设计合理吗? 现在的设计实现是什么样的, 一致吗")
Each gap below quotes the governing sentence from the Target OS and Framework sections. The lane that closes it works toward that sentence.

| Design says | Code today | Lane |
|---|---|---|
| "An **Image** is what a model starts from … An **Instance** is a running model"; "Activating a model is itself a Step of disk and DMA Ops. Small model, offload and many models are the same engine" | `serve/build.py` lines 152 to 230 compile one model family into the kernel, so another model needs a rebuild, and the many-model host can only run copies | `codex` item 1 |
| "Inside a Step everything dynamic is data … which rules out posting work per layer from the owner"; Join `resident` means "no host rendezvous, decided on the device"; "semaphores at rendezvous" | The Flash prompt path loops over layers from the owner, with 14 host waits in `serve/offload/prefill.c`, around the per-layer readback and the CPU share. This is where the fixed cost of about 200 ms per pass is expected to be | `dma` |
| "Prefill, decode, prefix reuse and speculation are one rule"; "`Commit(n_keep)` … prompt checkpoints and parking all use it" | Every Flash request resets its whole state, and nothing reuses a prefix | `kv` |
| M6: "Qwen served with kernels launched for any batch size and prompt length" | The 8B vLLM family composes prefill only at 128 or 2048 rows; chunking is in progress (`2e474a8d`, `bd1efd6d`) | `codex` item 2a |
| "Policies produce tables. Hooks `fill`, `observe`, `plan`, `route`, `batch`" | Both now have call sites: `serve/offload/model.c:503` calls `hooks->route` before a member moves and `:1047` calls `hooks->batch` for a Step's rows and chunk, through the table `os/engine/policy/policy.c` returns. `route` is priced from measured per-tier costs, `batch` from the request's own work estimate; both are in `os/engine/policy/policy.rs`. What is left is that the tables themselves are the four built-in kinds, not data a policy supplies | `dma` and `kv`, as they reach routing and batching |
| Agent backbone: "Op registry", "Step replay … evaluated in CPU minutes"; one declarative architecture graph per architecture | None of these exists. Per-model code is compile-time families | after the gaps above |

