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
- Node memory (11-24 14:40 UTC, replaces the 07:36 two-jobs rule): g485 has
  61 GiB and a shared-run guest takes 48 GiB. The 13:38 and 14:35 Workspace
  restarts were the container OOMKilled (exit 137) while a guest, a model
  suite and a coordinator build ran together, and they ended R8 and R10.
  While any qemu guest runs on g485, builds and test suites (cargo, nvcc,
  model suites, the coordinator's included) wait for that guest's completion
  marker; editing, reading and notes go on.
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
- Quotes 417, 418 (03:40 UTC 11-24): the 4c GPU run waits; what the paper needs comes first. Order of the remaining step 2 work: (1) `q27`, after item 10: the scene `agent-27b-flash-modelos` runs as function, the 27B and Flash in one guest under one VRAM budget, both answering coherent text on recorded agent sessions at the same time (numbers 1, 7 and 9, story 3.5 "global scope"); (2) `codex`: 9b (the single-model floor); (3) item 11's warm-up; (4) the 4c GPU run, with the next Flash run.
- Quotes 420, 421 (11-24): every number is a real run; the 27B runs its full context (262,144, `max_position_embeddings`) with MTP; agent traffic is replayed as the standard papers do (recorded sessions, recorded tool delays, prefix structure, job-level metrics). Today the 27B catalogue says `context = 8192`, both 27B baselines ran 8192, and the agent turns were cut at 8,049 tokens. Split: `q27`, after item 10: the 27B at 262,144 with MTP, KV in the precision or tier that fits, then the shared-GPU scene; `codex`: Flash at its full context (no recapture after 4c), then 9b; coordinator: the method and harness (`eval/traces`, `eval/loadgen`, `docs/numbers.md`) and the baselines at their largest context.
- Quote 424 (`docs/osdi/experiments.md`): five questions, RQ1 global scope to RQ5 the OS's cost. Step 1 still has gaps that design-status part 8 names, and RQ3 ablates exactly them, so they come before step 3: the cross-model VRAM budget as a policy table and runlist preemption used by a priority policy (coordinator); COPY4/COPY5 carrying Flash's fills (`codex`, with 9b); access counters into a KV policy table and GPU faults booted with a demand range (`q27`, after the shared run and F3's warm-up). The coordinator also sets up the baselines.
- Quote 425 ("先确保符合设计, 能跑出所有数据, 然后在考虑优化; 现在先不做优化"): the design gaps first, then every figure of `docs/osdi/experiments.md` produced as the system stands, then optimization. No tuning now: 9b and F3 stay algorithm parity with Strata and stop there; step 4 waits until all five questions have their data.
- Quote 429 ("我们的之前的 eval 方案冻结, 明确记住, 禁止修改."): `docs/osdi/experiments.md` and `plan.md` section 5, as approved by quote 425 (`bdef0209`, `13c5baa8`), are frozen. No one edits them; a question about other systems gets an answer, not a change.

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

- R14c trace (coordinator, 11-25 04:50 UTC), raw r14c/g/guest/eval-boot.log, decoded with the Qwen tokenizer: Flash's accepted text stays coherent Python through `def formatargspec(..., annotations={}):`; the window at 0x8411 takes `    ` then the target model itself predicts ` from` and, at absolute position 33,810, `0` (ID 15) after ` from`, kept as the window's bonus row; every later window builds hex from it. So the first bad token is the target model's own prediction, not an accepted draft; acceptance (target[i] against input[i+1]) checks out by hand on the windows 0x8400-0x842a. Strata on the identical input stays coherent (flash-r13-strata-coherence-20261125-r1). Suspect: the recurrent (GDN) state promoted at Commit for a window's accepted prefix. No ROLE_GRAPH_NATIVE_COMMIT line printed in r14c (the accessor codex found hides the retained bank), so the next run needs codex's r2 accessor patch (`native-commit-trace-confirmed-pending-r2.patch`, host checks passed) to print committed versions, then a solo Flash run on the same input to 200 outputs.
- r13-boundary-r4 (coordinator, 11-25 11:57 UTC), solo Flash on R13's identical input, built from clean 5978b0193 with the Commit trace (8854d30f0): all 200 outputs read as coherent Python (a stat-result wrapper: st_mtime, st_size, st_mode, st_blocks, st_nlink, st_uid, st_gid) well past output 167; every ROLE_GRAPH_NATIVE_COMMIT advances by its window's keep (0x840b to 0x8411 to 0x8417); exit 0. R14c (the 27B beside Flash, same input) differs from the first output line and drifts at 33,810. No commit between them touches Flash arithmetic, so the drift belongs to the shared placement: with the 27B resident, some of Flash's dense groups, cache chunks or experts sit in another tier, and a source placed there is filled or read wrongly (as 3f65101f3 was for VRAM groups). Next: diff the r4 and r14c placement lines (ROLE_GRAPH_VRAM, CACHE_VRAM, RAM_TIER, RAM_SEED, CACHE_UPLOAD) and check that tier's fill and read path.
- r13-1148-r6 (coordinator, 11-25 13:56 UTC): solo Flash with R14's budget (1148) on R13's identical input is coherent for all 1148 outputs (same opening as r4), exit 0, so the budget is not the cause. Both r4/r6 and R14c/R14f load the 27B first and park and RAM-evict it before Flash, with identical free-RAM figures up to Flash's RAM tier (free 0x531e09780). The one difference is the 27B's own request waiting through Flash's run in R14c/R14f: the admission path may start the 27B's wake while Flash prefills (body reads into RAM, RAM reclaim, the live RAM pool shrink of 972e5e1ee on Flash's pool). Next: list every instance=1 line between Flash's RAM tier and its first window in r14c/r14f, and check the RAM reclaim/shrink path against Flash's expert table and in-flight reads.
- R14c's 27B wakes during Flash's prefill (coordinator, 11-25 14:05 UTC): between Flash's RAM tier (r14c line 70) and its first window (line 141) the only 27B activity is `ROLE_NATIVE_BODY reading instance=1 disk_step=0x78` and its `disk_io_complete` with 0x4f1b0b000 bytes: the waiting 27B request started the 27B's wake, which read its 21 GB body into RAM while Flash prefilled. r4/r6 have no such read. So Flash is written while a neighbour's activation fills RAM: either the 27B body's RAM destinations overlap Flash's RAM tier chunks (an accounting gap), or RAM reclaim or the pool shrink takes chunks Flash still reads. Next: (1) a shared run with the 27B request sent only after Flash completes (coherent Flash confirms the concurrency); (2) log the physical ranges of the 27B body objects and of Flash's RAM tier chunks to find any overlap; (3) a wake that needs RAM a running neighbour holds must wait for that neighbour's Step boundary.
- Cause found (coordinator, 11-25 17:00 UTC): the 27B wake is not it: R14g sends the 27B request only after Flash completes and drifts the same. R13, R14c, R14d, R14f and R14g give identical Flash output IDs through output 166 (no race). Against r6 (coherent) the first different target is at position 0x8374, and the one Flash-side difference before decode is the RAM tier: r4/r6 unload the 27B, so no wake hold remains and the tier grows by 0x626 slots (`ROLE_GRAPH_RAM_TIER grown`); R13/R14 park it with a wake hold, so the tier stays at 0x1900 slots with 0x18aa kept and freshly read blobs land in GPU-mapped chunks. p166-r1 (r6's configuration, R13's 33,645 IDs plus R14g's first 166 outputs, 24 more) continues ` from` with ` inspect import FullArgSpec` instead of `0`, so R14's `0` is a wrong layer output, not the model's choice. Strata fetches an adaptive swap only into the slot of a resident Expert "that the window does not route" (expert_source.cpp); ModelOS chose the pair between Steps and fetched it in the first Step that missed the incoming Expert, also when the window routed the outgoing one, so the copy overwrote the VRAM slot that Expert's hit rows read in the same Step. Fix 924ee11e7 (probe_rows waits for a window that does not route it). GPU recheck: R14h (shared scene, concurrent requests, built after 924ee11e7).
- R14h (coordinator, 11-25 17:05 UTC): the adaptive-fetch hazard is not the drift's cause. R14h, built on 14aa19e24 (which contains 924ee11e7), streams Flash's same text: `isprefix`, then the hex table (837 events by 16:57 UTC). 924ee11e7 stays as Strata parity. Next, one variable against r6: park-r1 is r6's driver and graph-prefill mode with the 27B parked by Flash's activation (a wake hold, no tier growth) instead of unloaded. Drift there points at the small tier or the wake hold; coherence there points at the two drivers' boot modes (R14's native-request vs r6's graph-prefill).
- R14j (coordinator, 11-25 18:25 UTC): built on e87e87351 (with f4a907728, the GPU reads only kept RAM-tier blobs), 44 GiB guest because agenux-dev and axion-dev now hold about 7 GB of g485 and a 48 GiB guest no longer passes the host-memory admission. Flash opens `def __init__(self, isdir, islink)` like r4/r6, leaves r6's text at character 67 and stays coherent Python for all 933 tokens it sent, well past 33,810. The 27B sends all 1148; its jumps match the stitched AgentX prompt, which itself cuts mid-statement (`issue: int | None = None` then `try: import locale`), and its tail is a greedy comment loop: coherent by the R14 criterion. Not yet a pass: the 27B's activation waited about 2,336 s in `prepare`, then parked Flash in the middle of its request (`park_begin instance=2 pressure=1`, then `ram_evicted`), and Flash's stream closed 3 s later with no terminal event and was never resumed (flash/native-request.json complete False). A live request on a parked Instance must keep its state through Move/Commit and finish after the wake (design.md 6); the fix is in progress, then R14 runs again.
- R14j corrected (coordinator, 11-25 19:20 UTC): the line above has the order wrong. Flash was not parked in the middle of its request. The guest's 32 KiB TCP send buffer took part of SSE frame 934 and serve::drain returned on the short write, dropping the rest of that frame (flash/native-request.sse holds frame 936's chunk header inside frame 934); the client's chunked parser then failed and closed the socket without an error, cancel_gone cancelled the Request, and only then did the 27B's room request park the idle Flash (the client's last byte and the stream end both sit at serial byte 44,518, park_begin at 44,597; the 3 s was a clock conversion error). Every park path already required no live Request. Fixed in bc00783cc (one question, Instance::holds_requests, for the seven park and release paths) and 1bdbb52c6 (a connection keeps the bytes the transport did not take and sends them first next pass; a terminal releases its Request only once its bytes are out; a stream that cannot continue is reset, never cut silently). Preemptive park of a running Request is not built: the 27B waits for Flash's Request to finish. R14k reruns the shared scene after these.
- R14l passes (coordinator, 11-25 20:15 UTC): the shared scene's functional check is closed. R14l, built on 33e2581c2 (f4a907728 kept-only PCIe share, 1bdbb52c6 whole frames, 256610b9f demand range off by default), 44 GiB guest, the 27B and Flash requests sent together: both complete with all 1148 outputs (done.json pass_ True). Flash reads as coherent Python from `def __init__(self, isdir, islink)` to a weakref module, no hex table anywhere; the 27B's jumps follow its stitched prompt and its tail is a greedy comment loop, as in R14g/h/j. The 27B waits for Flash's Request to finish before its wake (no preemptive park).
- Part 12 verification run (coordinator, 11-25 21:10 UTC), design-status part 12 on 07292f25d to 82b93210d: (1) Flash function passes on the composed native path: flash-sharegpt-1client-function (82b93210d, the five 1-client ShareGPT requests with a 900 s client timeout) completes 5/5 with on-topic coherent text (add_player C++, Hasura on DigitalOcean, interview questions, a Python progress table, a landing-page review). The timed scene flash-sharegpt-1client completes 1/5: 298 ms a token (49 ms on the graph path on 11-22) and TTFT 27 s, so requests 2-5 pass its 45 s timeout. Cause found: the ranked RAM seed kept all but one step's miss set (fixed in 07292f25d, 430 to 298 ms) and the composed path reads missed blobs one at a time (about 4.9 ms a part against 0.56 ms on 11-22; first fill 1 blob/3 parts against 4 blobs/12 parts), in progress. flash-sharegpt-4clients and flash-prefill-1client failed with ROLE_IMAGE_REGISTRATION_ERROR: inputs-flash-prefill.json still named the 11-21 g2-prefill-r1 parts disk; moved to the canonical disk and rerun. (2) Activation: activation-modelos-qwen passes, five activations of the 0.6B: cold 1,121.5 ms, then 801-946 ms; Code 411-415 ms, state 186-188 ms, upload 185-497 ms, against the reference 600.9 ms and its 343.7 ms Code. Items 3-5 next.
- Part 12 items 3-5 (coordinator, 11-25 21:40 UTC), on 9b7d4fcde to 5e898c385: (1, continued) on the canonical parts disk flash-prefill-1client and flash-sharegpt-4clients register and serve; every completed text is coherent (prefill 2/5, four clients 2/4 including two concurrent requests), the rest pass the 45 s timeout. 5e898c385 (a layer's CPU share is one request read across the four lanes and one compute Op) takes flash-sharegpt-1client from 298 to 180 ms a token and TTFT 26.8 to 18.6 s (2/5); decode rounds median 631 ms with 167 part reads, plan 119 ms, fill 90 ms, compute 63 ms, gpu 264 ms, first 115 ms; the graph path ran 49 ms on 11-22. Speed is step 4/5 work, recorded here. (3) qwen38-27b-nvfp4-modelos passes (B16 128/128 closed gates, 146.6 tok/s output, last TTFT 1.11 s). (4) ROLE_COPY_PROBE fenced same=1 (the copy engine reads a mapping in the owner's Space) and ROLE_COPY_PROBE link with bytes_per_s; no G2 prefill round fence line found. (5) ROLE_GPU_EVENTS fault_ring_live and access_counters_programmed come up; no ROLE_GPU_FAULT (no demand range in default builds); park and restore through the retained state copy (Save/Restore) ran in R14l (the 27B parked twice, then woke and answered coherently); the body read through SourceDisk and the CPU share through cpu_layer::gathered both ran, but print no line of their own. The verification run is done except the G2 prefill fence.
- RQ3 ablations, round 1 (coordinator, 11-25 22:05 UTC): flash-sharegpt-1client-function's frozen scene, one build per variant on 8c44dd51f, jobs rq3-ablation-<variant>-r1, all five requests complete in each: on (default) TTFT median 97.7 s, 285 ms a token; --disable-copy-engines 81.3 s, 247 ms; --disable-runlist-priority 72.8 s, 238 ms; --disable-compute-preemption 72.1 s, 243 ms. One client with open arrivals, so TTFT holds the queue; one run each, the default first: not yet a difference between mechanisms. Round 2 repeats all four; the RQ3 bars need the latency-bound chat model beside a batch agent model for priority and preemption.
- RQ3 ablations, round 2 (coordinator, 11-25 23:25 UTC), same scene and inputs, all 5/5: on 73.0 s TTFT median / 239.4 ms a token; --disable-copy-engines 74.0 s / 241.2 ms; --disable-runlist-priority 77.3 s / 256.0 ms; --disable-compute-preemption 72.8 s / 238.9 ms. Round 1's on (97.7 s / 285 ms) was the first run after a fresh build and is the outlier; on one Flash client the three mechanisms differ by less than about 7%. They act under contention: the RQ3 bars need the latency-bound chat model beside the batch agent model.
- Floor and memory runs (coordinator, 11-26 03:30 UTC): single-model floor on 7dcfadc79: qwen3-06b-b128-modelos passes (13,295 tok/s out, 16,465 tok/s in, last TTFT 1.00 s); qwen3-8b-modelos passes (1,292 tok/s out, 8,852 tok/s in, last TTFT 0.23 s; its scenes now name inputs-qwen3-8b.json); q1-192-modelos runs its open-loop segments 672/904, then 283/3,737, 430/3,890 and 170/3,954 complete (saturated). agent-swesmith-27b-modelos 61/61 complete, SLO 2/61: inputs median 5,072 tokens, TTFT p50 2.6 s / p90 7.3 s, TPOT p50 12.4 ms, so the misses are prefill. agentx-27b-modelos does not serve yet: 1aa5fa54c (host allowance 4 GiB) let it start; its full-context turns need 262,144 tokens of KV (17 GB) beside the retained body copy in a 32 GiB guest; fd96ca9de reclaims that copy (ROLE_RAM_RECLAIM body_copy) and the KV reached 262,144 tokens, but the growth then asked for the sum of every waiting session (about 1.0M tokens, layout_wait) and no round ran: a cap and one-at-a-time admission are in progress. RQ1's first point after c79346dd3 went 0/600: a share of 0 shrank instance 2's prefix index under an admitted save (fixed in f31e45e64, which also makes idle wake holds yield first), and instance 1's KV growths, sized to every waiting request, drained through 120 s client timeouts; RQ1 reruns after the growth cap.
- AgentX 27B corrected (coordinator, 11-26 03:55 UTC): the line above is wrong that no round ran. The 27B runs its MTP path, which prints ROLE_NATIVE_MTP (91 lines, 194,516 input tokens accepted), not ROLE_NATIVE_ROUND fenced; the pool reached 262,144 tokens at about 18 s and requests 1 and 5 were admitted at once. It was slow: the 17 GB of KV sits in RAM and every Step's attention reads the whole context over PCIe (about 8.5 s more a Step per 4,096 tokens of context; 127-145 s a 4K step at 57K-70K), request 1's 70,609-token prompt reached decode at about 1,419 s (about 0.66 s a token); I stopped the guest at about 2,665 s while it was progressing. The layout_wait lines were harmless there (the pool was already at its largest layout). b675ea82c caps a growth at the largest layout and answers a request past it with 400 context_exceeded; about 11 GB of VRAM stays free after the growth because one KV backing keeps all its extents in one tier: a KV split across VRAM and RAM is next.
- RQ2(b) and RQ1's first point (coordinator, 11-25 23:15 UTC): RQ2(b) cold start, five fresh guests each on 978a50baa: the 0.6B QEMU start to first token 8.74-8.95 s (median 8.81 s; guest resume to first token 4.92-4.95 s, QEMU initialization about 3.9 s) against plan.md's 6.83 s / 3.38 s; the 27B 11.84-12.23 s (median 11.93 s; resume 7.92-8.10 s). RQ3 round 2: no-compute-preemption 72.8 s / 238.9 ms (round 1 72.1 s / 243 ms); the other three were skipped on a dirty tree and rerun after RQ1. RQ1 rq1-count-2-modelos fails: 37 of 600 requests, all of them arriving in the first 20 s, then every request times out. The prefix store takes each Instance's RAM ceiling from whatever RAM is free at its activation (ROLE_PREFIX_RAM grant 28.3, 9.5 and 3.4 GB in a 32 GiB guest); instance 1, parked under VRAM pressure with about 272 MB RAM free, then cannot wake: ROLE_NATIVE_BODY_ERROR code=5 phase=ram_admission after about 120 s, then upload and code errors, and it never serves again. The same grant left Flash's RAM tier at its minimum in the part-12 Flash scene. design.md 6 says each Instance has its own RAM budget; a fix (prefix RAM from the Instance's share, a wake reclaims lower-value RAM through the one ledger, a failed wake can retry) is in progress; the RQ1 sweep resumes after it.
- Lane `q27`: R13 on b8dd86096 is coherent only for its first166 tokens; event167 inside def formatargspec turns into from00011144, and an incrementing hex sequence (0x11145–0x1119F). That1532-byte data line is below4096: coherent whole full-context Flash is NOT established, and ad2b48238 buffer growth does not explain/fix degeneration. Last SSE arrived21:59:19; no later bytes are recorded. Overrun fits a silent read with the whole remaining budget as its socket timeout; the arriving-bytes causal claim in28cb6639a is withdrawn. Deadline tests now assert return under0.5s for the original0.35s fixture with both dribbling and silence after a partial event;16focused tests pass, and disabling shutdown fails both elapsed assertions. Generic SSE-size/sequence tests remain independently valid;2770cb695 cold growth remains GPU-unverified. R14/e926d7e86 was interrupted23:49UTC by g485DiskPressure, not a model failure. R14 recovery retains7200s functional deadline, same AgentXcase/tokenbudgets/48GiBguest/57344MiBworker; PASS requires BOTH WHOLE outputs coherent on manual review, not protocol completion. Drafts apply only inside owned GPU-guarded jobs; the prior shared-tree draft caused codex13E0308 and is acknowledged. Next actual recovery evidence, then quote424 mechanisms.
- `65eb62d6` E-9, `85b58985` solo checkpoint, `521dd8f4` PLE boundary; r7 prompt function checked; no further token-identity pursuit (410,411).
- `49e00dfa` fused-HC ABI, `3ca50f14` initial native decode HC graph; widths1..8 use original ordinary-v4 calls.
- `1988462f` connects native GDN QKV/Z/recurrence/output for all36 layers and widths1..8 across four quantizations.
- Full-context native parts (`dd364001`,302150144bytes) carry262144 context and0templates; `3f65101f3` fills all54 dense banks. The2957/75 short case is coherent. R13 turns from Python to hex after166 outputs, at samplecell33811/producer33810, inside KVpage4/window32768/chunk2949. The stitched input itself contains hex and ends in a docstring, but the identical33645 IDs through existing Strata/SAME GGUF/context complete300 outputs of coherent Python and comments, without that drift (`flash-r13-strata-coherence-20261125-r1`, actual0). This is qualitative coherence only, no token alignment. The tested temporary trace now logs original fenced native inputs/target IDs, accepted keep/drafts and actual Version before/after Commit; it changes no sampling, math or state policy. Required658kernel/600plain/access+demand/boot8/bootstrap13/nativehandoff2/gpu_execution9/Program9/176models/binding4/freestanding0warnings pass. Next one bounded native reproduction on the identical input, then remove the trace when the cause is established;9b execution overlap stays open. No downloads, large writes, environment/Image copies or capture.

## Step 2: the algorithms match (`docs/algorithms.md`)

### 9. F7/F8: Flash's prefill round. Lane `codex`. Done (410,411).

- Canonical baseline: 8K context, one slot, 2,957 input tokens; no new capture.
- `65eb62d6` composes 2,949+7 prompt chunks/E-9; `85b58985` fixes solo checkpoint; `521dd8f4` restores PLE before layer1.
- Receipt: `/workspaces/modelos/jobs/item9-flash-ple-order-8k-r7-20261123/done.json`; both chunks and 64 outputs fence, with coherent prose.
- The empty tool command remains in that receipt for step3's recorded-agent-session verification; no localization run.
- Quotes410–412 end token-identity work. Continue 4c, then 9b, 10 and 11; no benchmark before step3.

### 9b. Flash's decode round overlaps fill and compute. Lane `codex`.

- GPU check (coordinator, 11-25 20:15 UTC): R14l's Flash and r13-1148-r6 both log `ROLE_COPY_OVERLAP posted` and `collected` (a copy posted while the compute release is still pending, then collected) and both whole outputs are coherent: the done-when criterion holds. No timing taken (step 3 first).
- Now: 29.8 ms a token on 11-22 against 8.05 on 11-14 and Strata's 4.64. The
  round serializes: `walk_round` raises a step's flag before starting the
  next step's fill, so the GPU idles 70% of an 80.9 ms round (`71ecd030`,
  `89f639a2`). On 11-14 the stages overlapped, as Strata's streamed walk does.
- Done when: step k+1's fill overlaps step k's device work, as in Strata, and
  a GPU check shows the overlap with coherent text (no timing before step 3).
- `63f74555` stages Probe weights into the fenced VRAM ring; `5aa927f3` overlaps first fill with SHARED, and `ed5c7a05` checks CPU-only cancellation in both completion orders. The final GPU group now also prefetches the first remaining CPU Expert; its completed source is claimed once into the original compute path. Real mixed-source/claim/cancel hosts pass, including the old-code missing-node regression; required169models/binding4/OS605+559/access+demand/Program9 and freestanding0warnings pass. The submission-only native GPU receipt is below; execution overlap with coherent text remains open, with no timing or token matching.

- Quote424: `9efd46e9`/`9cc69e80` retain original COPY4/COPY5 contexts; `5fc284da` keeps independent compute/copy tickets and the ablation fallback; `beb1afe5` exposes collected sources; `3ac3c3b2` charges a separate copy-command bank. The native Group/Scan caller now emits a transfer after its actual CPU source ticket is collected, stages the unused of two original GROUP intervals, and retains both source and compute readers through their fences/cancellation. The real original-Context/pool/Step fixtures cover both completion orders, COPY4/COPY5 selection, accepted-loan table flips and compute-FIFO fallback. E-9 and captured staging keep their original single-interval scratch envelope. The original pool now records at most one accepted-copy and one completed-copy receipt while the compute SYS release is still pending; real-channel fixtures distinguish both completion orders and emit none for the ablation fallback. `ec49e5166` observes original releases. `copy-overlap-r1` (clean Role16524dc32, original2957/75) completes HTTP200/DONE with coherent text and one COPY4 posted record while compute SYS release is pending. No copy-collected-while-compute-pending record exists in that run: submission overlap shown; execution overlap with coherent text remains open. R13 has a collected record but its text degenerates after166 outputs, so it cannot close9b. The earlier012104be8 done claim was overstated. Required645kernel/589plain/access+demand/boot8/bootstrap13/nativehandoff2/gpu_execution9/Program9/freestanding0warnings and identical shared176models/binding4 passed; these host checks do not prove GPU execution overlap. Localize4c long-output corruption first; no tuning, timing or token-reference matching (425).

- Quote426: `7d034342` observes RM handles; `127a65637` collects the initial schedule; `f6b37f25` binds Latency/Batch to actual High/Low contexts; `acb1702a` exposes class intent/current channel and classified queued creation (required OS622+574/models171/binding4/Program9/access+demand/boot8/bootstrap13/nativehandoff2/freestanding0warnings pass). Build options now select initial priority/preemption/data-copy tables through Cargo features, recorded in dry-run/receipts and respected by build reuse. Python3 cases, four owner-callback variants, real dry-run, all-off Role check and required OS625+574/access+demand/boot8/bootstrap13/nativehandoff2/models171/binding4/Program9/freestanding0warnings pass. Role builds now respect `CARGO_BUILD_JOBS` (four by default), so two-job confirmations beside a48GiB guest are effective; focused Python3 and required OS628+577/access+demand/boot8/bootstrap13/nativehandoff2/models173/binding4/Program9/freestanding0warnings pass. Per-Instance VRAM shares now have GET/POST management, explicit quota at queued copy birth, and frozen class/share replies across partial writes; optional scene vram_shares uses actual Instance IDs and passes copy shares before activation. Zero keeps the original uncapped meaning. Focused HTTP/registry/short-reply4 and Python3 cases, required644kernel/589plain/access+demand/boot8/bootstrap13/nativehandoff2/gpu_execution9/176models/binding4/Program9/freestanding0warnings pass. Existing-Instance updates are placement intent; the bounded 9b GPU receipt is above.

### 10. F9: conversation checkpoints.

- Change: Strata's prompt cache (six checkpoints and a root of at least 2048
  tokens, one every 16K tokens and one at each turn's start) in place of the
  one `CHECKPOINT_BANK`.
- Done when: the F9 row reads "same".
- Lane `q27`: serving now uses six RAM running-state checkpoints plus a pending slot, replacing `CHECKPOINT_BANK`; live consumed keys survive Request-buffer reuse. Original root/turn cuts and completed-chunk16K saves run on the existing Step/CopyPlan; restore prefixes precede ordinary dispatch on that same Step.
- Source parity: root/last-turn cuts (`generate.cpp`15500–15523), completed-chunk16K saves (10736–10759), root/LRU6 (`conv_cache.hpp`), one-best slot handoff (16958–16999) and return (14200–14229) use the same original running-state CopyPlan and retained positional bank. Grouped cuts and early release/reuse are covered by real Object/Program/Step host fixtures; all required hosts/freestanding0warnings pass. Coordinator review `680b1db3` reads F9 **same**, meeting item10's algorithm criterion; codex checks GPU text once with4c.

### 11. F3: the profile's residency rank.

- Change: the profile's rank goes into the catalogue's `Initial.preferred`, and
  the parts disk is rebuilt.
- Done when: the F3 row reads "same".
- Lane `q27`: rank metadata is committed (`6707ce00`), using the original profile reader; Python2/parts3 and real24576-entry in-memory encoding pass. Parts rebuild remains deferred: g485 root is92%, above90%. Per18:35 scope, continue item10; RAM warm-up/kept-bit work is separate from this rank change.
- Coordinator 19:35 UTC: the parts disk is 941 MB, so its rebuild is allowed at 92%; it goes into `codex`'s next parts build for the 4c GPU check, with `6707ce00`'s ranks, once for both items.
- The installed context-free parts include all24,576 profile ranks with disk-only initial records and0rank metadata mismatches; source-context-build.json/source-context-profile.json retain actual publication/read receipts. No separate parts build is needed for11. Source review against Strata generate3015–3050/8730–8745 and FileExpertSource::pin_cache_complement3113+ finds the same hottest non-GPU complement retained after its original reads fence, within the charged pool/cold-miss capacity. The clean Role16524dc32 function run uploads the GPU cache, keeps6314 ranked RAM blobs, then binds and answers coherently. Current required645kernel/589plain/176models/binding4/Program9/freestanding0warnings pass; full model confirmation is shared on identical Rust. Lane flash-compose/f3-source-review.md has exact source/installed/GPU receipts; the coordinator’s F3 row update remains.
- Runtime half (`q27`): ranked RAM warm-up is connected before execution bind, using the actual filled GPU prefix, charged full24576-rank metadata and the existing WeightReader. Three source parts fence before keep; Body drains accepted reads before returning targets/reader, preserving the declared cold-miss set. Focused Seed3/activation6/native-parts2 and required kernel627/plain577/models173/binding4/access+demand/Program9/freestanding0warnings pass. No extra pool, reserve or I/O owner. R7 actually keeps6314 blobs before bind and publishes12 prompt chunks without a source failure; final shared coherence is blocked at the last known prompt token (4c), so F3 row review remains. No new pool or budget tuning.

### 12. Q1: the 27B's MTP verify round. Lane `q27`.

- Live draft2/verify1+2/Commit and cached Steps: `da62b967`, `47832910`; Image/capacity `e110286c`, `f84f885c`; causal split `e2f42a80`, gate precision `7ea1d2aa`.
- Full context (`8e0baffa`, `fe3f0de0`):262144 limit,8192 startup, original FP8/MTP,128split storage and demand-grown mapped RAM. Recorded-agent R4 (`q27-full-context-agent-functional-20261124/guest-r4`) completes90184 full inputs/76 outputs with coherent text;90260-token RAM state and retained wake fence successfully. Required hosts/freestanding0warnings pass. Serial ends before decode records, so no draft-acceptance count claimed. Shared full-context scene is next; benchmark manifests unchanged.
- First verifier at125: convolution history30720/30720 and normalized GDN output6144/6144 match torch; FP32 state rms2.43e-8, proving its original recurrence convention.
- Ordinary SG rounds beta to BF16; original vLLM MTP keeps FP32. Attention matches its own operands; numeric differences are retained, exact text equality remains unresolved.
- Done: Q1 same (`afeaf889`); quotes410–412 end reference-token pursuit and the125/128 case. Functional GPU checks use recorded agent traffic and coherent text.

### 13. Q2: the 27B's prefix granularity. Lane `q27`.

- `9f0f1c7c` saves recurrent state at its consumed position; finished-request saving now includes consumed generated inputs, as SGLang's finished-request checkpoint.
- Qwen exposes its retained token bank through `Runtime::consumed`; save validates committed history against that sequence, restore against the next prompt.
- The final decode publishes with the original Flight/ticket/fence before its terminal answer can release state; fixed-prefix/other-model defaults retained.
- MTP windows stop before the final unconsumed sample; host tests cover a three-output budget, checkpoint history, and final-answer release ordering.
- `061b6707` required/focused host checks pass, freestanding0 warnings0; corrected recorded-agent cohort completes all four with coherent text (`q27-hybrid-agent-functional-r3-20261123`), after release fix `bd07ac22`. Reuse figure stays in step3.

### 14. Q3, Q4 and F11

- Q3 is the 27B's prompt chunk, Q4 the scheduling of several Requests, F11
  Flash's row of the same name.
- Done when: each is compared with its source and its row is filled in.
- Q3: `7b69753c` raises the logical Step budget to8192, as both baselines ran; original2048 target/prime waves share one Step/writer/final Commit. Sole Image descriptor published in place; recorded-agent cohort completes all four with coherent text (`q27-prompt-budget-agent-functional-20261123`). Q3 same (`b52f84ab`).
- Q4 mixed Steps (`77aa8fe3`), per-Request MTP retention on release (`bd07ac22`): required hosts/four-to-three regression pass; recorded-agent cohort r3 completes all four with coherent text. Q4 same (`b52f84ab`).
- 8192 host confirmation: all8 MTP cases pass, including two4096 prompts past514 resident nodes and two3001 prompts crossing a Request boundary. Required hosts/freestanding pass0warnings; physical metadata/scratch/programs stay2048.
- 0.6B: `3218a360`, `89ea02af`, `091b52e3` make activation preflight count actual RAM/device Object records. Paired recorded-agent r4 completes both108-token Requests coherently: Flash runs, parks, then0.6B wakes successfully (`q27-dense-peer-agent-functional-r4-20261123`). Hosts/freestanding pass; no math/policy/budget change.

- 4c support: physical row storage now covers max(logical chunk, original HC width8); shared Join/Filler lowerers use that capacity while prompt scheduling retains its chunk. Actual charged metadata/PLE and native3-row Probe+Resident with logicalchunk1 pass; required139models/binding3/OS/program/Python/freestanding0warnings. Installed MTP compiler `6fb6366b`; codex keeps Step/Version/activation. Prompt MTP catch-up uses known next tokens.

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
- Form of step 3 (quote 423, `docs/osdi/eval-gaps.md`): curves, not points (SLO attainment against model count, rate and a tightened SLO, as Aegaeon); same-kind baselines run, not simulated (Prism's kvcached and ServerlessLLM for many models; time slicing and MPS for one GPU shared; KTransformers and llama.cpp beside Strata for Flash); one ablation per OS mechanism of story 3.5 (as LithOS); switch and activation CDFs by stage; ShareGPT beside the agent sessions; the OS's own cost against Linux. Coordinator sets up the baselines while step 2 closes.

## Step 4: optimization

Waits for step 3. The `flash` lane's item 18 notes of 11-23 (Flash's decode
round is CPU-bound and serial; the fill is 3.4x its PCIe floor; the 27B rows
against their floors) are in the lane log as input for this step.

- 18. Each key scene to its hardware ceiling (`docs/design-status.md` part 11):
  Flash's first token, the 27B at B1 and B16, activation.
- 19. Number 1 (models a GPU holds at the SLO) and number 9 (the gain only an
  OS policy gives).

## Coordinator work list (quote 458, 2026-11-25)

Quote 458: every item done and tested with data; full design conformance, good code quality that makes optimization easy, no optimization numbers; every experiment in eval that can run, run.

1. KV backing over several physical extents mapped into one contiguous GPU VA range (today KvPool and Resources slot 4 assume one Object, so a growth needs one extent of the full size: R14c, R14d).
2. The demand-fault wiring on it: the activation declares the KV tail (`declare_kv_tail`), the owner routes drained faults to `Declared::place`; behind `demand-faults`.
3. The native weight Upload reads the Instance's VRAM share.
4. Motivation M4: a microbenchmark of Linux's UVM fault path against an explicit copy of the same bytes.
   M4 measured (coordinator, 11-25 18:20 UTC): m4-uvm-20261125/r2 (eval/m4_guest.py, stock Linux guest, RTX 5090, driver 615.78.08, nvcc 13.4; r1 failed to compile until 8555f9a5e). Medians of 5, unified memory first touched on the host, then read once on the GPU: fault-driven migration 73.0 / 241.8 / 1023.9 ms for 256 MiB / 1 GiB / 4 GiB (3.7 / 4.4 / 4.2 GB/s); with the prefetch hint 6.1 / 23.7 / 94.1 ms (44-46 GB/s); pinned explicit copy 5.7 / 22.6 / 89.6 ms (47-48 GB/s); the read with the pages already resident 0.3 / 0.9 / 3.2 ms. Demand faults move bytes about 11x slower than an explicit copy of the same bytes. Done.
5. Flash's drift at position 33,810 (c22ddaf16), from the r13-boundary-r4 Commit trace; then R14f (27B and Flash, both whole outputs coherent).
6. Then every runnable experiment of `docs/osdi/experiments.md` in its order (M1-M4, RQ1 with RQ3's budget bar, RQ3, RQ2, RQ4, RQ5), one at a time on the GPU lease, each with its receipt.

### RQ1 scenes (prepared 11-25; every dry run passes)

- Set `kernels/capture/image/inputs-rq1.json`: Qwen3-0.6B vda, Qwen3-8B vdb, Qwen3Guard-Gen-0.6B vdc, Qwen3Guard-Gen-8B vdd; the two fine-tune Images by `capture finetune` (`eval/bench/evidence/rq1-finetune-images.json`). `eval/traces/rq1.py` builds corpora and scenes: model i replays its own W3 window (Azure LLM conversation trace for even i, BurstGPT for odd) at a fixed rate for 600 s; requests are W2 ShareGPT first turns (input median 43, output median 244 tokens); one model in four is an 8B, base and Qwen3Guard-Gen alternate, past four checkpoints a model is a private copy. SLO per model: MLPerf server (TTFT 2 s, time a token 100 ms) times the point's scale, sent as each request's deadline; `scaled_slo` in requests.json gives attainment and the models at 90% (capacity = the largest count at 90%).
- Points: (a) `rq1-count-{2,4,6,8,12,16}-modelos` at 0.5 requests a second a model; (b) `rq1-rate-{0_125,0_25,1,2,4}-modelos` at 8 models (0.5 is count-8); (c) `rq1-slo-{0_5,0_3}-modelos` at 8 models and 0.5 a second (1.0x is count-8). GPU: 13 runs of about 20 min, about 4.5 h with the first build of the set. The first run also shows whether the boot registers four native Instances and how 8B copies park and wake in the 32 GiB guest.
- Open on ModelOS: the cross-model budget policy (RQ3's bar) is not built, so these rows measure park and wake under pressure as they stand. W1 joins at the 27B and Flash points: 6,102 of AgentX's 68,266 requests fit 8,192 tokens, and their prompts need the RSInfer bank rebuilt in the Qwen3 tokenizer. More distinct 0.6B fine-tunes (about 3 GB each with its Image) wait for disk: /local-nvme had 13% free before these Images, below the 15% floor.
- Baselines, lane `base`: one RQ1 scene per system on the same corpora, model ids and `slo` block; `eval/lifecycle.py`'s replay config must pass the scene's `slo` to the client as `eval/perf.py` now does. kvcached 0.1.6 on vLLM 0.30: its function check, then one process per model from its checkpoint's HF directory (copies load the same directory). ServerlessLLM 0.8: store copies of both Qwen3Guard-Gen checkpoints and the native policy's GPU function. vLLM sleep 1 and 2: guest RAM at 8 to 16 models (level 1 keeps weights in host RAM; two 8B already take 33 GB). Always-resident processes with fixed shares: only counts whose weights fit 32 GB run, the others are recorded as not fitting. MPS (function pending) and time slicing (function r2 passes) with N processes. Aegaeon's policy, reimplemented on vLLM 0.30 with kvcached: not started.

## Coordinator

- Baselines, 11-26: XSchedv1.2.0 CUDA build/install/ldd/cache-clean completed under GPUlease, installed7MiB; eval/bench/evidence/xsched-v1.2.0-cpu.json. Subsequent framework99 had one PATH-only chroot lookup error (not scene coverage), normal-PATH rerunr4 passes99/99 framework-only, raw pyunit-r4.log. RQ3 pair functionr1 submitted after dry0, graph/queue/priority behavior unverified.

- Baselines, 11-26: kvcached0.1.6/vLLM0.30 functionr3 exit0 on both official full Qwen3Guard0.6B/8B fine-tunes resident together, patched MRV2 allocations and real completions; eval/bench/evidence/kvcached-function-r3.json. Both readable,8B repetitive. This is function evidence only; no RQ1 replay/capacity/quality claim. Next XSched build/function.

- Baselines, 11-26: kvcached supported0.30 functionr2 reaches patched MRV2/KV allocation, then fails sampler warm-up because wrapper PATH lacks existing ninja; eval/bench/evidence/kvcached-function-r2.json. Fixed PATH to include unchanged base tools, scene dry0; request/function retry pending. XSched buildr1 configuration found missing nested IPC/boost-ipc; exact pinned nested source fetched, buildr2 queued. Open upstream issue22 confirms transparent-only vLLM support; no install/suite/GPU pass claimed.

- Baselines, 11-26: kvcached r2 queued on GPUlease after refreshed dry0; own JSONL helper uses newline-only records. XSchedv1.2.0 source/pinned dependencies fetched (42MB), sm_120 genericLv1 and graph/shim source evidence in eval/bench/evidence/xsched-v1.2.0-cpu.json; CUDA build queued with no-guest discipline, install not yet claimed. RQ3 high-priority0.6B ShareGPT beside full-context27B AgentX scene/wrapper dry0; arrival-only/session and memory limitations explicit.

- Baselines, 11-25 00:27 storage freeze applied: no further downloads/environment or image copies. Removed only finished software download caches and two derived boot archives, preserving installed packages/source trees, fine-tunes and every raw receipt; eval/bench/evidence/storage-copy-cleanup-20261125.json. Historical freeze lifted for under5GiB downloads by11-26 coordinator; completed copies remain removed. kvcached r2 and native XSched build now queued per GPUlease; no stop condition remains. Assigned order remains kvcached function, XSched Lv1/xserver, libsmctrl sm_120, Aegaeon policy reimplementation.

- Baselines, 11-25: Native ServerlessLLM RQ1 runner headline-qwen2-sllm-native dry0; original controller/storage-aware scheduler/routers/autoscaler on documented local Ray topology, no ReplayPool policy. Live callback observer forwards text; integration overhead explicit. Own perf-sllm binary overlay fixes missing datasets; native backend/controller imports pass. eval/bench/evidence/sllm-native-cpu.json; GPU function/native behavior pending.

- Baselines, 11-25: Initial distinct-fine-tune kvcached scene headline-finetune2-kvcached dry0, official full Qwen3Guard-Gen0.6B/8B sources catalogued. Guard-task scope explicit; trace IDs retained as routing labels. Canonical downloadr2 exit0 for both, receipt eval/bench/evidence/rq1-finetune-download.json; native functionr3 exit0 on both fine-tunes, receipt eval/bench/evidence/kvcached-function-r3.json. This is not the full model-count curve.

- Baselines, 11-25: ServerlessLLM0.8 native store/TransformersBackend recorded mixed runner scene prepared, headline-qwen2-sllm dry0 and Python syntax0. Streams real generation callbacks and accepts native non-streamed function requests; no synthetic throughput/load times. This is a component control with common lifecycle admission; full upstream Ray policy baseline and GPU function remain open.

- Baselines, 11-25: Azure6 resident dry0 with canonical Strata bundle and explicit original vLLM shares/argv; eval/bench/evidence/azure6-resident-cpu.json records r1 malformed engine, r2 missing bundle and r3 reservation failure. Dense weights alone exceed VRAM; full-six feasibility is not claimed. Existing two-model time-slice scene supplies the feasible-count fixed-share control; GPU function pending.

- Baselines, 11-25: Azure6 sleep1/2 wrappers/scenes repaired and dry0; exact raw causes in eval/bench/evidence/azure6-sleep-cpu.json: missing IPC parent, stale Strata PYTHONPATH, sleep1 guest OOM, sleep2 external SIGTERM. Initialization allowance covers serial startup; workload/SLO/guest memory unchanged. Function and memory feasibility remain pending.

- Baselines, 11-24: AgentX27B SGLang HiCache scene/wrapper prepared at trained262144 context with original NEXTN MTP and memory settings; 23:30 CPU recheck: scene dry run and all four wrapper syntax checks pass; eval/bench/evidence/sglang-27b-hicache-mtp-cpu.json records full262144/NEXTN3/topk1/draft4. GPU function/active-context capacity unverified.
- Baselines, 11-24: KTransformers/kt-kernel/sglang-kt0.7.2 installed in a separate layered venv; source/wheel provenance in data.toml. CPU source review: NO same-GGUF qwen4exp server; exact file:line evidence in eval/bench/evidence/ktransformers-v0.7.2-architecture.json and base cont.md. Source inspection is the support evidence; no Flash GPU claim.
- Baselines, 11-24: two vLLM sharing controls (ordinary time slicing / driver-matched MPS) use the unchanged mixed 0.6B/8B trace and fixed0.20/0.70 fractions; 23:30 CPU recheck: both scene dry runs and each wrapper syntax pass; receipt eval/bench/evidence/mps-timeslice-cpu.json. Time-slice functionr2 exit0, both original requests answered (8B repetitive); eval/bench/evidence/timeslice-function-r2.json. MPS attachment/function pending.
- Baselines, 11-24: kvcached 0.1.6 overlay and server, qwen4/Azure6 control scenes prepared; both dry runs pass; copy-control metadata describes elastic KV with no sleep/static shares. Historical0.32 attempt failed before request; raw base-kvcached-function-r1 retained. Authors-supported vLLM0.30.0 installed in own perf-kvcached-vllm030 overlay; both control scenes dry0. CPU resolves27B/Flash architecture classes, not weight loading; eval/bench/evidence/kvcached-vllm030-cpu.json (Cutlass core pin/import also corrected). Fine-tunes downloaded; function pending;0.32 sleep/MTP unchanged. Azure6 retains Strata for Flash; not a six-model Prism result.
- Quote 445 (11-25): XSched, LithOS and Aegaeon are measured baselines too (`docs/osdi/experiments.md` RQ1 and RQ3's priority row). Lane `base`: XSched (OSDI'25, github.com/XpuOS/xsched) first, on the RTX 5090 around unmodified vLLM/SGLang servers, a function check of the RQ3 pair (latency-bound chat model beside a batch agent model) before any measurement. LithOS (SOSP'25) and Aegaeon (SOSP'25) published no code as of 11-25; the coordinator's code search decides artifact or a reimplementation of the paper's policy on the same Linux stack, written here before any work on them.
- How the quote 445 baselines run (coordinator, 00:30 UTC 11-25, from a code search: no LithOS or Aegaeon code in the SOSP'25 artifact results, arXiv, Zenodo or the authors' pages): XSched runs as released at its Lv1 level, the only level it implements on Blackwell (Lv2/Lv3 are Volta only), in transparent mode under `xserver` with the chat model at high priority; its open vLLM issue #22 means the function check comes first. LithOS: its kernel atomization rewrites Blackwell's launch descriptors, months of reverse engineering, so it is not reimplemented; its TPC partitioning is measured through libsmctrl once libsmctrl is shown to mask TPCs on sm_120 (else that cell reads not runnable on this GPU), named as such in the paper, beside LithOS's own baselines MPS active-thread percentage and stream priority. Aegaeon: its token-level turn scheduler (paper sections 4 and 5) is reimplemented on vLLM 0.30 with kvcached's shared KV memory, the closest runnable mechanism, and named "Aegaeon's policy, reimplemented"; function check before any measurement. Order in lane `base`: kvcached function check, XSched, libsmctrl on sm_120, then the Aegaeon reimplementation.
- Every hour: read both lanes' commits and notes, check each claim against
  the code and tests, correct a lane through its `resume-msg.md`, report the
  design's gaps, and add a line to `C:\Users\10678\modelos-control\supervise.md`.
- Coordinator, 11-24 12:00 UTC: R6's placement boundary (q27 above) is the cross-model VRAM budget of quote 424's line. Measured from R6's guest log: the device has 31.4 GiB; the resident 27B holds 30.4 GB (weights 21.0, KV 8.2, workspace 0.93, code 0.17) and Flash's Resources ask 6.9 GB (KV 4.1, workspace 2.5, local 0.19), about 37 GB together. Flash's residency ran beside the resident 27B and placed 0 of 6 groups, 0 program banks and 0 of 50 cache chunks in VRAM (`ROLE_GRAPH_VRAM`, `ROLE_GRAPH_CACHE_VRAM`); its Resources then parked the idle 27B, and the 29.1 GB that freed stayed outside Flash's placement; a 2,949-row prompt round took about 260 s, and the 27B's Upload waited for Flash to idle. Coordinator builds the design's per-Instance VRAM budget (design.md 6, quote 186): each Instance's share as a table a policy writes, read by graph residency, KV backing (already able to fall back to RAM) and Upload; what lies beyond an Instance's share stays in RAM mapped in place, so a neighbour with a waiting Request keeps its share; a neighbour's park moves groups up by `Move`. q27 reruns the shared case on it. Placement piece 1 `5efaf1990` (an idle neighbour parks before residency settles dense groups in RAM; R7 placed 6 of 6 groups, R6 0). Piece 2, the share table: `registry::vram_share` read by graph residency through `place_in_share`; `codex` exposes it through management as it did the class, after its current item; a scene then sets a share per model.
