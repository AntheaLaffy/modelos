# Documentation, metrics and hygiene audit — 2026-11-01

Baseline project: `8f15de15f2d6466264242fb7372368e9fc254cb5`.
Reports describe their own source snapshots; historical evidence is not rewritten.
The audit adds its own verified status and hands other owners their changes.

## Numbers, logs, JSON and source citations

| Report / evidence | Independent check | Result |
| --- | --- | --- |
| `docs/minimal-serve/README.md:160-171`, `results.json`, `tests.log` | All five 64-token outputs match `reference.json`; four complete concurrent outputs and the cancellation prefix match; 115/115 final balance and zero live counts; FUNCTIONAL_RATE JSON equals log JSON and recomputed ratios | **PASS for recorded numerics/accounting.** 64/11.58269643993117 = 5.5254836671158; 256/18.431643133983016 = 13.88915779993616. Whole-image static PASS is wrong: A01. |
| `docs/gpu-serve/l1.md:321-338`, `l1-qwen-checked.json`, `l1-qwen-result.json`, `l1-qwen.log` | Parse all 320 actual `got` tokens and independently compare with CPU reference; compare checked JSON arrays; recompute console/reference/runner SHA256; 126 input steps + 315 subsequent decode steps | **PASS.** 441 steps; 491.599743092 s rounds to 491.600; five decode rates round to 0.855, 0.865, 0.858, 0.853, 0.854. QEMU exit 0, CPL0/mm-none and successful release/free markers agree. This is historical functional evidence, not a new GPU run or speedup. |
| `docs/gpu-serve/l1.md:58-75`, raw PVC tape | Read-only stat/hash of `/workspaces/traces/l1/20261101-001103/events.bin` in modelos-vfio | **PASS.** 309142070 bytes; SHA256 `0c33fc445e39233d76cc3759c509ecb3acda693985c4394207b4114bbbb65ef4`. |
| `docs/gpu-serve/l2.md:38-46,153-197`, seven PVC manifests/tapes/counters | Read-only stat and SHA256; inspect each recorded compute/pass/QEMU-exit result; compare counter strings and joint hashes | **PASS for all seven recorded sizes and available counter totals.** joint1 160815322 bytes / `b74bac0a...`; joint2 161058538 / `bd6de848...`; all compute pass and exit 0. Initial run1/run2 lack dropped counters as the report states. Detailed replay-admission completeness remains the L2 lane's recorded negative result. |
| `docs/gpu-serve/kexec.md:89-124`, `serve/gpu-kexec/results/ram-result.json` | Compare 2097152-byte named region, warm/cold flags and FNV32 with the retained excerpt | **PASS for historical stock-to-stock RAM.** Does not prove model retention, GPU execution or context adoption. New ModelOS receiver evidence is separate, below. |
| All committed JSON and evidence-index rows | Parse JSON; recompute 147 indexed file sizes and SHA256 values | **PASS; no malformed JSON or indexed byte/hash drift.** The complete scan is retained outside Git; bounded results are in the linked evidence. |

The commit inventory checked hexadecimal citations in Markdown against project,
Linux and NVIDIA object stores. It distinguishes real commits from RM control
IDs, memory addresses, FNV checksums, UUID pieces and exported citation IDs.
All identified project/Linux commit citations resolved to commit objects.
Driver citations were supplemented from the VFIO caches and exact public
fetches for `194190ef...`, `9fddf51d...` and `61dcc937...`; the L2 recorder
revisions exist in its source object store. External research source pins
resolve through their immutable source URLs in the HTTP scan. The model
revision is a Hugging Face revision, not a missing ModelOS Git commit.
No nonexistent cited commit was established. Anonymous 404s for two private
ModelOS URLs are not evidence that their locally verified commits are absent.

This is an implementation/artifact consistency audit. It does not revalidate
every scientific number in the immutable exported the coordinator conversation or
recertify all literature claims. Those remain the research lane's source audit;
the export is explicitly provenance, not current measured ModelOS results.

## A07–A09 — Medium: perf metric definitions need correction before qualification

Read-only inspection in modelos-vfio found `serve/perf/` and `docs/perf/`
**untracked**, with an active baseline run's partial files. These are WIP and
not attributed to the committed project baseline. No live benchmark was altered.
Observed source hashes:

```text
3f8732204a29af7347170b57cf3539c025eacb7e10121cab59ee06e60a5adffe  serve/perf/bench.py
ea132c1af737e8f404d88c2c6d493787c942b6a94ccc12ae025a843a0e87c961  serve/perf/trace.py
408a6a148a0388a3e76dbe8170482471340715abe93cbdf1551863451d2e71ee  serve/perf/megakernel.py
c5cde535f2182edbf59832de1b87028725547d1408b20817ceb68218b45d292e  serve/perf/guest.py
```

**A07, TTFT.** `bench.py:97-99` records `start` immediately before preparing
submission, but `:129` computes TTFT from scheduled `due`. The test plan
`docs/test-plan.md:190-192` defines first-token receipt minus actual tokenized
request submission. For due=100, sent=100.5 and first=101, this reports 1 s
instead of 0.5 s; dispatch delay already has its own field at `:132`.

**Instruction → perf (`serve/perf/bench.py:129-135`): compute and name submission
TTFT using the actual submission boundary; retain scheduled-arrival latency and
client dispatch delay separately, and use the frozen declared boundary for SLOs.**

**A08, goodput.** Open-loop code at `bench.py:193-198` waits for every response,
then passes the complete drain-inclusive elapsed time to `summarize`.
`:227-228` divides SLO successes by that elapsed time; the test plan
`:209-211` requires the measurement arrival window. Calling the actual extracted
`summarize` on one SLO success with elapsed=20 returns 0.05 requests/s;
there is no offered-window parameter. This establishes the denominator choice,
not a measured performance difference.

**Instruction → perf (`serve/perf/bench.py:193-198,216-228`): retain the offered
window and drain duration explicitly; divide open-loop SLO goodput by the
declared arrival-window seconds, while reporting drain-inclusive throughput and
all offered/rejected/failed work separately.**

**A09, attribution intervals.** `trace.py:24-26,31,42-43` defines a GPU activity
span, selects CPU/CUDA intervals only by start timestamp, excludes intervals
starting before the span but overlapping it, and leaves selected CUDA durations
unclipped at the end. A CPU interval [5,15] overlapping a GPU span [10,20] is
lost, while CUDA [19,30] contributes 11 rather than one time unit. This makes
the reported union costs inconsistent with their declared boundary.

**Instruction → perf (`serve/perf/trace.py:24-43`): include every interval
intersecting the declared span and clip it to that span before union/per-step
accounting; preserve the note that overlapping CPU/API/GPU costs are not additive.**

Board energy is explicitly labeled in `bench.py:64-78,232`; it is not yet the
design's total-machine tokens/J. The current 3-repeat exploratory batch/rate
matrix is also not the frozen five-repeat, same-backend C1 protocol. These are
declared qualification gaps, not fabricated completed baseline comparisons.

## A10 — Medium: status drift, partially resolved during audit

At the baseline, `README.md:33` correctly records consolidated CPU FAIL,
while `docs/design.md:81-83,696,703` still says fresh consolidated results are
unpublished and marks the minimal CPU checkpoint done without its later static
failure. `docs/minimal-serve/README.md:148-150,167` still asserts the incomplete
static check as final acceptance. Preserve the functional checkpoint but name
the failed source/ELF boundary. A01 supplies a fresh reproduction of that defect.

During this audit, project `755785f` published Linux receiver
`ce804470d1510fce093fb1b49f03b99adaa0f26c`, the checked ModelOS warm RAM result,
and a kernel-only receiver ELF audit. The old failure manifest remains valid
history, but `README.md`'s Kexec row, `docs/gpu-serve/kexec.md:98-101,143-155`,
`docs/design.md:701,771-773` must no longer describe receiver linking as the
current blocker. No GPU/first-token/C2 claim is closed by this RAM result.

Two design-internal statements also remain stale: `docs/design.md:401-405`
asks for operator clarification that D1 (`:754-764`) has already decided;
`:704` lists isolation acceptance as an M4 blocker despite §0/D4 deferring it.
The later `bbc68e0` protected-document update was inspected; these statements
were still present. The audit did not edit the protected files.

**Refresh through project `9981f57`:** repo commits `ee3e2d3` and `9981f57`
now link the current consolidated CPU failure and ModelOS receiver evidence;
`6806168` explicitly labels the old Kexec failure table historical. Those
owner portions of A10 are closed. The protected design still has the old status
rows, D1 clarification and isolation gate (their line numbers shifted by six
after quote 45). the coordinator's portion remains open; the original evidence above is
kept as the baseline finding rather than presented as unchanged current README.

The same refresh includes L1 project `7e71dd5`/public Linux `bb3f4e4`:
15 resource operations and 20 symbolic slots, compiler rejection of three
invalid-format cases, and two checked guest layouts using the same image/trace.
The audit independently checked both additional 320-token arrays against the
CPU reference and their console/runner hashes. The latest source closes A04;
its image-header gate and recursive-free failure path leave A03/A05 open.
No GPU was used for this verification. Newly recorded quote 45 requires graph,
persistent/hybrid and standard GPU mechanisms; the two existing layouts do
not establish those launch comparisons.

The complete committed-document scan was repeated at `9981f57`: **825 local
links/anchors and 228 indexed size/SHA256 rows pass**, with no malformed JSON.
There are still 229 distinct external targets, 224 accessible and the same
five access failures. The baseline counts above remain pinned to `8f15de1`;
the larger counts reflect newly published evidence and indexes, not repairs
to previously broken local links. Audit-owned additions receive a separate
local-link/JSON/verdict self-check before commit.

**Instruction → the coordinator (protected design), repo (`README.md`, indexes), kexec
(`docs/gpu-serve/kexec.md`) and serve (CPU report): reconcile these exact rows
against dated static/runtime results and `755785f`, retain historical failed
evidence, keep C2 and K1/K2 unqualified, and remove superseded clarification/
isolation gates from the current-status description.**

## A11 — Medium: inaccessible links limit the public artifact

The committed Markdown/HTML-link scan checked **668 local file/anchor links**:
all resolve. It checked **229 distinct external targets**: **224 returned 200**;
five remain inaccessible. An HTTP success only establishes target access, not
scientific correctness. Public GitHub source pages and local Git objects provide
separate evidence for source pins.

| Target | Source and line | Observed result / responsibility |
| --- | --- | --- |
| `github.com/agent-sight/server-manage/blob/main/docs/configuration-decisions/2026-10-31-vfio-dev-template-g485.md` | `docs/design.md:450,697`; proposal `:473,728` | Anonymous 404. May be private; no public access established. the coordinator owns protected citations; repo owns artifact navigation. |
| `github.com/yunwei37/modelos/commit/2dbef84920d2aad71fc19911a6fc29d07ec5fbd2` | `docs/proposals/review-notes.md:12` | Anonymous 404; commit exists locally. Proposal/repo owners. |
| `github.com/yunwei37/modelos/tree/6405147e608f18d91e4472bc66abb5d0a8e7ff11` | proposal `:16`, review notes `:5` | Anonymous 404; commit exists locally. Proposal/repo owners. |
| `doi.org/10.1145/3102980.3102992` | immutable reference export `:833` | Publisher 403 after redirect. Access failure, not a proven invalid DOI. Repo should add accessible navigation outside the export. |
| `pdos.lcs.mit.edu/papers/exo-sosp97/exo-sosp97.html` | immutable reference export `:771` | TLS hostname mismatch; no insecure TLS bypass was used. Repo should verify an authoritative accessible mirror outside the export. |

**Instruction → repo/coordinator/proposal owners (paths above): provide verified,
reader-accessible evidence links or explicit access requirements/alternate
bounded evidence, preserving the immutable conversation and leaving protected
design edits to coordinator. Do not call private 404s nonexistent commits.**

## A12 — Low: generated-output and duplicate evidence debt

The tracked-blob scan found no model weights, VM disks, object/ELF binaries or
trace archives to remove. `tests/bin/qemu-system-x86_64` is source, and resolved
kernel `.config` files are intentional reproduction inputs. It found no duplicate
live patch/config blob requiring immediate deletion.

Known owner-maintained generated output remains: the incomplete
`serve/gpu-l1/normalized-candidate.json` is **2147282 bytes**; trim's
`docs/kernel-trim/trim/mm-to-final-bloat.txt` is **574114 bytes**, with two more
dense bloat tables above 100 KiB. Full integration-build logs at
`docs/test-results/2026-10-31-000518Z-578011/evidence/integration-build.log` and
`2026-10-31-0012-runtime/evidence/integration-build.log` are byte-identical.
Other identical JSON/summary paths are mostly explicit dated latest aliases or
separate provenance copies; an identical/empty blob is not by itself a defect.

The existing `docs/repo-layout.md:77-124` already records ownership and migration
intent. The two serving patches and the Git-history patch extraction are live
inputs; deleting them would break the documented CPU recipe. Unreferenced-looking
historical configs are not proven dead code merely by a textual caller search.

**Instruction → serve/L1, trim, test and repo (named paths): apply the existing
owner migration plan when updating producers/consumers, externalize unbounded
candidate/dense outputs or duplicate full logs with immutable hashes and bounded
indexes, and retire historical configs only after confirming their supported
reproduction callers. Preserve all currently relied-on evidence bytes.**

No other lane's generated file was removed. The safe audit-owned repair is the
new current-status index and these source-grounded reports; the repo owner must
add their links to `docs/README.md` because that file already has an owner.
