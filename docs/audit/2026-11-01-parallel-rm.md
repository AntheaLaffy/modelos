# Multi-CTA execution and native RM audit — 2026-11-01

Local audit lane, America/Los_Angeles. Baseline project `ecd260a`,
following [f3219f5](2026-11-01-optim-cpu.md), with source/report refresh
through `6badffb`, with supplemental CPU/L2 review through `10ba9b0` and control reassembly
review through `8c55f81`. [Bounded evidence](../../results/archive/docs/audit/evidence/2026-11-01-parallel-rm.json)
contains independent raw checks, exact build pins/artifacts, failures,
timings and remaining limits. Current findings remain **0 high, 10 medium,
1 low open**. No product/protected document was edited and no agent was
created. No GPU or guest was launched by this audit.

## Clean reproduction

The audit rebuilt four components with clean tracked project/source inputs
and fresh output. Builders were sequential and used at most four jobs.
Compiler and firmware are provisioned inputs; no host driver was installed.

| Component | Documented command / pinned inputs | Result |
| --- | --- | --- |
| Multi-CTA ModelOS image | `CUDA_HOME=… L1_LAUNCH=parallel JOBS=4 L1_KERNEL_BUILD=/workspaces/build/parallel-clean bash serve/gpu-l1/build-modelos.sh`; public Linux805e7ba2d809bc1d2993153850cbc5ce9868345b, NVIDIA3751c47901dccc668830e38f8970c06788a4e314 | Initial standalone invocation FAIL in3s; after creating the missing output directory, PASS176s. Fresh image95454208 bytes; complete common entry audit passes. |
| Canonical public CPU kernel | `JOBS=4 LINUX_SRC=… BUILD_ROOT=… kernel/build.sh modelos-trim-cpu`; Linuxeb321a69567c2e157e9da13af4b0cf80de6221fe | PASS95s, image623616 bytes; complete common entry audit passes. This is the full public checkpoint, not the source-only thirteen-patch644096-byte image. |
| Public CPU serving image | `JOBS=4 bash serve/build.sh`; Linux805e7ba2 | PASS130s, image1057792 bytes; complete common entry audit passes. The earlier1061888-byte c165 image is historical, not this artifact. |
| Final native L2 graphics-removal variant | `L2_NATIVE_BASE=/workspaces/l2 bash serve/gpu-l2/build-native.sh no-gr-rtti`; Linuxf6c0a9435b0f20b953bb181cbccb4845d9a955d1, NVIDIA90b22e42650e33cce27ae16149bfd4b7870848ef, workload5d306454 | First attempt FAIL128 after2s because the audit clone's Git alternates were hidden by its private namespace. After making the project clone self-contained, PASS175s. Image95298560 bytes; complete common entry audit passes. No GPU execution by audit. |

Raw dev root: `/workspaces/build/audit/20261101-parallel`. Existing audit-owned
source caches were reused with clean tracked files and explicit checkout of
public pins; no owner's checkout was reset. Private mount namespaces map the
documented absolute `/workspaces` locations to owned directories and read-only
firmware/compiler dependencies. Fresh output differs from accepted historical
images by build metadata; matching file size is not asserted hash equality.
The unchanged3751 NVIDIA core target reused its previously built audit cache;
the changed90b core rebuilt affected units and linked again. Thus tracked
inputs and kernel output are clean/fresh, but these are not claims that every
generated dependency cache was purged. All four final ELFs have user GDT4/5/6 zero, no forbidden user-entry roots or
syscall-return instructions, and six interrupt-return IRETs.

**A12 reproduction detail, serve.** `launch/parallel.py:112-120` writes
`qwen-gpu.h` before creating its output directory; `build-modelos.sh:45-48`
calls it before another producer creates that directory. The standalone
builder fails with `FileNotFoundError: .../launch/qwen-gpu.h`. Only
`mkdir -p /workspaces/build/gpu-serve/launch` was added for the successful
retry. The full owner recipe runs `launch/prepare.sh parallel` first, which
creates the directory, so this is not evidence that the complete ordered
recipe fails. Make standalone-build prerequisites explicit or make the
builder initialize its output; this is a low-priority reproducibility detail
under A12, not another medium finding.

The documented compiler prerequisite was absent on dev. An audit-owned venv
was provisioned in7s with the exact owner metadata versions: nvcc/crt/nvvm
13.4.92, runtime13.0.96 and CCCL13.3.4.3.1. This minimal pip provision is an
additional environment step, not one of the four component build commands;
the guide specifies nvcc13.4/CUDA_HOME but does not supply that minimal
installation recipe. No global Python environment was modified. The generated
source SHA256 `da58339741cf1d25e6ee7436f225edf062fbe0e848c23bb3e6399e1fa859ff03`
and entire cubin SHA256
`a59ea7c8a7f503afc78ee1c891d0d339a55e0700ec2f815690364cb89eba312e`
match the committed ordinary-compiler witness exactly. No PTX/SASS edit was
needed. The L2 alternates failure was an audit isolation mistake, not a
product regression; its original log and failed result remain retained.

At entry only3.2GiB remained on the shared PVC. The audit removed2,180,064,990
logical bytes of its own completed-build `.o`/`.a`/`vmlinux.unstripped`
intermediates, checking retained image/ELF/config hashes before and after.
The cleanup receipt preserves exact directories and final hashes. Other
lanes' data/processes were untouched. Available space again fell below2GiB
after these builds; no additional model-copying test sandbox was started.

## CPU and multi-CTA raw evidence

The independently checked formal `tests/run.sh all` run
`2026-11-01-232433Z-1978569`, project907c062a, independently passes readback:
Unit115.768114s, Kernel276.705342s, Integration311.282429s. The source record
has thirteen core patches; the serving pin is805e7ba2. All nine retained
image/ELF/config hashes agree with the original JSON; full5x64 outputs,
concurrent/cancel prefixes and final115/115 admitted/released with zero live
resources match. This is **owner-run independent readback, not a fresh audit
test invocation**. Earlier independent audit integration and older formal
passes/failures retain their own source pins and verdicts. No composite
fictional `all` pass is constructed.

The audit independently reads the stock raw75908992-byte capture
SHA256`4b2a6e0ae016c0c02178bc5aab7686eba109fb3b4fec140e049bbf3e22d6d526`:
598 call/return pairs, zero reported gaps, and the first-launch QMD digest,
grid170x1x1/block256x1x1 agree with `graph-parallel.json`. The witnessed
source phase is `graph-launch-1-issued`; a single-node upload alone did not
expose the inline QMD. This remains a restricted, observed CUDA kernel-node
contract, not arbitrary CUDA graph/runtime relocation support.

Both native modes produce all320 original and128 long-shape tokens exactly:
**896 total**, including checked position cursors. All per-token timing sums,
means/medians and report arithmetic independently reproduce:

| Mode | Five-prompt decode tokens/s | 128/128 decode tokens/s | 128/128 output tokens/s including prefill | TTFT ms |
| --- | ---: | ---: | ---: | ---: |
| Finite one-node Graph | 32.051588 | 10.926161 | 7.979989 | 4416.616580 |
| Cooperative persistent queue | 28.422931 | 9.629931 | 7.043121 | 4985.690493 |

The exact frozen perf matrix supports757.306 output tokens/s for the normal
SGLang B1 128/128 point. Its ratio to7.979989 is94.900632, or ModelOS1.053734%
of that baseline. The report correctly treats this as a target comparison:
different arithmetic, seeds, prefill implementation and request boundary;
one acceptance pass rather than randomized SLO repetitions. The new image
has no TCP frontend and does not replace the earlier four-stream service.
Graph is favored for this tested decoder; no universal persistent/Graph
winner,1.3x OS benefit or strongest-engine parity follows.

The later five-node optimization chain `next=[1,2,3,4,-1]` now has a separate
passing native archive and exact console match. This new named run is recorded alongside the earlier
failed-chain/independent-node reports. A18 remains:
neither a passing dependency chain nor output equality distinguishes the
current full-set page permutations from table bypass.

**A17 remains medium.** The new multi-CTA archive
`kernel-uefi-20261101-231339` (image`d7f8bfc5…`) and full-chain archive
`…230638` (image`3d544117…`) also contain only `boot.log`/`result.json`.
The clean audit build is another artifact, not the missing exact accepted
image/ELF/config. The A17 instruction to freeze/locate accepted bytes and
source/compiler identities is unchanged. This extends one finding, not a
separate defect for each run.

The publication refresh checks the newer formal CPU run
`2026-11-01-233945Z-2061457` atd2951a8: Unit125.607057s,
Kernel313.558617s, Integration301.221617s, all PASS. All nine retained hashes,
golden/concurrent/cancel outputs and115/115 drain independently agree. All13
patch hashes match the trim reference and its recorded source-only tree.
The run’s disposable source directory has since been removed, so the actual
current index/worktree cannot be rechecked; retained binary/config/log hashes
are verified. This is now the latest checked CPU
checkpoint, again an owner run rather than a new audit invocation.

## L2 binary, protocol and claim verification

Independent readback covers **19 variants /57 archived binary artifacts**
from `context-and-catalog`, `graphics-code-removal`, `bootstrap-objects` and
the two newer `doorbell-and-fecs` variants.
Every retained size/SHA256, console hash, class row, register-set digest and
available final census agrees. The automatic `watch-observe` timeout remains
failed admission even though its raw runner says pass; missing final census
is unknown. The explicit watchdog notification is a separate positive test,
not proof of automatic watchdog policy or recovery.

The named-RM text inventory independently reconstructs all symbol intervals,
including duplicate local names, and unions overlapping addresses:
baseline3319550 bytes/16049 linked names; candidate3072276/13554.
The reduction is **247274 bytes,7.449022%**, a lower bound attributed by
symbol names, not a fraction of all driver functionality. The native build
still contains firmware, GSP/RM transport and resource ownership.

**A13 remains medium.** Independent ELF section parsing confirms the capsule
producer stores section-family sums under exact section names. For the final
candidate, exact `.data` is637056 and `.data..percpu`98976, while the capsule
labels736032 as `.data`; the original continuation's649728+98976=748704
remains the same defect. Prefix-family differences are recorded95 times
across these artifacts; these are instances of A13, not85 new findings.
Choose distinct exact/family labels and align producer, capsules and prose.

The full-stack tapes `joint2`/`mapped8` independently match hashes,
loss counters and all93 numeric control-opcode tallies, with211 requests and
211 replies each. The original5ebedb3 first-envelope comparison covered240693
bytes per direction; its historical receipt is retained, not reused as the
complete logical-message result. Owner8c55f81 reassembles one function71
continuation per direction using consecutive RPC sequence and declared size:
81952 parameter bytes =65440 initial +16512 continuation bytes.

The audit independently reconstructs those complete messages and verifies
all changed offsets. Each direction now compares257205 bytes: requests255709
equal/1496 changed or unpaired (99.418363%),198 wholly equal records;
replies255792/1413 (99.450633%),200 wholly equal. Tape hashes,211/93 counts
and changed-byte totals stay unchanged. Three unresolved SDK names remain
explicitly numeric. The corrected99.42% byte stability is not99.42% of RM
replaced; these are full-stock captures, not the native112-control stream.
The owner continuation fix is credited; no replay-semantic equivalence or
new RM-removal fraction is inferred.

Supplemental owner4896486 results now independently verify direct BAR0
doorbell mapping (CPU creations102/classes22/C661 zero) and explicit FECS
backing/map (103/23/C661 one), each64 GSP allocations/zero failures,
201/217 messages,17739 register offsets and checked release. These are
separate source changes, not a combined run. Their archived binaries/logs
are checked; the fresh audit build remains the earlier no-gr-rtti profile,
not an audit rebuild of these two newer variants. RM transport/memory/context
ownership remains. Neither source experiment closes A13.

## Design conformance at current pins

| Constraint | Implementing code/artifact and remaining boundary |
| --- | --- |
| Ring0, no service process/VM abstraction | Four fresh complete final-ELF audits;805e7ba2 `init/modelos_l1/launch.c:172-230`, native CPL0/mm-none/PID1 witnesses. Internal Linux kernel workers/page tables remain. A17 limits historical exact-ELF availability. |
| No libcuda/CUDA userspace; direct RM | NVIDIA3751c479 `src/nvidia/arch/nvalloc/unix/src/modelos-rm.c:8-49`;805e7ba2 `launch.c:73-91` writes GPFIFO and doorbell; `replay.c:497-510` binds direct resources. Compiler/stock reference and the new full-Linux K1 comparator may use CUDA; those are not ModelOS userspace execution. |
| Load-time compilation | `launch/parallel.py:112-120`, `parallel-variants.py:10-23`, builder`:45-55`,805 `launch.c:39-60`: ordinary offline compilation, typed footprint/geometry binding and code installation. Exact source/cubin reproduction supports this subset, not a complete arbitrary-model compiler. |
| Stable mappings, explicit privileged changes |805 `launch.c:39-60,73-91`; `parallel.py:64-72,99-107` uses fixed request/queue/barrier storage and system-scope request ordering. Descriptor/ABI writes at`:50-51` explicitly establish0x360/0x370 geometry. No per-request userspace VM is introduced. |
| Image/Instance/Request/Job/Task |805 `launch.c:143-147` still checks magic/byte count;`:172-230` remains a fixed request harness. A03 complete image/layout/platform admission, A05 `probe.c:110-112` failed-free ownership and A06 `serve_core.c:79-89,461-480` incomplete-connection lifetime remain. Full Rust domain/Job semantics are not demonstrated. |
| C2 three-part split | Previously verified K1 real KV/cursor data retention reconstructs fresh resources; it is not live-context adoption. New `gpu-kexec/experiments/linux-handoff/plan.md` and comparator sources are prepared comparison work, not a new accepted matched result at this checkpoint. Full C2/multi-request/Job/5-s/gateway boundaries remain. |
| Per-platform memory | Explicit discrete-GPU weight copies and bounded VRAM state;805 `launch.c:143-148`, `parallel.py:99-107`. No native GB10/coherence/unique-physical-page result or host-offload policy benefit is inferred. |
| Whole-path attribution | The measured decoder includes device barriers/serial prefill and excludes TCP/model upload; quotes46/47 same-engine/kernel, copies/scheduling/TCP/allocation/offload scenes remain unqualified. C3 remains deferred, not a gate for these functional checks. |

## Documentation, quality and exact handoffs

A18 is **partially addressed, still open**: owner d2951a8 narrows proposal
claims, and test6273d5b adds a discriminating wrong-mapping acceptance gate.
The actual stronger fixture/control has not yet been independently admitted.
A10 remains because these changes are proposals/test text; the protected
governing design's older status/clarification/isolation/C2 conflicts are
unchanged. A07/A08/A09 published metric formulas remain open. A12 keeps its
owner-reviewed migration and new standalone-build prerequisite detail.

The tracked-file census finds no `.pyc`, object/archive, cubin, binary model
or disk-image candidates. One identical config pair is a live input and its
historical witness (`gpu-kexec/configs/stock-producer.config` /`results/stock.config`);
it is not proven dead duplication. Generated diagnostic logs/JSON remain
owned evidence. No active patch, config or witness was deleted from Git.
All1064 immutable inventory rows match exact Git bytes/digests. The final
1383-local-link scan has zero broken targets or JSON parse errors. Of1328
external URLs,254 return HTTP200 and1074 are inaccessible; unchanged URLs reuse
this audit’s cached responses and additions are checked. Access details remain
in the bounded evidence;
anonymous private-blob404 is not proof that its exact Git object is missing.

| Lane | Paths / one outcome per finding or remaining boundary |
| --- | --- |
| serve | A03 public `launch.c` complete selected-image/layout/platform admission; A05 `probe.c:110-112` retain failed-free ownership; A06 `serve_core.c` bound incomplete/idle lifecycle; A17 `probe-modelos.py` and archives retain exact acceptance bytes; A18 `launch/optim*` distinguish wrong page selection. A12 `launch/parallel.py`/builder/guide make clean-output prerequisites explicit or initialize outputs. |
| perf | A07/A08/A09 `serve/perf/{bench,trace,report}.py`, `docs/perf/`: fix actual-submission TTFT, offered-window goodput and interval clipping, preserving original receipts; do not promote the94.9x target gap into an OS ratio. |
| l2 | A13 `summarize-native.py`, capsule JSON and `docs/gpu-serve/l2.md`: distinguish exact sections from families. Retain failed watchdog admission and scoped7.45% attribution/control-byte evidence; next removals need separate cold acceptance. |
| kexec | `experiments/linux-handoff/`, request-state results: keep baseline Linux/libcuda separate from ModelOS and preserve tested artifact/continuation/timing identities; prepared comparison is not accepted performance. |
| trim | `kernel/`, trim evidence: keep full public623616 versus source-series644096 identities; existing active source work remains untouched. No new trim defect found. |
| test | `tests/`, test records: latest805e7ba2 CPU acceptance verifies independently; retain A18 numerical sensitivity gate and exact artifact identities, including new1057792-byte serving image. No audit GPU rerun occurred. |
| repo | `docs/README.md`, `docs/repo-layout.md`, indexes: maintain current scoped acceptance and immutable inventories; finish A12 migration while preserving owned witnesses. |
| the coordinator | Protected `docs/design.md`: targeted A10 reconciliation with current CPU/multi-CTA/L2/K1 evidence and A18 limit; maintain C2 split and deferred C3. No protected edit by audit. |

Only this report, its JSON and the audit index are authored here. Existing
supervisor queues carry named paths/instructions; delivery/readback and
agent consumption are separate states. Later concurrent GPU publications
require their own evidence check and do not replace this bounded snapshot.

