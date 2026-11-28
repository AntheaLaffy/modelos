# Controller cuts, memory owners and backend audit — 2026-11-01

Local audit lane; America/Los_Angeles. This continues
[the control reproduction audit](2026-11-01-control-repro.md). The implementation
snapshot is `ea1679f`; supplemental test/documentation review is bounded by
`d2bc24a`. The clean CPU build uses public Linux
`f152463669f2e3d20b6bdb814b33e6f65784d218`; serving remains independently pinned
to `805e7ba2d809bc1d2993153850cbc5ce9868345b` / NVIDIA
`3751c47901dccc668830e38f8970c06788a4e314`.
[Bounded evidence](../../results/archive/docs/audit/evidence/2026-11-01-controls-backend.json) retains exact
identities, timings, output comparisons, artifact/storage checks and limitations.

**0 high, 10 medium and 1 low findings remain open.** No product finding is
newly closed in this increment. A12's test-reference subdetail remains closed,
now with an independently checked 17-patch run; A13 persists in four new L2
variants. Successful stock-DPS numerics are new progress, not C1 acceptance.
Only this report, its evidence and the audit index are changed. No GPU was
used, no other agent was started, and protected or other-owner files were
not edited.

## Current design conformance

The earlier full matrices remain historical. The following checks update the
current implementation boundary; a destination gap is not presented as an
observed failure of the functional fixture.

| Design constraint | Implementing code / artifact | Verdict and remaining boundary |
| --- | --- | --- |
| Ring 0, no process/VM service abstraction (§§3,5) | `serve/serve_core.c:216-224`; `kernel/audit-entry.py`; new `f1524636` ELF and `cold-boot.log` in the raw receipt root below | Four CPL-0/mm-none workers, 20-second progress, return 37 and common entry audit pass. User GDT slots 4/5/6 are zero; no forbidden user-entry symbols or syscall returns; six kernel IRET sites remain for IRQ/NMI. Retained kernel tasks/page tables are allowed mechanisms. C CPU/Rust boot is not a complete Rust model runtime. |
| No libcuda/CUDA userspace; direct RM (§8) | Public `3751c479:src/nvidia/arch/nvalloc/unix/src/modelos-rm.c:8-49`; `serve/gpu-l2/build-native.sh:39-42,59-78`; hash-checked native boot logs | L1 remains direct built-in RM; the new L2 variants still use RM allocation/context/bootstrap/transport. Ordinary stock-DPS Torch/CUDA runs are before/outside ModelOS entry and do not qualify the kernel-only path. |
| Load-time compilation, mature engine (§§0,7,D1) | `serve/gpu-l1/build-modelos.sh:31-53`; `serve/megakernel/qualify-dps.py:15-56`; `docs/megakernel/README.md:120-179` | DPS passes the recorded target-model stock numerical gate. Native ordinary-cubin loading, checked layout/launch metadata and matched Linux/ModelOS execution remain pending. No runtime JIT/libcuda is admitted by this new result. |
| Stable mappings, explicit privileged changes (§5.1) | `docs/gpu-serve/l2.md:1010-1065`; public direct-DMA kernel `b0874bbee` / driver `d936ba3`; raw `L2_DIRECT_DMA` map/unmap records | Three real VA reservations are returned before owner retirement. This is explicit privileged allocation/mapping, consistent with the selected mapping discipline, not a process paging service. The independent flush page is device-owned across client-root release; PCI-remove release was not exercised. No combined DMA+flush variant is inferred. |
| Model Image / Instance / Request / Job / Task (§4) | `serve/qwen.h:29-56`, `serve/serve_core.c:40-58,176-210,285-380`; public `805e7ba2:init/modelos_l1/launch.c:143-147` | Working immutable CPU weights/domain arenas and request lifecycle remain. A03 complete image/platform admission, A05 failed-free ownership and A06 bounded receive lifetime remain. Full generation/epoch Task, Instance and real training Job/optimizer semantics are destination work. C3 hostile-isolation work remains deferred. |
| C2 retained data / reconstructed execution / live context (§9,D2) | `serve/gpu-kexec/experiments/request-state/`, checked [previous request-state evidence](2026-11-01-optim-cpu.md); new exact 18-patch KHO tree | CPU source reconstruction is not a new GPU handoff. Prior single-request KV/cursor recovery remains partial C2; live-context adoption, multi-request/Job state, gateway timing and the five-second target are unqualified. |
| Per-platform memory (§9.1,D3) | RTX L2 VA/heap/DMA witnesses; `docs/design.md:520-543` | RTX host/device regions have explicit owners. No native GB10/arm64 or shared physical-page accounting result is added. An RTX DMA address or retained RAM cannot establish the GB10 coherence/SMMU/KV-capacity contract. |

## Clean builds and exact source reconstruction

Raw audit root: `/workspaces/build/audit/20261101-controls` in modelos-dev.
Public source caches are audit-owned; their tracked sources are clean at
selected pins. Fresh kernel output starts empty; installed tools and retained
source/driver build caches are prerequisites. This is not a virgin-host build.
No owner source/cache was switched or cleaned.

| Component / documented command | Independent result |
| --- | --- |
| `JOBS=4 LINUX_SRC=<audit cache> BUILD_ROOT=<raw root>/build kernel/build.sh modelos-trim-cpu` | PASS, **87 s**. bzImage **623616 bytes**, ELF **10987200 bytes**; common entry audit passes. |
| `BUILD_ROOT=<raw root>/build BOOT_TIMEOUT=30 kernel/boot.sh modelos-trim-cpu` | PASS, **30 s**. One CPU-only **1024 MiB / 4 vCPU** guest, no disk/initrd/network/GPU; four workers reach elapsed 20 s and CPL 0/mm-none; return 37; QMP quit, exit 0 and socket absent. |
| Official `tools/modelos/export-trim-series.sh`, with and without `--with-kho` | All **17 / 18** ordered patch hashes match owner records. Isolated Git indexes apply to upstream `2ff600d2`; trees exactly **c6d8a9af6e76523735339efd992be87bfe0632bd** / **67fe875841ddc23ab2b5f58cf23ca2d2d2cdf378**. No source worktree/index is replaced. |
| `JOBS=4 L2_NATIVE_BASE=<audit root>/l2 serve/gpu-l2/build-native.sh direct-dma` | First attempt **FAIL, exit 2, 167 s**: missing absolute firmware prerequisite. Resume with the same partial output and read-only firmware namespace: **PASS, 47 s**, `L2_NATIVE_READY`, common entry audit passes. This retry is incremental completion of the initially fresh output, not a second independent clean build. |

The L2 command uses public Linux **b0874bbeee4714d751a13dd002782960ab81403f**,
NVIDIA **d936ba3ade3ff3097a26e94dabd56bdf695546c3**, frozen workload
**5d306454ca2906e3ff6b3b1b084e657180d541ab**. `native.config` still requires
`/workspaces/build/gpu-serve/reference/root/lib/firmware/nvidia/615.78.08/`.
The original error names missing `gsp_ga10x.bin`; no guest was started.
The already-provisioned audit firmware from the documented reference recipe
was bound read-only at that location **inside a private mount namespace**.
The empty mountpoint created for that namespace was removed after completion.
An initial setup preflight stopped before retry because that mountpoint did
not exist; no product/config change was needed. Full original/retry logs and
firmware hashes remain. The nonfatal NVIDIA compiler-version probe warning
also remains visible; do not confuse it with the fatal missing-input error.

`serve/build.sh` and `serve/gpu-l1/build-modelos.sh` inputs have not changed
since the previous audit's independently passing builds. Those exact earlier
results are linked rather than relabeled as new builds. The changed L2 build
and new canonical kernel were exercised here. Neither invokes a GPU.

Trim owner's two new public source commits are `17b6f0490f95` and
`020c20a40304`: Generic Netlink controller queries and bus/driver sysfs
dispatch are excluded from kernel-only source branches. Evidence includes
`f1524636:net/netlink/genetlink.c:1353,1426`,
`drivers/base/bus.c:87-147,155-226`; normal Linux branches and automatic
driver probe remain. All **12 stage/profile arithmetic records** in
`docs/kernel-trim/controls/summary.json` recompute. Both stage clients match
320 golden tokens/concurrent/cancel prefixes, finish 115/115 and zero live
state; bounded cold/warm logs agree with the reported 2-MiB/FNV witness.
Original full-console digests were not independently rehashed in this check.
Compressed CPU/service size stays 623616/984064 bytes; fewer symbols/source
positions are not a measured performance benefit.

## Formal CPU results and harness closure

The latest independently checked full `tests/run.sh all` is
**2026-11-01-011621Z-2457003**, project **feb47fd2a4c8ca6e3c2bad07149baf77f2cf73fa**:
Unit **118.600222 s**, Kernel **290.396243 s**, Integration **277.871997 s**,
all PASS. Its 17-patch reconstructed/expected tree equals the independent
tree above. Nine retained image/ELF/config bytes and SHA256 values match.
All five 64-token outputs, four concurrent outputs, cancellation prefix,
115/115 final accounting and zero active/live/arena/user-task counts verify.
Serving is still the independent `805e7ba2` source; it is not silently rebased
to the canonical trim pin.

The preceding **010052Z** full 15-patch run separately verifies:
Unit **105.773736 s**, Kernel **299.423238 s**, Integration **251.942660 s**,
also with nine retained hashes and correct output/balance. Both earlier
002819Z and still older failures/passes remain literal historical runs.
These are readbacks of actual complete runs, not a composed all-suite PASS.

Owner `feb47fd:tests/kernel_series.py:80-87` now prioritizes the controls
record; `tests/run.py:104-110` uses the matching sysfs-stage image provenance.
The actual selector function was executed CPU-only with 17/15/13/9 manifests
and a mismatching hash list; all matching trees and mismatch rejection pass.
A12's test-reference subdetail therefore remains **closed**. Serving's
frozen-protocol regeneration and fresh-stage ordering subdetails remain open.

## Mature backend: accepted stock numerics, pending native qualification

At `ea1679f:docs/megakernel/README.md:120-179`, recomputation from actual arrays
confirms:

| Candidate | FP32 golden full streams | Same-precision HF full streams | B1 128/128 median output tokens/s |
| --- | ---: | ---: | ---: |
| AlpinDale original / corrected RoPE | 0/5; **11/320 positions** | BF16 0/5; **16/320 positions** | **490.758210**, diagnostic only |
| Head size 256 | **3/5** | BF16 **1/5** | **488.255722**, diagnostic only |
| Padded-384 head | **3/5** | BF16 **1/5** | Unknown; timing stalled, manifest `pass=false` retained |
| Unmodified Qwen DPS, FP16, auto/CLC | **5/5, 320/320** | FP16 **5/5** | **511.240507** |

All rates recompute as 128/elapsed, then median across three repeats. Every
DPS repeat's actual 128-token array also equals the independently produced
versioned `docs/gpu-serve/l1-parallel-128-reference.json` output. Six retained
build-log/extension artifacts match exact length and hash. All four published
console byte hashes match their manifests, including the aborted timing run;
QEMU exits and reported post-run VFIO identities are checked read-only.
Here `manifest.pass` is the runner boundary, distinct from the per-case
numerical verdict: original AlpinDale can have a successful guest lifecycle
and failed numerics simultaneously.

The forced-input records show original head selection 40864 versus full
projection argmax 14582 on its own final hidden state; the 256-thread record
selects 14582. Equal reported hidden-error scalars do not independently prove
that every hidden-vector byte is identical: those full vectors were not
recomputed by this audit. The CPU 384-thread lost-peak witness was already
independently established. The barrier-race attribution for the padded timing
stall remains a hypothesis, not an isolated causal GPU experiment.

DPS is bounded stock target-model numerical qualification at its declared
precision and B1 shape. B16 is unsupported. No native DPS image, validated
loader/resource contract, kernel-only execution, native TCP/cancel result,
same-engine OS comparison or SLO/energy qualification is inferred. The existing
handwritten path stays a functional/size control under quote 48. No GPU was
used by the audit, and no competitive win is manufactured from these rates.

Publication supplement at8b6bc40: a new, explicitly patched FP32 activation/KV
mode independently passes readback of320/320 short tokens against CPU and its
retained HF/FP32 arrays. Each of three128-token timed outputs matches the
versioned128-input reference; recomputed median is470.491177 output tokens/s.
The committed console hash and successful guest lifecycle match. Earlier BF16
failures/padded timing stall remain historical negatives; this new precision
mode does not retroactively qualify them. The completed bounded run is liveness
evidence, not a universal barrier-race proof. DPS remains the owner's selected
native-port candidate; neither candidate has new ModelOS acceptance here.
The supplement does not extend the d2bc24a mechanical inventory/link census.

## L2 evidence, mapping owners and continuing A13

At `67746d1`, four added variants (`no-usermode-class`, `control-phase`,
`direct-dma`, `flush-owner`) retain **12** exact logical binaries. Independent
decoding/hash checks verify each image/ELF/core object. Gzip encoded hashes
and decoded hashes agree with `storage.json` and the original measurements.
All boot hashes, aggregate RPC/MMIO counts, register-set hashes and successful
root-free markers agree. This is lossless representation, not discarded
accepted ELF evidence; A17's distinct L1 archives are unaffected.

Raw `direct-dma/boot.log` verifies actual VA allocation 0x120000000 /
0x120200000 /0x120210000, reservations 2097152/65536/4096 bytes, and each
unmap's reservation zero/status zero. Heap free bytes return from
140736949313536 to 140736951480320. `flush-owner/boot.log` records a 4096-byte
all-zero device-owned coherent page at DMA/physical 0x1022fa000 and
`rm_memdesc=0`. Its PCI-removal destructor is source evidence only; QMP exit
does not test that release path.

`control-phase` has 60 control opcodes and 112 request/reply pairs, matching
function 76 totals. The sole failed opcode is 0x20800a87; 0x20800a22 has 81952
parameter bytes and requires the already-accounted continuation. Bootstrapping
and teardown retain 201/217 messages and 64 GSP class allocations. A measured
zero instrumented RM RPC/MMIO delta around launch excludes direct consumer
writes and is not a proof that the machine executes no RM instructions.

The committed MMIO parser was rerun CPU-only on both complete stock tapes,
changing only its output destination. Tape digests, record ordering/counters
and the published classification agree: 17740 observed offsets per tape,
17478 PRAMIN write offset/width pairs, 262 non-PRAMIN offsets, 18594 common
ordered writes; value-set classes 17454 single / 63 multiple / 4 changed.
The retained full inventory digest also matches. This is observed protocol
evidence, not an address-relocation mask or an RM-free replay implementation.

The committed MMIO parser was rerun CPU-only on both complete stock tapes,
changing only its output destination. Digests, sequence/counters and the
published classification agree:17740 observed offsets each,17478 PRAMIN write
pairs,262 non-PRAMIN offsets,18594 common ordered writes; value-set classes
17454 single/63 multiple/4 changed. The full inventory digest also matches.
These are observed protocol bytes, not relocation masks or RM-free replay.

**A13, medium, remains:** `serve/gpu-l2/summarize-native.py:9-13` deliberately
sums section families but stores keys as exact section names. New examples:

| Variant / vmlinux | Capsule `.data` | Exact ELF `.data` | `.data..percpu` included |
| --- | ---: | ---: | ---: |
| no-usermode-class | 735968 | 636992 | 98976 |
| control-phase | 736032 | 637056 | 98976 |
| direct-dma | 735968 | 636992 | 98976 |
| flush-owner | 736096 | 637120 | 98976 |

The binary is consistent; the capsule's label is wrong for an exact-section
interpretation. This is the existing A13, not four additional findings.
Rename aggregate fields or emit explicit exact/family fields, then regenerate
capsules and align prose while preserving frozen historical receipts.

## Documentation, hygiene and unresolved owner instructions

At supplemental snapshot `d2bc24a`, **1188 immutable inventory rows** match
their exact Git objects/lengths/digests; **1528 local Markdown links** resolve,
with no JSON parse errors. Of **1469 external URLs**, **266** return HTTP 200
and **1203** are inaccessible; unchanged URLs reuse the explicitly retained
earlier HTTP cache. Anonymous private GitHub access is not a missing object.
These are bounded mechanical checks, not semantic validation of every
external citation. The full current finding list and earlier negative controls
remain in the [audit index](README.md).

The tracked-file census finds no `.pyc/.o/.a/.cubin/.bin/.qcow2/.raw`
candidates. The only identical patch/config pair is the K producer input and
its retained `results/stock.config` witness; duplication alone does not prove
dead code. No new stale executable or safely removable owner evidence was
established. Under PVC pressure, only 2373 `.o/.a` intermediates in the two
completed **audit-owned** build outputs were removed (399745238 logical bytes).
Before/after image/ELF/config identities are unchanged; full build/boot logs,
final artifacts, source caches and all other owners' paths remain intact.

The tracked-file census finds no .pyc/.o/.a/.cubin/.bin/.qcow2/.raw candidates.
The only identical patch/config pair is the K producer input and its retained
results/stock.config witness; duplication alone does not prove dead code.
No new safely removable owner evidence or stale executable was established.
Only2373 .o/.a intermediates in the two completed audit-owned outputs were
removed (399745238 logical bytes), with unchanged final image/ELF/config hashes
and retained full logs/source caches. No other owner path was reclaimed.

**A10 remains medium:** protected `docs/design.md:132-138,394-401,454-457`,
§8.2, §9.2, §13 and D2 still contain the old consolidated-test, GPU, receiver-link,
D1-clarification or isolation/status contradictions. The root README cannot
truthfully be made identical to both a current result and those stale design
sentences. The design's current-status text is wrong at these points; the
new source/JSON/logs do not need to be reverted. Only the coordinator may reconcile
the protected sentences. Quote-48 engine policy is preserved.

| Finding / owner | Precise instruction and paths |
| --- | --- |
| A03 / serve | Public `init/modelos_l1/launch.c`, replay/image producers: validate the complete selected image/layout/platform/resource contract before live admission. Keep the trusted fixture's limited status explicit. |
| A05 / serve | Public `init/modelos_l1/probe.c`: on recursive RM-free failure retain ownership, adapter and referenced storage until safe recovery; do not execute the success release path. |
| A06 / serve | `serve/serve_core.c`: bound incomplete-frame and idle connection occupancy, with correct admitted-work drain and slot release. |
| A07 / perf | `serve/perf/bench.py`, `docs/perf/`: publish actual-send TTFT, separate dispatch/planned-arrival latency, migrate the old results/bounds. Frozen v2 correctness does not publish the main-source correction. |
| A08 / perf | Same paths: use the frozen half-open N/rate offered window for SLO goodput; retain drain throughput with its own denominator and recompute affected results. |
| A09 / perf | `serve/perf/trace.py`, reports: clip every intersecting CPU/API interval before union accounting; retain the recomputed old/new values and attribution limit. |
| A10 / the coordinator | Protected `docs/design.md`: targeted status/D1/C2/deferred-isolation reconciliation using the checked 17-patch CPU, stock DPS and bounded L1/L2/K results; preserve incomplete C1/full C2/native GB10. |
| A12 / serve, perf, repo | `launch/parallel.py`, throughput recipe and `throughput/freeze-protocol.py`: initialize the output before first write and identify committed regeneration inputs, or explicitly document the self-contained frozen artifact workflow. Maintain owned migration/navigation. Test selector subdetail is closed, not a request to fix it again. |
| A13 / l2 | `summarize-native.py`, `results/{control-phase,memory-ownership,continuation}.json`, `docs/gpu-serve/l2.md`: distinguish exact sections from families, regenerate and label consistently. |
| A17 / serve | `probe-modelos.py`, Graph/optim native manifests/archives: retain accepted image/ELF/config/source/compiler identities and checked outputs, or keep exact availability limitations explicit; fresh builds are separate artifacts. |
| A18 / serve, test | `launch/optim.cu`, native loader, page-selection report: retain an independent logical-state oracle and a wrong-map/bypass control whose required output changes and fails; roundoff or full-set permutation equality is insufficient. |
| Destination gates / mega, serve, test | `serve/megakernel/`, native image/load/acceptance paths: carry qualified DPS source/precision/shape/artifact identities into actual kernel-only correctness before matched performance admission. Preserve failed candidates and unsupported B16. Implementation route remains the owner's decision. |
| Destination gates / trim, kexec | `kernel/`, `docs/kernel-trim/`, K experiments: retain source/config/compiler/console identities; do not relabel CPU export or independent data/reconstruction tests as live context or full C2. |

Messages are appended to existing controller and Workspace owner queues,
with file readback. **Consumption by running agents remains unverified.**
No lane is interrupted, concurrently resumed, replaced or prescribed a new
implementation route. Only audit-owned reports/evidence are committed.

