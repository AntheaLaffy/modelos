# DPS continuity, optimization and source audit — 2026-11-01

Local audit lane, America/Los_Angeles. Main snapshot
2a77a1b5958cc686adcd767cf8bc607cf6196590; explicitly checked supplement
b7ec7c2 (production-source inventory, formal CPU rerun and A12 prose fixes).
This continues [c267859](2026-11-01-cpu-publication.md).
[Bounded evidence](../../results/archive/docs/audit/evidence/2026-11-01-dps-continuity.json) preserves the
independent arithmetic, source checks, hashes, commands and scope. Later
publication-parent changes do not enlarge acceptance. No GPU, guest, other
agent or product/protected-file edit was used by this audit increment.

**1 HIGH / 12 MEDIUM / 1 LOW open.** New A20 is a measured-source publication
gap, with valid numerical results retained. A02 still blocks the current
default CPU build. A12's previous budget/count errors are fixed; four absent
preload markers are a new low-severity completeness detail. C1 is unproved,
full C2 lifecycle unqualified and C3 deferred.

## New A20 MEDIUM: published optimization scripts differ from tested scripts

docs/megakernel/optimization/static/manifest.json:71 labels repository10f14c6,
but :85 records optimize-dps.py SHA256
216547e9c5baaa6ba9cee9d9c53955828385b83cbbd8970ab158cdb9c1afdede.
That commit's file, and the file still published at2a77a1b, hash to
f8f1a24d593ab0322af456279a12786dae0e781c6a53ce914fb8542c2fc984a1.
The same manifest :82/:86 names prepare-dps-experiment.py and dps-warps.py;
neither file is present in the frozen Git tree. dps-chunks.py named by later
profile manifests is also absent. These are exact Git blob/path checks,
not an inference from anonymous HTTP access.

Across20 manifests,79 file/revision labels disagree with their committed
contents. Of those,60 references (nine distinct path/hash pairs) have no
matching committed path version reachable from2a77a1b. The other19 do have
retrievable later versions. This does not prove that no private file or Git
blob exists elsewhere. Actual CUDA sources and19 extension binaries remain
available and hash correctly; the missing reproducible binding concerns the
generator/runner/helper snapshots.

The incompatibility is also concrete: published optimize-dps.py:46-60 has no
phase extraction and always assigns an eligible rate to qualified results.
Actual static-profile/result.json:1026,1173,1320 has phase_ns; :1474 correctly
sets eligible_rate to null. report-dps-experiments.py:62-71 expects that newer
format and suppresses profiling rates. The published old runner cannot
regenerate these receipts as written. The source publication is incomplete;
the stored numerical results themselves independently verify below.

Mega owner: publish the exact required generator/helpers and measured runner
versions, then bind every accepted/phase experiment to retrievable committed
contents or an explicit retained byte snapshot matching its recorded hashes.
Preserve historical manifests/hashes and failures; a silent replacement with
the newest script does not repair historical identity. Paths:
serve/megakernel/{optimize-dps.py,prepare-dps-experiment.py,dps-warps.py,dps-chunks.py},
docs/megakernel/optimization/*/manifest.json. Audit sent this evidence to the
existing mega/repo queues before publication and did not rewrite their code.

## Stock optimization: verified scheduling gain, native pair still pending

All20 manifest console hashes, declared four-vCPU/24-GiB shapes, unchanged
VFIO identities, configuration-parent single-axis comparisons and result
arithmetic verify.18 configurations pass all320 short,128 warm and3x128
timed output IDs:14976 successful token comparisons in total. Two profiling
configurations are excluded from selection, leaving16 eligible rates.
The576-thread variant really matches only246/320 short positions and is
excluded. The three-stage variant has a driver invalid-argument failure and
no numerical result; no zero throughput is invented.

| Selected observation | Recomputed value | Interpretation |
| --- | --- | --- |
| Fresh CLC reference | 511.898474152 output tok/s | One stock guest, median of3 warm request timings. |
| Static170 | 585.070819212 output tok/s | Same extension binary as reference; launch scheduling changes. |
| Static / historical511.2 | 1.144504732x | Correct published denominator. |
| Static / fresh reference | 1.142943081x | Fresh-reference comparison. |
| Target | 664.56 output tok/s | Not reached. |

The profile medians also agree: reference108.745728ms to first output,
141.065952ms for127 later outputs,0.000416ms tail and0.049406ms residual;
static92.970880/125.688192/0.000384/0.052262ms. Profiling builds remain
separate from selected rates. These are warm direct-ID GPU requests, not
TCP/SLO goodput. Tuning20 configurations and three within-guest timings do
not provide20 independent repetitions of the winning configuration or an
OS contribution. A20 limits clean regeneration of this measurement ledger.

## Selected DPS/TMA survives kexec: new requests on a live instance

The exact committed serve/gpu-kexec/dps/analyze.py was rerun CPU-only on
all six committed result/log pairs; its complete JSON equals summary.json.
Independent parsing also matches every stored request array and timing
marker subtraction. All27 raw-sha256.json rows verify.
There are21504 generated-token comparisons,10752 after kexec: each OS phase
checks24 requests/1792 IDs per guest. Both source shutdown probes pass in
each log (serial25 then26); the first receiver command follows that serial.

| Same cubin per OS pair | Linux median output tok/s | ModelOS median | ModelOS/Linux |
| --- | ---: | ---: | ---: |
| TMA/mbarrier atomic resident queue | 447.042281650 | 447.035935043 | 0.999985803 |
| Emulated copy/barriers, same queue | 351.767276047 | 352.050241178 | 1.000804410 |

TMA/emulated is1.270846699x on Linux and1.269807211x on ModelOS. Thus the
approximately27% difference belongs to the copy/barrier compatibility path.
These are three independent guest medians per copy mode; sequential OS phases
and unlocked clocks do not establish a sub-percent causal OS effect.
This uses atomic resident scheduling, separately from the stock static585
configuration. The earlier native emulated357.607/360.061 pair is historical.

TMA median quiescence-to-first-completed-new-request is1.506744475s;
kexec-marker-to-completion0.702980182s. Emulated medians are1.810049881s
and0.804222670s. Polling resolution is100ms. The endpoint is a whole new
64-output request; this does not resume an interrupted Request or measure
streaming TTFT. Initial loading/preparation and gateway reconnect are excluded.
The prior3.715s interrupted-request experiment has a different endpoint.

## CPU reproduction and source/retention checks

The frozen prepare.py was run in a private mount namespace using clean
upstream compile dependencies at5bb05f54 and the pinned f6c17b61 wrapper.
Both cubins recompile in1s and are byte-identical to the accepted artifacts:
TMA ea02e753672298af991efe00d786f762876bdb1a673a9d2892b10ff75ce3fcb3;
emulated b14089ea80ff12532e630cec65a56103be7ac9f88b37994ccdf443a54d77bcca.
This AOT compile invokes no GPU. An initial audit bind hid nested read-only
.git and exited128; recursive bind fixed that setup error. Both logs remain.

Thirteen named retained inputs (images, initrd, weights, two cubins, modules,
producer/publisher and oracles/header) match actual bytes/digests. Five source
pins exist in the recorded Git stores. Audit additionally fetches tested
receiver f8f3a768102d7026a9cea1c0c4983bae60e095b2 directly from the public Linux
fork into its own object cache. The K source binding is present; this does not
close A19 for the different old direct-L1 private-patched receiver.

The default kernel/build.sh, serve/build.sh, L1 builder, source pins and test
runner inputs checked here are unchanged from c267859. Fresh
JOBS=4 serve/build.sh still exits1 before compilation (0s) at a2eec0ec's
serve_core.c cmp. No new unchanged default-kernel/L1/full-all execution was
needed: the preceding147s L1 compile and81s full-fork kernel build remain
their own historical results. This increment freshly compiles the new AOT
and capture tooling and reads the new independent formal all-run below.

Supplement b7ec7c2 retains test run041320Z-2905759 at projectd37d84f7:
unit PASS112.654702663s, canonical C/Rust kernel PASS301.185639620s,
integration FAIL55.870735884s at the same source cmp. Six retained image/
ELF/config hashes, CPL0/mm-none20s workers/QMP quit, all20 ordered patch
hashes/tree04f4b18a9175a1e9537601cdadbbb0784f47dc1a,252 numerical records,
reference arrays and host aggregate checks independently verify. Serving
runtime was not reached. This is owner-run evidence, not an audit guest.

## Production sources and A12 corrections

At supplemental d4322d4/b7ec7c2, bash serve/kernels/prepare.sh and
python3 serve/kernels/provenance.py pass in8s in an audit-private namespace.
All15 copied source files independently match the installed wheel RECORD
and actual upstream297e54fd105e974cdf401e5b4d20253a22c16f90 bytes; the original
package license is retained. The capture library compiles. No capture/measure
guest ran. Builder libcuda/CUPTI use is outside ModelOS entry; source copying
does not establish executed module extraction or native Qwen qualification.
Quote54 is now recorded; kernels owner keeps those acceptance gates pending.

Test owner fixes the previous644096-size/708608-budget label and current20
versus historical17-patch count; audit verifies those A12 subdetail closures.
A12 still has the older recipe/input/status hygiene items. New low-severity
evidence: four of six K raw logs (emulated1/2, tma2/3) lack LOAD_END entirely,
not just a separate host polling timestamp. The other two observed durations
are about0.10045/0.10049s. experiments/dps/README.md:86-87 describes preload
markers generally; missing durations must stay unknown, not be attributed
solely to sub-100ms resolution. Kexec owner: identify missing records explicitly
and make any future separately reported preload cost require both markers.
This does not change the valid quiescence/kexec intervals or token verdicts.

Main-snapshot census:1188 immutable Git inventory rows pass,1743 local links
have no broken target,1504 external URLs comprise276 HTTP200/1228 inaccessible.
Supplement census:1778 local links,none broken;1506 external URLs comprise
276 HTTP200/1230 inaccessible. Unchanged URLs reuse the prior cache; no universal
live or semantic citation validation is claimed. JSON parse errors are zero.
Intentional per-run log/config/patch copies and quote54's upstream source copies
are evidence or inputs, not dead code merely because duplicated. No new
compiled binary/weight cleanup in another owner's Git area is justified.

## Design conformance and precise outstanding instructions

| Constraint | New exact code/artifact evidence and remaining boundary |
| --- | --- |
| Ring0, no process/VM abstraction | receiver.config:667-678 selects kernel-only/no NVIDIA/no executable formats; tma1/boot.log:1182/1188 records CPL0/pid1_mm-none. Kernel tasks and hardware mappings remain allowed. |
| No CUDA userspace/direct submission | Old-Linux producer.c:15-26 uses libcuda to resolve/load once. Public f8f3a768:init/modelos_dps.c:15-35 then validates and writes the resident queue with no RM/libcuda; normal L1's direct RM bridge remains a separate path. |
| Load-time compilation | dps/prepare.py:9-39 emits both cubins before entry; TMA helper resolution occurs in old Linux. No new runtime JIT is introduced. |
| Stable mappings/privileged changes | Public receiver:17-21 requires the retained reserved queue page and live PCI bus mastering. tma1/boot.log:1007 records16099483648 quarantined bytes/1GiB scratch. This preserves mappings, without proving reusable resource ownership. |
| Image/Instance/Request/Job/Task | The resident instance accepts new whole Requests. Interrupted Request KV/cursor, training Jobs and full Rust lifecycle are not implemented by this experiment; CPU domains remain partial semantics. |
| C2 three properties | Old data/device execution survive; receiver does not reconstruct RM or import a complete reclaim/cancel/epoch/interrupt/IOMMU control plane. Full C2 remains unqualified. |
| Platform memory | Discrete RTX old host RAM/VRAM stay pinned; no new native GB10/SMMU/coherence/unique-physical-page result exists. |

| ID | Owner / paths | Precise required outcome |
| --- | --- | --- |
| A02 HIGH | serve/trim; serve/sources.env, serve_core.c, build.sh:26-29 | Publish matching intended CPU source/pin, retain cmp and restore clean build/full CPU acceptance. |
| A03 MEDIUM | serve/L1; selected image producer, public launch.c/replay.c | Validate complete selected image/layout/platform/resource compatibility before live admission. |
| A05 MEDIUM | serve/L1; public init/modelos_l1/probe.c | Preserve resource/adapter ownership when recursive RM free fails. |
| A06 MEDIUM | serve; serve/serve_core.c:79-89 and transport loop | Bound stalled receive lifetimes/reclaim slots while preserving admitted drain/accounting; retain the16-slot negative. |
| A07 MEDIUM partial | perf; serve/perf/bench.py:98-136, docs/perf | Publish actual-submit TTFT and separate arrival/dispatch, migrating affected numbers. |
| A08 MEDIUM partial | perf; serve/perf/bench.py:203-239, docs/perf | Publish offered-window goodput with separate drain throughput. |
| A09 MEDIUM | perf; serve/perf/trace.py:24-43 | Clip every intersecting event before union accounting. |
| A10 MEDIUM partial | the coordinator; protected docs/design.md:365-368,489-490,753-755,821-826 | Target-update stale tests, link/backend and K/C2 statements from exact evidence, retaining deferred C3 and lifecycle limits. |
| A12 LOW partial | kexec/test/repo/serve/perf; K preload records and prior hygiene paths | Keep missing preload durations unknown; finish prior recipe/input/status hygiene; budget/count and five-fragment details are closed. |
| A13 MEDIUM | l2; summarize-native.py:9-13/results/doc | Distinguish exact ELF sections from section families in schema/prose. |
| A17 MEDIUM | serve; old Graph/optim manifests/native archives | Retain exact accepted image/ELF/config/source/vectors or keep unavailable historical artifacts explicit. |
| A18 MEDIUM partial | serve/test; paged-KV fixture/oracle | Retain a logical reference and a wrong-map/bypass control with changed required output that fails. |
| A19 MEDIUM | mega/trim; direct native-L1 receiver recipe/manifest | Bind that accepted modified receiver to an exact tested public revision/tree or prove public tree equivalence. |
| A20 MEDIUM | mega; optimization generator/runner/helpers/manifests | Publish exact tested script bytes and reproducible per-run source bindings; preserve historical hashes and excluded failures. |

Kernels owner: serve/kernels/ and docs/kernels/ have verified source provenance
and CPU build only. Qualify actual witnessed module/launch identities and native
model numerics/drain before making production-kernel execution/performance claims.
Current documentation correctly leaves this pending; no fabricated defect is added
for unfinished authorized work. Root README/current tests versus protected design
status remain A10; audit does not rewrite other owners' files.

Only this report, its bounded evidence and docs/audit/README.md change. Precise
instructions go to existing lane file queues in the controller/dev/VFIO locations.
File readback proves delivery; agent consumption remains unverified. All owner
source trees, dirty/index work, guests and GPU ownership remain untouched.
