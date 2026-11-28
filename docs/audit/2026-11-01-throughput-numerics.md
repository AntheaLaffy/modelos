# Throughput, numerical gates and production-source audit — 2026-11-01

Local audit lane, America/Los_Angeles. Frozen
90197e53adedcfa04fa56183f94a1837eb599fa0. This checks the96 paths through
57bb0cb deferred by the [previous audit](2026-11-01-l2-firmware.md): public
native TCP, broader DPS rejection, production BF16 baseline/source notices
and formal CPU run045632Z. Protected instructions/design and eleven recorded
governing/default-build inputs remain byte-identical to403a63e. The
[bounded evidence](../../results/archive/docs/audit/evidence/2026-11-01-throughput-numerics.json) retains the
independent arithmetic, hashes, command scope and source/reproduction limits.
Later publication-parent changes do not silently enlarge acceptance.

**1 HIGH / 13 MEDIUM / 1 LOW open; new A21, no finding closes.** A02 still blocks
default CPU serving. A17 now includes the explicitly lost final-public
vmlinux; A12's frozen-source/provenance limitations also affect the new
stock baseline. New numerical rejections are correctly reported by owners
as failed eligibility gates; pending backend integration is not mislabeled
as a newly discovered false success. Audit changes only three audit files,
uses no GPU/other agent and starts zero guests. Owners' recorded8/24-GiB
guests are read-only history, not audit guest starts.

## Native public TCP: actual output arrays and SLO tails

The frozen analyze-native.py fast-final-public and analyze-stages.py both
rerun CPU-only against the audit's private checkout. Their full generated
JSON equals the committed checked/stage JSON. An independent parser also
checks every timed output, raw event timestamp, inter-token interval,
nearest-rank percentile and request SLO verdict.

The12 native cells each contain16 requests, for192 timed requests and
13104 actual output IDs matching the fixed shape references. Original
goldens add320 IDs; concurrent completion/cancellation adds260 IDs
(64+64+64+64+4). The100 reuse requests add100 one-token checks through
throughput/bench.py:42-43 assertions and guest account records. Their
individual client arrays are not retained. Thus13784 is the correct total
checked count, while13684 has individually retained output arrays here.
The remaining100 individual output arrays cannot be reconstructed from totals.

The raw guest log accounts for302 distinct requests, all32 arena canaries,
302 admissions/releases and zero live/active/arena/user-task balances at
drain. All warm fault-entry counters are zero and observed front-end steps
are valid. The host workload includes the external token-ID JSON/SSE
gateway, QEMU forwarding, TCP, scheduler/submission and final response drain.
It excludes tokenization equally and measures no energy meter.

| Shape / streams | Output tok/s across three repeats | SLO goodput tok/s |
| --- | --- | --- |
|128/128 /1|192.3591,192.2826,192.1465|192.3591,192.2826,192.1465|
|64/1 /1|85.9252,84.6239,86.1670|85.9252,84.6239,86.1670|
|1024/16 /1|19.7569,19.7434,19.7421|19.7569,19.7434,19.7421|
|128/128 /4|336.1161,311.1619,339.0620|252.0871,272.2667,233.1052|

Exact cell values are in evidence; rounded prose is checked against them.
For four streams, requests passing TTFT<=1s and every ITL<=50ms are12/14/11
of16. Nearest-rank TTFT p99 spans111.13–1057.47ms. Throughput is not
equivalent to SLO goodput here. These are warm closed-loop batch cycles;
they establish neither sustainable open-loop capacity nor C1's same-kernel,
tail-SLO/background-training resource claim. Frozen v2 calculations are
correct; A07/A08/A09 still concern the uncorrected published perf implementation.

Cold upload separately measures155.918135ms, including127.267280ms CPU
staging,25.232768ms GPU copy brackets and0.074854ms submission. These
overlap/nest within the whole measured interval; no additive latency claim
or warm-throughput charge is invented. Earlier CPU-BAR upload51238.764304ms
remains a separately labeled historical observation.

## A17: source binding improves, accepted full ELF is still unavailable

The final receipt binds clean public Linuxa2eec0eca and NVIDIA3751c479,
with the empty patch SHA and source/cubin/generated-header/resource hashes.
Actual retained bzImage95863808 bytes hashes
7947fe09a1d9c75ebdf86892ecaf1106207e6014947652d075607784a7cb4d2c;
retained config56065 bytes hashes
0a44a500725363e54258e2e8042de7c28c1a61db9e4a421a589e671cd98defe0.
Both match the tested receipt. This is independent positive source/image
binding progress, separate from A02's repository CPU-source-copy mismatch.

However l1-throughput-cache-recovery.json:7 explicitly says the original
full vmlinux is unavailable after external cleanup. Its historical
4ad7d07351d6b035a1ecbe23e59b2a7815b2c9341704c40e3d6ebdc5635f9942
identity and previously performed static result remain. Audit cannot rerun
that original full-ELF static check or treat metadata's true flag as a new
binary inspection. A17 remains medium. Freeze accepted artifacts before
cleanup; a future freshly built equivalent is a separate result.

Audit does freshly run the ordinary CUDA generator/compiler with the
published selected flags: fast.py --stage tree64-reduce --bf16-prefill
--batch --upload --out <audit>/fast-output. It exits0 in2s with no GPU.
Sourcea557588693abaf395139b5ca8d666fba5a89e42fc34ca136ffc66144f086c48c
and cubindc7a9463a543f1b5d8b668d409ad863ae32fc4c1af031427d22ce66830a69123
are byte-identical to selected.json and the accepted receipt. Compiler
resource reports show no stack/spills. This proves CUDA artifact reproduction,
not missing full-kernel ELF retention or a new GPU run.

The matched selected stock cubin checks all448 original outputs; its
128-input decode body is about5.040ms. Stage analyzer results and globaltimer
arithmetic match. The native random-input approximately5.01ms/step figure
uses different inputs; its small timing difference is not a causal OS gain.
The earlier matched92ms engine body and current engine improvements retain
their original scopes. All39 mixed retained probe files match actual bytes/
digests; retention preserves both passing and failed/superseded cases.

## Broader DPS input fails with the same pinned cubin

Both stock logs report exactly case11/index10/got1/expected198. The second
log retains all12 attempted arrays. The first11 complete cases pass1088
tokens: the five original64-output prompts and six128-output serving cases.
The seventh serving input (shape case6, seed4700128) has the first difference
at zero-based output10, after ten matching tokens. The checked input and
reference arrays equal the committed serving fixture.

The fixed cubin isceb6c01effa2562cea605c9e64b4b8fbffeddedc2e629d64fda8baef229c02fa,
with the previously qualified FP16-image identity.37 cases were planned,
12 attempted; later cases including64/1 were not reached.1024/16 is outside
that wrapper's256-token context. No rate from this failed broader run is
qualified. This reproduces a workload-specific counterexample; the cause
is not isolated, and it does not refute every later static/tuned DPS variant
or the previous six-case pass. Serve/mega must resolve the selected broader
numerical contract before substituting that backend into the strict service.

## Stock production BF16 baseline: failure precedes native import

All13 raw source/log/request/result/manifest files match the frozen evidence
hashes. The stock server command equals the original exact-flags SGLang
command; before/after device identities match, QEMU exits0, and capture
instrumentation is absent. All384 timed request records across12 cells
have zero errors and exact single-token event counts. Independent rates,
TTFT quantiles and SLO verdicts agree with the committed metrics.

| Shape / batch | Median output tok/s | Min–max |
| --- | ---: | --- |
|128/128 /1|759.011515|758.905424–759.712552|
|128/128 /4|2349.910592|2332.620846–2352.411464|
|64/1 /1|179.518026|176.483822–182.300651|
|64/1 /4|299.365729|284.674074–345.540177|

These are drain-inclusive stock-Linux/BF16 observations with three repeats
per shape/batch, not independent matched ModelOS execution or OS advantage.
The one-output cells have visible noise. Energy values remain the recorded
NVML aggregate estimates; audit does not independently reconstruct unavailable
underlying energy samples or attribute them to individual CUDA operators.

All320 short output IDs are actually retained. Matching prefixes are
8,45,64,17,64; cases0/1/3 first differ at one-based9/46/18. Exactly2/5 full
streams match. Prefix sum198/320 at BASELINE.md:41-42/evidence.json:6 and
position-wise sum199/320 at result.json:5 are both correct: case0 has one
additional equal position after divergence. They are distinct metrics, not
a report/JSON contradiction. The four long128-output checks really match
512/512 IDs and do not cancel the short failure. A complete process/manifest
pass does not mean all_equal=true; the numerical failure remains literal.

This original BF16 engine already fails before a native loader is involved.
Kernels/coordinator must resolve the numerical acceptance contract with retained
failed arrays. An arithmetic/precision change needs new kernel provenance
and its own ordinary-engine baseline; copied sources alone qualify neither
the selected inference backend nor native Request/Job lifecycle.

## New A21 MEDIUM: ambiguous same-name capture metadata

capture-elf.h:65-73 first checks the explicit function-handle map, then falls
back to kernel name. The fallback rejects differing parameter layouts but
does not establish the module or compare differing resource metadata.
capture.c uses this result for static_shared/register/parameter reporting.
Exact Triton bindings have a separate path; unbound functions can reach the
fallback, including non-Triton launches observed by the same callback.

Audit compiles two actual sm_120 cubins, each exporting collision(float*).
They have identical one-pointer parameter layouts and12 registers, while
their actual .nv.shared.collision sections are1152 and1280 bytes. The
unmodified frozen decoder reads both values correctly; independent readelf
agrees. After loading both, find_kernel for an unbound handle/name returns
a non-null1152-byte record, rather than distinguishing the second module
or marking ambiguity. A launch of the second function would be mislabeled.
The bounded JSON retains both CUDA sources, cubin hashes, CPU host-driver
source and literal result; complete compiler/test artifacts remain outside Git.

This reproduction performs CPU compilation/ELF parsing only, with the capture
environment unset: no CUDA launch, callback subscription or GPU guest runs.
It demonstrates an actual metadata-lookup defect, not observed corruption of
the current stock numerical results. The baseline measured without capture
and all previously verified arrays/rates keep their literal verdicts.

Kernels owner: bind resource/parameter metadata to the correct function/module,
or record ambiguity/unknown when that identity cannot be established; never
select one conflicting same-name record solely because signatures agree.
Retain this two-cubin counterexample when validating the repair. Paths:
serve/kernels/capture-elf.h:65-73 and the lookup/reporting in capture.c.
Audit does not modify product tooling. Live capture/native qualification
must retain this limit until the owner validates a repair.

## CPU build, notices and reproducibility limits

The documented bash serve/kernels/prepare.sh and python3
serve/kernels/provenance.py run in a private mount namespace on frozen
sources, exit0 in7s and compile capture.so. All17 source copies match
installed wheel RECORD and actual primary upstream bytes:15 SGLang and2
FlashInfer. Six dependency notices match actual installed license bytes.
Two PyTorch installed headers independently match wheel RECORD; fetching
their precise primary-source commit and applying each retained guard patch
reconstructs the installed bytes exactly. Copied sources/patches/notices
therefore have explicit input/provenance roles, rather than dead-code status.

capture.c:30 begins the CUPTI callback. Its metadata work uses the CPU ELF
decoder (capture-elf.h:11); function binding at:60-63 occurs outside the
callback via the Triton hook. Source inspection finds no CUDA driver API
call in the callback. The fresh compile does not prove live capture or
native launch correctness; those remain separate owner gates. CUDA/cuBLAS
notices retain their distinct identities and unknown commit fields.

A12 remains: the public serve/perf/metrics.py input does not exist, and the
committed bench.py hashes64099cb1..., while the measured frozen baseline
uses metrics40a6ac3c... and bench19f3690d..., both preserved on the PVC.
The frozen native protocol instead names bench5f7314b3.... Its direct
committed protocol executes correctly; freeze-protocol.py cannot regenerate
it from the current published perf inputs alone. Raw-file availability and
public clean-checkout regeneration are separate evidence boundaries.

Production manifest.json:74 gives base Git403a63e, while:75 onward fingerprints
14 working files. Those hashes are not the contents of that base revision;
seven now match public90197e5 files (including the actually used guest and
experiment runners). Other entries include three unpublished native helpers
not executed by this stock measurement and changed provenance/header-patch
helpers. Their names are not evidence of native execution. Keep the base
revision distinct from actual measured file retrieval; publish the exact
required benchmark inputs and bind executed files without silently rewriting
historical hashes. Detailed per-file outcomes are in bounded evidence.

Default kernel/build.sh, serve/build.sh, serve/gpu-l1/build-modelos.sh,
source pins and tests/run.sh/run.py are unchanged. Audit freshly compiles
the changed capture tooling and selected CUDA artifact, and reads the new
independent formal045632Z-2998474 run: unit PASS113.835198402s, kernel
PASS291.376657486s, integration FAIL23.118349552s. Six final C/Rust image/
ELF/config hashes, all20 ordered patch hashes/tree04f4b18a...,252 numerical
records, references and four CPL0/mm-none workers per boot verify. Serving
source preflight still fails at char775/line31; runtime is not reached.
Prior default build timings remain their historical results, not new runs.

All1188 immutable Git blob inventory rows pass.1862 local references have
no broken target;1529 external URLs are281 HTTP200/1248 inaccessible, using
exact-URL cache entries for unchanged targets. JSON parse errors are zero.
This is mechanical coverage, not universal external semantic verification.
No compiled binary is newly tracked in the audited delta; no other-owner
artifact, source, cache, dirty/index work or guest is removed by audit.

## Design constraints and owner instructions

| Constraint | Exact evidence and remaining boundary |
| --- | --- |
|Ring0/no process or VM service|Final-public.log records SERVE_USER_ENTRY compiled_out=1/no_initramfs=1, L1_RM_CONTEXT cpl=0/mm=none; receipt records publica2eec0ec. Current full-ELF reinspection is limited by A17; QEMU is the external harness.|
|No libcuda/CUDA userspace; direct RM submission|The final kernel log records no_libcuda=1 and RM teardown, with builtin privileged submission. Stock BF16/DPS libcuda runs are explicit reference controls. No standalone RM-free claim follows.|
|Load-time compilation|fast.py:186-189 compiles the selected cubin before entry; audit reproduces it exactly. This is pre-execution AOT, not dynamic per-Request compilation or a completed image compiler.|
|Stable mappings/explicit privileged changes|Publica2eec0ec typed kernel backend retains warm model/KV mappings and explicitly drains/releases RM resources; final302-account log checks ownership balances. Mapping churn elsewhere is not disproved by zero warm fault counters.|
|Image/Instance/Request/Job/Task|serve/serve_core.c:28-63 remains the partial C model/domain fixture. TCP concurrency/cancel/reuse improves Request evidence; no training Job/optimizer or full typed Task lifecycle is added. A03/A05/A06 remain.|
|C2 data/execution/control split|The new native TCP run is fresh initialization, not a kexec continuation. Previous retained DPS data/device execution and incomplete control-plane ownership retain their boundaries; no full C2 closure.|
|Platform memory contract|RTX warm weights/KV remain in VRAM; CPU staging, pinned guest RAM and PCIe transfers remain distinct. No native GB10/SMMU/coherence/unique-physical-page evidence is added.|

C1 remains unproved, full C2 lifecycle unqualified and C3 deferred. Root
README/protected design status reconciliation remains A10. Test-plan now
explicitly preserves four missing K preload durations as unknown, a correct
caller-side A12 clarification, without inventing missing raw markers.

| ID | Owner / paths | Precise required outcome |
| --- | --- | --- |
| A02 HIGH | serve/trim; serve/sources.env, serve_core.c, build.sh:26-29 | Publish matching intended CPU source/pin, retain cmp and restore clean build/full CPU acceptance. |
| A03 MEDIUM | serve/L1; selected image producer, public launch.c/replay.c | Validate complete selected image/layout/platform/resource compatibility before live admission. |
| A05 MEDIUM | serve/L1; public init/modelos_l1/probe.c | Preserve resource/adapter ownership when recursive RM free fails. |
| A06 MEDIUM | serve; serve/serve_core.c:79-89 and transport loop | Bound stalled receive lifetimes/reclaim slots while preserving admitted drain/accounting; retain the16-slot negative. |
| A07 MEDIUM partial | perf; serve/perf/bench.py:98-136, docs/perf | Publish actual-submit TTFT and separate arrival/dispatch, migrating affected numbers. |
| A08 MEDIUM partial | perf; serve/perf/bench.py:203-239, docs/perf | Publish offered-window goodput with separate drain throughput. |
| A09 MEDIUM | perf; serve/perf/trace.py:24-43 | Clip every intersecting event before union accounting. |
| A10 MEDIUM partial | repo + the coordinator; README.md:47-48,58,173; protected docs/design.md:365-368,489-490,753-755,821-826 | Target-update current README/design status from the latest exact CPU/K/L2 evidence; label old PASS/size/patch records historical and preserve deferred C3 and lifecycle limits. |
| A12 LOW partial | kexec/test/repo/serve/perf/kernels; K preload, frozen protocol and provenance paths | Keep missing preload durations unknown; make exact required benchmark/protocol input snapshots retrievable and distinguish base Git revision from measured working-file hashes. Finish prior recipe/status hygiene; preserve closed subdetails. |
| A13 MEDIUM | l2; summarize-native.py:9-13; firmware-profile.json:16,1284,2585; results/doc | Publish exact sections and explicitly named family sums; migrate current and historical labels while retaining artifact identities. Exact data636992 plus percpu98976 equals the published family735968. |
| A17 MEDIUM | serve; Graph/optim manifests/native archives; current l1-throughput-cache-recovery.json:7 | Retain exact accepted image/ELF/config/source/vectors before cleanup; current final-public bzImage/config verify but full vmlinux is unavailable. Preserve that limitation and keep any fresh build separate. |
| A18 MEDIUM partial | serve/test; paged-KV fixture/oracle | Retain a logical reference and a wrong-map/bypass control with changed required output that fails. |
| A19 MEDIUM | mega/trim; direct native-L1 receiver recipe/manifest | Bind that accepted modified receiver to an exact tested public revision/tree or prove public tree equivalence. |
| A20 MEDIUM | mega; optimization generator/runner/helpers/manifests | Publish exact tested script bytes and reproducible per-run source bindings; preserve historical hashes and excluded failures. |
| A21 MEDIUM | kernels; serve/kernels/capture-elf.h:65-73, capture.c | Bind metadata to the actual function/module or report ambiguity; same-name/same-signature1152/1280-byte cubins must not receive an arbitrary resource record. |



Each row is one outstanding finding instruction. Serve/mega and kernels/
the coordinator additionally own the explicitly failed broader numerical eligibility
gates above; current docs correctly withhold native qualification. Kernels
continues actual witnessed launch/module and native numerical/drain proof.
Messages name all11 existing owners and exact report/source paths in the
controller/dev/VFIO supervisor queues. File delivery/readback is verified
separately from agent consumption, which remains unverified. No lane is
restarted, interrupted, replaced or assigned a competing writer.
