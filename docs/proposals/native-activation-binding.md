# Bind native models when their disks are opened

The 2026-11-13 23:20 todo assigns native model binding to Codex. The many-model
experiment and policy work belongs to Flash. Existing copy, load-operation,
idle, parking and request-wake mechanisms remain available to that experiment.

The current `mos_native_model_header` is 216 bytes. It describes byte ranges,
counts and attention policy. It does **not** describe model geometry, tensor
names, original program entries or admission demand. Those currently come from
`native-image-data.h`, `image.rs` and the selected captured family's tables.
Deleting the comparison with `native_expected_header` would therefore admit
bytes that the owner still interprets using another model's dimensions.

The first change is an explicit version-3 disk format. It keeps the existing
216-byte header structure, with version 3 and an updated total size. A locator
immediately after that header names a directory appended after the original
program bank. Weight, rotary and program offsets and bytes stay unchanged.
Old kernels reject version 3. Existing immutable version-2 inputs are never
rewritten. `native_image.prepare(..., runtime_metadata=True, catalog=...)` publishes the new
directory only into its own unpublished output before the atomic rename;
ordinary publication remains version 2 during the runtime migration.
The catalogue identity is mandatory for the new directory. Architecture names
such as `qwen3` cannot substitute for distinct checkpoint identities.
`native_descriptor.publish_v3` can publish a directory around an existing
immutable input: it streams the original banks unchanged into a new producer
output, with no rotary reconstruction or GPU module compilation. Builds never
invoke this publication implicitly. The transitional builder reads the actual
directory and rejects a build-only catalogue/geometry overlay that disagrees
with it. No production input was upgraded by the component tests.

The directory contains family, geometry, numerical policy, catalogue key/name,
serving demand, typed tensor records, original program entry/origin records and
an offset-based string table. It contains no addresses, hardware handles,
launch trace or hashes. A tied tensor or shared original module can still have
several semantic references to the same input bytes. Duplicate tensor names
and program roles are rejected. Descriptor parsing checks the complete tables
and every range before publishing a borrowed view. It does not claim to verify
GPU kernel ABI or numerical parity: the existing original-program loader and
family composer still do that work.

The directory reader performs at most one synchronous transport operation of
at most 1 MiB per owner pass. Its selected reader, header, locator and RAM
backing remain bound even after a transport error. Partial data never becomes
a descriptor view. The Image owns directory RAM through all Programs and
Instances borrowing its names and tables. Directory retirement must follow
the last such borrower; a weight upload completion is insufficient.

The owner now reads the header and directory before program materialization,
and retains directory bytes and decoded pointer tables through full unload.
The intermediate implementation still requires the compiled family, geometry,
capacity and catalogue identity; it checks Qwen tensor names/types/shapes before
program publication. This permits the format/lifetime migration without
mistaking a foreign ABI for an already supported model. Those temporary
restrictions leave heterogeneous execution unfinished.

The remaining changes are part of the same task:

1. Finish the migration away from the explicit version-2 bootstrap binding.
   No foreign-disk error falls back to the compiled model.
2. Replace compile-time geometry in allocation sizes and scalar parameters
   with an Instance-owned layout. Fixed host array capacities remain capacity
   limits, checked before adoption; they are not another model's dimensions.
3. Compile both existing native family dispatchers into the one kernel and
   select roles/composition from the loaded Image. Keep their existing original
   GPU binaries and precision policies. The 8B path currently requires its
   exact 36-layer production ABI; an unknown family is unsupported.
4. Supply catalogue identity and the actual loaded envelope to Rust adoption,
   rather than deriving identity from the bootstrap Image. Select text routing
   and vocabulary from the selected Instance too. A shared tokenizer requires
   an explicit compatible input identity; equal vocabulary size alone is not
   proof of equal tokenizer contents.
5. Remove model-dependent generated kernel input tables after both families
   use the descriptor path. Bootstrap/device configuration remains build input.
   Then exercise 0.6B and 8B with the **same** kernel build before the ordinary
   final benchmarks. Directory CPU tests are not that execution evidence.

The existing transport has one active virtio data borrower. Native initial
readers serialize; resident Flash keeps its pack port open for ongoing expert
reads. This change does not supply per-device queues or establish native cold
load beside resident Flash. That remains a separate transport requirement.

This proposal is implementation discussion, not an edit to `docs/design.md`.
The version-3 format is explicit until runtime binding is implemented. If its
record schema cannot represent a required original program ABI, extend the
schema version before publishing that input; do not silently reinterpret it.

## Runtime progress, Turn 84

The sole dual-disk build #304 compiled and linked both original host families.
The runtime now derives per-Instance geometry and selects original role tables
from its decoded directory. Native catalogue keys are input-owned; key 2 stays
reserved for Flash. A prepared context supplies its own semantic identity and
actual resource envelope to Rust adoption. These explicit labels are not
payload hashes. Copy operation receipts retain the loaded key, and scoped HTTP
copy, idle and wake controls recognize native keys beyond the default.

Text dispatch copies the selected Instance name into the posted CPU call. The
current native text service deliberately supports one shared immutable codec:
packaging resolves each native input's checkpoint tokenizer and compares its
actual JSON bytes with the selected boot tokenizer. The real 0.6B and 8B JSONs
are byte-for-byte equal at 11,422,654 bytes. Equal vocabulary sizes alone are
insufficient, and a different codec is rejected rather than silently using
the default. Flash keeps its separate text model. This is not a general
per-Image tokenizer loader.

CPU checks cover foreign catalogue adoption, retained operation labels,
actual C/Rust ownership, decoder-name lifetime and tokenizer compatibility.
They do not establish heterogeneous GPU execution. The existing short
three-Instance/six-Request/48-token capability can select explicit native
devices and verify their returned keys; its next affected execution uses
default 0.6B, private 8B, and private 0.6B. The original corpus, request count
and lifecycle boundaries remain intact. No full SLO or capacity claim follows
from that test. The compiled default factory/image.rs and explicit version-2
bootstrap remain unfinished work; the first todo item is still open.

## Factory and capability progress, Turn 85

The production Rust owner no longer includes generated `image.rs`,
`IMAGE_ID`, or `IMAGE_BOUNDS`. Its default factory owns registry storage before
materializing the selected source, then constructs identity and the resource
envelope from that fenced context. A failed or uncertain context remains
reachable. Reload checks actual identity before accepting the old Image
again. The absent-GPU fixture supplies its own input/output contract through
the same metadata port. Backend storage and bounded per-Request metadata
capacity are separate; physical inventory remains a different observation.

The first mixed capability job compiled kernel #311, served its ordinary
default-model conformance preamble, bound and uploaded the actual 8B input,
and reached its registered initial parking operation. It failed there before
the six capability Requests. Its old client lost the HTTP status body. Error
receipts now preserve that body and the posted operation, and native
placement reports its exact stage/status and free/largest RAM. This is not
yet a successful mixed-model inference result.

The original vLLM varlen attention and predicated CUTLASS entries now take
actual monolithic prompt lengths from 1 to 2048, including the observed
43-token probe. No padding tokens or device code are introduced. The staging
limit is an upper bound, not a required prompt length. Incremental/cached
prefill remains unsupported; its prefix capability stays disabled.

Resident streaming does not require a whole model disk in RAM. Whole-weight
parking currently requires one contiguous RAM object. With the existing
fixed boot arenas, even a generous physical upper bound for the 32 GiB guest
cannot allocate the actual 16,393,437,184-byte 8B weight object: the largest
remaining extent is at most 15,569,256,448 bytes. The actual allocator
reproduces this geometry despite aggregate free space exceeding the object.
The next affected functional job explicitly requests 44 GiB guest RAM through
`role_memory_mib`; the ordinary default stays 32 GiB. This is a recorded test
resource boundary, not a model-disk RAM reservation or a 32 GiB capacity claim.
Its actual parking result is still pending.

Remaining first-item work is the model-dependent legacy C header/default
source and captured-provider vocabulary input, plus actual unified-kernel
execution evidence. The full same-SLO trace and final floors are not repeated
for these component checks.


## Turn86: mixed functional receipt and neutral C bootstrap

The explicit 44 GiB r2 job completed the whole functional suite: default
0.6B, private 8B and private 0.6B, six Requests and 48 tokens, idle-triggered
parking, Request-triggered wake, physical storage checks and final unload.
The CPU preamble is exact for eight cases; the default GPU preamble is exact
for six of eight. The capability traffic has no independent output oracle.
This is mixed execution/lifetime evidence, not a common-SLO capacity number.
The 32 GiB parking limitation above remains unchanged.

For v3 inference inputs, production now emits only a neutral bootstrap flag:
no compiled native geometry, name, key, tensor/program table or expected
model header. The initial owner binds only transport callbacks and optional
source slot. It reads its header and directory, retains decoded metadata, and
derives its geometry before allocating Programs or model VA. A neutral source
rejects v2; old v2/paired-training descriptors are an explicit compatibility
path. The default input selects the already published v3 model disk.

Captured inputs must carry their own logits width. A missing GENERIC_VOCAB no
longer borrows the native checkpoint's width; that unqualified legacy capture
provider refuses attachment. This does not change either source-native family
or the separate Flash provider.

Actual neutral-source post/bind/read/lifetime and legacy-stream tests pass.
The complete engine TU compiles with a header containing no model constants.
A final ordinary canonical build and mixed functional confirmation for this
neutral-bootstrap batch is pending. Long/cached/incremental 8B prefill remains
outside its advertised capability. No new floor or full trace was run.


## Turn87: packed16 fresh prefill over original entries

The neutral-bootstrap r3 canonical build succeeded and its build receipt
reports runtime-directory. The wrapper then read the wrong generated-header
path and stopped before starting a guest. Its old exit marker incorrectly
contains zero; the failed phase and traceback are retained. The replacement
wrapper records exceptions as failure and reads the actual gpu/ subdirectory.
No successful new neutral-kernel execution is inferred from that compile.

B16 fresh equal prompts no longer require16 complete independent forwards.
An explicit Step/metadata version2 carries16 sequences and at most2048 total
rows. Positions reset per sequence, query cumulative lengths and paged KV
metadata remain independent, and all fresh writable pages must be disjoint.
The original varlen FA2 batch16 entry shares one projection/MLP graph. After
that graph,16 calls to the already loaded original int64-copy kernel gather
only the last hidden row of each Request into a separate16-row object, then
one original WMMA Head16/cast/argmax emits the outputs in Request order.
There is no device-code change, padding or new binary/module.

Packed metadata uses a128KiB aperture in the existing1MiB owner staging area
and a sufficiently large existing GPU attention-metadata allocation. Tokens,
page arrays, staging, gather object, all Programs and complete copy/compute
fences stay under the original Instance/Step lifetime. Deep validation precedes
all callbacks; failure discards private construction without a GPU post.
Only16 equal fresh prompts of1..128tokens each use this path; v1 single and
decode APIs remain unchanged. Ragged groups and incremental/cached/chunked
prefill have no expanded capability claim from this change.

Actual C owner/Rust composer and retained20-entry ABI checks pass. The CPU
B16 plan has381 device entry descriptors rather than16*365 (5840), one metadata
copy,36 batched attention entries,16 last-row copy entries and one Head16.
This is a construction count, not GPU time or a speedup. The one canonical
neutral mixed functional confirmation remains pending; a standard B16 affected
measurement must use the real8B scoped Instance and its original corpus.


## Turn88: neutral execution confirmed; public identity survives cold unload

The r4 job actually executed the neutral bootstrap kernel. Its generated
native header contains only the runtime-directory flag. Default0.6B/private8B/
private0.6B completed six capability Requests and48tokens, automatic idle,
Request wake, physical parking and final unload at explicit44GiB. CPU
preamble8/8exact and defaultGPU6/8exact remain separately recorded; capability
traffic has no independent oracle. This is not a B16 or capacity result.

DMA then identified a separate public-control regression: a cold unload freed
the default C context/directory, and the neutral source had no compiled name
or key to fall back to. Public model enumeration changed identity mid-unload,
breaking normal Flash scene setup. The logical registry Entry now owns a
copy of the admitted name alongside its immutable Imagekey. The inline256-byte
name uses the existing posted-text ABI, requires no extra object lifecycle,
and outlives backend/descriptor/context retirement. Entry destruction is its
final boundary; failed Entry free keeps the same metadata reachable.

Default C identity ports consult the actual default registry Entry first.
Creating/selecting a private backend cannot rename the default. Native sources
remain neutral; no model name/key was compiled back in. The new key port is
preserved explicitly through the production Rust partial link. CPU tests
execute actual Rust/C stop, backend free, reload, failed registry free and
stale access; adoption copies a mutable source label before it is changed.
Rejected overlong adoption keeps its caller-owned prepared context. Actual
HTTP inventory and posted-text subsets also pass. DMA's next ordinary scene
will exercise its cold-unload setup; no duplicate Flash probe is requested.

The first draft source-selected B16 scene used an arrival replay and ignored
closed_shapes/repeats. It was not submitted as a B16 result. The owner received
concrete fixes to reuse the original stock closed client, original16short
inputs/reference vectors and five rounds on the selected8B numeric Instance.
Both old reference corpora carry the same16short texts/inputIDs. Packed GPU
performance remains pending.


## Turn89: next decode candidate from retained evidence

While the current canonical compilation was queued, no owned guest was hung
and no peer process was stopped. The already retained frame-r1 B1 HTTP subset
has10.796508ms per token against the retained stock vLLM10.157610ms: a0.638899ms
difference across those runs. Its separate instrumented component has128valid
and0invalid device intervals,0.537278ms mean compose time per Step and
0.167311ms nested emit time. The decode device completion envelope averages
10.270329ms across127decode Steps. These populations/boundaries are distinct;
none of those counters is an additive explanation of the HTTP difference or
a new performance gain.

Source inspection identifies a bounded follow-up after the packed B16 result:
vLLM decoding reconstructs its full original401-entryB1/473-entryB16Program
on every Step. The per-token IDs, positions, used-key lengths and block tables
are fresh GPU metadata, whereas the original kernel CB addresses and decode
geometry stay fixed for an identical owner/workspace/shape. A future reuse
path must still validate/transfer fresh metadata and restore every hardware-
owned QMD from private CPU input. It must include complete original Step
bindings, loaded-Program generation and mode in its key; discard on profile
mode, load/unload, placement/workspace rebuild or changed views. Existing
source_compute_cache excludes round_cpu_write for a reason: vLLM may not
simply bypass that guard or reuse a prefix/CPU-write plan blindly. The first
miss must finish the existing final fence before reusable staging is eligible.
No patch to this decode path or GPU claim is made by this source analysis.

Per-kernel comparison must retain its timing definition. ROLE_NATIVE_KERNEL
currently charges the preceding completion-to-current completion interval,
including launch/copy gaps. Stock CUPTI kernel-active durations cannot be
quoted as the same quantity. Compare matched original entry/geometry/Request
phases and compatible completion envelopes, or clearly report both boundaries
without calling the ratio pure kernel slowdown. The oldprofile mixes one
prefill and127decode Steps and lacks a phase tag per role; its first embedding
also includes the Step's metadata/frame transfers. A new experiment is needed
before attributing an individual kernel's serving cost.


## Turn90: identity link receipt and phase-specific completion counts

The queued public-identity canonical compile completed successfully. Its actual
neutral header has only `MOS_NATIVE_RUNTIME_ONLY`, and the final Rust partial
object retains `mos_instance_default`, `mos_instance_model_name` and
`mos_instance_image_key`. This is compile/link evidence, without a VM or a
Request. The earlier neutral mixed execution remains a separate functional
result, not a B16 measurement.

Profile operation3 now additionally records `ROLE_NATIVE_KERNEL_PHASE` rows
for prefill and decode, with valid/invalid adjacent completion counts and
`boundary=preceding_completion`. Missing or nonmonotonic stamps invalidate
their interval and the following ungrounded interval. Existing aggregate rows
are preserved for old readers; use the new rows for phase-specific comparisons.
The first interval still includes metadata/frame uploads and launch gaps;
these are completion envelopes, not CUPTI active-kernel durations.

Actual owner CPU fixtures pass both families (two tests,8.537s, overlapping
with earlier owner tests), including missing/reversed stamps, phase isolation
and control-read reset. The first fixture attempt lacked the production
stamp tail in its fake allocation; ASan caught the fixture write, the fake
allocation was corrected, and the failed log is retained. No GPU timing or
serving gain follows from these checks. This profile-only addition will ride
a later necessary canonical build; ordinary B16 uses the existing binary.


## Turn91: packed B16 receipt, explicit RAM and bounded decode reuse

The source-selected standard B16 job completed all80streams/10,240tokens over
five rounds with the original sixteen short input IDs, text and token arrays.
The actual copied Instance2 carries key3 from the second native disk; the
0.6B default carries no measured traffic. TTFT median142.874759ms includes all
five rounds (first257.018674ms); median first-to-last-token time divided by127
is12.088945ms/token and throughput1219.32485tok/s. Each round has1666/2048
matching tokens and8/16exact streams against its stock SGLang reference.
The completion policy passes, without an exact-parity conclusion. Historical
vLLM B16 TTFT151.923595ms gives1.0633x, but throughput remains0.9310x of its
1309.63188tok/s. These are affected-subset comparisons, not a new final floor.
An inactive carrier does not change which Image supplies the measured math;
its resident memory/context is explicitly part of this serving configuration.

The low-RAM attempt independently exposed a boot-size interface error.
Explicit RAM now stays exact when fixed boot inputs fit; unspecified sizing
keeps the legacy minimum and allowance. A24GiB q35 role guest has its high
RAM end at26GiB because the PCI address hole is remapped, not because it has
extra RAM. This covers the actual Expert fixture at24GiB+5,644,800bytes.
Boot receipts include occupied physical_end, with sector-rounded input spans.
CPU3tests pass0.176s; the launcher half belongs to Flash, and DMA will run
the one low-RAM affected case. No NVMe execution result follows yet.

2a3b12b5 implements the bounded decode candidate: after fresh actual request,
page and metadata validation and a real metadata DMA, one complete B1/B16
decode group may reuse its private CPU compute suffix/CB/QMD input. Its key
contains the entire bound Step,36layers,20loaded bank descriptors, monotonic
load owner, Program generation and profiling mode. A cache hit also requires
existing invalidation state and the previous upload's exact completed fence.
Prefill, partial groups, changed bindings/modes, failed metadata or failed
publication use original composition or invalidate. GPU-owned QMDs are always
restored; final submission, polling and Request Commit are unchanged. Generic
round_cpu_write exclusions remain intact. This is host preparation reuse, not
new arithmetic or a device kernel.

Actual C owner + original Rust composer tests cover B1/B16 hits with changed
tokens, positions and pages, malformed metadata, stale owner/layers/bank,
mode changes, incomplete upload and errors. Together with the real frame
upload and complete owner-family checks,4tests pass9.858s (overlapping with
prior checks). No GPU speedup or unchanged output is claimed until the next
affected B1 subset completes. Native cached/incremental/chunked prefill is
still unsupported; immutable decode launch input is a separate mechanism.


## Turn92: observed decode reuse and prompt chunks

The affected B1 job completed three128-token streams. Median TTFT18.339809ms
and TPOT10.201451ms compare with retained frame-r1 TPOT10.796508ms:5.5116%
lower, still0.4316% above retained vLLM10.157610ms. Its three actual output
arrays are identical to the old implementation; independent reference match
remains47/128tokens. A separate warmed128-Step component observed126decode
preparation hits and1miss,128valid/0invalid device intervals, and51,292valid
phase-tagged kernel intervals with0invalid (365prefill,50,927decode). Mean
compose9.358microseconds/Step and decode completion envelope10.191630ms are
diagnostic boundaries, not an additive explanation of the HTTP difference.
Full floor and independent numerical equivalence are not established here.

2e474a8d extends the remaining prompt-length boundary. Single monolithic
1..2048prefill and packed16fresh rows remain unchanged. New Step/metadata
version3 is one1..2048-row query chunk after a fenced prefix in the same
private paged KV, with actual absolute positions and slots. Current token
slices start at Work.position, used_key includes prior rows, and the original
FA2 entry retains its472-byte argument ABI. Its maximum-key field is8192;
actual valid history comes from metadata, without extra query rows.

The original pinned upstream [BlockInfo constructor](https://raw.githubusercontent.com/vllm-project/flash-attention/9cd61de3/csrc/flash_attn/src/block_info.h)
uses seqused_k for the actual key length. The original [paged split-KV forward](https://raw.githubusercontent.com/vllm-project/flash-attention/9cd61de3/csrc/flash_attn/src/flash_fwd_kernel.h)
uses the block table and aligns causal query rows with actualK-minus-actualQ.
These contracts allow the host to compose existing entries over retained
history. The source owner still checks and fences each chunk; no kernel,
module or arithmetic implementation was added.

Admission no longer confuses whole prompt length with the per-Step row arena.
Sequence/output-budget and physical KV capacity remain checked. Host tests
cover43rows after128,2048after2048, short tails near8192, real page mappings
and error-before-output behavior. The real C owner/Rust bridge and ELF ABI
checks pass; five Rust targets pass20tests, including three new chunk tests.
The first library-only compilation exposed a missing exhaustive Shape arm
in Stage, which was fixed before tests and publication.

This is not an advertised reusable prefix cache, an arbitrary tokenizer, or
context beyond8192. Native prefix restoration remains separately disabled;
request-owned prior chunks are the new path. GPU confirmation is pending on
a functional two-request witness:43tokens from the original short text and
2092tokens from the original2048text plus the same short suffix, verified
with the real tokenizer. Each asks for8outputtokens. Missing independent
references are reported explicitly; these requests do not produce a floor
or a numerical-parity claim.

The first GPU witness, native8b-natural-length-r1, failed as a whole:
43input tokens completed8outputs, but2092input tokens completed0
(curl56/status0) before admission; the guest continued serving management.
The actual source-selected8B binding was key3/Instance2. The stale core
envelope still exported max_prompt=min(rows,sequence-1)=2048, although
the backend and chunk composer already accepted a longer whole prompt.
Commit bd1efd6d exports sequence-1 for native whole-prompt admission and
keeps per-Step rows, output/sequence and physical KV checks. The regression
fails on the old getter; both original full-owner configurations and the
8B-family compile pass (two tests,9.234s) after the fix. The same two-request
GPU confirmation is prepared as r2; no long-prompt GPU success, independent
numerical agreement or performance gain is established yet. Raw failed r1
and targeted red/green logs remain in the lane and result index.

The repaired r2 witness passes as a whole: both43/8 and2092/8 return
HTTP200 and8tokens,16outputs total. Source binding is Image3/Instance2;
the inactive0.6B default admits no traffic. The8B Instance admits/releases
two Requests and records17Steps, comprising3prefill and14decode Steps,
consistent with one43-row chunk and2048+44rows for the long prompt.
Independent references are unavailable for both requests. This establishes
natural-length/chunked functionality within the8192sequence bound, not
numerical parity, cross-Request prefix restoration or a performance floor.
All failedr1 and successfulr2 raw data remain retained.

## Stock references and per-entry evidence (2026-11-14)

Offline receipt and readers: /workspaces/.agent-state/lanes/ws/codex/native8b-offline-reference-r1-comparison.json and native8b-offline-{reference,comparison}-r1.py. This uses existing raw jobs only; no new GPU job or build.

Every repeat, including the first, remains in each median. TPOT is client stream tail divided by127. Historical references and current subsets are separate runs, not the final floor. Sources are perf-done.json and closed-gates.jsonl under the job directories named below.

| Job | Shape | Repeats | TTFT ms | TPOT ms | Output token/s | Completed |
|---|---|---:|---:|---:|---:|---:|
| core-qwen8b-codex-vllm-reference-r1 | 128/128-B1 | 5 | 17.756166 | 10.157610 | 97.887380 | 5/5 |
| core-qwen8b-codex-vllm-reference-r1 | 2048/128-B1 | 5 | 153.654077 | 10.281597 | 87.723557 | 5/5 |
| core-qwen8b-codex-vllm-reference-r1 | 128/128-B16 | 5 | 151.923595 | 11.118955 | 1309.631881 | 80/80 |
| core-bench-qwen3-8b-sglang-r3 | 128/128-B1 | 5 | 17.335942 | 9.835405 | 101.088327 | 5/5 |
| core-bench-qwen3-8b-sglang-r3 | 2048/128-B1 | 5 | 154.375443 | 10.114152 | 88.978112 | 5/5 |
| core-bench-qwen3-8b-sglang-r3 | 128/128-B16 | 5 | 149.153534 | 11.063806 | 1317.283675 | 80/80 |
| bench-qwen3-8b-codex-source-b16-r1 | 128/128-B16 | 5 | 142.874759 | 12.088945 | 1219.324850 | 80/80 |
| bench-qwen3-8b-codex-decode-plan-r1 | 128/128-B1 | 3 | 18.339809 | 10.201451 | 97.420270 | 3/3 |

Actual measured native B1 and B16 case IDs, text and input-ID arrays match the retained vLLM short reference literally. Extra unused corpus rows differ across jobs; comparing entire corpus dictionaries was therefore inappropriate. The long measured case is absent from the retained vLLM short reference file, so this pass does not independently establish literal long-input equality.

Actual native outputs versus actual stock SGLang outputs for the same short measured cases/repeats:

- bench-qwen3-8b-codex-source-b16-r1: 40/80 exact streams; 8330/10240 equal token positions; 0 unavailable.
- bench-qwen3-8b-codex-decode-plan-r1: 0/3 exact streams; 162/384 equal token positions; 0 unavailable.

The old vLLM B16 reference itself changes versus its frozen first output in later repeats:2048,1674,1720,1865,1684 matches out of2048. Stock SGLang B16 reports2048/2048 each time. Completion is separate from numerical agreement. Native B1 still trails both engines; native B16 first token leads both but decode and throughput trail. Final three-engine full runs remain outstanding.

### Per-entry populations

Existing capture core-qwen8b-codex-vllm-capture-r8/kernel-capture/cupti-326.jsonl contains3,481,400 positive GPU kernel intervals and0invalid intervals. Every442,704 ordinary launch and13,482 graph launch is labelled startup, so phase cannot select a timed HTTP Request. Structurally selected graph7832 contains2,548 B1 embeddings and397 kernels per forward; its records are not filtered to individual measured cohorts or prompt lengths, and exclude LM head/sampling. Its measured multiplicities are retained in the receipt.

Native decode means below cover127 Steps from the separate warmed decode-plan profile and use preceding-completion envelopes, including launch/copy gaps. Stock means use CUPTI start-to-end active intervals from graph7832. Different populations and clocks prevent a causal speedup ratio or matched-request GPU union.

| Role | Native envelope mean us | Stock active mean us | Stock records |
|---|---:|---:|---:|
| vllm_embedding | 17.233134 | 3.273055 | 2548 |
| vllm_rms0 | 1.769757 | 1.651089 | 91728 |
| vllm_kv | 1.563969 | 1.456207 | 91728 |
| vllm_silu | 0.878096 | 0.816263 | 91728 |
| vllm_fa_decode | 6.187185 | 7.543844 | 91728 |
| vllm_fa_combine32 | 7.289806 | 7.089206 | 91728 |
| vllm_gemv128 | 70.963675 | 71.560974 | 275184 |

Gemv128 combines equal QKV/gate/down populations with three grids. Native Gemv64 additionally includes the wide LM head; no graph-only output-GEMV ratio is valid. Original QK/RoPE uses fused1 once and fused3 for35layers; native uses its bound fused1 entry throughout. Residual/final module ABI/thread variants differ too (original512threads versus native Separate256). These differences need source-contract investigation, not a claim that equal symbols imply equal work. Prefill/final/reset/cast/argmax have no matched cohort here and receive no invented zeros.

Original B16 graph7820 has1,292 row16 embeddings, WMMA grids[8,48,1]/[8,32,1]/[8,192,1], attention grid[1,5,128]. Both original and native already use WMMA16 matrix work; replacing decode GEMV with GEMM is not the missing B16 optimization. Native source-b16 has no matched per-entry profile yet. No extra instrumentation build/job is submitted for this offline report.
