# M6 launch contract: RTX 5090 / SM120

This is the native module's contract with the owner. Capture supplies evidence
about the hardware and the production ABI. A native launch receives a cubin,
arguments, placement and geometry; it does not receive a recorded pushbuffer,
QMD template or whole-program image. Bring-up remains the qualified M3 replay.
The two native kernel gates below pass. The existing full Qwen serving path
still uses captured programs; replacing its complete Step is separate work.

## Evidence and its limits

Read against main `53ac2a3`. Local, uncommitted evidence:

- `/workspaces/serve/image-mega-pair-r1/capture/image.json`, SHA256
  `8637b27e03aa658d389053de7e5c1b1e09bc45baf2a8a4bae81e9ba5248b7090`;
  `streams.json`, SHA256
  `eb33b2e36a564cb939317e4bac8fdc39d0ab6c749fc7fdd8f0544d92aff1db85`.
  Raw recording resolves to `/workspaces/serve/linux-pair-r1/events-230.bin`.
- `/workspaces/kernels/20261103T040556Z-compose-batch/schedule.json` and its
  `module-203-*.cubin`: actual stock-CUDA function attributes, parameter sizes
  and offsets, and production launch arguments. `tests/production.tsv` retains
  metadata for its 15 distinct production entries, with module SHA256 pins;
  none of these closed/module binaries is committed.
- `/workspaces/m6/launch-evidence.json` and `contract-probe.py` retain the local
  extraction. Its first pass found 8,623 v5.0 descriptors, including dispatcher
  and null descriptors, from inline publications and final-snapshot dependency
  walks. This is **not** a count of executed kernels or a complete reconstruction
  of transient descriptors at every publication. Full-text matching against
  304 existing module exports identified 37 distinct code locations and 5,778
  descriptors. Fourteen code locations remain unresolved (including a null
  program); no execution or symbol identity is inferred for them.
- Field definitions: NVIDIA's local `clcec0.h` and `clcec0qmd.h` under
  `/workspaces/gpu/vendor/`, and `nv_615.py` under
  `/workspaces/src/tinygrad-reference/`. The recorder readers are the current
  `serve/gpu-l1/{decode,normalize}.py` and `serve/kernels/image-{state,stream}.py`.

The Triton attention entries are independently witnessed in the CUDA schedule
as `_fwd_grouped_kernel_stage1` (module 49) and `_fwd_kernel_stage2` (module 50).
Their parameter layout is checked against the CUDA schedule. The final code
join resolves 196 stage-1 descriptors exactly to the earlier capture's
`/workspaces/kernels/20261102T054631Z-capture/module-230-52.cubin`: code
0x7f9e55775100, grid 1x8x2, block 128x1x1, 84 registers, 22,528 physical shared
bytes, banks 0/1/4/7, cache policy 0x0f, CWD membar 3 and dependent-QMD0 set.
It also resolves 280 prefill `_fwd_kernel` descriptors, including grid 1x16x1,
block 256x1x1, 255 registers and 66,560 shared bytes. The later stage-2
specialization has no exact code-location match in this image; it remains
covered by independent cubin/CUDA metadata checks and the subsequent native
B3 equality gate below, rather than that earlier image's code-location join.

## Compute channel and QMD

The captured resource class is `BLACKWELL_COMPUTE_B = 0xcec0`, on compute
subchannel 1. The channel/FIFO is class `0xc96f`; copy resources include
`0xcab5`. A QMD v5.0 has 96 little-endian words (384 bytes), with 256-byte
address alignment. Allocate a 512-byte slot when packing several descriptors.
The observed SASS-version field is **0xa4**, not decimal 120.

Bit ranges below are inclusive, high:low, in the little-endian QMD:

| Field | Bits / interpretation |
|---|---|
| Version, type, SASS | major 471:468 = 5; minor 467:464 = 0; type 153:151; SASS 455:448 = 0xa4 |
| Program | 1076:1024, address >> 4 |
| Program prefetch | address 1936:1888, address >> 8; size 1085:1077, 256-byte units |
| Grid | X 1279:1248, Y 1295:1280, Z 1327:1312 |
| Block | X 1103:1088, Y 1119:1104, Z 1127:1120 |
| Registers / barriers | registers 1136:1128; barriers 1141:1137 |
| Shared / local | shared 1162:1152, 128-byte units; local low 1199:1184 and high 1215:1200, 16-byte units |
| Shared configuration | min 1168:1163; max 1174:1169; target 1180:1175 |
| Constant bank i | address (1394+64i):(1344+64i), address >> 6; size (1407+64i):(1395+64i), bytes >> 4 |
| Constant policy i | valid 1856+4i; prefetch (1858+4i):(1857+4i); invalidate 1859+4i |
| Cache flags | 472 header, 473 sampler, 474 texture data, 475 shader data, 476 instruction, 477 shader constant |
| CWD memory barrier | 625:624; observed value 3 |
| Dependent QMD i | enable 336+8i; action (339+8i):(337+8i); prefetch 340+8i; pointer (415+32i):(384+32i), address >> 8 |

Actual examples from the code join: SGLang QK norm uses 40 registers, block
128x1x1, 1,024 physical shared bytes; fused add RMSNorm uses 68 registers and
17,536 shared bytes; a cuBLAS CUTLASS WMMA entry uses 84 registers and 34,816
shared bytes. Their grids vary with the captured bucket. CUDA's stage-1
Triton attention record uses 84 registers, block 128x1x1 and 21,504 *dynamic*
shared bytes; stage 2 uses 26 registers and no dynamic shared allocation.
These resource numbers describe these entries, not every attention/GEMM.

## Cubin, constants and arguments

Cubins are ELF64 little-endian, machine 190, with SM120 in flags bits 15:8.
An entry is a function symbol in `.text.<name>`, with its section-relative
symbol value. Preserve allocated text, constant and global sections, section
alignment and internal relocations; debug sections are not GPU programs.
Captured text sections are 128-byte aligned. Native placement aligns allocated
sections to at least 128 bytes, maps the resulting Program at a 4-KiB boundary,
and adds a zero guard page for prefetch beyond the last section.

`.nv.info.<entry>` is a sequence of 4-byte headers: format, attribute and a
16-bit immediate/size. Only format 4 has a following payload of that size.
Relevant attributes:

- `0x0a PARAM_CBANK`: constant-section symbol index, u16 parameter base,
  u16 parameter bytes. The first word is **a symbol index**, not a bank ID.
- `0x17 KPARAM_INFO`: 12-byte payload, u16 ordinal at +4, u16 byte offset at
  +6, parameter size in the high 14 bits of the u32 at +8.
- `0x19 CBANK_PARAM_SIZE`: immediate parameter bytes. Parameter offsets are
  relative to the parameter base, not to the start of bank 0.
- Global `.nv.info` supplies symbol-indexed `0x2f REGCOUNT`, `0x11 FRAME_SIZE`
  and `0x12 MIN_STACK_SIZE`. A module's last REGCOUNT does not describe every
  function; match the entry symbol.

All 15 selected entries put arguments at bank 0 offset **0x380**. Copy the
compiler's `.nv.constant0.<entry>` initializer, then write each argument at
`parameter_base + parameter_offset`. Pointer widths, struct fields and padding
come from the ABI; counting all arguments as u64 is incorrect. Examples: QK
norm takes one 72-byte struct; Triton attention stage 1 has 29 parameters and
stage 2 has 13, mixing 4/8-byte fields. Preserve `.nv.constant4` and other
constant sections and resolve their internal references before launch.
The loader currently handles CUDA64 and the CUDA32_LO/HI forms used by its
relocation path; it rejects other relocations. Four selected Torch/KV modules
also require `__assertfail`. `load_with` accepts an explicit owner-provided
symbol binding; plain `load` rejects these modules. Unit bindings are test
addresses only, not a GPU implementation of that device function.

The driver prefix of bank 0 is also part of the contract. Blackwell's shared
and local address windows are at offsets 0x2f0 and 0x2f8 (64-bit); offset
0x37c contains 0xfffdc0 in the checked M3 path. They must agree with channel
methods `SET_SHADER_SHARED_MEMORY_WINDOW_A/B` (0x2a0/0x2a4) and
`SET_SHADER_LOCAL_MEMORY_WINDOW_A/B` (0x7b0/0x7b4). They are channel state,
not arbitrary addresses to copy from a different capture. A further prefix
probe of four matched production classes (`/workspaces/m6/prefix-probe.log`)
finds parameter-start/end pointers at 0x348/0x350, a descriptor selector at
0x358 (observed zero), blockDim u32s at 0x360/0x364/0x368, reserved zero at
0x36c, and gridDim u32s at 0x370/0x374/0x378. Disassembly confirms that the
fresh CUDA-13 open kernel loads blockDim.x from 0x360 and uses 0x358 for its
global stores; setting QMD geometry alone is insufficient. The matched
production prefix initializes R1 with 0xfffbc0 at 0x37c, differing from the
checked M3 integer fixture's 0xfffdc0. The selected open and stage-2 entries
do not use R1 after initialization. General stack/local-memory conventions
remain unqualified. `mos_native_prepare` constructs parameter pointers from
the new bank VA, and `mos_native_qmd` sets both bank and QMD geometry from the
same launch. Its no-local-memory path uses the checked M3 initial R1 value.
Production QMDs
also enable driver banks 1 and 7; some entries enable bank 5. Whether each
entry actually reads those banks requires disassembly and the native gate;
absence of an ELF constant section does not prove a driver bank unnecessary.

CUDA 13 SM120 `.nv.shared.<entry>` includes a 1,024-byte reserved prefix when
present. The CUDA attribute excludes it: the reduction entry reports 16 bytes
while the ELF section is 1,040 bytes. Retain the raw section size separately.
For these exports, physical shared extent before rounding is
`max(1024, shared_section_bytes) + dynamic_shared_bytes`. Do not add the
prefix twice. Other toolchain conventions still require qualification.

## Submission, coherence and completion

Increasing method packets encode `(1<<29)|(count<<16)|(subchannel<<13)|method/4`.
The observed compute root path is `SEND_PCAS_A` 0x2b4 = QMD address >> 8,
then `SEND_SIGNALING_PCAS2_B` 0x2c0 = 9 (prefetch/schedule). Inline QMDs use
0x318/0x31c and 96 words at 0x320. Existing captures have both forms.
A native module can use the root path and construct the descriptor itself.
That root QMD pointer and the GPFIFO push address currently have a 40-bit
address envelope; high program/data reservations alone do not qualify this
transport. Reject unsupported addresses rather than truncating them.

The owner writes Program, constants, QMD and pushbuffer; publishes a GPFIFO
entry `push_va | (word_count<<42) | (1<<41)` into the next inherited FIFO slot;
executes a write fence; writes GPPut at USERD+0x8c; fences; writes the channel's
live token at doorbell+0x90. The owner must prevent FIFO overwrite through
actual completion credit. Blackwell `gb100/dev_ram.h` publishes RAMFC GPGet
(word 38) and USERD GPPut (word 35), but no USERD GPGet. The integrated image
observes USERD+0x88 staying zero after four completed setup submissions while
GPPut and owner PUT both reach four; it is not a qualified progress word.

`Channel::inherit_fenced` therefore requires the exclusive platform lease and
actual GPU completion fences for **all** previous submissions. It inherits the
range-checked current GPPut without reading/writing USERD+0x88. The native path
keeps at most one Op in flight; only its GPU-written release permits the next
post, so each preceding FIFO entry is consumed before reuse, including wrap.
The platform must establish these fence preconditions before handing off and
verify the caller's completed work before resuming captured submissions. A
cursor comparison or a fabricated GPGet write is not a substitute.

Within a graph, dependent QMD pointers/actions and latch/reference-count
fields express dependencies. They cannot be discarded while replaying an
opaque production graph. A fresh serial native path can issue independent
root launches, waiting on a release from each before reusing storage.
QMD release slots use enables 288+16i, structure size (290+16i):(289+16i),
SYS memory-barrier bit 291+16i. Slot 0 address is 536:480 and payload 607:544;
slots 1/2 start at bits 768/896. One-word release has structure size 1.
Poll the actual payload with an acquire fence before reading results.

Captured cache policy bytes differ (e.g. 0x0f versus 0xcf at bits 479:472).
CUDA's dependent/latch invalidations are part of that choice, not dead bits.
The conservative native builder invalidates data, instruction and constants,
uses CWD L1_SYSMEMBAR (value 1) and a SYS-membar completion release; the
captured value 3 means L1_MEMBAR, not SYS scope. This policy passes the native
affine and production stage-2 hardware gates below. Other kernel classes and
advanced execution modes remain unqualified. Method 0x21c supports
instruction bit 0, data bit 4, constant bit 12; 0x1698 is the NO_WFI form.
Neither NO_WFI nor descriptor publication substitutes for a dependency fence.

Cross-channel FIFO semaphores use methods 0x5c/0x60 (address), 0x64/0x68
(payload), 0x6c (execute). The existing reader observes acquires and requires
matching GPU completion words. Compute completion methods at 0x1b00 through
0x1b0c and CE semaphore 0x240/0x244/0x248 plus LAUNCH_DMA 0x300 also occur.
The CE contract includes source/destination offsets, length/pitch and layout,
plus SYS flush on a release. M6's first implementation must not equate CE
completion, host FIFO completion and completion of a dependent kernel chain.

## Remaining full-native Step work

| Kernel class | What the owner must supply at run time |
|---|---|
| Triton attention | Stage-2 B3 equality is qualified below. Stage 1 and prefill remain native gaps: select/compile valid constexpr specializations; build Q/K/V, KV-index and split metadata for arbitrary lengths; pack mixed-width arguments; supply dynamic shared and stage dependencies, then qualify new shapes. |
| Engine CUDA helpers | Construct the actual embedding, QK norm, RoPE, KV-store and activation structs; set grids from live rows/heads; honor PDL `griddepcontrol` dependencies. QK norm's 72-byte struct includes pointer, stride, head-count, epsilon, weight and token fields defined in the upstream source. |
| RMSNorm/CUTLASS DSL | Preserve tensor-map/layout and extra constants, dynamic shared, barriers and compiler specialization assumptions; test BF16 bytes against the identical compiled entry on stock CUDA. |
| cuBLAS calling convention | Separate item: cubin loading is insufficient. The observed GEMM takes a 360-byte CUTLASS Params struct; split-K reduction has a 60-byte leading struct plus many pointers/scalars. Learn dimensions, strides, tiles, alpha/beta, workspace/counters and epilogue fields per selected algorithm, with relocation/global constants and all reduction launches. A captured struct for one shape is not an arbitrary-shape ABI. Closed binaries remain local. |
| Sampling / copies / Step | Torch iterator/reduction structs or open compatible compiled entries; native CE copies and reductions; explicit per-Op releases and cross-channel acquires; retain every Program, tensor and KV mapping until its last fence. |

The engine still needs a run-time kernel catalogue and per-Step argument builders,
using current batch membership, lengths, routing and placement. The existing C
exports supply parsing, packing, QMD construction and serial submission; the
acceptance fixture is not an inference provider. Driver banks, barrier counts,
stack/local allocation, device symbols (`__assertfail`), PDL/TMA and CE must be
qualified where a selected entry uses them. A captured Params blob or bucket
cannot stand in for those builders.

CPU/GPU shared data also needs a publication contract beyond shader-cache flags.
The native owner currently maps SYS_COH RAM with VER3 PCF 1
(`REGULAR_RW_ATOMIC_UNCACHED_ACE`); owner VRAM stays cached with PCF 0. This avoids
GPU L2 retaining old values when CPU code rewrites reused host backing. CWD and
release membars, shader invalidations and MMU fences are distinct operations;
none alone establishes every other form of coherence. GPU-resident tensor
pipelines remain a separate qualification from this shared-host fixture.

## Hardware acceptance and current evidence

The owner contract requires a producer-reserved physical VRAM arena, a reserved
VA interval and an exclusive, quiescent compute-channel lease. The native module
never infers ownership from BAR gaps or overwrites a captured model allocation.
The standalone M3 integer fixture belongs to a different bring-up.

The merged-image producer now has a paired ownership witness:
`/workspaces/modelos/jobs/trim-owner-producer-r2/done.json`. It explicitly retains
64 MiB physical VRAM at `0x2f8a00000` and reserves the entire 64 MiB VA interval
at `0x4000000000`. Both captures agree; the typed plan SHA256 is
`b973245b8abf269b1039c5a58abe97829fef2acc37effa85e34d17e514fcbd7f`.
The first producer attempt returned `0x600000000000`, outside the current root
QMD/GPFIFO envelope; no address was truncated. Producer captures establish
ownership and initialization only, not native kernel execution.

M6 source `4985338` passes the full `./modelos test unit` framework at
`/workspaces/m6/unit-native-ready/result.json`: the loader is checked against
15 production entries and 123 parameters, alongside the open compiled cubin,
channel, C ABI, geometry and strict byte-gate checks. The one native-linked
image at integration source `2fa1726` also passes full CPU acceptance, including
5% network loss and negative-image cases, in `trim-native-cpu-r1`. CPU acceptance
does not exercise GPU mappings or launch descriptors.

The stock Linux CUDA oracle for the production stage-2 cubin passes at the new
3x16x1 grid, with 12,288 output bytes and exact guards. Output SHA256 is
`b247636762dc29eedcfd7efc5be16343cb0f40cbf9422525cf831db495ddd4b6`;
`/workspaces/modelos/jobs/m6-native-oracle-r1/native-cuda/data/cuda-output.bin`
retains those bytes. This is the same compiled entry, not another implementation.
Its reference acquisition uses the existing GPU runner, not launch capture.

The first integrated attempts activate the owner but stop before posting at
an unqualified USERD GPGet equality check. The owner now records each submitted
tail and advances its completed tail only after the root and every graph
completion fence. The native serial path uses the same actual release proof.
No GPGet value is fabricated.

Native step 3 passes in the one image at integration source `9efdedd5`, kernel
SHA256 `a4253e6fd70175b839618d65db29acda29f10f0234f4da60e79395cc105fd89a`:
`native_affine`, built from the retained open source without capturing/running
it under CUDA, executes grid 19x1x1 and block 96x1x1 with fresh pointer/count/
scale/bias arguments. All 1,739 words exactly equal `37*i+11`; guards and actual
GPU release 73 pass. Program, constants, QMD and pushbuffer are newly allocated
and mapped owner VRAM. Mapping retirement and channel return complete before
ordinary Qwen serving, whose existing HTTP/SSE gate also passes.

Native step 4 passes in the one image at integration source `83fe6269`, kernel
SHA256 `674e23de973854c22b9a81a50554b6bdce33a48fc48f7c23fcbd0b5a504ce992`.
The production `_fwd_kernel_stage2` cubin is unchanged at SHA256
`49903a4167aed40a380ed9a4d06ff9472e5ce8389e96aa2c763283f5df49c84f`.
Its grid 3x16x1, block 128x1x1, lengths 65/137/257 and split counts 1/3/8 were
not captured. All 12,288 output bytes match the same cubin under stock CUDA,
with output SHA256
`b247636762dc29eedcfd7efc5be16343cb0f40cbf9422525cf831db495ddd4b6`.
All four input buffers remain exact before submission and after release 74;
output guards pass. Affine equality also passes again in this image.

The preceding cached-host attempt differed only in the first 128 BF16 elements,
all `0x0001`. The successful run deliberately retains VA/backing reuse: affine
output page 2 and stage-2 mid input page 1 are both VA `0x4000007000`, physical
`0x107000`. Owner fix `931b126` changes shared RAM's GPU cache policy to PCF 1;
the exact gate, cubin, geometry and data remain unchanged. Shader invalidations
alone had not prevented this stale-data case. No numerical tolerance or fresh-VA
workaround is used.

The complete unit/build/CPU (5% loss) and GPU pipeline passes at that same source
in `trim-native-owner-r6/done.json`. The GPU suite's
`trim-native-gpu-r6/done.json` records both the native comparison and the existing
Qwen 16,644-ID/final-text gate. These are diagnostic acceptance results under the
plan, not throughput or full-native-Qwen claims. Ordinary Qwen still uses its
captured whole programs; the class-by-class work above remains necessary for a
complete native Step at arbitrary batch size and prompt length.

The fixture allocates Program/CB/QMD/push objects from owned VRAM and maps
coherent RAM Objects for inputs, output and the release word. It publishes only
after MMU fences, checks the GPU-written release before reading output, and
retires mappings through their unmap fences before returning the final producer
cursor. A timeout retains its storage and channel lease until reset. Submit
acceptance through `./modelos test gpu` and its existing runner/flock; use
`/workspaces/.agent-state/lanes/local/m6.wait` with the queued job's end marker.

## Fresh idle-context component integration

The paired offline native producer now allocates an actual compute object and
CAB5 object, an owned VRAM extent and a VA reservation. Context ABI 2 carries
its real FIFO/USERD pages and doorbell mapping. The boot compiler emits that
same admitted record as operation 30; the consumer checks imported RAM and BAR
bounds and requires an unpublished FIFO before handing the channel to native
post/poll. It does not consult the historical model resource table for this
handoff.

The existing GPU suite can additionally consume `native_kernel.context`, a
hash-pinned `modelos-native-context-replay-v1` descriptor prepared by
`serve.image.native_context.prepare`. The diagnostic uses the same built
kernel, disk loader, VM profile, queue and exact component gates. Its plan must
match every byte of the producer's admitted plan apart from the inserted
handoff record. Its immutable disk is hardlinked into submission-owned storage.
Three virtual CAB5 transfers exercise RAM to VRAM, an unaligned slice back to
RAM, and a full guarded roundtrip; actual output bytes and all three releases
are required. Until a source-defined model engine is integrated, this input
fails closed after the component boundary and never enters the captured model.
The ordinary retained-model GPU checks still run separately within the same
suite. Neither admission nor these component checks is a full native Step or
model performance result. Source `0b2fcc26` passes fresh-context affine (1739
words), attention (12288 bytes), WMMA B5 (2560 bytes) and the 20480-byte CAB5
roundtrip with three releases, exact guards and fenced retirement. The same
kernel separately passes the retained-model 16644-ID/text regression. This
qualifies the idle-context component handoff, not a complete native model Step.

The next sampling input is source-defined `argmax.ptx.S`, compiled with final
ptxas linking so its shared symbols and CUDA reserved prefix are resolved.
It selects the first maximum index, including first-NaN and signed-zero ties,
directly from BF16 rows, with no device runtime, local stack or reset counters.
The B9 full-vocabulary fixture requires agreement with independent scalar CPU
indices and stock CUDA execution, plus complete native bytes and guards. This
sampling gate passes at source `740df637`: nine exact int64 indices (72 bytes)
match the independent CPU reference and stock CUDA, including ties, first NaN,
infinities and signed zero, through both the fresh-context input and retained
context. The same kernel also passes the retained-model 16644-ID/text check.
The complete source-defined Qwen Step remains unqualified.

The semantic ModelImage input contains named checkpoint tensors, source-built
rotary coefficients and the kernel ELF catalogue. Its header and descriptors
contain input offsets and shapes only. Neither GPU addresses nor captured
parameter blocks, QMDs or a Step graph appear in that interface. The runtime
loader remains responsible for ELF admission, relocation and resource bounds.
CPU checks cover all input bytes and the wire/header ABI. The initial host
scalar rotary recipe is unqualified: its low bits differ from the original
worker. The canonical input now uses the original source construction under
CUDA, with a checked producer receipt; complete native-model token gates
remain unqualified.

An Image acquire holds a real versioned ObjectMemory pin after its disk/CPU
Move fences. A temporary GPU mapping can retire while the source stays pinned
for ELF/tensor users. Free and rebind remain Busy until the serialized model
owner returns the Image after all users finish; disk unbind does not release
that model lifetime.

Resident entry templates retain admitted ELF metadata and immutable constant
bytes only. Each round binds a new semantic parameter block and constant-bank
address; CPU checks compare every byte with a fresh ELF bind for all thirteen
kernel roles. The host semaphore acquire builder orders an earlier real GPU
release before a dependent compute or copy Op. The fresh-context component
gate submits affine output in VRAM, an acquire and a CAB5 readback as one
stream, and accepts only its final release and exact guarded bytes. Source `758038bb` passes this single-post stream gate: 1739 exact affine
words with guards, an actual GPU acquire and copy release, followed by all
component and retained-model gates. It is not a full native model Step.

The source forward builder composes each round from current row counts,
owner-held weight/KV/scratch bindings and causal metadata. It emits embedding,
metadata, all 28 layers, final normalization, per-Request final-row copies,
logits and BF16 sampling. Split-K reduction follows the requested current
geometry. No captured launch sequence is an input. CPU checks bind every
emitted parameter block to the real ELF entry and construct its QMD, including
uncaptured B5, 65/513-row and 8192-row inputs. This checks composition and ABI
only: causal prefill arithmetic, complete-model outputs and performance still
require the native engine integration and exact GPU gates.

The source provider is integrated behind the same `mos_engine_*` owner ABI.
Its input is a separately hash-pinned semantic payload on the same MOSGPU01
loader and frozen VM profile. The default retained-model input and control
artifact remain unchanged. A fresh-context input with no semantic payload
still stops after the component boundary. A semantic payload must match the
header admitted by this kernel build; its last GPU page is real disk-owned
padding, rather than a mapping beyond the Image object.

The provider loads the real fault function and thirty-seven kernel roles once,
keeps their admitted templates, copies weights/rotary data with CAB5, and
allocates KV and scratch through the shared object allocator and PTE writer.
A round stages all QMDs/parameters and GPU waits before publishing one post.
KV slots follow live Requests and retire only after the actual final release.
The current bounded configuration admits 8192 token rows per Step, 64 Requests
and 16384 usable KV slots. Decode attention uses the device resource count
from the hash-pinned CUDA producer receipt in SGLang's live KV-split policy.
The earlier one-unit substitute changed the floating-point reduction as well
as scheduling. Correcting it alone has not passed the model gate. These are resource limits, not
captured batch or prompt families. Prefix reuse is not enabled by this provider.
Host tests exercise causal indices, failed staging with no post, exhausted KV,
Busy retirement and commit after an explicit completion. They use mock GPU
methods and do not qualify arithmetic. Complete native-model token/text gates,
uncaptured shapes and the finished-item performance pair remain pending.

The first complete source-forward attempt at `b2f75a5e` executes all thirteen
roles and uploads 1213403136 weight/rotary bytes, but fails the retained B64
exact-token gate. Stock CUDA health subsequently passes. This is not a native
model pass. The original `compose.py` explicitly constructs RotaryEmbedding
under the CUDA default-device context and warns that CPU sin/cos changes the
BF16 trajectory. The input producer therefore gains an optional execution of
that original source construction in the existing stock-oracle guest. It
records source/compiler/runtime identity and every coefficient byte, with no
launch, QMD or address capture. Its output still needs input verification and
a new complete-forward check before any cause or fix is considered measured.

The source rotary producer passes at `81aa2e3d`, together with the complete
component and retained-model regression suite. Its 20971520 coefficient bytes
come from SGLang 0.5.23 / Torch 2.14.1+cu130 source construction. The first 2048
positions (1048576 bytes) match the original worker coefficient bytes exactly.
`serve/image/inputs.json` now pins the ModelImage containing those coefficients.
This verifies the model input correction; full native-forward and uncaptured
shape gates are still required before attributing the earlier token failure
or qualifying M6.

The serving forward now reuses PyTorch's existing BF16-to-FP32 cast and
ArgMaxOps<float> kernel binaries, with the source TensorIterator and ReduceConfig
parameter factories. The serving kernel roles include both upstream sampling
entries. Any multi-CTA reduction uses owner-held VRAM scratch and counters;
CAB5 initializes the counters from fenced CPU staging before the actual kernel.
The fixture-only BF16 sampler is still a loader diagnostic. No serving math
kernel is hand-written. CPU checks bind every emitted parameter block to the
actual upstream ELF, including the 1960-byte argmax constant bank, and test
that pending work prevents staging-counter reuse. Hardware qualification of
this serving change remains pending.

With source CUDA rotary inputs, the first retained B64 round still fails the
exact gate: 23 of 64 complete 128-token streams match. Both prior B1 streams
(128 tokens each) match, and every B64 first token matches. Stock CUDA health
passes. The rotary correction is therefore an input fix, not a complete
explanation or resolution of native-model divergence. Exact gates remain
mandatory; prefill operator composition and reduction policy need further work.

The current linear dispatcher selects from the original library's GEMV, four
WMMA and nine TensorOp entries using the round's actual M/N/K dimensions.
Fresh parameter and launch factories match all 70 calls across the independent
57-shape CUDA inventory. Parallel split-K emits the original reduction kernel;
serial split-K first zeros explicitly owned VRAM counters with CAB5. Those
checks cover calling conventions and selection, rather than full-model
arithmetic. Identical ELF modules share one immutable input extent, while
each live binding retains separate parameters and constant banks.

The source factories also pass an isolated arithmetic check under stock CUDA:
all 57 shapes and 146871680 BF16 output elements match ordinary Torch linear
calls bit for bit, including GEMV, WMMA, TensorOp and parallel/serial split-K.
The fixture calls the production Rust forward builder through its actual C
ABI. This verifies those factories and binaries under CUDA; it does not
qualify the OS launch path or the complete native model.

The complete source B1 128/128 forward also produces identical 128-token
trajectories under stock CUDA and ModelOS. Both first differ from the retained
original-worker reference at index 18. A bounded CUDA-only diagnostic compares
the existing attention outputs with the original worker's FlashInfer wrappers
before substituting those outputs into the same source forward. It records
wrapper source identities and per-layer differences. In this B1 case,
substituting only the original attention restores all 128 reference tokens.
All 3584 layer/round attention comparisons differ at some BF16 elements. This
was a numerical-configuration clue, rather than evidence that the frozen
control used FlashInfer. The original preserved worker command selects Triton
and maximum KV splits2; the previous source composition had used maximum8.
The current default stock worker and FlashInfer source/native paths agree on
all8192 B64 tokens, but only22 of64 complete streams match the frozen control.

An isolated CUDA diagnostic replacing only attention with the original Triton
factories and maximum2 restores all64 complete B64 trajectories (8192 exact
IDs). It consumes the original command's checked configuration, without captured
launches or a graph. This qualifies that numerical hypothesis under CUDA;
it does not qualify a complete native Step or a performance result.

The one source provider uses the original Triton extend/decode factories,
with the metadata kernel choosing actual splits from current lengths and
resources subject to the ModelImage's explicit maximum2. Version2 of the
semantic input header adds backend, maximum and original command SHA256;
the manifest preserves that command as provenance. The owner checks the whole
expected input header before activation. The untimed uncaptured original-worker
oracle must have the same numerical identity. Performance baselines, frozen
references and exact acceptance criteria are unchanged.

The superseded FlashInfer forward composer and extra owner buffers are removed.
Forward returns to2512 bytes, with attention_maximum replacing its reserved
word; ModelOp remains1128 bytes. Independent FlashInfer component learning
factories and their tests remain. Native retained and uncaptured exact
token/text gates and a finished-item pair are still required.

The complete native gate at446d289c passes all16644 retained IDs/final text and
all243 additional IDs/final text at the explicit uncaptured batch/length cases
B5P65O17, B1P513O3 and B3P129O9, plus the independent B1P128O128 original-worker
check. The actual GPU vendor remains10de. The corresponding source forward
under CUDA also matches all8192 B64 retained reference IDs without attention
replacement. This qualifies native execution of the complete source Step on
these cases. It does not establish performance parity or finish the whole goal.

An optional paired_control field on the same queued native-context input adds
the fixed control's eight exact warm requests and one complete cold128-token stream
on each image, timing its first token. Both cold inputs use the existing eviction helper and launcher;
native cold includes the one image's boot component checks. Every shape must
have two exact warm responses and both cold responses must be exact. These
small-sample comparisons are diagnostics before M5, not final paper tables.

Cold pair requests complete the retained128-token stream so both IDs and final
text are checked; timing still ends at the first token. Truncating the expected
128-token text to a one-token request is not accepted as a text gate. Warm
control receipts may be reused only with matching host boot ID, frozen control
file hashes and exact corpus hash; changed or incomplete receipts are rejected.

Canonical build promotion: the default MOSGPU01 disk now contains the semantic
ModelImage and the independently paired idle-channel bootstrap. It has the
same hash as the qualified native input disk. Serving has one source-native
provider; the captured provider and generated state/family/alias tables are
removed from the consumer build. The fixed control and capture/rebuild helpers
remain preserved as comparison/producer inputs. Core identity comes from the
semantic weight/program hashes. The producer-owned VRAM pool is charged once
for activation's preallocated KV/scratch storage, rather than charging a second
fixed VRAM allocation for every Request. ObjectMemory remains authoritative
for real storage, and the provider still bounds aggregate live KV slots.

`serve/image/native_boot.py` promotes successful paired producer records into
hash-identified immutable local input files, then revalidates and recompiles
them for the build. The tracked input catalogue pins the asset manifest and
compiled plan, rather than a run directory. Only bootstrap uses recorded
addresses; serving arguments, mappings and Steps remain owner-built. A default
GPU acceptance must identify native Steps and reject captured-bucket markers.
Canonical promotion requires its own complete build/CPU/GPU validation; the
earlier native-context measurements alone do not qualify that promotion.

Canonical promotion is qualified at source `6d8b4d98`: full unit/build/CPU
and the default GPU image gate pass, alongside16644 retained and243
uncaptured exact IDs and final texts. The complete source-native Step is now
the default serving mechanism. The shared-launcher N=2/shape warm and N=1/side
cold comparison reports a performance regression; see `../conformance.md`.
This correctness exit does not qualify load-driven GPU relocation, every
Cartesian combination of the admission envelope, M5 or final performance.
