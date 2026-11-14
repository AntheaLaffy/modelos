# Native GPU launches

`modelos-gpu-native` is a freestanding `no_std` library, with no allocator,
CUDA/RM calls, captured command bytes or dependency on the engine. The owner
provides cubin bytes and mapped Program storage; `Cubin::load` places allocated
sections and applies supported internal relocations. `load_with` additionally
requires explicit caller bindings for external device functions such as
`__assertfail`; plain `load` rejects unresolved symbols. `kernel` reads the entry,
resource requirements, constants and parameter layout. `Kernel::arguments`
initializes bank 0 and packs exact-width arguments by ordinal. The caller must
then initialize the channel's driver-prefix values documented in the
[launch contract](../../docs/m6/launch-contract.md).

`launch::qmd` constructs a v5.0 descriptor from live geometry, resource sizes,
constant addresses and a release word. `launch::pushbuffer` constructs a root
launch for the inherited compute channel. The owner posts it through the one
channel transport and polls the release; this crate does not infer ownership
or ring an arbitrary doorbell. Local/stack allocation and advanced graph/PDL,
TMA and CE composition still require the native hardware gate and integration.
The affine and production attention stage-2 hardware gates qualify the simple
serial path. A complete native Qwen Step remains unfinished.

`channel::Channel::inherit_fenced` takes exclusive ownership of the initialized
FIFO/USERD/doorbell aliases only after actual GPU fences prove all preceding
work complete. It posts one native Op and polls the QMD's SYS-membar release
word. The single in-flight Op prevents ring overwrite; only its real release
returns credit. Blackwell's public header has RAMFC GPGet and USERD GPPut, but
no USERD GPGet; the observed USERD+0x88 stays zero through completed setup.
Neither that word nor any cursor is used as a completion substitute. Retain Program/data/mapping leases through a pending Op,
including after a timeout. The C owner can use `native.h` and the exported
`mos_native_prepare`, `mos_native_qmd` and `mos_native_pushbuffer` functions.
These call the same parser/packer/builder. Preparation fills driver windows
and new parameter pointers; QMD construction also fills bank0 blockDim/gridDim.
Publish all staging writes after those calls, not before geometry is filled.
A handoff back to the captured adapter must update
its cached producer index from `Channel::put()` before it can post again.
The channel tests model MMIO and GPU writes on the CPU; no hardware launch
has been qualified by these tests.

Run loader and launch-contract tests with the one framework:

```sh
./modelos test unit
```

The open fixture is built from `tests/open.cu`, never captured. Its small cubin
is retained so CPU-only CI requires no CUDA toolkit. Build-side reproduction:

```sh
nvcc -cubin -arch=sm_120 serve/gpu-native/tests/open.cu \
  -o serve/gpu-native/tests/open.cubin
```

Builder CUDA 13.0.88 produced this open fixture.
The fixture's four parameters are an output pointer, count, scale and bias;
output word i must equal `scale*i+bias` modulo 2^32, for every i below count.
The GPU gate must also check untouched guard words and the release payload.

On the prepared Workspace, unit tests additionally compare 15 actual
production entries against the independent CUDA attributes/parameter records
in `tests/production.tsv`. Module paths and the producing Git commit identify the exported
input. `MODELOS_NATIVE_CUBINS` can select the directory containing these exact
exports. When that external directory is absent, the test explicitly skips
that local corpus; the open cubin and invalid-input tests still run. This
local corpus gate is not a hardware result.

GPU steps 3 and 4 pass in the one Image: the uncaptured source-built affine
kernel produces all 1,739 expected words, and the production attention stage-2
kernel at the new B3 shape matches all 12,288 CUDA output bytes. Both have exact
guards and actual GPU releases, using owner VRAM and the inherited channel.
The same image passes the full unit/build/CPU/GPU suites and Qwen regression.
See the contract's hardware acceptance section for source pins, shared-RAM cache
policy and boundaries. The retained default payload still uses captured programs;
the semantic ModelImage selects the source provider in the same kernel and
engine interface. Its complete native exact gate remains unqualified.
No second VM runner, build profile or standalone GPU fixture is introduced.

`tests/gpu_native/fixtures.py prepare` builds fresh stage-2 attention inputs from the pinned
production cubin/schedule and rejects a grid already in the supplied capture
inventory. The prepared case is B3, 16 heads, lengths 65/137/257 and split
counts 1/3/8. Its guarded BF16 output is 12,288 bytes. `cuda-oracle` runs only
inside stock Linux, launches that same cubin with fresh CUDA allocations and
writes exact output bytes after synchronization, guard checks and cleanup.
Neither action captures a launch or starts a VM.

The unified GPU suite accepts an optional `native_kernel` object in its
existing `--config` manifest: `bundle` names this immutable prepared directory.
Its producing Git commit identifies the source. Submission references its inputs
and helper source. The existing runner boots the accepted stock guest for
the oracle under `/workspaces/gpu.lock`, then performs the usual ModelOS gate.
A build receipt advertising `native_gpu` additionally requires byte-exact
native output and release/guard checks. Earlier images report native execution
as `not_run`; their ordinary GPU pass plus CUDA oracle is not M6 acceptance.

The module's diagnostic output decoder expects one affine exact-output marker
and a stage-2 begin marker with cubin SHA/extent, followed by offset/hex byte
chunks and an actual/expected GPU release marker. Missing, duplicate, changed,
truncated or out-of-bounds bytes fail the native gate. CPU parser fixtures
exercise rejection, and do not count as GPU output. The producer/owner may
adapt this internal log bridge when wiring the native calls; no public HTTP
endpoint or second runner is involved.

`mos_native_requirements` queries allocation extents before owner allocation.
The C channel exports call the same Rust `Channel`; their state layout is
checked against `native.h`, without a second FIFO writer.

`tests/gpu_native/fixture.c` is the one-image acceptance entry. It consumes the platform's
explicit placement and exclusive inherited channel lease. Program, bank0,
QMD and pushbuffer use allocated/mapped VRAM objects; input, release and output
use owner RAM objects mapped SYS_COH. It uses the runtime bulk writer and MMU
post/poll API. It checks all affine words/guards, emits actual stage-2 bytes,
retires mappings behind MMU fences, then returns the final producer index.
An error retains objects/channel for device-reset recovery; the owner must
stop that guest rather than continue serving.

The retained fixture source and header generator describe the earlier
component experiments. The canonical serving build no longer includes or
executes them during boot. Production Programs still use the same loader,
object table and inherited channel lease. A model's serving result comes from
its actual HTTP requests; host argument/layout checks alone do not establish
GPU execution.


`gemm::WmmaGemm` constructs the witnessed cuBLAS CUTLASS WMMA 16x16x128
TN/align8 360-byte Params from live dimensions and tensor addresses. It computes
iterator strides, tiled geometry and split-K workspace sizes, rather than
copying a captured Params blob. `mos_native_wmma_parameters` exposes the same
builder to the owner. Unit coverage compares all 360 bytes and launch grids against 113 independent
production CUDA records. The epilogue uses a neutral QNaN FMAX threshold and
BF16 infinity bound; scalar/gather pointers are initialized to null. The ABI is specific to this entry, not arbitrary
cuBLAS algorithms. Split-K reduction remains a separate launch.

`tests/gpu_native/fixtures.py prepare --wmma-module MODULE` additionally prepares a fresh B5
WMMA case for the existing one-image GPU suite. Its exact integer-scaled dot
products give an independent CPU oracle; stock CUDA runs the same cubin with
freshly constructed arguments. The ModelOS fixture obtains its Params from the
Rust owner API, then checks actual bytes, input integrity, guards and release.
This new class gate must pass before it counts as hardware-qualified; its
presence does not provide a complete native Qwen Step.


`helpers.rs` builds six Qwen BF16 helper argument sets from live rows and
owner bindings: RMSNorm, fused residual RMSNorm, QKNorm, RoPE, KV store and
SiLU gate multiplication. `mos_native_helper_parameters` returns by-value
argument ranges for the existing cubin loader, launch geometry and dynamic
shared memory; it neither posts nor acquires a second channel. The C binding
order is in `native.h`. TensorPtr row extents are rebuilt for every call.

The engine-source layouts are `sglang/kernels/jit/csrc/elementwise/`
`qknorm.cuh`, `rope.cuh`, `kvcache.cuh`, and `activation.cuh`; the norm DSL
TensorPtr boundaries are independently checked against compiler metadata in
the production loader corpus. The helper unit corpus checks all semantic
bytes of 169 production calls (1/56/28/28/28/28); only C++ struct padding is
normalized. Portable cases exercise B5 and 65/513 flattened prefill rows.
Blackwell SiLU uses 32-byte vectors, 192 workers per row and 256-thread CTAs;
QK/RoPE persistent work loops permit launch grids without a captured bucket
or an occupancy query. The owner may later bound those grids for occupancy.

These are ABI unit checks, **not GPU/full-Step qualification**. The original
KV-store binary has an `__assertfail` relocation; the serving owner now resolves
it to the source-built trap function described below. Plain standalone loading
still rejects an unresolved import. Embedding, attention and sampling are
integrated in the source provider; complete-model gates remain required. The build
owner must retain `mos_native_helper_parameters` in the partial-link roots
before a C consumer calls it. All hardware gates use the single GPU suite and runner.


`WmmaGemm::reduction()` / `mos_native_splitk_parameters` build the cuBLASLt
BF16 split-K reduction (32x16 threads) from the companion WMMA configuration.
The source pointer is final output and the WMMA output pointer is partial
workspace; actual partitions follow rounded K tiles, including when they are
fewer than requested. Argument0 is 60 bytes, arguments1..20 are 8 bytes at
64..216. The CUDA scalar pointers are cleared: SASS at entry offsets0x80..0xe0
loads through them only when parameter44 selects device-scalar mode. Our
parameter44 is zero, with inline alpha1/beta0. CTAID.X/Y and TID.X/Y index
columns/rows respectively; parameter36 advances BF16 partial matrices.
The constructor enforces the binary's signed32 partial-index bounds.
Unit checks compare 28 production reductions with only the two disabled
scalar pointers normalized, plus new row counts and nontrivial actual split
rounding. Hardware execution and exact model gates remain pending; retain
`mos_native_splitk_parameters` in the canonical partial-link roots to call it.


`attention.rs` / `mos_native_attention_parameters` construct both compiled
Triton grouped-decode stages from live bindings and batch extent. The selected
Qwen specialization is PAGE_SIZE1, 16 Q heads, 8 KV heads, head128, up to8 KV
splits, no forced splits/sink/score modifier. Stage1 reads packed QKV with4096
elements per token; stage2 outputs2048 BF16 elements per token. Intermediate
FP32 tensors have16x8x128 elements per row, plus16x8 LSE values. The source
`sglang/kernels/ops/attention/decode_attention.py` derives batch indices from
program_id0; batch is not a constexpr in these two entries. A B5 launch builds
fresh grid[5,8,8]/[5,16,1], arguments and QMDs with the existing loader.
The unit corpus checks all168 staging bytes and .nv.info argument ranges of
56 production stages. This remains an ABI check; only the previously qualified
standalone B3 stage2 has run natively. The metadata kernel's MAX_NUM_SEQ *is*
constexpr: its B4 variant cannot be used for B5. Compile the same engine source
with a sufficient MAX_NUM_SEQ on the build side, independently of capture.
Canonical linking needs `mos_native_attention_parameters` retained.


The existing build helper now supports source-only attention metadata:

```sh
/path/to/triton-python tests/gpu_native/fixtures.py compile-metadata OUT \
  --source /path/to/sglang/kernels/ops/attention/metadata.py --max-sequences 64
```

It records the engine source hash, SM120 cubin hash, constexpr capacity,
compiler and dynamic shared requirement. It uses an explicit compiler target,
without initializing CUDA, running a guest or capturing a program. The same
MAX_NUM_SEQ64 binary handles any live batch1..64 through masked engine-source
loads; compile a larger capacity if the owner's admitted batch exceeds it.
`Metadata::parameters` / `mos_native_metadata_parameters` pack this program's
live lengths/splits/uneven bindings and hardware core count. Capacity is
checked against rows, and both compiler scratch pointers are zero. The owner
must pair capacity with the selected program receipt and apply its shared
requirement: the newly compiled MAX_NUM_SEQ64 variant requires8B, unlike the
old captured small variant. Unit loads this source-compiled cubin and packs B5
through the existing loader. This proves loading/ABI only; metadata GPU/output
and full-Step exact gates are still required. Retain the metadata C export
in canonical partial-link roots before integration.


`tensor.rs` constructs the existing PyTorch BF16 index-select embedding,
BF16-to-FP32 logits copy and FP32 `ArgMaxOps<float>` kernels. Their ABIs are
from `ATen/cuda/detail/{TensorInfo,OffsetCalculator,IntegerDivider}.cuh`,
`ATen/native/cuda/Reduce.cuh` and `SharedReduceOps.h`. Index-select uses live
indices TensorInfo size, reduced matrix size1x1024, vocabulary151936, and
uint32 offsets. Casting supplies explicit c10 BF16/Float types and sizes.
Argmax builds both fast integer dividers and the full ReduceConfig, including
actual device core/thread limits, block geometry, split-CTA workspace and
semaphores. It retains Torch's first-maximum/first-NaN behavior through the
same production kernel. Empty C++ functors, unused dimensions, stack bytes
and struct padding are zero, never copied from capture. Unit compares every
defined field and launch geometry with the three production calls, and checks
fresh B1/B5/B64 configurations. This is ABI evidence, not output equivalence.

`mos_native_tensor_parameters` returns argument ranges, launch geometry and
scratch extents. Argmax semaphores must start at zero; GPU release fences
protect partials and output. The canonical build must retain this export.
The uint32 TensorIterator variant rejects signed32 byte-offset overflow;
a different index-width program is needed beyond that bound. Original module
external symbols still require an actual device fault handler. Prefill attention
and full Step execution remain unimplemented here; no whole-Qwen native gate is
claimed.

`copy.rs` constructs the selected SGLang `_small_copy_kernel` counter reset
from live contiguous int64 source/destination tensors and row count. It launches
only field0 of the three-field specialization, with 256 elements per grid-y
tile, explicit masked tails, and no captured parameter bytes. The owner must
reserve **eight bytes per row** in both objects, even though argmax consumes
four-byte semaphores; the reset must fence before argmax starts. The source
must already contain the intended values. Exact argument/geometry checks cover
the remaining production call and fresh sizes through8192, bringing decode ABI
coverage to15 entries/371 calls. These are CPU checks, not a full native Step
or a GPU qualification of the copy entry. Retain `mos_native_copy_parameters`
in the canonical partial-link roots when connecting the native Step.

Component acceptance keeps computation, input/guard checks and real GPU releases
before service readiness. The GPU mappings, scratch objects and channel lease
still retire at their fences. It copies the two larger output tensors into
small CPU-only receipt objects retained until VM exit, rather than printing all
bytes through the serial port during startup. After timed requests and idle
accounting, the same GPU suite reads those immutable RAM bytes using the shared
launcher's existing QMP connection. It bounds every read to the frozen guest's
low RAM, retains raw binary files and checks full bytes against CUDA, including
guards and case/release identity. Hashes only protect those saved receipts;
they do not replace the CUDA byte comparison. The historical serial-byte logs
remain readable by this same gate. No VM hardware, request clock or baseline
setup is changed.

The C owner can load a module once with `mos_native_load`, then create a fresh
constant bank for each launch with `mos_native_bind`. The combined `prepare`
adapter uses that same parser and packer. `mos_native_function_offset` returns
only an executable function defined in the module; it does not allocate a VA
or establish ownership. Keep program, constant banks and every imported device
function leased through the last dependent GPU release.

`__assertfail` is NVIDIA's own: the device module of the stock root's libcuda
that defines it (and `vprintf`), with the small module that defines the syscall
table it calls (`__cuda_syscall_asmFuncs`). The loader handles their call
relocations; the table's address is bound when the first is loaded, and every
program binds `__assertfail`. Extract both without a CUDA context or compiler:

```sh
python3 tests/gpu_native/fixtures.py extract-fault OUTPUT
MODELOS_NATIVE_FAULT=OUTPUT ./modelos test unit
```

The helper records the source, compiler and cubin hashes. Its extra unit case
loads the actual function and resolves the four available production modules
that import `__assertfail`. CPU-only addresses in that test are relocation
fixtures, never runtime ownership claims. Missing imports, duplicate bindings,
malformed function definitions and invalid target addresses fail. A failed
load may have changed CPU staging bytes; publish them only on success.
This verifies loading and ABI construction, not execution of those four kernel
classes or recovery after a device trap. Full native Qwen remains unfinished.


The source Qwen provider selects original Triton extend and two-stage decode
attention with the ModelImage's explicit maximum KV splits2. The metadata
kernel chooses actual splits from current Request lengths and device resources.
Original FlashInfer component factories remain numerical diagnostic tools;
they are not a second serving composition. ABI checks alone do not qualify
complete model arithmetic.

The admitted extend binary declares 32 bytes of local memory per lane. The
owner allocates and maps 64 MiB from the producer-declared VRAM arena and retains
it until every local user has fenced. This budgets 512 possible TPC slots, two
SMs per slot and 64 warps per SM; these are conservative capacity bounds, not
observed topology. Ordinary QMD creation still rejects nonzero local memory;
the explicit local API requires sufficient mapped backing, configures CEC0's
local-memory base and non-throttled size, and writes the QMD v5 local size.
CUDA R1 starts at the end of the owned LOW interval; its prologue subtracts
the declared frame into that interval. The producer's HIGH-stack origin is
replaced together with the QMD, rather than copied without backing.
The method/field definitions are NVIDIA's `clc6c0.h` and `clcec0qmd.h`;
sizing and binding follow the MIT Mesa implementation at
[794cd9d33458](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/+/794cd9d334584cf034084d611a1d8ede10b6b6bc/src/nouveau/vulkan/nvk_device.c).
Capacity and lifetime checks precede submission; an unsupported declaration
cannot silently use bring-up's local storage. Full native token/text and paired
performance qualification remain required.


Prefill linears now use the four ordinary cuBLAS CUTLASS TensorOp entries
(QKV, attention output, gate/up and down), retaining WMMA for decode and the
selected-row language head. The source 440-byte factory constructs each live
row extent, tile grid, iterator strides and alpha1/beta0 scalar epilogue; it
accepts no launch records. All 112 original prefill calls match byte for byte,
and the four ELF entries load, rebind and pass QMD resource admission at a new
row count. Those CPU checks are ABI evidence only; the complete native model
still requires the strict retained and uncaptured-shape GPU gates.


The optional `native_kernel.matmul_inventory` input points to a hash-pinned
`matmul_inventory.prepare` CUPTI-tool receipt. The same stock CUDA guest can
then inventory 57 ordinary Torch BF16 linear shapes before any original-worker
oracle. Only that child process receives `LD_PRELOAD`; worker commands and
baseline settings remain unchanged. Each shape is warmed and synchronized,
then the actual CUfunction's compiler parameter ranges are queried outside
CUPTI callbacks. This disambiguates same-named entries with different module
ABIs; a name match alone is insufficient. The committed hook caps saved modules at
2 GiB, and the producer rejects incomplete argument metadata, missing shapes
or more than 3 GiB of output. Inputs are hardlinked and rehashed; submission
cleanup retains only results/receipts. This is an offline kernel/ABI learning
producer, with no model state dump, native arithmetic pass or timed result.


The source library now admits the 15 ordinary cuBLAS math classes observed by
the complete CUDA producer phase: GEMV, four WMMA variants, nine TensorOp
variants and split-K reduction. Source constructors rebuild every semantic
parameter and launch dimension; comparisons normalize only proven C++
alignment padding and inactive device scalar pointers. WMMA offset260 is
padding before its64-bit scalar pointer, rather than a numeric bound. The
TensorOp BF16 bound at336 is16bits; its next pointer begins at344.

Per-matmul dispatch uses the current M/N/K and placement rather than a captured
model program. The matched Qwen library choices include parallel split-K with
BF16 partials and a reduction, and serial split-K with explicitly owned,
zeroed VRAM semaphores. Every reset, launch and reduction is an Op with GPU
release/acquire dependencies. Unprofiled extents retain a valid generic WMMA
fallback and remain subject to exact model qualification.

The owner admits up to8192 new-token rows while keeping decode-only partials
bounded by64 live Requests. Its512MiB scratch and64MiB local arena remain
inside the producer-declared4GiB VRAM pool alongside weights and KV; allocation
and PTE checks still reject insufficient capacity. This is capacity admission,
not a measured model pass. Identical ELF modules occupy one hash-identified
span in the semantic program pack, even when several entries use that module.
Only exact same-hash/same-extent aliases are accepted; partial overlap fails.
The small GEMV ELF input is admitted from the qualified CUDA inventory phase;
no captured addresses or launch records enter the Image. Complete native
retained/unseen-shape exact gates and the final pair remain pending.


`flashinfer_plan.rs` ports the original eager Qwen CPU scheduling algorithm;
`flashinfer.rs` packs nine original attention launch classes. Host tests compare
partition decisions and complete mixed-request scheduling arrays with the
original C++ functions, then compare actual compiler/driver argument records.
The same ELF loader admits and relocates these entries. Numerical GPU kernels
remain the original compiler images; plans and live arguments are rebuilt at
run time, without recorded device addresses or graph templates.

The complete source CUDA check isolates the original numerical configuration:
Triton attention with maximum KV splits2 produces all8192 retained B64 tokens
exactly. Default FlashInfer attention matched the current stock worker, but
only22 of64 complete streams matched the retained control. These configurations
must not be mixed when supplying an exact oracle.

The one source forward uses original Triton extend/decode factories and the
original metadata kernel's live split decision, with maximum2 from the
ModelImage. Its version2 input header carries the backend and maximum;
the owner checks those numerical settings before activation. Batch
lengths, causal slots, mapping addresses and launch dimensions remain runtime
decisions. The uncaptured original-worker oracle uses this same numerical
identity; performance baseline commands remain frozen.

The superseded FlashInfer forward composer and extra owner buffers are removed.
Its independent component factories/planner remain diagnostic learning tools.
The serving provider loads28 kernel roles plus the real trap function. Forward
is2512 bytes: the former reserved word is attention_maximum; ModelOp remains1128
bytes. Generic kind2 bounded RAM writes retain their ownership checks. Native
retained/unseen-shape exact gates and the finished-item performance pair remain
required; CUDA diagnostic success does not qualify M6.

At446d289c the native OS passes the complete retained16644-ID/final-text
corpus and243 additional exact IDs/text from B5P65O17, B1P513O3, B3P129O9
and the independent B1P128O128 worker check. The uncaptured worker and native
ModelImage share the pinned Triton/split2 numerical identity. Every kernel
class is launched from source-built Ops on the inherited idle channel; no
captured whole program is consumed. This is feature/correctness evidence,
not final performance. The queued suite also supports an explicit
context.paired_control boolean: two warm requests per retained shape and one
complete cold128-token stream per image, timing its first token, using the fixed control, shared queue,
launcher and exact predicate. It reports the native boot component-test cost
within the cold boundary and does not claim parity or final-table qualification.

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

Flash checkpoint geometry and Commit are owned by ../../os/mem/state. It validates
running state and original paged Q8 main/draft pools without allocation or GPU
access. The owner supplies its admitted descriptors and page maps; planning
does not imply a committed or reusable prefix. The exported C ABI keeps the
current owner call sites on this single Memory implementation. This crate
assembles that allocation-free Memory module once; its CE adapter consumes
the public state interface and contains no state layout or Commit copy. Adjacent integration fixtures live with the checkpoint
transport under serve/offload.

The DMA module also encodes SYS timestamp signals and owner-held QMDv5
secondary releases. External rendezvous use circular GEQ and SWITCH_TSG from
the common launch encoder. C callers supply live mappings and keep all
reader/writer leases through the actual final release; packet preparation
never supplies a completion receipt. The adjacent `rendezvous_tests` cover
address/ABI rejection and preservation of an occupied reader signal.

The `program` module appends original entry templates and live argument blocks
to owner-held staging. It uses the same rebind/QMD/local/chain functions as
single launches, validates all extents before advancing the list, preserves
secondary readers and emits the immutable-input root policy. No allocations,
uploads or doorbells occur during append. Scratch remains unpublished on
failure; the existing prefix and list state remain usable. Template pointers,
argument targets and stage/local objects stay leased through the final fence.
The module's adjacent tests cover the original 1144-byte fused ABI, dependent
chains, next-segment refresh, capacity errors and malformed existing chains.
