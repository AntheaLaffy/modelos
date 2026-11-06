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

Builder CUDA 13.0.88 produced SHA256
`79274d224033f071249b87d61a160d2999a828268002d596303fc05088c0b152`.
The fixture's four parameters are an output pointer, count, scale and bias;
output word i must equal `scale*i+bias` modulo 2^32, for every i below count.
The GPU gate must also check untouched guard words and the release payload.

On the prepared Workspace, unit tests additionally compare 15 actual
production entries against the independent CUDA attributes/parameter records
in `tests/production.tsv`. The module SHA256 column identifies the exported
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
policy and boundaries. Full Qwen serving still uses captured whole programs.
No second VM runner, build profile or standalone GPU fixture is introduced.

`fixtures.py prepare` builds fresh stage-2 attention inputs from the pinned
production cubin/schedule and rejects a grid already in the supplied capture
inventory. The prepared case is B3, 16 heads, lengths 65/137/257 and split
counts 1/3/8. Its guarded BF16 output is 12,288 bytes. `cuda-oracle` runs only
inside stock Linux, launches that same cubin with fresh CUDA allocations and
writes exact output bytes after synchronization, guard checks and cleanup.
Neither action captures a launch or starts a VM.

The unified GPU suite accepts an optional `native_kernel` object in its
existing `--config` manifest: `bundle` is this prepared directory and `sha256`
is `serve.eval.artifacts.tree_digest(bundle)`. Submission freezes its inputs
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

`fixture.c` is the one-image acceptance entry. It consumes the platform's
explicit placement and exclusive inherited channel lease. Program, bank0,
QMD and pushbuffer use allocated/mapped VRAM objects; input, release and output
use owner RAM objects mapped SYS_COH. It uses the runtime bulk writer and MMU
post/poll API. It checks all affine words/guards, emits actual stage-2 bytes,
retires mappings behind MMU fences, then returns the final producer index.
An error retains objects/channel for device-reset recovery; the owner must
stop that guest rather than continue serving.

The canonical build supplies the platform/object/placement headers and creates
its input header with `fixtures.py header BUNDLE --affine tests/open.cubin
--output BUILD/native-fixture-data.h`. This contains cubins and fresh tensors,
not captured commands or QMDs. The engine calls `mos_native_fixture_run` only
after the producer-owned placement has been activated. Paired producer ownership,
canonical compilation, full CPU acceptance, native affine and attention equality
have passed. These two kernel gates do not qualify an arbitrary-shape native
Qwen inference provider; host unit success alone is not a GPU result.


`gemm::WmmaGemm` constructs the witnessed cuBLAS CUTLASS WMMA 16x16x128
TN/align8 360-byte Params from live dimensions and tensor addresses. It computes
iterator strides, tiled geometry and split-K workspace sizes, rather than
copying a captured Params blob. `mos_native_wmma_parameters` exposes the same
builder to the owner. Unit coverage compares all 360 bytes and launch grids against 113 independent
production CUDA records. The epilogue uses a neutral QNaN FMAX threshold and
BF16 infinity bound; scalar/gather pointers are initialized to null. The ABI is specific to this entry, not arbitrary
cuBLAS algorithms. Split-K reduction remains a separate launch.

`fixtures.py prepare --wmma-module MODULE` additionally prepares a fresh B5
WMMA case for the existing one-image GPU suite. Its exact integer-scaled dot
products give an independent CPU oracle; stock CUDA runs the same cubin with
freshly constructed arguments. The ModelOS fixture obtains its Params from the
Rust owner API, then checks actual bytes, input integrity, guards and release.
This new class gate must pass before it counts as hardware-qualified; its
presence does not provide a complete native Qwen Step.
