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
The new QMD policy is not hardware-qualified.

`channel::Channel` takes exclusive ownership of the initialized FIFO/USERD/
doorbell aliases after a work fence. It posts one native Op, rejects a full
ring, and polls the QMD's SYS-membar release word. GPGet is submission credit,
not completion. Retain Program/data/mapping leases through a pending Op,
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

GPU steps 3/4 remain pending the explicit owned arena and channel integration
in the one production Image; see the contract's hardware dependency. No second
VM runner, build profile or standalone GPU fixture is introduced.
