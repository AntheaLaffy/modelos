# ModelOS L1 RM resource trace, version 1

`resource-trace.json` is the reusable, load-time replay contract. `trace.py`
produces it from `workload-image.json`, which `image.py extract` derives from
the stock-guest raw recording. The source trace SHA256 and allocation call
numbers remain in the contract. The raw recording and its address witness
stay outside Git under `/workspaces/traces/l1/`.

This ABI targets driver 615.78.08 and the SM120 submission backend. It is not
a portable representation for arbitrary NVIDIA generations. Within that ABI,
guest RAM, vCPU count, model physical address, fresh RM handles, CPU mappings,
GPU addresses and returned work tokens are not recorded process constants.

## Envelope and symbols

The envelope has `format: "modelos-l1-rm"`, `version: 1`, `driver`, `gpu_class`,
`source_raw_sha256`, `symbols`, `external_symbols`, `defaults`, `templates`
and an ordered `operations` array. `adaptations` lists deliberate translations
from the ordinary CUDA environment to a kernel-only client.

The bootstrap enumerates the passed-through GPU, holds its initialized adapter
and supplies fresh `client`, `device`, `sub` handles. These three external
symbols are the only RM bootstrap inputs. The trace creates the remaining
resource graph. Each symbol has a scalar `value` and optional memory fields
`gpu`, `cpu`, `bytes`. Handle allocation binds `value`; memory allocation also
binds all memory fields; `map_cpu` binds `cpu`; token control binds `value`.
No file descriptor or recorded CPU pointer is a replay input.

An expression is an unsigned literal or a symbolic reference:

```json
{"symbol":"local", "field":"gpu", "add":0}
```

`field` defaults to `value`. The expression is evaluated at runtime after its
producer succeeds. For example, the channel parameter's GPFIFO address uses
`local.gpu`, and its context handle uses `ctx.value`. RM outputs are never
replaced with assumed handle numbers. Kernel map outputs are actual kernel
pointers, without a user VMA.

`gpu_bias`, `weights_phys` and `model_bytes` are named input values. The first
two can be overridden by kernel boot arguments `l1_gpu_bias=` and
`l1_weights_phys=`. Bias changes the requested GPU placement; consumers still
use the DMA map's returned address. The model byte count is pinned to the
validated model image and is checked against the model header before copying.

## Operations

| Operation | Inputs | Outputs |
| --- | --- | --- |
| `alloc` | class, parent expression, byte template, relocations | fresh handle in `out.value` |
| `memory` | recorded memory template/class, size, GPU placement, CPU cache mode | handle, GPU VA, CPU pointer, bytes |
| `map_cpu` | object, length, flags | mapped pointer in `out.cpu` |
| `control` | object, command, template; optional first-word capture | returned scalar when capture is enabled |

`memory` expands into the trim lane's direct RM allocation, fixed DMA mapping
and kernel CPU mapping calls. It sets the fresh owner/client, uses the trace's
virtual-memory resource and matches VRAM allocation coherence to the requested
write-combined mapping. This is an explicit, versioned macro, not a hidden
libcuda dependency. `qwen_only` resources are skipped by the arithmetic image.

A parameter relocation is `{offset, width, value}`. Width is 4 or 8 bytes,
using the pinned SDK's little-endian layout. The compiler checks template
bounds; the runtime checks widths, bounds and narrowing to 32 bits before a
call. The generated table has 20 symbol slots and 15 operations for this
workload. Runtime parameter storage is bounded to 512 bytes. Templates for
FIFO, context sharing, memory and VASpace come from the recorded input buffers;
control parameter bytes come from the first applicable recorded control.
The schedule template is the actual three-byte SDK structure, not a guessed
word-sized buffer.

The trace compiler emits `l1-plan.h`; the kernel interpreter runs this table
through the unchanged direct RM bridges. The JSON is trusted model-image
build input, never supplied by a network client. The kernel does not need a
JSON parser, filesystem, ioctl frontend or CUDA library. The existing SM120
launch backend relocates QMD/code/constants/queues using the table's outputs;
architecture-specific QMD fields remain tied to the declared GPU/driver ABI.

## Explicit adaptations

CUDA's external/UVM VASpace flags are cleared so RM owns GPU page tables.
The kernel virtual-allocation adapter uses class `0x70`. USERMODE is NVIDIA's
hardware doorbell class; its name does not imply a Linux userspace mapping.
The model's weight/state sizes reuse the recorded VRAM allocation schema.
Driver-owned CPU pointers, handles and work tokens are bound afresh.

## Build and inspect

```sh
python3 serve/gpu-l1/image.py extract RAW/events.bin \
  /workspaces/build/gpu-serve/l1/persistent.cubin serve/gpu-l1/workload-image.json
python3 serve/gpu-l1/trace.py extract serve/gpu-l1/workload-image.json \
  serve/gpu-l1/resource-trace.json
python3 serve/gpu-l1/trace.py header serve/gpu-l1/resource-trace.json \
  serve/gpu-l1/workload-image.json OUT/init/modelos_l1/l1-plan.h
L1_QWEN=1 serve/gpu-l1/build-modelos.sh
```

Each guest must run under `flock /workspaces/gpu.lock`. Console records
`L1_TRACE_OP` with actual outputs/status and `L1_TRACE_PASS` with format,
operation count and placement inputs. The runner records the resource-trace
and image hashes alongside the complete QEMU command. Token equality is
independently checked by `analyze-qwen.py`; replay completion alone is not
inference acceptance.

The `state_bytes` input controls the private decode-state pool. The recorded
VRAM allocation schema is unchanged; its size expression references this
symbol. The native backend selects 64 MiB per stream (`l1_streams=1..4`).
Each QMD CTA receives a 256-byte command slot and each request owns a distinct
64-MiB state arena. Queue words 8/9 carry request ID/echo, 10/11 select arena
and capacity, and words 12..15 record GPU globaltimer start/end. A single
QMD grid contains all persistent CTAs; it is not a sequence of per-token
kernel launches. `L1_STREAMS=4` selects the concurrent acceptance run.
