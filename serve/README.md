# serve

The image's code: what runs on the owner and the CPU Ops, the build that
places it in a boot image, and the clients that drive a booted image.

Nothing here is a Linux service. The image has no tasks, no tick, no sockets
of its own; the owner polls, and `os/platform/net` carries HTTP over a polled NIC.
The runtime is Rust wherever the object and channel code can be, with C left at
the Linux early-boot interface and for vendor ABI headers.

## Build and drive

- `build.py` — builds the one image. It bakes the offload programs, the model
  descriptions and the CPU text component into `image.c`, links the role
  runtime, and writes the disk Image. One image at a time; see `AGENTS.md`.
- `prepare_model.py` — turns a checkpoint into the objects the image reads.
- `client.py` — talks to a booted image over HTTP.

## The pieces

| Directory | What it owns |
|---|---|
| `core/` | The owner: allocation-free Rust request/Step state machine, the Flash engine, storage. |
| `offload/` | The Step engine: expert placement, checkpoints, prefill programs, the Flash HTTP control map. |
| `memory/` | Object groups, placement tiers and the policy hooks (`route`, `batch`). |
| `gpu-native/` | Native channels, doors, CE copies and the Rust GPU FFI. |
| `hw/` | Device mechanisms: the driver calls the image makes, and the rings it posts. |
| `platform/` | The one role platform: entry, faults, time, pauses, the object ABI C sees. |
| `image/` | The image description a build produces, and its inputs. |
| `boot/` | Firmware disk boot. |
| `net/` | Polled Request streams and HTTP/SSE over smoltcp. |
| `cpu-text/` | The CPU text component (tokenizer) as a wasm2c object. |
| `cache/` | Prefix checkpoints. |
| `kernels/`, `gpu-l1/`, `gpu-l2/`, `megakernel/`, `gpu/` | GPU program qualification, generated inputs and diagnostics. |
| `gpu-kexec/` | The retired kexec path, kept with its own notes. |
| `eval/`, `perf/` | Evaluation framework and the stock-Linux baseline workers. |
| `replay/` | Step replay on a null GPU: a recorded run, a cost table. |
| `training/` | LoRA training. |

## Reading order

`platform/` then `core/` then `offload/` is the order the owner takes on a
request: it enters a role, takes a Request, splits it into Steps, and places
experts for each Step. `memory/` is what the placement decisions read and
write; `hw/` and `gpu-native/` are what actually moves the bytes.