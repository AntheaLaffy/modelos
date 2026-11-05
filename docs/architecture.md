# Implemented architecture

Source scope and bounded evidence are in [STATUS](STATUS.md). The
[design](design.md) also contains contracts that do not yet exist.

```mermaid
flowchart TD
  S[Original SGLang worker on Linux / CUDA] --> C[modelos image build: capture and compile]
  C --> I[Local Image: memory, programs, bindings, kernel]
  I --> R[Fixed-VA restore through retained RM]
  H[HTTP/SSE text client] --> G[Default external Python text gateway]
  H --> T[Optional ring-0 CPU text component]
  G --> N[Kernel TCP transport]
  T --> N
  N --> O[Rust Instance and Request owner]
  O --> E[Captured prefill/decode Engine]
  E --> R
  R --> P[RTX 5090 production kernels]
```

`serve/kernels/modelos` invokes `production/stock-guest.py` and the generic
compiler/builder. The original worker supplies output oracles. The image
compiler and `image-restore.h` retain allocation/command/dependency observations
and restore captured addresses. This is hardware/driver/profile-specific replay,
not a general CUDA ABI or compiler of arbitrary GPU programs.

`serve/core/src/objects.rs` is allocation-free Rust shared with Linux controls.
An Image has identity and declared bounds; an Instance exclusively owns an
Engine. Request slot/generation handles are session-checked. Admission reserves
capacity, scheduling selects prefill/decode, and output acknowledgement/cancel
control reclamation. Uncertain Engine failure quarantines reservations.
Engine calls finish synchronously: there is no general asynchronous Task/epoch
graph, training Job object or optimizer execution.

`serve/core/kernel.rs` and `transport.c` bind policy to built-in kernel
threads/TCP. `serve/gpu-l1/generic/engine.h` binds production programs and stable
KV slots. It selects captured buckets, not arbitrary prefill chunks; its prefix
operation returns unsupported. Other core bindings have bounded prefix
experiments, which are not a full production radix cache.

The default `production/gateway.py` is outside the guest. Optional `serve/cpu-text`
reuses the Hugging Face tokenizer/stream decoder through Wasm/WABT AOT and puts
HTTP/SSE in the kernel. It forwards over loopback to the same binary service.
CPU parity is recorded; complete GPU-backed qualification is pending. Neither
path is a production authenticated public API.

Linux/driver changes live in pinned public forks. Kernel tasks, allocation,
page tables, IRQs, timers, TCP/virtio and substantial NVIDIA RM remain. User
execution and libcuda are absent from the serving node; ordinary Linux/CUDA
remain essential to capture. Firmware and closed kernels are local build assets.

The Strata adapters in `serve/core/strata-*` bind real CPU experts, GPU segments
and read-only virtio-blk n-gram reads, with experts resident in RAM/VRAM. Bounded
requests run, but production batching/MTP/prefill/worker parity is incomplete.
`serve/multi` holds residency/activation tools. Neither completes v2 evaluation.

Historical DPS, L2 and kexec are in [experiments](../experiments/README.md).
Same-engine Linux controls and production baselines are needed to attribute
gains; removing user processes alone establishes no performance advantage.
