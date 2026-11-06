# Implemented architecture

The [Target OS](design.md#target-os-quotes-96-to-99-2026-11-05) governs the
system; [STATUS](STATUS.md) distinguishes implemented interfaces from measured
behavior. There is one ModelOS build and image. CPU-only testing boots the same
image without GPU passthrough and selects a checked fixture engine.

```mermaid
flowchart TD
  C[Linux / CUDA capture and independent oracle] --> I[Image: programs, weights, tokenizer, initial placement]
  I --> D[Polled virtio-blk disk reader]
  D --> B[ModelOS direct boot: E820, ACPI, direct map, role cores]
  B --> R[RM-free bring-up replay]
  H[Text HTTP / SSE over TCP] --> N[Polled virtio NIC and smoltcp]
  N --> O[Single owner: HTTP, tokenizer, admission, Step planning]
  O --> S[Ops: post and poll]
  S --> G[Captured production GPU programs]
  S --> W[CPU workers with FPU enabled once]
  S --> M[Model-object moves and placement]
  M --> A[Shared ObjectMemory: RAM and VRAM ranges]
  A --> P[Owner-callable GPU PTE writer and MMU fences]
  R --> G
```

`./modelos build` invokes `serve/build.py`. Linux source must match
`serve/sources.env`; the success manifest identifies the kernel and disk. The
canonical CPU adapter is `serve/platform/restore.c`; generated headers contain
captured data, not copied service implementations. Opaque GPU programs and
licensed firmware/cuBLAS assets remain local. Capture still requires ordinary
Linux/CUDA and a hardware-specific producer; this is not an arbitrary CUDA ABI.

ModelOS enters directly from firmware/bootloader using the retained Linux-source
boot header and decompressor. Its entry discovers E820 RAM and ACPI cores, constructs one direct map,
starts application processors in mailbox loops, then calls the owner. It does
not enter `rest_init` or create Linux tasks. Each core enables its FPU once;
there is no task switch or per-Op FPU ownership handoff. Device cache attributes
use 2 MiB mappings where MMIO and framebuffer share a larger aperture. Worker
wakeups use a mailbox/IPI. Idle waits use HLT and a wake interrupt; TCP deadlines
use a one-shot deadline, not a periodic Linux tick. Exceptions/NMI print and
halt. This is a trusted single-owner system, not process isolation.

`serve/core/http-owner.c` owns TCP/HTTP parsing, tokenizer/decoder work, Request
admission and output. It polls `smoltcp`, builds the next batch from current
Requests, posts the GPU Op, and polls completion while servicing the network.
It flushes NIC writes once per owner round through `mos_net_flush`. No Linux
socket, skb, softirq, workqueue, RCU thread or scheduler is on this path.

`serve/core/src/{objects,step}.rs` supplies Image/Instance/Request lifetimes,
round-built Step graphs, budget and cancellation/fence rules. A graph describes
the current round; it is not an immutable whole-model execution plan. Captured
GPU programs provide the supported shapes, while membership and chunk selection
remain owner decisions. Expert routing and full Strata offload are M5 work.

`serve/core/src/memory.rs` is the authoritative bounded model-object table and
range allocator. Entries identify tensors, KV blocks, experts, gradients and
programs with size, tier and current address. It allocates, frees and moves
objects at runtime; the Image supplies initial placement. Its allocation unit
is an object, not a host page. Generation-checked IDs and leases prevent reuse
while a device or mapping still owns the storage.

`serve/hw/runtime` writes VER3 GPU page tables using that same allocator.
`kernel/role/gpu.rs` exposes its single-owner C API in
`serve/platform/objects.h`: allocate, map/unmap, post/poll MMU completion, then
release. Hardware PTE alignment is private to the device adapter. The owner
must fence work before a mapping change and register a producer-owned VRAM pool;
unused-looking BAR space is not an allocator arena. Errors retain leases and
uncertain mappings. GSP communication remains available where hardware needs it;
firmware stays on the GPU, while NVIDIA RM is not linked into the service image.

The first combined image passes exact Qwen BF16 text/ID gates at 128/128 B1 and
B64, 64/1 and 512/1, plus the CPU fixture, roles and idle/NMI checks. Runtime
PTE/object rebinding has standalone cubin qualification; live Qwen KV/expert
relocation, the combined B24/B48 and prefix/chunk asset, and multi-model/offload
activation are not thereby qualified. See the bounded
[merge evidence](proposals/one-system-merge.md) and
[conformance report](conformance.md). These are diagnostics before M5; the new
qualified KV reuse revision (`c33f97a`) has no slower median at the four required
HTTP shapes (fifty requests each) or resume to first token (five alternating
cold starts each) than the pinned comparator. This is a measured diagnostic,
not a final scene table or a causal attribution to its dormant PTE interface.

Stock-Linux SGLang, vLLM, TensorRT-LLM and Strata harnesses remain baselines.
Historical ModelOS service variants are being removed or moved to
[experiments](../experiments/README.md); they are not alternative product builds.

The single compiled text program uses separate encoder and owner execution
storage. A CPU worker prepares token rows without allocating Request IDs;
the owner validates and adopts the complete batch after its CPU fence. Existing
stream events and request retirement can proceed during encoding. Initial
placement reserves two512-MiB linear regions and two4-MiB table regions; each
Wasm instance retains its own call-depth guard. This is one Image/Instance,
not a second service image or Linux task.
