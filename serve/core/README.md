# Model object core

The single ModelOS owner runs this allocation-free Rust core in ring 0.
`./modelos build` builds its canonical freestanding binding; the same image
boots with a GPU or with the CPU suite's explicitly recorded fixture.
`./modelos test unit` runs the existing core and hardware-memory contracts.

- `src/objects.rs`: Image/Instance/Request identity, admission, budget, batch
  policy, cancellation, acknowledgement and uncertain-work quarantine.
- `src/step.rs`: the owner builds a graph each round from the current batch,
  routing and placement. Ops use post/poll and retain their object leases.
- `src/memory.rs`: one object table and range allocator for RAM, VRAM and disk
  locations, object-sized allocation/free and fenced moves. Image placement
  is an initial condition, not an immutable runtime layout.
- `src/worker.rs`, `src/disk.rs`: worker Ops and polled storage contracts.
- `kernel.rs`, `http-owner.c`, `engine.c`: the owner binding, text HTTP/SSE and
  single GPU-or-absent-device ABI. GPU Ops do not block the owner loop.
- `serve/gpu-l1/generic/gpu-step.rs`: captured GPU work through the same Step
  interface. `serve/platform/objects.h` binds runtime GPU memory to the same
  object table, without a second allocator.

Linux tasks, threaded transport, Linux TCP and RM are superseded paths, not
alternative runtime bindings. The CPU suite fixture checks prompt/output IDs
and text; it does not perform LLM arithmetic. The first unified GPU image has
complete exact-token/text gates at 128/128 B1 and B64, 64/1 and 512/1. The
combined B24/B48 and chunk/prefix asset is still being qualified. A single
immutable prefix has ownership machinery; a production radix cache does not.

M5 will bring Strata CPU experts, moves, offload and multi-model activation
through this owner and object API. Existing component math/parity checks do
not establish full-model Step-engine serving. Training Jobs, reusable device
reset recovery and adversarial isolation remain unimplemented. Historical
AlpinDale/threaded/standalone-image instructions are retained only as
[archived evidence](../../experiments/pre-one-system/docs/core-README.md).
See [architecture](../../docs/architecture.md), [status](../../docs/STATUS.md)
and the [merge report](../../docs/proposals/one-system-merge.md).
