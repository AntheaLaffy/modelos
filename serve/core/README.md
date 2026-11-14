# Model object core

The single ModelOS owner runs this allocation-free Rust core in ring 0.
`./modelos build` builds its canonical freestanding binding; the same image
boots with a GPU or with the CPU suite's explicitly recorded fixture.
`./modelos test unit` runs the existing core and hardware-memory contracts.

- `src/objects.rs`: Image/Instance/Request identity, admission, budget, batch
  policy, cancellation, acknowledgement and uncertain-work quarantine.
- `../../os/engine/mod.rs`: the owner builds a graph each round from the current batch,
  routing and placement. Ops use post/poll and retain their object leases.
- `os/mem/mod.rs`: one object table and range allocator for RAM, VRAM and disk
  locations, object-sized allocation/free and fenced moves. Image placement
  is an initial condition, not an immutable runtime layout.
- `../../os/image/mod.rs`, `../../os/image/layout.rs`: checked, borrowed model-disk directories,
  bounded activation reads and private storage derived from admitted geometry.
  Flash identity is admitted from its initialization footer and checked
  against actual Program context and embedding Tensor capacities.
  `../../os/image/activation.rs` sequences the borrowed directory, Program loading,
  Tensor initialization, provider binding and state fence. Failed activation
  retains both model and Image owners; park/wake uses the same sequence.
  `../../os/image/tensors.rs` validates initialized extents and aliases;
  `../../os/image/loader.rs` owns disk/source borrows, charged metadata, Tensor fences
  and retirement through the existing Linux/provider ABI.
  Failure never publishes an incomplete descriptor or replaces its source.
- `../../os/engine/mod.rs`, `../../os/dev/disk/mod.rs`: worker Ops and polled storage contracts.
- `kernel.rs`, `http-owner.c`, `engine.c`: the owner binding, text HTTP/SSE and
  single GPU-or-absent-device ABI. GPU Ops do not block the owner loop.
- `serve/gpu-l1/generic/gpu-step.rs`: captured GPU work through the same Step
  interface. `os/platform/objects.h` binds runtime GPU memory to the same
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
AlpinDale/threaded/standalone-image instructions were retained under
`experiments/pre-one-system`, which has since been deleted; their results keep
their original boundaries under `results/`.
See [architecture](../../docs/architecture.md), [status](../../docs/STATUS.md)
and the [merge report](../../docs/proposals/one-system-merge.md).


A Step may borrow its batch as before, or use `Step<N, B>::new_owned` to copy
Work descriptors into B caller-selected slots inside the task. The latter
needs no heap and no reference into its own storage, so the owner can move the
task while keeping that round's metadata independent of admission buffers.
Referenced model objects still require their original leases and fences.
The production GPU adapter uses its existing request-slot capacity for B;
each Instance retains its own task batch through completion or quarantine.
The C engine still copies descriptors at post, and its default service remains
one model. This storage change alone does not qualify multiple model Images.


Prefix restoration has an explicit asynchronous Engine contract. A Restoring
Request remains live but cannot enter a compute Step. Only a terminal receipt
for all data/mapping fences publishes consumed position and hit/source counters;
cancellation retains backing until a terminal poll and transport acknowledgement.
The common transition also handles the existing synchronous native snapshot.
See [provider restoration](../../docs/proposals/provider-prefix-restore.md).
The adjacent prefix_restore_tests.rs checks this lifetime with a delayed
provider; it does not establish a Flash cache hit or physical tier transfer.

Prefix keys belong to the provider's charged storage, rather than inline Core
Request arrays. Core passes sharing scope at fenced publication and consumes
the provider's restored-position receipt; a miss has no legacy restore fallback.
Lookup invalidation reaches that same owner without freeing old readers.
The Native adapter keeps one immutable physical block cache and uses Memory's
exact-token index over a copied key in its existing cache metadata Object.
Its key and slot metadata are both charged. Core has no fixed1024-token key
limit; its long-prefix check covers131K keys and a differing final key token.
This interface does not yet establish Flash nonzero snapshots or tiered reuse.

Prefix publication uses the same asynchronous lifetime as restoration. The
provider returns Published, Skipped or Pending with an exact nonzero ticket.
Core retains the producing Flight, all batch buffers and Request reservations
through its terminal snapshot data/mapping receipt. It polls compute only
through the compute fence, then polls publication; no next Step or transport
output can reuse the bank meanwhile. Cancellation drains the accepted save.
An uncertain copy or changed ticket quarantines the retained batch.
The native adapter maps its existing synchronous publication into this same
contract. Adjacent prefix_publish_tests.rs checks delayed copies, cancellation,
batch progress and failure retention; this alone is no Flash cache-hit receipt.
