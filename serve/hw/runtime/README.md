# Owner-managed GPU memory

This no_std crate shares ObjectMemory from serve/core/src/memory.rs. Add only
VRAM ranges reserved for this owner after subtracting firmware,channels and
captured objects. The owner chooses object sizes,placement and virtual ranges
at run time. The allocator has no process/page-fault interface.

PageTables inherits a root and a user VA envelope from bring-up. It allocates
missing directory nodes as pinned driver-private Program objects and writes
VER3 PITCH PTEs. Whole objects aligned to2MiB use PDE0 large PTEs;
other objects use4KiB leaves. A retired small-leaf directory stays owned and
is reused at4KiB. Existing occupied large/sparse mappings are rejected; the
writer never silently splits or replaces captured mappings or guesses free VRAM.
Relocations preserve the admitted granule, including destination alignment and
temporary aliases. The native owner aligns/pads large objects and reports the
fenced weight mapping's actual granule; the GPU gate checks its stable VA and
owned byte count through both relocation directions. The new host metadata
case maps/moves a12GiB Expert bank with64 directory slots and checks raw VER3
entries plus busy/stale/alias fences. This is simulated copy evidence; live
large-mapping numerical qualification requires its own queued GPU result.

Fence all device/worker Ops using the range before constructing Quiescent.
map returns PendingMap;only its completed MMU fence yields a usable Mapping.
The object stays pinned while mapped. unmap returns PendingUnmap;only its
completed fence releases that pin. Core may then move or free the object.
Drop does not release uncertain allocations. Partial writes poison the table
and retain object/table storage until device-reset recovery. Driver-private
tables are retained for the running instance rather than recycled unsafely.

The kernel feature binds to m3/runtime.h. Calls are serialized by one owner;
there is no RM,thread creation,sleep or allocator in that C API. Its present
SYS window is the bring-up carve-out;M4 host-memory integration must register
its own owned physical ranges before using other RAM. GSP's raw message path
is in the same header:the caller handles every reply and unsolicited event.

CPU validation uses cargo test with an external target directory. The kernel
fixture links the same crate into the no-RM image. After the cubin's release
fence it borrows unused owned VRAM,maps a KV object,unmaps it,maps an expert at
the same VA with different backing,and checks real GPU page tables and range
reuse. These object/PTE checks passed on hardware. A further fixture relaunches
the unchanged checked cubin from a Program object behind the new VA;that
execution check passed:32/32 outputs matched and release1 completed at fresh
VA0x4000000. Production Qwen now serves without RM,including its B1/B64
guest text HTTP gates. This fixture does not qualify live Qwen KV/expert
relocation:that historical fixture covers new/rebound4KiB PITCH mappings.
The new2MiB path needs its own numerical gate. Other large/sparse formats
remain unsupported.

The unified role image exposes the single-owner C binding in
`serve/platform/objects.h`, implemented by `kernel/role/gpu.rs`. It uses the
same `ObjectMemory` as RAM objects and CPU moves, retains mapping leases across
MMU post/poll, rejects stale tickets, and retains state after incomplete or
failed fences. `m3_gpu_root` supplies the live bring-up root; the caller must
supply an Image-reserved virtual interval and register only a producer-owned
physical VRAM arena. No free pool is inferred from the BAR or from gaps in
captured model mappings. These exported calls are compiled into the role image;
this does not extend the standalone cubin qualification to live Qwen KV moves.
The production input manifest now pins a paired producer declaration of a
64-MiB physical VRAM allocation and a disjoint 64-MiB VA reservation below
1 TiB. The typed plan activates this owner after bring-up. Native checks use
that table and MMU fences, with coherent RAM objects for inputs and releases.
This integration is awaiting its GPU execution gate; the producer's two
matching ownership records alone do not qualify execution or live Qwen moves.

Contiguous leaf updates use bounded range transfers through one PRAMIN window
selection per 64-KiB segment, restoring the prior selector before returning.
Each 2-MiB leaf needs one directory walk per pass; zeroing a fresh table is one
4-KiB transfer. Metadata preflight and rollback still precede publication;
posted writes are flushed before MMU invalidation. This reduces transaction
count without changing the supported 4-KiB PTE format or activating production
placement without the reserved-pool manifest described above.

CPU/GPU shared RAM uses SYS_COH with VER3 PCF1, regular read/write atomic
uncached GPU access. SYS_COH with cached PCF0 alone is insufficient when a CPU
rewrites backing previously cached by the GPU. VRAM objects keep cached PCF0.
The exact two-kernel reuse gate checks this publication boundary; a completed
MMU invalidate and work release do not by themselves invalidate old data lines.

The canonical source-native model now uses the paired producer's explicit4GiB
VRAM pool and32GiB VA reservation (the64MiB component input above is historical).
Stable-VA relocation exchanges the unique Mapping lease for a pending Move.
An additional work lease or alias rejects admission. A temporary alias maps
only the reserved destination backing; its MMU completion precedes the CAB5
copy. The real copy semaphore precedes stable-VA replacement and alias removal.
Only the replacement MMU completion commits placement/version and frees the old
backing. Partial publication retains both allocations until reset recovery.
CopyComplete consumes its relocation; it cannot be reused after cancellation.

The kernel C ABI returns a fresh ticket for every relocation. The native owner
retains the accepted Step while polling alias, data and replacement fences,
then posts the same source forward at the unchanged VA. The initial policy
uses VRAM for at least8 requests or512 prefill rows and shared RAM otherwise;
it moves the KV and weight objects separately through a reserved2GiB alias.
This policy is functional scaffolding, not tuned performance. Each move checks
8192 boundary bytes through independent before/after DMA samples and4096 guard
bytes; it does not compare the whole object on the CPU. Full workload ID/text
and both objects' residency directions are separate GPU acceptance requirements.
Host allocator/PTE/C-ABI tests and the actual C owner with explicit simulated
completions pass, including stale tickets, backpressure, cancellation, corrupted
copy samples and version/identity retention. Real serving relocation is qualified at `d090822c`:14 moves covering both
objects/directions,16644 retained plus243 uncaptured exact IDs/final texts,
and the default image gate pass through the shared GPU suite. The diagnostic
pair shows substantial regressions under this initial policy; see
`../../../docs/conformance.md`. Full offload and many-model M5 remain unqualified;
no baseline setup changes.

Admission reserves the exact prompt plus output budget in the shared KV slot
ledger before a Request becomes runnable. Its release returns those credits.
An atomic HTTP batch whose demand exceeds the entire ledger is rejected with
413; demand that fits the pool but conflicts with live Requests is retryable.
This avoids accepting a batch that later runs out of KV during a native Step.
The source-forward ABI is unchanged; the owner C adapter adds budget-aware
reservation and atomic preflight alongside the legacy reservation entry point.
