# Native entry and input resources

`Resources::new` consumes Code's original drained channel and genuine Uploaded
capability. `poll` uses the same Space/MMU, CE/GpuDevice and whole Step to
initialize shader-local and private KV backing. It retains original validated
Entry templates and every Mapping in disjoint charged storage. Callable modules
remain retained by Uploaded without another metadata table.
Partial or unknown resources remain owned on failure; no Drop frees or resets.

The native causal input port admits family 0. Its Image supplies dimensions,
row/batch/context limits and KV geometry. No Request is reserved at activation.
Only after the complete initialization fence may model Request owners borrow
the pool and Memory. Native Inputs receives its charged arena; Flash receives
the same pool with no separate input arena. NativeInputs and coherent Readback
(-1 initially) pass to the Binding factory.
Metadata sizing and serialization share one ABI layout implementation. The room
query and allocation use one packed metadata layout with the actual channel
depth and KV tail references. Construction carries those exact offsets and copy
capacity into preparation instead of computing them again. DMA command sizing
uses the shared `dma::batch_words` rule. Resource geometry comes directly from
`kv_layout.state`; `kv_bytes` retains the actual aligned backing size. Initial
zeroing uses the shared `zero_copies` recipe: seed from the zero source, then
extend each range from its initialized prefix within the original copy capacity.
It posts the emitted CopyOperands through the existing Move/Mover
using Resources' original command backing, then seals the same activation Step. All six RAM backings allocate directly
from the same Requirements that admission consumed. Shader-local extents and
device metadata also consume those retained allocation asks directly.
Cold RAM arenas reuse activation's large-page rounding; retained wake reserves
KV and local storage before allocating its remaining device metadata span.
Typed CPU aliases use the packed layout's offsets, element counts and alignment.
Empty regions keep their existing empty slice representation.
Cold activation maps ordinary resources and their split local/KV extents in one
Map batch through the existing shared MMU fence protocol. Declared KV tails keep their own head
mappings; no initialization COPY starts before both mappings complete.
Cold initialization and retained restore share one completed-Step handoff and
model-view attachment. Preparation aliases and mappings come directly from
their original PrepareBackings owner after its fences. Relocation capacity stays
uninitialized until recording writes its used prefix; it needs no activation
initialization state. Device descriptors and initialization Steps keep their
existing initialization and fences.
The initialization Step fences before the model views become available.
KV access observation walks the retained range's mappings, including heads and
replayed demand extents, rather than the original allocation slots alone.
The Instance retains an ABI Block/target table for those independent tail
Objects, charged sizes and heat. Resources stages this table and the VRAM room
after mandatory backing; the existing loaded placement hook writes its targets
between Steps. The default object ranks heat and places evictions before
promotions. Attached policies replace that rule. The owner refreshes and reads
the table after drainage before each Move. Pool heads, recurrent prefix and
Request pins stay retained. A selected
tail block is copied and remapped at its existing VA by the activation owner's
COPY pool before its new Object placement is published.
Resources calculates that geometry once, after selecting the retained KV's
backing tier. The owner consumes C7's `resource_plan` conclusion over those
asks before consuming the reservation. ObjectMemory owns the charged bytes;
Instance RAM shares and the registry VRAM share drive the existing room policy.
A wait keeps the reservation and records those exact ordered asks;
an admitted construction uses the same Requirements and metadata offsets.
First admission and suspended retry share this physical fit and peer-reclaim
query; one pass through RAM, VRAM and Disk returns the first tier that needs
room, sharing the Object record count across the tiers. `ResourcePlan` directly
carries Ready, room or retain.
Eager preparation uses the largest constant bank retained by the module layout.

ExpertRequirements owns the pool geometry selected from the Instance's RAM room
alongside mandatory resource asks. Resources allocates its declared chunks and
tables, then transfers those original pins with the weight reader to C6.
Retained pools name their existing Objects on attach or wake. Optional growth
uses this same resource owner at a Step boundary; shrink retires mappings before
returning detached chunks. Prompt retirement performs no pool allocation.

Two disjoint 4 GiB VA leases supply driver windows, not physical mappings.
NativeContext v2 carries no windows; the original first model Program binds
these and the initialized local pool through initialize_context. Context
setup, round storage, final Binding and model arithmetic still follow.

Use canonical kernel-feature checks and the original registry/metadata/Step
CPU tests. The single-request consumer checks prefill, canonical Commit and
decode within the charged arena. Simulated MMU/DMA never qualifies hardware;
the changed-source GPU guest must confirm the actual initialization Step.

For an ordinary native idle park, Resources now saves shader-local, KV and
native-device metadata bytes to an Image-owned RAM Object with the original
CE/Step. Only its actual completion permits releasing those VRAM allocations.
Original templates/registry, windows and coherent host arenas remain charged;
old model/broker/tensor views end before retirement. Wake maps fresh VRAM and
copies the retained bytes back, then attaches fresh Model views after that
actual restore Step. It neither rebuilds entries nor zero-initializes the pool.
The logical broker starts empty because park permits no live Requests; prefix
Snapshots retain their own Versions independently. Capacity growth keeps the
original reserved-new-state path.

The RAM state Object and its mapping stay owned by the same Resources across
repeated parks/wakes (also while Ready), and are overwritten only after the
next idle detach. They are additional real RAM cost, reported by
retained_state_ram_bytes; not a second tier/cache/runtime. Unload and actual
pressure eviction retire Resources and this RAM before Code/Body. Save/restore
state_copy records require actual Step completion; their wall includes owner
polling/backpressure, not only device time. Host fixtures emulate copies/fences;
physical wake still needs its own served output and stage receipt.

Resources writes retained local/KV/metadata `CopyOperands` directly into its
charged storage: one listed Move and one Step node per save or restore, with
the shared 1 GiB COPY limit and exact span offsets. Disjoint spans use the
existing pipelined CE batch with one final SYS release, in both directions.
The Move retains the VRAM/RAM direction for PCIe byte and time accounting. Prefix Store writes its
schema Regions directly into its charged snapshot frame.
Both use Move/Mover and the same CAB5 encoder; retained RAM, map retirement
and exact Step publication remain with their existing owners.

Preparation Mapping records occupy the same fixed metadata allocation array as
the other Resources records. Moving Resources into Retained keeps those records
at their charged addresses; retirement drains preparation before freeing the
metadata. The fixed VRAM floor counts its preparation records once alongside
code, tensors and shader-local memory. Qwen and Flash share the slot geometry
declaration in `models::activation::preparation`; Flash declares its existing
two-slot template arena through that same layout.

C7 retains each prepared shape's immutable CPU command source. The initial
charged arena supplies its first ranges; further shapes allocate exact RAM
regions in the same C7 RAM owner as the initial backing. These Program Objects
join the Instance's execution RAM floor; an optional cache's surplus share does
not gate a new execution shape. The physical allocator still supplies or refuses
the backing. Only the selected
source is copied into the fixed binding slot. Existing sources survive capacity
refusals. C7 owns the Image-local shape index as well as the immutable bytes; its keys
carry only command shape and dimensions. Its ordered map compares the complete
TemplateKey; vendor Program IDs follow insertion order and stay fixed as it grows.
Park/wake reissues the binding slots
and keeps those sources and their allocator position for dense, hybrid and
Flash Images. Binding relocates slot descriptors, signals, timing, context roots,
worker flags, COPY operands and declared row/state arguments; fixed operands
remain with their retained Mapping owners. Final C7 retirement drops the index
before releasing initial or additional RAM.
