# Versioned state

`Version`, `initialize` and `commit_batch` are the canonical
state publication interface. `KvReservation::restore_after_fence` publishes a copied Version.
Initialization directly publishes the fenced empty state;
Commit publishes the owner's approved successful append without rechecking position or Step outcome.
`Commit(n_keep)` tracks consumed input history,
never generated output. The owner validates device-returned counts and tokens
at readback; Commit directly publishes its constructed records.
`Region` and `SchemaWorkspace` describe model-declared extents without interpreting
them. The model owns schema decoding; the prefix Store writes COPY operands from those Regions and
the prefix snapshot retains the declared frame and its exact Object pin.

`kv::KvPool` owns one ObjectMemory KV allocation. Its private Request spans
reuse AddressReservations and retain the original extent pins. Dense radix entries
and Request readers share these range leases through `KvPrefix`; each writer
keeps its private append suffix. Slot projection binary-searches the ordered
prefix endpoints and uses the private span for the append suffix.
Source release and radix eviction cannot recycle
slots held by another Request. The pool reclaims drained leases on its next
reserve, release or retirement. Slot
projection and drained release consume that constructed ownership without a
second fallible adapter. `KvReservation::begin_write`
records one append Step without publishing Version. Explicit unsafe fenced
commit/abort calls publish or drain that same writer and preserve ownership
on refusal. Mutable GDN state still uses the snapshot path and its actual copy fences.

Owners construct KV views with `MappedRange::over` from their retained Mappings
in extent order.
`MappedRange::sub` and `head` project constructed ranges directly, locating
boundary extents by virtual address without walking prefixes or summing coverage.
Command views use `sub` to select their first Mapping and relative offset.

Inputs admits and releases directly through that same pool and ObjectMemory
table. Qwen initializes each fresh logical Version at reserve, after the owner
has fenced physical pool initialization. Flash retains the same reservation in
its Request, projects a context-sized span into the native bank ABI, and initializes
its Version after the first reset/compute Step fences. Both use the reservation's
writer, canonical Commit item and fenced restore; the pool keeps the existing
whole backing pinned. Granule-rounded spans and holes start at granule multiples,
including non-power-of-two context sizes.
Model adapters use the same whole-batch Commit port; no
architecture-specific state publisher lives in Memory. Native stores these pins in its charged Inputs arena and publishes its original
canonical batch only after the matching Step drains.

Callers supply charged metadata and actual producing/reader/MMU/visibility
fences. Memory has no device polling loop. CPU `kv_reservations` and scoped
`memory::state` tests compile the sole OS crate under mtp-build/cargo; their
emulated fences do not qualify physical KV or native serving integration.

`kv::KvBacking` reserves original ObjectMemory bytes before growth drains the
old pool. It has no logical users or initialization grant. `KvPool::from_backing`
consumes that exact Object without allocating again; failed handoff or retirement
returns the same owner. NoSpace changes neither the old pool nor other Objects.
The Image's normal MMU/zero-copy Steps still precede a usable reservation source.

The frame layout computes operand and command storage directly from the
model's declared capacities, including RESTORE mirrors.
Prefix Store writes live-state/payload `CopyOperands` directly into its charged
frame in schema order, splitting at 1 GiB and including declared RESTORE mirrors.
The GPU encoder attaches the owner's release word and value when encoding CAB5
packets. Memory adds no post/poll loop or separate state publisher.

Image Resources owns its retained RAM and MMU lifecycle. Its local/KV/metadata
ranges become `CopyOperands` in its existing charged buffer. Its original
2 MiB chunks and serial CAB5 batch remain unchanged;
prefix copies keep the original 1 GiB bound. Both post operand lists through
Move/Mover on their original channels and retain the Step's actual SYS fence.
CPU tests use real ObjectMemory/PageTables mapping pins with emulated MMU and
completion events; they do not establish physical GPU park/wake correctness.

`KvLayout` keeps an Image's fixed state prefix and envelope K/V addresses.
Startup heads include that prefix and any shared boundary pages. Interior
first-touch extents align to their size; the existing bitmap and Object record
capacity determine their granule. `no-demand-paging` retains eager backing and
owner-driven growth for the paired mechanism scene. All placements, replay,
zeroing, snapshot transfers and park/wake use their existing owners.
