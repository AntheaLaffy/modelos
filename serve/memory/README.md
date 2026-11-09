# Object groups and placement

`placement.h` defines Image geometry, source extents, device tier measurements,
Instance residency, and the four Select variants. The owner supplies storage;
there is no model count, member count, allocation or policy on the Select path.
The table contains both CPU addresses and GPU-visible operands. Its optional
`table_va` describes a mapping owned by the caller, not an implicit mapping.

The routed-data adapter binds layer/member geometry from its Image and exports
GPU slots from this table. The native provider binds its owned Tensor and KV
backings and resolves their device addresses through the same Select API.
The retained `strata-tier` functions are the format/RAM-reader adapter for the
production CPU dispatcher; its residency storage is the shared table.

`move.h` gives an owner one transaction over any number of members, including
members of different groups. ObjectMemory reserves the physical destinations.
`begin` retains the old locations and excludes new readers. The device owner
posts copies and continues independent work. Only after both data and mapping
fences does `finish` publish the complete set and advance its epochs. A fenced
failure keeps the old locations. An uncertain failure keeps the transaction
active and retains both backings. Reader leases exclude relocation until the
last dependent CPU/GPU reader fences.

Expert swaps use one transaction for promotion and demotion. Native Tensor/KV
relocation uses the same transaction around its existing copy and MMU Ops.
Expert exchange downloads the victim then uploads the new member in one
ordered CE pushbuffer with a single final SYS release. Its CPU commit and
both publications follow that fence. Native Tensor/KV mapping relocation still
submits objects separately; copy/compute overlap and larger multi-member
batches remain to be integrated.

`policy.h` defines owner-side `fill`, `observe`, `plan`, `route`, and `batch`
hooks. Policies borrow counters between Steps and never run inside Select.
Recency replacement has moved from the routed model into `policy.c`. Its
compatibility rows come from group geometry, and its copy budget counts both
sides of a replacement. The other hooks describe the interface; profile fill,
decayed-frequency observation, prefetch, measured-cost routing and request
batching have not yet moved into implementations here.

Remaining integration includes Image serialization of group extents, a mapped
full residency table for device programs, larger batched copy backends, boot-measured
tier costs, changing policy at a drain, and Select trace/replay. The current
providers continue using ObjectMemory's actual physical admission. No guessed
bandwidth or latency is used to make a routing decision.

Host tests exercise the actual C mechanism with two independent group shapes,
all four Select variants, leases, cross-group publication, fenced failure,
duplicate-member rollback, row-compatible planning and a real copy budget.
These tests do not qualify device arithmetic or a performance improvement.
