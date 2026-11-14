# Provider-owned asynchronous prefix restore

The common Rust Request bridge is implemented in `serve/core/src/objects.rs`.
KV owns it and prefix/state storage; Image metadata belongs to the Image owner.
The existing native snapshot adapter still has its fixed key and synchronous
byte operation. Its restoration now uses the same validated receipt publication
as asynchronous providers. Replacing that remaining lookup and wiring the Flash
checkpoint provider are separate unfinished work.

## Engine contract

`Engine::start_prefix_restore(work, prompt, sharing_scope)` returns
`PrefixRestore::Miss`, `Pending(ticket)`, or `Restored(PrefixReceipt)`.
`poll_prefix_restore(ticket)` returns the same outcomes; a pending response must
echo the exact nonzero ticket. A ticket cannot own two Request destinations.
`cancel_prefix_restore(ticket)` requests retirement and does not retire storage.
An error is uncertain completion and quarantines the Request and Instance;
it never frees backing or becomes a cache miss.

Reserve already owns the prompt before start. The admission slice is borrowed
only for that call. A retained dependency key must use the provider's owned
reserve copy or independent accounted storage. The provider owns the Image
generation, immutable source manifest, destination writer lease, mappings and
all transfer tickets until terminal completion. A Miss guarantees valid
version-zero state for recomputation, including any required initialization.

A receipt contains an explicit main consumed INPUT position and its checkpoint
source tier (the common ObjectMemory Tier: VRAM, RAM or disk). Core accepts only 0 < consumed < prompt_length,
because logits and sampling state are not cached. Dependency key length is
independent: MTP draft state can include the next input token beyond main
Commit. A dependency key of length n+1 may restore consumed position n; neither
a matching key nor the latest emitted token is a consumed-position receipt.

## Request lifetime

Pending Requests enter Restoring, keep position zero and enter no compute Step.
They remain live/running work in the existing owner accounting, so idle sleep,
automatic parking and unloading cannot escape their dependencies. Unrelated
Requests can still execute. Existing owner polling visits all live Instances,
and `poll_step` polls restores even while another compute Step is outstanding.

After every required running, positional-KV, fixup and mapping fence completes,
Core publishes the consumed position, hit count, skipped tokens and source-tier
tokens together. Candidates and intermediate copied chunks increment nothing.
A terminal Miss schedules the original prompt from zero.

Cancellation retains all backing and polls until a terminal receipt. Even a
successfully completed cancelled copy publishes no hit. Only then can the normal
cancel event and separate transport acknowledgement release the reservation.
Invalid bounds, changed/duplicate tickets and unknown errors retain reservations.

## Scope and remaining integration

`os/mem/prefix/mod.rs` supplies dependency-aware exact-token metadata and
batched tier Move accounting. Flash checkpoint planning and transfer leases live
in the GPU-native/state modules. The Core bridge does not submit CE/NVMe Ops or
create another cache transport. Provider publication must still occur at actual
producing fences with source writer protection; disk writes and physical
three-tier restoration are not established by this bridge.

The adjacent `prefix_restore_tests.rs` exercises pending/miss/ready, independent
compute, immutable prompt ownership, cancellation, stale/duplicate tickets,
consumed bounds, placement/retirement exclusion and source accounting. Existing
native prefix and owner tests remain in the same focused `objects::` suite.
A real Flash provider, model-reference agreement, larger-context execution and
hardware mechanism probes remain required.


The receipt, statistics and physical-tier types are owned by `os/mem`, with
the prefix protocol exported by `os/mem/prefix/mod.rs`. Core reexports these
same types. The restored source counters retain their explicit VRAM/RAM/disk
display order independently of the physical numeric IDs. Disk classification
alone does not prove a physical NVMe or peer-to-peer transfer.
