# Owner

The `Engine` implementation a registered Instance drives: one serialized port
per Instance over the runtime registry, with no second owner loop.
Image bounds and the catalogue key stay on the Instance. Prefix binding uses
that key and the original Instance Object; Gpu keeps no identity copy. The
Image handoff invalidates prefixes when installing a fresh Image; waking the
same retained Image preserves them. Catalogue publication and control clients
share the same Source record without unpacking its fields.

## What it is

`mod.rs` implements `engine::objects::Engine` for the model's `Gpu` Step
engine, so the registry stores one kind of port and `owner_loop::pass_once`
drives it like any other. A Submission is the owner's own work: the owner
submits its native Step and polls it, rather than the port spinning here.

`run_batch` accepts asynchronous Programs only and returns `Error::Engine`
for a synchronous batch. That is why no model request reaches a worker core
yet; the boot advertises it (root `README.md`) and nothing hides it.

`registry.rs` is the Instance table: `Info` (id, Image, state, live) and the
state codes `admit` and the boot report. Owner passes filter entries without
an Instance before applying their visit limit; failed entries retain their
resource owner and remain visible to management.

`loading::QUEUE` holds the activation operations. Image outcome handling calls
its original methods directly; all access stays on the serialized owner core.

## Public interface

`owner::Gpu`, the re-exported `Gpu` Step engine, and its
`impl Engine for ModelGpu`. `registry::{Info, state_code}` for the table.

## Depends on

`engine::objects` (the `Engine`, `Handle` and `Instance` traits it
implements), `engine::step::Gpu` (the Step engine it wraps), `image` and
`memory` (the Image and the pool the Steps run in). It decides no policy and
owns no socket.

## Test

`./modelos test unit`; `registry_tests.rs` covers the table's states and
`engine/objects_tests/` the `Engine` contract. The no-GPU guest is where a
real Instance is registered and driven.
The kernel registry allocates and frees through the canonical typed Rust
ObjectMemory ports directly, without allocation/free forwarding helpers. Only
host fixtures use injected C-name callbacks to exercise allocation/address/free
failure ownership; production declares no
registry allocation ABI. The original failure semantics and retained Entry
remain in the same registry.

Dynamic prefix hooks now delegate to the same Engine-owned Store. Image enables
it with the original logical Instance Object; no cache exists before binding.
SAVE/RESTORE return exact pending tickets and retain the producing Flight or
target admission through their real copy Steps. References in those hooks are
metadata only until Image services the original Space and Device.

C4 `Planner::plan_next` owns row allocation. The Instance supplies per-request
progress and prefix split caps; Runtime facts fill the Gpu's existing demand
and limit storage in place. Planning errors leave those buffers and the
reserved slot with the owner.
C4 orders the full candidate set using the owner cursor, deadlines and phase
fairness, with decode rows preceding prompt rows for native causal metadata.
Batch and per-phase limits are charged alongside the physical pass budgets;
Instance does not truncate or repack a provisional batch through its output table.
