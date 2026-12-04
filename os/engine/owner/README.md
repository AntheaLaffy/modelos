# Owner

The `Gpu` a registered Instance drives: one serialized port
per Instance over the runtime registry, with no second owner loop.
Image bounds and the catalogue key stay on the Instance; management reads
the key directly from it. Prefix binding uses
that key and the original Instance Object; Gpu keeps no identity copy. The
Image handoff invalidates prefixes when installing a fresh Image; waking the
same retained Image preserves them. Catalogue publication and control clients
share the same Source record without unpacking its fields.

## What it is

`Instance::prepare_step` reserves a charged slot before projecting candidates,
then gathers draft policy and Program facts for the frozen BatchIntent.
After Commit, `submit_batch` seals that same slot through the `Gpu` Step engine.
A Commit exposing cached answers releases the prepared successor before another
writer is claimed; the existing answer path consumes those tokens first.
The Instance calls the Runtime's reserve/release ports directly. Request
lookup combines slot existence and session ownership in the Instance.

`registry.rs` is the Instance table: `Info` (id, Image, state, live) and the
state codes `admit` and the boot report. Owner passes filter entries without
an Instance before applying their visit limit; failed entries retain their
resource owner and remain visible to management.

`loading::QUEUE` holds the activation operations. Image outcome handling calls
its original methods directly; all access stays on the serialized owner core.

## Public interface

`owner::Gpu`, the re-exported `Gpu` Step engine, with its native Binding for
direct Runtime calls. `registry::{Info, state_code}` for the table.

## Depends on

`engine::objects` (`Handle` and `Instance`), `engine::step::Gpu`, `image` and
`memory` (the Image and the pool the Steps run in). It decides no policy and
owns no socket.

## Test

`./modelos test unit`; `registry_tests.rs` covers the table's states and
`engine/objects_tests/` the Instance contract. The no-GPU guest is where a
real Instance is registered and driven.
The registry and its allocation/failure fixtures use the same typed
ObjectMemory ports. Failed frees retain the original Entry and workspace;
registration creates no runtime binding before those allocations succeed.
The owner derives `InstanceWorkspaceLayout` once and passes that same layout
and its allocated storage directly to `InstanceWorkspace::bind`.

Dynamic prefix hooks now delegate to the same Gpu-owned Store. Image enables
it with the original logical Instance Object; no cache exists before binding.
SAVE/RESTORE return exact pending tickets and retain the producing Flight or
target admission through their real copy Steps. References in those hooks are
metadata only until Image services the original Space and Device.

C4 `Planner::plan_next` owns row allocation. The Instance supplies per-request
progress and prefix split caps; Runtime facts fill the Gpu's existing demand
and limit storage from candidates. Selection projects Work once, keeping N's
posted storage separate. Planning errors leave the reserved slot with the owner.
C4 orders the full candidate set using the owner cursor, deadlines and phase
fairness, with decode rows preceding prompt rows for native causal metadata.
Batch and per-phase limits are charged alongside the physical pass budgets;
Instance does not truncate or repack a provisional batch through its output table.

Registration consumes the Image directly and constructs its unbound Gpu only
after workspace and policy allocation succeed. The registry reads the name
from that same Image, including after retirement; it stores no second name
or prefix capability. Prefix support comes from the bound runtime codec.
