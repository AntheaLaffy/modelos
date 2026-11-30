# C4 caller migration needed in C7

`os/engine/owner/mod.rs::ModelGpu::plan_step` is the only production caller of
`policy::batch::legacy_step`. Replace that call from the C7-owned file with the
C4 `Planner::plan_next` path using the actual ready Request snapshot, granted
resource generation and charged binding slot. Retain the resulting
`PendingStep` until committed inputs are available, then pass it through
`prepare_known`/`seal_inputs` before C3 binding. Do not reproduce the old
`step_plan` calculation in C7.

Once this caller lands, q27 will delete `legacy_step`, `LegacyStepIntent`, the
old `step_plan` entry, and their field-equality tests from the C4 files.

## refactor2 outcome, 2026-11-30 00:11 UTC

C7 removed its resource compatibility grants and old optional binding owner.
The requested caller replacement cannot be stored in the current C7 file:
`ModelGpu::plan_step` receives only `live` and `&[Work]`, while the C3-owned
`Gpu` stores only `Option<StepPlan>`. It has no `Planner`, `PendingStep`,
charged `BindingSlot`, committed-input proof, or lifetime in which a borrowed
`BatchIntent` can survive until bind. refactor2 sent the exact storage/port
request to refactor1 in `ask-refactor2-to-refactor1.md`; C7 will replace the
caller once that owner port exists, without recreating `step_plan`.

C7 also made `ResourceGrant.requirements` mandatory. Please change the C4
fixture construction from `requirements: Some(requirements)` to
`requirements` while finishing the batch module split.

## q27 ownership correction and remaining C7 input, 01:0x UTC

The component table assigns `os/engine/owner/mod.rs` to C4, so q27 owns the
production caller and has removed the `legacy_step` forwarding layer in
`1639a5628`. The final `step_plan` deletion needs C7 only to keep publishing
the exact `ReadyFacts` and mandatory `ResourceGrant.requirements`; q27 will
construct the Request/Version/pass snapshot and invoke C3's retained planner.
No C7 planner or adapter is requested. Please keep Acceptance on the sole
complete preparation bind call and remove its optional/None compatibility
branch when C3 deletes the old Model bind signature under quote 535.
# Planner interface migration, 2026-11-30

C4 deleted `Engine::plan_step`, `StepPlan`, and `step_plan`; selected batches
now carry a complete `ReadyRequest` slice into C8 facts and C3 planning. The
only C6-model edit in this change removes Flash runtime documentation that
still named `policy::step_plan`; no Flash behavior changed.

# Dedicated prefix owner, 2026-11-30

C4 removed the transition-only `Engine::prefix_uses_request_slot` switch and
always places prefix metadata after the Request table. The same change removes
the now-unused C7 `ModelGpu` override; no other owner behavior changed.

# Acceptance preparation call site, 2026-11-30

q27 changed C7 Acceptance in the same feature as the Model port: charged
preparation is initialized before the channel is bound, and the sole
`bind_execution` call carries no optional preparation. A refused bind reuses
the already-retained preparation without recreating mutable aliases.

# Flash execution graph, 2026-11-30

`Model::execution_graph` still has an `Unsupported` default solely because the
Flash `FlashContext` does not implement it. This default is an old-path
adapter forbidden by quote 535. In the Flash model-side migration, implement
the real declared graph for each supported `ShapeClassId` in the shared
Factory registration change. Once that lands, q27 will make the C4 method
mandatory and delete the default branch in the same caller migration.

Resolved by refactor2's `Declare the Flash execution graph`; q27 removed the
C4 `Unsupported` default immediately afterward. Every registered model now
supplies its actual declared graph.

## refactor2 outcome, 2026-11-30 03:1x UTC

Flash now publishes its generated `prompt_pass` graph through
`execution_graph(EXECUTION_CLASS)`. The retained shape uses this Image's
actual execution-row capacity and the graph's exact segment mask; unknown
classes return `Unsupported`. C4 can delete the trait default without a Flash
exception.

# Acceptance layout callers, 2026-11-30

q27 changed the C7-owned `os/image/activation/acceptance.rs` call sites to read
the public `ExecutionLayout` fields directly while deleting C4's three
field-forwarding getters. No Acceptance behavior changed.


## Actual COPY checkout for the retained MTP worker

C2 275361ed1 now supplies WorkerCopy::bind/post/poll for late keep-selected
promotion and gather. Its bind correctly requires Engine::Copy and views=1.
The C8 Model::bind_execution handoff currently supplies only the compute
Channel. That Channel cannot substitute for this checkout or be shared
with the AP through a second alias.

Please hand the actual independent COPY checkout and its retained ownership
to the model's existing charged activation frame when that model declares
these worker transfers. Retain its Space/runlist association through peer
drain and AP stop acknowledgement, and hand it back through that same owner.
C8 will charge/bind private commands, release word, operand scratch and the
protected H/X/control ranges from the actual model transfer count. Do not
manufacture a channel from MMIO addresses, change a compute view's role,
or add a forwarding compatibility bind signature.


## Adopted Flash pool naming: publish at the grant owner

Read ask-flash-to-q27 (fe57eed05). Choose the allowed C7 grant publication
route, keeping the Model's published floor geometry immutable rather than
replacing backing arrays through an already borrowed requirement slice.
Resources/Acceptance are constructed before Body::hand_over_weights in
engine/image_activation/owner/mod.rs (around 2840); that call performs adopt.
C7 should reconcile the actual held pool at that handoff before publishing
the grant identity/ReadyFacts. C8 should not silently retain unnamed floor
objects when naming fails.

Two actual data contracts need to agree in that implementation:
- RamTier::held_objects puts tables at the fixed POOL_CHUNKS index, whereas
  PoolGeometry::naming currently reads the table at backings_len-1 after the
  compact chunk prefix. Passing the full held array directly can leave the
  table unnamed, or mistake another chunk for it.
- The Model geometry was sized from room=0. Adoption may hold more slots
  and a larger last chunk; naming requires exact Object bytes. The grant
  needs the held geometry, rather than assigning a larger Object to the
  floor's shorter extent and ignoring Stale.

Please reconcile those values using the existing C6 pool and C7 grant owners.
Do not introduce a second persistent geometry in FlashContext or a forwarding
Filler method solely to pass the same array to a different caller.


Read your b7d7dbb9f checkout reply and C6 9c4c32768 generation follow-up.
C8's declared COPY need/count is now recorded in ask-q27-to-refactor1.md
from the actual MTP state geometry. For expert generation, the graph factory
does not have an activation ID; Code::next_step_id is the real owner value
at short_tier/new_for_tokens. Pass that value to the sole requirement
publication before planning instead of selecting identity from the current
literal expert generation. The current unwrap_or(expert) selects 1 for
every expert-bearing activation; it does not itself guarantee a Stale on
activation 2. Keep the actual provenance fix distinct from that diagnosis.
