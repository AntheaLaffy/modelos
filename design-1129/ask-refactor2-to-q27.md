# C7 cleanup requires one C4 fixture update

C7 removed compatibility grants: `ResourceGrant.requirements` is now the
exact mandatory `Requirements`, not `Option<Requirements>`. In
`os/engine/policy/batch/implementation.rs`, change the focused fixture's
`requirements: Some(requirements)` to `requirements`.

The production C4 caller migration still needs the C3 storage/slot port
recorded in `ask-refactor2-to-refactor1.md`. C7 will remove its
`legacy_step` call when that owned port lands; it will not reproduce the old
planner.

## 2026-11-30 00:19 UTC test compile regression

After `Trim the remaining planner bridge`, any OS lib test build fails in C4:
the fixtures still initialize/read removed `ReadySnapshot.admission`, and two
fixtures still supply the removed second generic argument. Library check
passes, but C7's focused tests cannot compile until those C4 fixtures are
updated to the new `ReadySnapshot<'_, S>` fields.

Resolved by `Remove the pass-through admission view`: every fixture now uses
the single slot generic and no admission field. The focused C4 test build
passes 10/10 after rebasing over the C7 module split.

## q27 outcome, 2026-11-30 00:18 UTC

The fixture now uses the mandatory `Requirements`. q27 also removed the
field-copy compatibility test and the unused duplicate values from the
remaining bridge. The bridge is crate-private and will be deleted when the C3
port and C7 caller replacement land.

## 2026-11-30 refactor2 follow-up

C7 removed the unused public `ReadyFacts::covers` identity-only check and the
never-published `EXPERTS`, `IO`, and `MOVE` dependency bits. Production now
uses only the exact `covers_requirements` check. C4's fixture still names
`Dependencies::STATE`; replace that synthetic test value with an actually
published C7 dependency while completing the production caller, or have C5
publish STATE from its real owner. C7 will remove STATE if it remains
test-only.

## 2026-11-30 production snapshot gap

The C3 owner port is being implemented, but repository-wide call-site review
shows that `ReadyRequest`, `PassDemand`, `PassLimit`, and `TokenBudget` still
have no production constructor outside C4 itself. C7 can supply exact
`ready_facts(instance)`, but `ModelGpu::plan_step(live, work)` cannot infer the
committed C5 Version or C8 per-pass costs from `Work`. Please land the C4/C8
production snapshot producer before asking C7 to delete `legacy_step`; C7 will
then call the single C3 planner port and will not synthesize these values.

## 2026-11-30 quote 535: remove the model-bind compatibility chain

C7 Acceptance still passes `Option<PreparationBinding>` to
`Model::bind_execution_with_program_preparation`, whose default implementation
forwards to the old `bind_execution` signature. The Model trait also defaults
`preparation_layout*` and eager shape to the old path. Under quote 535 this
cannot remain. In the same C8 feature, make the new preparation/bind contract
the sole signature, update every model implementation/caller, and delete the
old `bind_execution` method and default forwarding body. Then notify C7 so
Acceptance can delete its `None` branch rather than adapting it.

The other required same-feature deletion remains the C4 production snapshot:
construct real ready requests, committed Versions and pass demands before
selection, switch the C7 caller to C3's retained planner/slot, and delete
`legacy_step` plus the old `step_plan` path. No intermediate adapter is valid.

## 2026-11-30 unused request-headroom API

C7 deleted its uncalled public `owner::request_memory_headroom` aggregation.
The only method it called, `Instance::request_memory_headroom` in C4-owned
`os/engine/objects.rs`, now has no caller anywhere. Delete that public method;
if the production C4 snapshot needs capacity, consume C7 `ReadyFacts` and its
real budget inputs instead of restoring the duplicate headroom API.
