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
