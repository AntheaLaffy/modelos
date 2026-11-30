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
