# C3 storage and binding port needed for the C4 planner

`os/engine/owner/mod.rs::ModelGpu::plan_step` is the last production caller of
C4 `legacy_step`, but C7 cannot retain the replacement in its owned files.
The C3-owned `os/engine/step.rs::Gpu` currently stores only
`Option<policy::StepPlan>`. C4 `Planner::plan_next` returns a view borrowing
the Planner's reusable storage; `prepare_known` adds the actual
`BindingSlot`; the resulting `PendingStep` must survive until committed inputs
are available for seal and C3 bind.

Please add the C3-owned storage/port that:

- owns one reusable C4 `Planner` for the Instance;
- exposes the actual charged `BindingSlot` and current in-flight slot facts;
- retains the planned/pending batch until the existing bind point has C5
  committed inputs;
- consumes the sealed batch in the C3 Program bind path.

Do not add a second Step planner or copy the old `StepPlan`. Once this port is
on main, C7 will construct the ready Request/pass snapshot in its owner call
and remove the `legacy_step` caller.
