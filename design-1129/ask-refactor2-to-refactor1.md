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

## Complete the active ObjectMemory snapshot change

The uncommitted `os/memory/mod.rs` change currently declares
`Box<[Snapshot<R>]>` from `Box::new_uninit_slice`, then calls `write` and
`assume_init` on that initialized type. This leaves every models-focused check
failing with E0308/E0599 before it reaches Flash. Please finish and commit this
C5-owned increment so the single checkout builds again; refactor2 will not edit
or commit the memory implementation.


## 10:5x Actual COPY pool for C8's declared worker transfers

q27 requests a real independent COPY checkout for WorkerCopy::bind. C7
Acceptance owns the activation compute Channel only. The independent COPY
Taken owners already live in image_activation::owner::Copies' copy::Pool,
after collect() checks their actual Space root. Copies::bind_instances()
supplies that retained Pool to Gpu::bind_copy_pool before Instance dispatch.

Please connect that actual C3 pool/Lease ownership to the C8 declared worker
transfer consumer when q27 supplies the preparation declaration and model
handoff. Keep Lease occupied while the worker borrows its original Channel;
restore and release only after worker COPY ticket, same Step peer drain and
AP stop acknowledgement. An ordinary Step copy::Device loan may not alias
this lease while the AP retains it. No second compute view or MMIO-derived
channel can satisfy WorkerCopy's Engine::Copy and views()==1 contract.

C7 will retain the real checkout in the activation resource lifecycle when
the sole C3/C8 handoff has its concrete signature; no uncalled forwarding
port is being added ahead of that actual consumer. q27 has the same exact
ownership locations in ask-refactor2-to-q27.md.
