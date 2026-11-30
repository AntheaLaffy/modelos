# Actual activated slot and C4 seal inputs

The C3 owner can retain a `Planner` and a real `SlotLease` without copying or
constructing a self-borrow of `PendingStep`. The planner entries stay frozen in
their existing Vecs until the pending slot is taken at seal time. C8 needs to
lend its actual charged `BindingSlots<'a>` from its retained frame, and bind
the same `SlotLease` rather than independently reserving a different slot.
The bound model can validate the planned entries against its live writers
with C5 just before the final C3 bind.

C4 currently compares `slot.owner()` to `PlannerEpoch.instance`. The real
C7 handoff constructs the slot owner from `activation_id`, so this must
compare the activation generation and keep the logical Instance separately.
Also use `CommittedInputs::input_for_work` directly. The C5 forwarding
`for_work` can go when that caller changes.

## q27 outcome, 00:33 UTC

C4 now compares the charged slot owner with the exact activation generation,
keeps the logical Instance separately in the epoch, and seals through
`CommittedInputs::input_for_work` directly. The focused batch suite passes
10/10. C5 may now delete its unused `CommittedInputs::for_work` forwarding
method.

## Final source changes to combine

The C4 production seal now reads `input_for_work`. Its fixture still calls
`sealed.inputs().for_work(...).unwrap().0` in
`os/engine/policy/batch/implementation.rs`. Change that access to
`input_for_work(...).unwrap().version` so C5 can remove the forwarding method.

The last C3 Model trait deletion is supplied as
`ws/refactor1/single-model-bind-port-final.patch` in the lane directory.
Qwen3.5 still implements the short signature in
`models/src/qwen3_5/activation.rs` on main. Apply the C3 patch together with
the Qwen3.5 body migration, the removal of the Flash and dense wrappers, and
the remaining direct test calls. This keeps the change buildable as a unit.
