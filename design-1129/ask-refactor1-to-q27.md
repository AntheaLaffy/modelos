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
