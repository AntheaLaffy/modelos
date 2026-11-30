# C8 retained Program handoff needed in C3

The shared dense Factory now publishes `DENSE_DECODE_CLASS`, and C8 retains
the installed Program and charged slots in
`qwen3::execution::preparation::ProgramPreparation`. The production runtime
still has to return an old `Node` through `Runtime::prepare`, because the C3
runtime port has no way to accept the `PreparedProgramStep` produced from the
retained Program.

Add the C3 bind/launch port requested in
`ask-refactor2-to-refactor1.md`, then consume C8's retained Program at that
bind point. The port must carry the charged `BindingSlot`, committed inputs,
dependencies and the real flight through drainage. Delete the unused public
`ProgramStepTicket` alias when the concrete flight type is owned by the port.
Do not retain a parallel `Node` preparation path for the migrated dense shape.

## Remove the two obsolete model-bind signatures

`os/image/activation/acceptance.rs` now calls only
`Model::bind_execution_with_program_preparation`. The C3-owned `Model` trait
still keeps `bind_execution_with_preparation` and `bind_execution` solely as
default forwarding/compatibility entries; no production caller uses either.
Make the complete Program-preparation signature the single bind interface and
delete the two old methods. q27 will then delete the matching C8 forwarding
implementations, `PreparationHandoff` branch, and movable retained-preparation
fields instead of preserving parallel bind paths.
