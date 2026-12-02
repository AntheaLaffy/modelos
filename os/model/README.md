# Model interface

Defines the OS side of model activation and execution. The executable supplies
one factory; Image owns allocation, mappings and initialization fences. Models
retain their typed views inside that same charged context. Engine schedules the
original compiler/device through an exclusive runtime borrow. Model builders
seal their complete prepared node list before posting; polling collects
the actual device completions and retires that same ticket.

The public interface is the root `Factory`/`Model`, followed by
`Binding`/`Runtime` and the shared Step ports. Layouts describe exact storage, not readiness.
A binding refusal returns its original Channel or already constructed Binding.
Program and Step serials come directly from `program::next_id`.

Dependencies are the shared Image, Memory, Work, Version, Step and GPU ports.
There is no architecture import, allocator, global factory table, transport or
additional execution loop here.

Run the existing `qwen_native_program`, `flash_program` and `flash_binding` CPU suites via
`models/Cargo.toml`, using the
canonical Cargo target. Their real model adapters cover retained context,
refusals, owned prompts, compile/post/cancel/Commit with emulated devices.
Real inference requires the unified `modelos test boot` request.

`DrainedStep` reads lifecycle status from `resources::Status`. This shared
value carries no engine loop or scheduling policy.

`Model::state_layout_for_tokens` is a layout query for owner-selected capacity.
Models apply their Image ceiling and exact byte/stride/metadata geometry; fixed
state models keep their original capacity. The query allocates nothing and
publishes no readiness.

`Runtime::checkpoint_layout/checkpoint` project opaque model state from a
retained private reservation. The Engine's existing request checkpoint ports
keep model semantics out of Memory. Layout/schema/regions grant no copied
state, Version publication or prefix hit; the owning Step must keep every
input and Mapping frozen until its transfer drains. Providers without a
codec report no layout.

`StateCopy::SavePrefix` requests a model-proved committed selection. The saved
Version may precede `CheckpointLayout::frozen`; both describe the same retained
producer lineage. A layout still grants no transfer fence or publication.

`speculation::Greedy` stages frozen candidate chains and records the unchanged
SGLang acceptance entry. Counts exclude the mandatory input; Commit keeps
count + 1. Model arithmetic and scheduling stay in their existing owners.

Join tables hold owner-published destinations for each Expert dictionary.
Prompt grouping admits GPU keys once while building the retained source,
offset and count rows; CPU consumers reuse those intervals.

`Runtime::join_policy/read_join` expose the retained Join bank and source facts.
After batch planning and before Step preparation, the loaded policy publishes
one dictionary split using that Program's PCIe and staging limits. Each Step's
workers borrow the validated Target cells directly; there is no compiled fallback publisher.

The Program binder preserves materialized commands in coherent slots at binding.
Recorders clear the slot record with `SlotLease::begin_recording` before lowering
a different shape. Separate descriptor uploads become current at the Step fence.
While the predecessor runs, the owner reserves the spare charged slot and
prepares candidate identities and capacities. A known successor Program may
prepare that slot through `InstalledProgram::prepare_slot`; an unknown shape
leaves its command bytes alone. After Commit, `seal_program_step` selects the
current Program and binds inputs, writers and submission. The binder prepares
only that Program, reusing matching slot bytes. One-slot activations use the
same interface after drainage.
