# Model interface

Defines the OS side of model activation and execution. The executable supplies
one factory; Image owns allocation, mappings and initialization fences. Models
retain their typed views inside that same charged context. Engine schedules the
original compiler/device through an exclusive runtime borrow. Model builders
seal their complete prepared node list before posting; polling collects
the actual device completions and retires that same ticket.

The public interface is the root `Factory`/`Model`, followed by
`Binding`/`Runtime` and the shared Step ports. Layouts describe exact storage, not readiness.
Binding construction initializes observations; receiving a replacement resets them.
Reactivation refusal returns the already constructed Binding.
Step serials come directly from `program::next_id`; retained Programs use their
disjoint command ranges without another serial.
Recorders use the model's architecture and the shared composer directly.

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

`Runtime::join_policy/read_join` expose the retained Join bank and sizing.
`Runtime::policy_sources` borrows the owner's current source bitmaps through the
policy Context; tier and Join hooks read those same facts without copying them.
After batch planning and before Step preparation, the loaded policy publishes
one dictionary split using that Program's PCIe and staging limits. Each Step's
workers borrow the validated Target cells directly; there is no compiled fallback publisher.

The owner reserves the actual charged slot and the Runtime preparation port
stages its retained immutable commands there. The owner keeps the lease while
the preceding Step runs and gives it to seal after Commit. Template offsets share the original
slot capacity; selecting a different retained shape does not recopy commands.
Recorders discard CPU relocations before overwriting commands. Arena reclamation
drops the retained ranges and clears both CPU preparation prefixes. Every range
tracks its two slots separately, so returning to another fenced shape only
uploads dynamic patches. Successful Step retirement publishes the selected
range; CPU preparation and device post do not.
