# Model interface

Defines the OS side of model activation and execution. The executable supplies
one factory; Image owns allocation, mappings and initialization fences. Models
retain their typed views inside that same charged context. Engine schedules the
original compiler/device through an exclusive runtime borrow. Model builders
seal their complete prepared node list with a charged SlotLease before posting.
Each leased slot holds its device ranges and CPU aliases together; C7 retains
their resources. `BoundProgram::prepare_step` seals and retains native recordings,
captured commands or the vendor slot through completion; other Steps use generic StepTicket.

The public interface is the root `Factory`/`Model`, followed by
`Runtime` and the shared Step ports. Layouts describe exact storage, not readiness.
Gpu owns observations and resets them when binding or successfully detaching a runtime.
It keeps the last cumulative KV Object row and separately accumulates valid
notification counts until the next between-Step heat publication.
Reactivation refusal returns the original mutable runtime reference.
Step serials come directly from `program::next_id`; retained Programs use their
disjoint command ranges without another serial.
Recorders use the model's architecture and the shared composer directly.
`graph::Graph::buffer_bytes` reports `Invalid` for an absent buffer record;
valid records keep their declared layout calculation.

Dependencies are the shared Image, Memory, Work, Version, Step and GPU ports.
There is no architecture import, allocator, global factory table, transport or
additional execution loop here.

Run the existing `qwen_native_program`, `flash_program` and `flash_binding` CPU suites via
`models/Cargo.toml`, using the
canonical Cargo target. Their real model adapters cover retained context,
refusals, owned prompts, compile/post/cancel/Commit with emulated devices.
Real inference requires the unified `modelos test boot` request.

`CompletedStep` retains the drained Step status and exposes readback only after
success. This shared value carries no engine loop or scheduling policy.

`Model::state_layout_for_tokens` is a layout query for owner-selected capacity.
Models apply their Image ceiling and exact byte/stride/metadata geometry; fixed
state models keep their original capacity. `initialize_inputs` binds the same
fenced C5 pool to every model; models without a host input arena receive the
state range and an empty CPU slice. The query allocates nothing and
publishes no readiness.

`Runtime::checkpoint_layout/checkpoint` project opaque model state from a
retained private reservation. The Engine's existing request checkpoint ports
keep model semantics out of Memory. Layout/schema/regions grant no copied
state, Version publication or prefix hit; the owning Step must keep every
input and Mapping frozen until its transfer drains. Providers without a
codec report no layout.
Dense prefix adoption uses `Runtime::borrow_prefix` so the model refreshes its
existing host index view together with the reservation's shared slots.

`StateCopy::SavePrefix` requests a model-proved committed selection. The saved
Version may precede `CheckpointLayout::frozen`; both describe the same retained
producer lineage. A layout still grants no transfer fence or publication.

`speculation::Greedy` stages frozen candidate chains and records the unchanged
SGLang acceptance entry. Counts exclude the mandatory input; Commit keeps
count + 1. Model arithmetic and scheduling stay in their existing owners.

Join tables hold owner-published available sources for each Expert dictionary.
Prompt grouping admits GPU keys once while building the retained source,
offset and count rows; CPU consumers reuse those intervals.

`Runtime::join_policy/read_join` expose the retained Join bank, sizing and
the planned Step's one-Request window and PCIe group capability facts.
`Runtime::policy_sources` borrows the owner's current source bitmaps through the
policy Context; tier and Join hooks read those same facts without copying them.
After batch planning and before Step preparation, the loaded policy publishes
available sources, the PCIe fraction and staging quota. The coherent strategy
storage holds one cell per layer followed by the shared fraction and quota.
Probe consumes grouped routed misses; Scan streams the full nonresident
layer dictionary through the same source owner. Ranked activation seeding uses
the same global Expert-key requests and completion service. A batch retains its entries
and slots through CPU and I/O drainage. Retained policy swaps keep adaptive
priority. The Join hook selects the PCIe fraction from placement and
the Image default within the Program's capability. The policy ABI is version 15.
Workers borrow the validated Target cells directly; there is no compiled
fallback publisher.

The owner reserves the charged successor slot while the preceding Step runs
and passes its frozen BatchIntent to model preparation. Dense, hybrid and Flash
prepare candidate rows and Program selection independently of the predecessor's
scratch and writers; seal consumes the same lease after Commit. Binding
uses the actual selected template, preserving its materialized bytes when the
slot already holds that source. Recorders discard CPU relocations before
writing. Successful Step retirement publishes the slot's device upload;
reservation, binding and post publish no fence.

The expert requirement is one owned geometry value across room admission,
reservation and weight-reader adoption. Flash lends C7 its Image sizing; C7
passes the same original chunk/table grants back to the source tier.

Resident cache models supply their packed chunks and per-slot byte offsets.
Models without a cache expose no chunks and refuse slot-offset lookup.
