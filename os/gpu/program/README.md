# GPU Program construction

`image::modules::Entry::after_module_upload` binds an original full module and
entry from the parsed Image metadata and current device addresses. Qwen and Flash retain their
selected Image identity in the same code/template entry. The unsafe caller
must retain the real uploaded code, Mapping, constant windows and template.
Construction supplies no upload fence or Ready transition.

`Sequence` records ordered compute and copies in one pushbuffer; `Storage`
borrows charged descriptors, commands and coherent release. Neither selects
models or placement, allocates Objects, submits work, or polls devices.
Dependencies are the original CUBIN ABI, entry/launch/DMA encoders and fenced
Mapping owners. Model adapters own argument semantics and source admission.
Worker ports borrow the retained `CoherentFlag` slice in declaration order and
resolve by Mapping address and flag value, including rebuilt flags. Recipe launches
check the entry, argument count, pointer slots and GPU dimensions while retaining
each scalar field's original bit pattern.
Recipe parsing retains bounded record, launch and input-name slices; evaluation
reads those slices directly without walking section lengths again.
Owners construct COPY operands alongside their Moves from the fenced source
and destination Mappings, retaining both through the enclosing Step's drainage.
The recorder writes dynamic operand ordinals directly into COPY relocations;
retaining a template copies those declarations without matching slot lists.
Binding resolves context roots from its current windows and local storage.
Recorder construction requires relocation storage and worker ports together;
`Storage::record` passes timing and descriptor-upload addresses at construction.
`Sequence` owns its counters, parameter base and QMD links directly.
Relocation capacity is `MaybeUninit`; recording initializes sites as they are
emitted, and sealing exposes only that initialized prefix. Retention copies exactly that prefix.
Scaled argument ports multiply a bound row-table value before adding the retained
offset, so existing pointer and packed-scalar ABIs share the same relocation path.
Recipe stages expose their declared pointer field offsets beside each kernel;
recorders use these declarations without inspecting opaque scalar bytes. Dynamic
COPYs use the CopyOperands table for uploads, row selection and sampler resets.
One failure record prevents sealing after relocation capacity or encoding errors.
`Timing::after_mapping` and `BoundProgram::submission` also return their values
directly; device preparation and posting retain their errors.

`Sequence::import_captured` consumes a parsed Image template, records its QMDs
in rank order and resolves declared waits through the same worker ports.
A temporary index reads ranks, waits and input bindings once during import.
Image-declared input CB0 banks are retained in charged descriptor storage and
use the existing kernel relocation; other constant banks stay Image-owned.
The model callback records head/Commit operands at the template's declared
`patch_before` QMD, or at its tail when `patch_before == qmds`. `u32::MAX`
declares no insertion. Opaque constants do not identify dependencies.
Original code, geometry and undeclared constant bytes remain intact; retained slot
relocation and final release use the same recorder as composition. The former
fixed-slot raw-packet encoder is removed.

Use the existing `qwen_module_activation`, `qwen_native_program` and
`flash_program` Cargo targets through `models/Cargo.toml`, with the canonical Cargo
target. Their physical aliases, uploads and fences are CPU-emulated. Retained
guest receipts qualify only their recorded source and request boundary.

`Sequence` is the only public Program recorder used by both model compilers.
Dependent-QMD run state and invocation encoding are private parts of that
recorder, not a second `List`/`Append` construction interface. Existing entry,
root, acquire and CAB5 encoders remain the hardware mechanisms it uses.
`launch::qmd` encodes the launch fields directly; the retained local backing
is sized and bound by `LocalStorage` and `local_pushbuffer` when the context
is initialized. Encoding address windows returns their command words directly.

Each charged slot records CPU relocation and successful device upload for
its materialized source. With an independent RAM descriptor source, rebinding
compares argument bytes there and uploads only changed argument spans. Worker
publications relocate once per slot materialization; prelude acquires and COPY
operands still rebind each Step. Unchanged arguments need no descriptor COPY or
its acquire. Device descriptors are never read for this comparison. Selecting another source copies
its commands once. With no descriptor patches, replay submits past the initial
COPY/acquire; input copies,
worker dependencies, timing and final release remain in the submitted suffix.
First use of a range or slot uploads the complete selected descriptor range.

While the predecessor executes, the owner reserves the successor slot and
prepares candidate identities and row capacities. Its shape is selected at seal;
binding copies that template only if the slot does not already hold its
materialized commands, then relocates and patches COPY, argument and worker
ports. Reservation and binding record no device completion; descriptor upload
reuse still requires the slot's actual completed Step.

Optional `Timing` borrows two16-byte reports in the same charged coherent RAM.
Recording emits the original CAB5 report after initial producers,
then an ordered SYS release/acquire before the first compute run. The exact tail
QMD acquire precedes the end report and final CE SYS completion. No timestamp
payload is a completion, no global wait-for-idle or extra root is added, and
cancellation retains all reports and original operands through the final fence.
`GpuDevice` then fills the existing `Completion.busy_ns`; absent/regressing reports
remain unknown, never a request failure. This is device elapsed time over the
compute/mid-Program dependencies, not SM-active cycles; it excludes the initial
metadata uploads. The field layout follows NVIDIA UVM's
[semaphore timestamp contract](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/kernel-open/nvidia-uvm/uvm_hal.h)
and its Hopper CE encoder, with16-byte alignment and time in the second u64.
The real `program-timestamp-06b-r1` and `program-timestamp-8b-r1` guests
complete the original requests and retain prefill intervals of 2,240,480 ns
and 15,250,336 ns. Teardown truncates the deferred serial records after the
first fence; these qualify the physical report layout, not decode statistics.
CPU fixtures separately exercise missing/regressing reports and exact fences.

The recorder and native cache use the same `ProgramTemplate`; binding reads its descriptor and push
slices to identify the source. Each slot retains that source and its static relocations. Reserving
it for an unknown successor shape preserves those bytes. Recording discards
its CPU relocations; separate device storage keeps its fenced commands. Dynamic descriptor
ports are applied again after CPU staging was restored. Binding,
preparation and post publish no fence; successful Step retirement publishes
only that range in its slot. Cancellation or failure requires a fresh upload.

Sealing returns that single descriptor over borrowed command slices. Retention
copies it into charged CPU storage and partitions dynamic relocations once;
binding applies the selected sites in one pass, preserving upload and fence order.
