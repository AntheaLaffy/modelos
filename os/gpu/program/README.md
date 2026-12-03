# GPU Program construction

`image::modules::Entry::after_module_upload` binds an original full module and
entry through the one CUBIN/entry implementation. Qwen and Flash retain their
selected Image identity in the same code/template entry. The unsafe caller
must retain the real uploaded code, Mapping, constant windows and template.
Construction supplies no upload fence or Ready transition.

`Sequence` records ordered compute and copies in one pushbuffer; `Storage`
borrows charged descriptors, commands and coherent release. Neither selects
models or placement, allocates Objects, submits work, or polls devices.
Dependencies are the original CUBIN ABI, entry/launch/DMA encoders and fenced
Mapping owners. Model adapters own argument semantics and source admission.
Worker ports resolve once by Mapping address and flag value, including rebuilt
flags. Recipe launch frames retain parameter storage bounds without rechecking
entry/frame constant counts or rejecting the selected shape through requires.
Owners construct COPY operands alongside their Moves from the fenced source
and destination Mappings, retaining both through the enclosing Step's drainage.
Recorder construction and storage, relocation, timing and descriptor-upload
setup return values directly. `Sequence::argument` records relocation directly;
trace capacity errors remain reported when sealing. Encoding and sealing retain their real errors.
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

Each retained command range records CPU relocation and successful device
upload separately for each charged slot. Switching A→B→A keeps both fenced
ranges: only declared argument and worker patches are uploaded again. With no
descriptor patches, replay submits past the initial COPY/acquire; input copies,
worker dependencies, timing and final release remain in the submitted suffix.
First use of a range or slot uploads the complete selected descriptor range.

Immutable template copying runs while the predecessor executes. Fixed slot
relocation follows shape selection, before dynamic port binding.
Sealing patches COPY, argument and worker ports without copying that template
again. CPU preparation records no device completion; descriptor upload reuse
still requires the slot's actual completed Step.

Optional `Timing` borrows two16-byte reports in the same charged coherent RAM.
`Sequence::time_interval` records the original CAB5 report after initial producers,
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

The binding may receive a pre-copied immutable command arena. Shape selection
then relocates only that template's window and fills its dynamic ports; it does
not recopy the selected template. Each materialized range retains its static
relocations. Recording and suffix staging discard affected CPU relocations;
separate device storage keeps its fenced immutable ranges. Dynamic descriptor
ports are written and uploaded even after CPU staging was restored. Binding,
preparation and post publish no fence; successful Step retirement publishes
only that range in its slot. Cancellation or failure requires a fresh upload.
