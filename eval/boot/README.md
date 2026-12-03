# First serial boot

`./modelos test boot --dry-run`, then `./modelos test boot --output JOB`, runs
one functional no-GPU Rust boot and control-plane GET. It uses the one canonical
EFI/GPT Image and original readonly model disks, existing launcher/queue and
memory supervisor. Build readers hold both existing leases through teardown.
No kernel, boot image, base or framework source tree is copied into the job.

Inputs, original serial log, launcher/memory/process receipts and done.json
remain under JOB. Success requires actual Rust entry, actual System header
read and a real HTTP 200 control-plane response. No model arithmetic, Native
binding, parity or performance is claimed. Frozen benchmark scenes and suites
are unchanged. Canonical build and existing QEMU/KVM/tap permissions are required.

`--gpu-bootstrap` selects the original launcher's GPU profile/lock/VFIO and
requires both actual bootstrap completion and the same post-bootstrap private
MMU Space, in addition to the original System/HTTP response. Its fixed
functional deadline is 600 seconds. It does not serve a model or establish
model parity. Use the public dry-run first. The mode retains the same resource,
memory, original model disks and teardown rules; benchmark scenes stay fixed.

The current GPU-resource continuation also requires the actual original
channel set to be inherited after that fence (`channels_ready`). Its dynamic
pending tables and one-time owner transfer are runtime resources for model
activation. Earlier bootstrap-only receipts qualify their recorded narrower
boundary; none is evidence of a served model.

The selected Native Image continuation now also waits for `native_image_admitted`:
the same retained model reader's actual header and header-sized directory both
complete original disk Steps and pass the public Image/Qwen validators. Only
metadata is admitted; weights, module upload, Instance Binding and inference
remain unqualified. Failures record the header/directory phase and retain raw
guest/PCI evidence. Earlier receipts keep their original narrower boundary.

The GPU-resource body continuation additionally waits for `native_body_complete`:
all original weights/rotary/module disk Steps must complete, followed by the
same ProgramPayload bounds and original ELF parser. Exact logical byte counts
are in serial. This grants no GPU tensor initialization, module upload, KV,
Instance Binding, model output, parity or performance qualification. The
CPU-only `--native-image` continuation uses the same reader without GPU setup.

The next GPU-resource continuation requires `native_tensors_uploaded`: fresh
source/destination/command mappings acknowledged by the original MMU, then
weights and rotary copied by the original CE/GpuDevice and the exact whole
activation Step's SYS release. Partial maps/unknown work remain owned. Module
code upload, KV/inputs, Instance Binding and model arithmetic remain pending.
The CPU-only selected-Image read requires no GPU or tensor-upload evidence.

The GPU continuation now also requires `native_code_uploaded`. Every admitted
original module has its own real code Mapping; the existing loader relocates
full modules and resolves callable dependencies, then its existing CE Program
runs through the same retained channel and exact whole Step. Only the original
Prepared::finish issues Uploaded. Neither CPU parsing nor a completed tensor
copy qualifies code. KV, inputs, Instance binding and arithmetic still follow.

The GPU continuation now also waits for `native_entries_local_initialized` and
the selected Image's one registered logical Instance. Original Uploaded methods
construct and validate its real Entry/Function templates. Its private shader
local backing is initialized through the original CE and exact full Step.
Serial reports entry/function counts, actual local bytes and leased special VA
windows. The first model Program still has to bind those context windows;
KV, inputs, final Instance Binding and model execution remain unqualified.

The same GPU mode now requires `native_kv_inputs_initialized`. The retained
resource Step initializes both local and private KV storage through the
original CE, then constructs the canonical Inputs borrowing that pool and Memory, native metadata
publisher and coherent readback. Serial reports exact pool bytes and slots.
No Request has been reserved or executed by that activation. Final Binding,
context-window setup and the first model Program still follow.

`--mode flash-cpu-layer --case MANIFEST` continues the same no-GPU boot after
control HTTP. The manifest names retained original final-layer fixtures and
the same-target compiler's Rust layout observations. The debugger uses existing
RAM Object allocation ports, actual checked `Format`/`Expert`/`Layer`
constructors and typed `Layer::run`, which posts through the existing CPU
queue. It injects no executable and adds no runtime callback. Every selected
CPU output float is compared bit for bit to Strata; unscheduled rows must stay
untouched. Outputs, original object IDs, method disassembly and per-case
results stay in the job. This is serial owner work in ring 0, with no AP
handoff, router arithmetic, GPU combine, model request or performance claim.

The native-request mode accepts `--reference` to select an unchanged original
reference file. Its provenance model must match one actual build catalogue/text
binding whose tokenizer was compared literally. The worker waits for that
Image's completed binding, obtains the actual Instance ordinal from serial
and sends the one POST there. It does not substitute the first model, change
sampling/case bytes or generate a reference. Boot markers alone never count as
model output; the same original strict ID/text comparison still owns the result.

`--mode graph-prefill` runs only Flash in the existing offload guest. It
uses the unchanged original 128-token prompt and retains 64 generated tokens,
the original reference IDs and serial prefill fence observations. It skips
the inherited native request and placement cycle so item 9 can examine the
Flash prefill path. This is a functional run; its receipt is not a performance
qualification.
