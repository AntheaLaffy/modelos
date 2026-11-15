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
