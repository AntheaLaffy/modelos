# Offline native GPU input bootstrap

This input producer uses the canonical Linux and NVIDIA source pins, the one
recorder in `serve/hw/m3/capture.c`, and the existing queue/launcher. It builds
a conventional Linux capture kernel with `MODELOS_CAPTURE_PRODUCER`; that
option excludes `MODELOS_ROLE_BOOT`. RM stays on the build machine. The
serving image remains RM-free and is still built with `./modelos build`.

With the documented toolchain prefixes prepared and locally extracted NVIDIA
615.78.08 firmware and an SM120-capable PTX assembler available:

```sh
./modelos bootstrap --capture-producer /workspaces/modelos/assets/native-producer \
  --firmware-dir /absolute/path/to/firmware \
  --ptxas /absolute/path/to/ptxas
```

The firmware directory contains `nvidia/615.78.08/gsp_ga10x.bin` and
`nvidia/615.78.08/ucodes_ga10x.bin`. No vendor binaries enter Git. The command
freezes committed recorder sources, builds the open RM object and capture
kernel, retains the kernel/ELF/config/log and source revisions, and removes its
transient kernel build on success or failure. It then queues two captures in
the existing VM controller and prints that job's `done.json`. `--wait` is
available for a foreground diagnostic. Submission inputs are removed when the
job ends, while recordings and receipts remain.

The producer creates a fresh idle CEC0 compute channel and requests real RM
VRAM and VA reservations. VA metadata is allocated first; the physical pool
uses the RM-reported largest contiguous region, aligned inside the returned
bounds, instead of a fixed4GiB request. The adapter patch is applied only under
the capture source lock and reversed before releasing it. It loads no model graph and posts no GPU kernel.
The native producer also creates an externally owned, faultable VASpace and
binds its actual recorder-allocated SYS root before constructing channels. The
RM page-directory control copies its reserved PDEs and commits that root. Fault
interrupt ownership is then transferred to the owner before the idle handoff.
This prepares hardware capability; a consumer must still demonstrate a hole,
fault entry, mapping, replay and completion before fault servicing is qualified.
Record41 describes the returned reservations; record42 contains the actual
channel, work token and page-resolved queue/error/doorbell backing. The compiler
requires equal paired records, actual CPU allocations/mappings and a recorded
page-table root. A failed or varying capture is rejected. Guest failures exit
QEMU before the stock CUDA health check; a guest error alone does not set the
shared recovery marker.

A produced pair is input evidence. It still needs replay and consumer gates,
and does not qualify native Qwen, a device trap/recovery path, or performance.
The existing pinned control and its rebuild sources remain intact. The full
clean-repository bootstrap still has other documented missing input groups.
