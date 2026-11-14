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
builds the open RM object and capture kernel in the sole canonical
`/workspaces/core/mtp-build`, reading recorder sources directly from this
checkout. It retains config/log/provenance receipts, while the next serving
build replaces the same kernel/ELF in place. No copied source tree or second
kernel build is created. Submission retains a direct reference to the sole canonical kernel, plus its
published build generation and file identity. It holds both shared build
leases through the two captures and refuses an intervening rebuild before
booting; no job receives a physical kernel copy. It queues those captures in
the existing VM controller and prints that job's `done.json`. `--wait` is
available for a foreground diagnostic. Submission inputs are removed when the
job ends, while recordings and receipts remain.

The producer creates a fresh idle CEC0 compute channel and requests real RM
VRAM and VA reservations. VA metadata is allocated first; the physical pool
uses the RM-reported largest contiguous region, aligned inside the returned
bounds, instead of a fixed4GiB request. The adapter patch is applied only under
the capture source lock and reversed before releasing it. It loads no model graph and posts no GPU kernel.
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

For the shared captured/native serving input, pass `--captured-input DIR`, the
fixed resource metadata and opaque memory payload selected by the Image. The
same offline provider restores its actual allocation/mapping/channel resources
without dispatching model work, then requests the largest remaining real RM
reservation. Its paired alias/token/owner records enter the same compiler and
consumer. This builds an input producer, never a second serving Image.

Fresh native-channel inputs query the actual instance allocation through
FIFO_GET_CHANNEL_MEM_INFO, enable the documented RAMIN TEX/GCC replay bits,
read them back and record the real physical writes, then transfer replayable
fault ownership before the final snapshot. The channel remains idle. This
avoids asking RM to map an externally owned VASpace and supplies the existing
root/mappings intact. Both the flag handoff and actual fault/replay still need
consumer execution; no fault latency is inferred from a producer result.

`python3 -m unittest bootstrap.test_capture` checks actual exclusive/shared
kernel-lock ownership and refusal of a replaced producer generation. It does
not build or boot a kernel. The paired hardware probe remains separate.
