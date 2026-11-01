# GPU serving experiments on g485

This lane uses the privileged `yunwei356/modelos-vfio` Workspace on g485.
Its experiments are temporary guests, not deployed services. Host device
bindings and recovery are outside this lane. The single RTX 5090 is shared
with the L2 and kexec lanes; every subsequent GPU guest is launched through
`flock /workspaces/gpu.lock`, with the lock released between experiments.

## Step 1: ordinary Linux reference — passed

The reference is Debian's stock Linux 6.12.113+deb13-amd64, with NVIDIA open
615.78.08 compiled from source commit
`1a82fbfda8f321b056eb3568850f9316c5e465c5`. This guest deliberately has user
space, an initramfs and the matching libcuda. It is not ModelOS. ModelOS
replay must contain none of those user-space interfaces.

QEMU uses q35/KVM, four vCPUs, 8 GiB RAM,
`host,host-phys-bits=on`, a 128-GiB 64-bit PCI hole, and the four assigned
GPU/audio/Thunderbolt functions. The host continues to bind all four to
vfio-pci. [reference-result.json](reference-result.json) records the full
command, before/after bindings, immutable artifact hashes and result.

A precompiled sm_120 cubin writes 32 uint32 words with `3 * thread_id + 7`.
The reference fills its output with `0xdeadbeef`, launches one 32-thread
block, synchronizes, copies the result back and checks every element.
The actual guest log contains:

```text
REFERENCE_GPU NVIDIA GeForce RTX 5090
CUDA_CALL cuInit(0) status=0
CUDA_CALL cuCtxCreate_v2(&ctx,0,device) status=0
CUDA_CALL cuModuleLoad(&module,"/smoke.cubin") status=0
CUDA_CALL cuLaunchKernel(kernel,1,1,1,32,1,1,0,NULL,args,NULL) status=0
REFERENCE_COMPUTE_PASS words=32 first=7 last=100
REFERENCE_EXEC_EXIT=0
```

The retained [console log](reference-boot.log) gives actual call order.
The guest completed with QEMU status 0 in 6.432 seconds wall time, including
startup; this is a functional observation, not a performance claim. After
exit and a three-second wait the GPU vendor remained `0x10de`; no host
reboot or rebind was attempted. The guest is stopped.

Two packaging failures preceded the passing run. First, the stock nvidia
module needed the matching `drm.ko` to resolve `drm_gem_object_free`. Next,
the 615.78.08 firmware package required `ucodes_ga10x.bin` in addition to
GSP firmware. The final recipe includes DRM core and all four matching
firmware files. Initial logs remain under `/workspaces/logs/gpu-serve/`.
QEMU also reports that PCI peer-to-peer BAR transactions are unsupported;
this did not prevent this single-GPU compute check.

## Reproduce the reference

Prerequisites in the Workspace: Debian's stock kernel and exact matching
common/generated headers, build-essential, libelf-dev, kmod, static BusyBox,
Python venv, curl, cpio, gzip, xz, QEMU and working KVM/VFIO. Builds use four
jobs and do not install or load any host driver. Artifacts are outside Git.
The NVIDIA `.run` package is extracted only, for matching user libraries and
firmware; its installer is never run.

```sh
cd /workspaces/repository
serve/gpu/prepare-reference.sh
nohup serve/gpu/run-reference.sh > /workspaces/logs/gpu-serve/reference-run.log 2>&1 &
```

The runner permits 300 seconds for its own QEMU and terminates only that
process if it times out. A normal init powers off after the check. The
post-exit PCI vendor check writes a stop marker if it sees `0xffff`; no
further GPU experiment is allowed until the operator recovers the host.
Only the temporary guest and its process are cleaned up; reproducible
artifacts remain on the Workspace PVC.

## L1 and L2 record/replay

The operator redirected the next step to record and replay GPU bring-up.
This lane owns L1, the RM API sequence plus mapped submission memory;
a separate lane owns L2, GSP RPC/MMIO. See design section 8 and operator
quotes 32–34. The original direct-port plan is superseded by this experiment.

L1 recording, tested control omissions and fresh kernel-only persistent-cubin
replay passed; see [l1.md](l1.md) for separate evidence at each gate.
Qwen3-0.6B GPU validation also passed: 5 × 64 tokens equal the original
CPU/HF reference in a fresh kernel-only guest. L1 now has a symbolic resource
trace tested across two guest configurations, passes the serving deletion
static audit, runs four concurrent GPU CTAs with private arenas, and serves
actual in-guest TCP requests through replayed bring-up. The full network
acceptance ends with 115/115 requests released and clean GPU/RM drain.
See the current acceptance table in [l1.md](l1.md). The whole ioctl tape is not a
generic, fully normalized CUDA checkpoint. Raw L1 traces belong under
`/workspaces/traces/l1/`; tools and normalized traces belong in
`serve/gpu-l1/`, with results in `docs/gpu-serve/l1.md`.
