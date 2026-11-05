# Live GPU data-plane continuity through kexec

This experiment continues an already running Qwen3-0.6B GPU kernel after replacing
Linux with ModelOS. It distinguishes live execution from the earlier K2 result:
constructing a fresh RM fails at the running-WPR2 guard. The receiver here does
not construct RM, import opaque RM handles, launch a second cubin, or restore a
CPU process. It sends new commands to the existing resident kernel's host queue.
The data plane continues; RM control-plane adoption remains unimplemented.

## Mechanism and lifetime

The full Linux 6.18.57 source boots the NVIDIA 615.78.08 open driver and matching
CUDA reference libraries. It runs the frozen functional cubin, validates eight
outputs after the 26-token prompt, and leaves the process/context/VRAM allocations
alive. The next input is token 16566 at position 33. The producer records the
pinned host queue's guest physical address, diagnostic GPU VA, command/ack serial,
cursor, next token, generation, and queue snapshot in a checksummed 1 MiB named
`modelos-live` KHO region. It also holds 4096 ordinary `GFP_KERNEL` allocations
(16 MiB), fills/checksums them, and **does not** register those pages with
`kho_preserve_pages()`. Weights, code and KV remain in GPU memory; none is copied
back for this live path. No host virtual pointer is dereferenced in the receiver.

KHO already constrains early receiver allocations to scratch. The opt-in
`CONFIG_MODELOS_KEXEC_RESIDENT` reserves every non-scratch System RAM region before
`memblock_free_all()`, keeping old DMA buffers/page tables out of the new allocator.
It does not deserialize the old RM's CPU object graph. The receiver validates the
descriptor and sampled pages, checks the parked queue, enables guest PCI bus
mastering, then submits eight higher-serial decode commands. All old allocations,
queues, GPU context and RAM stay quarantined until QEMU exits. There is no RM
allocation/free, cancellation/reclamation, interrupt-service import, new-context
creation, or exception/recovery protocol. The generation is recorded and covered by the checksum; there is no demonstrated
epoch validation, reusable ownership or reclamation mechanism.

The source masks GPU MSI/MSI-X before transfer. An idempotent repeat at the same
KV position proves the resident kernel still works after that mask. A syscore
shutdown callback repeats it again **after** `device_shutdown()` and **before**
`machine_shutdown()`. Both repeats leave the cursor and logical output unchanged;
only the serial advances. They are instrumentation, included in the pause time.

Skipping NVIDIA's shutdown alone is insufficient: generic PCI shutdown still
clears `PCI_COMMAND_MASTER`. The separate source-only experimental option
`CONFIG_MODELOS_KEXEC_KEEP_GPU_MASTER` plus `modelos_keep_gpu_master` skips that
one clear for NVIDIA display functions during kexec. It does not skip the driver's
shutdown itself. Both options are off by default and are guest-only experiments;
using the DMA flag with a normal receiver that recycles old RAM is unsupported.
No guest IOMMU is configured, and the VFIO mapping stays within the same QEMU
process. This does not establish a bare-metal IOMMU or GPU-reset migration result.

## Sources and immutable inputs

Exact tested receiver revisions in [yunwei37/linux](https://github.com/yunwei37/linux):

- `70872d658714b0395fc2449f176e249a0940b20a`: quarantine option and receiver.
- `26a476f9404d3ba8d46c37052a9cadd15df47055`: accept post-shutdown probe state.
- `e2dd26345ad03688ea0c8c44f6fc52cff3b5cb83`: final two-probe serial range.
- `da5b2dac1d57cd45ca7e0f4f0d51e3f24edc359b`: full-Linux source PCI experiment,
  based directly on stable `2ff600d29ee478d0a8d46ef8a58afb5e038fe692`.

Forward ports `8b0ba86fc`, `76d910cd4`, `877ea5042`, `ac2453663` were integrated
on `modelos/v6.18.57`. Tree-preserving merges make the exact tested revisions
reachable without replacing other lanes' newer source. Publication merge
`208ee80f8861d13fdfea0a614651b22af4f34536` contains both histories. Measurements
use the exact pins above; the newer integrated tree is not a separate boot sample.
Only the experimental option, small receiver, and PCI source flag are new kernel
changes. The NVIDIA driver uses the already published shutdown instrumentation
`84953c21eafc8daa24fa341caa9627a98789aaaf`; it was not modified by this experiment.

`inputs.json` records image/module/config input identities. The model/cubin are
unchanged from the earlier request-state experiment: BF16 weight image SHA256
`15f274d4434191168c6f15fa249181aec8691cec378ae066e9e8843a9b171efb`, cubin SHA256
`bcab0f48252e3bf3750ce6b078da8cf7c741622f078490265d56d9e772e3fef4`.
This one-CTA FP32-compute backend is a functional/liveness control, not the selected
high-performance engine. Reusing its already checked numerical ABI avoids mixing
GPU survival with a new kernel implementation. The mature DPS adapter was not a
committed, qualified native handoff ABI at admission; porting this thin queue to
the selected qualified backend is the next integration, not a new handwritten
numerical optimization. See the [megakernel lane](../../../../../../docs/megakernel/README.md).

## Reproduction

First prepare the full-Linux producer, frozen Qwen files, reference libraries and
`request-state/payload.ext4` as in the parent report / `build-producer.sh` and
`pack-gpu.sh`. All producer libraries and filesystems remain in the old Linux.
In the lane's private trees, check out the exact receiver and source pins above;
do not change another lane's Linux checkout. `resident-source-build.sh` merges
the source fragment and builds at `-j4`; `LOCALVERSION=` and disabled automatic
local version preserve the existing stock modules' `6.18.57` vermagic. Then:

```sh
bash serve/gpu-kexec/resident-source-build.sh
bash serve/gpu-kexec/resident-build.sh
result=/workspaces/kexec/resident-repro-$(date -u +%Y%m%dT%H%M%SZ)
python3 serve/gpu-kexec/resident-run.py cpu --output "$result/cpu-final"
python3 serve/gpu-kexec/resident-run.py cpu --corrupt --output "$result/cpu-corrupt-final"
for i in 1 2 3; do
 python3 serve/gpu-kexec/resident-run.py continuous --output "$result/continuous-$i"
done
# Expected negative continuation results (exit 1); retain their JSON/logs.
python3 serve/gpu-kexec/resident-run.py gap --output "$result/gap-control" || test $? = 1
python3 serve/gpu-kexec/resident-run.py teardown --output "$result/teardown-control" || test $? = 1
python3 serve/gpu-kexec/resident-analyze.py "$result" > "$result/summary.json"
```

Every GPU invocation automatically re-execs under `flock /workspaces/gpu.lock`;
each releases the lock after guest exit and vendor check. GPU guests use 16 GiB,
four CPUs, KVM, the previously assigned four VFIO functions and read-only disks;
CPU setup tests use 4 GiB and no VFIO device. The controller bounds a guest at
420 seconds and stops subsequent own GPU work if vendor becomes `0xffff`.

Final commands use valid 6.18.57 syntax `kho_scratch=512M,512M,0` for GPU and
`512M,0,0` for CPU. Initial `1G`/`512M` forms were malformed and used the kernel's
default scratch calculation; original logs/commands are retained. This does not
invalidate their byte checks, but those runs cannot be described as fixed-size
scratch tests. The report uses actual logged sizes, not the ignored parameter.

## Recorded results (2026-11-02 UTC)

Three independent final-image guests produced 24/24 new continuation tokens,
each matching the existing HF FP32 reference (indices 8 through 15). Both
same-image negative controls validated all old sampled RAM but lost GPU progress
at the source pre-jump probe. All seven GPU guests, including the two initial
negative explorations, exited with vendor `0x10de`. Six CPU-only setup/control
guests also exited normally. No own guest is retained.

| Final cell | Source probe after IRQ mask | Probe after device shutdown | Receiver result |
|---|---|---|---|
| Keep NVIDIA + keep PCI master, n=3 | ack34, correct16566 | ack35, correct16566 | 8/8 new IDs in each guest |
| Keep NVIDIA, allow PCI master clear, n=1 | ack34, correct16566 | command35 / ack34, timeout | no new token |
| Normal NVIDIA shutdown + keep PCI master, n=1 | ack34, correct16566 | command35 / ack34, timeout | no new token |

The clear-master control restores bus mastering immediately in the source
syscore callback, but still gets no ack within five seconds; merely restoring
the bit later is insufficient in this setup. The positive path never clears
it. This locates the tested failure before the new kernel, rather than at
ModelOS's old fresh-RM/WPR2 guard. It does not identify a specific GSP/channel
fault code or establish that recovery is impossible by another method.

| Run | kexec marker to first new token (s) | Full pause to first new token (s) |
|---|---:|---:|
| continuous-1 | 2.410171 | 3.714728 |
| continuous-2 | 2.417688 | 3.525028 |
| continuous-3 | 2.510257 | 3.815370 |
| Median | 2.417688 | 3.714728 |

Full-pause range: 3.525028–3.815370 s, 100 ms polling. These samples
are below five seconds at this instrumented functional boundary, which includes
two repeated GPU probe steps. This is not the complete design's external request
or reclaimable service boundary and is not a best-OS performance acceptance.

Final GPU scratch is exactly 1,073,741,824 bytes; quarantine is
16,099,483,648 bytes (about 14.994 GiB) of the 16 GiB guest. The new kernel reports
709,680 KiB available after its own early allocations in the first final run.
All 4096 old sample pages and the live queue survive. CPU final scratch is 512 MiB;
the final single-bit-corruption control reports exactly one bad sample and rejects
before GPU use. Earlier malformed scratch requests and first negative attempts
remain in `keep-1/`, `probe-1/`, and the CPU setup logs, outside the final matched
GPU cells; they are not dropped from the archive.

With PCI/MTRR/PAT held identical, the resident option changes the measured
`size` text+data+bss sum from 5,594,456 to 5,595,102 bytes (+646); both `bzImage`
files are 734,208 bytes (717 KiB). Padding hides most init-code growth, so the net
ELF delta is not a literal sum of source functions. The receiver has no NVIDIA
driver/firmware image; the inherited GPU work is why a fresh RM is unnecessary.
This small image and its large retained RAM cost must be reported together.

`summary.json` validates the token arrays, same final inputs, source/receiver
probes, privilege/mm evidence, CPU corruption rejection, and vendor/exit status.
All raw serial logs and JSON results are committed; SHA256 identities are in
`raw-sha256.json` and `inputs.json`. No statistical speedup over the prior K1 or
Linux reconstruction measurements is inferred across those different paths.

## Interpretation and limits

The causal controls use the same final source image, receiver, initramfs, model,
queue ABI and instrumentation, changing only the PCI-master / NVIDIA-shutdown
flags. The source-after-mask probe distinguishes mask effects from shutdown.
Negative probe samples remain failed continuation attempts, not correctness
passes. Their pending probe can still be retried by the diagnostic receiver;
that is not a safe admission/reclamation protocol and is not used to infer a
successful ownership transfer. The decisive negative observation is already in
the source before jumping to ModelOS.

This is a C2 execution-continuity mechanism, not complete C2 service acceptance,
an optimized backend benchmark, or a best-Linux/best-OS C1 speedup. The target has
no init process execution, no initramfs, no userspace mm, and executes at CPL 0;
the old full stack is used only to prepare the live GPU job. RAM quarantine is
intentionally expensive. First-token time excludes booting/preparing the initial
full Linux; full pause starts when that source stops issuing new logical work.
Host timestamps use 100 ms serial-marker polling, so small differences and ratios
are not precise. Three repetitions are functional evidence, not tail-latency or
statistical performance claims. No requests are admitted over the TCP gateway in
this test. All resources are released by QEMU exit, not by a ModelOS RM lifecycle.

Next: bring the same data-plane handoff to the selected optimized backend and an
explicit ownership/epoch ABI; then account for DMA/IOMMU/interrupt state, import
or reconstruct only the required RM control state, drain/cancel, and prove
reclamation across repeated handoffs. Only then compare against equally tuned
Linux on the same backend and external request boundary. The older K1 data-only
reconstruction remains the path with clean RM release; live continuity adds a
different, constrained capability rather than replacing that result.

## Shared-checkout publication provenance

The complete measured kexec artifact set was staged only under this lane's paths.
While its raw-serial whitespace check was still running, concurrent L2 commit
`544b171` included that shared index alongside L2's changes. That commit is
already published; its history was preserved. This lane's follow-up records
the provenance rather than rewriting or splitting a published commit. Every
archived log/config blob in `544b171` was checked against `raw-sha256.json`.
The raw CRLF serial captures were kept byte-identical; source/document checks
exclude `*.log`. The receiver/PCI changes are separately published in the Linux
fork commits listed above. No protected design/operator files were changed.
