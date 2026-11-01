# ModelOS test plan

The governing source is [user-instruction.md](user-instruction.md). This plan
tests the architectural requirements in [design.md](design.md); a passing
build, PCI enumeration, or ordinary Linux GPU launch does not establish a
working ModelOS GPU service. Historical lane reports are useful baselines,
but only a fresh run's evidence establishes that run's result.

## One command and ownership

In `yunwei356/modelos-dev`, from `/workspaces/repository` on a committed
checkout, run:

```sh
tests/run.sh                 # unit, kernel, integration; no GPU
tests/run.sh unit
tests/run.sh kernel
tests/run.sh integration     # regenerates and checks the unit/reference dependency too
```

The test lane owns this plan, `tests/`, and `docs/test-results/`. The trim
lane owns kernel source/build fixes; the serve lane owns CPU engine/domain
fixes; the GPU lanes own their device and replay acceptance. The test lane
records product failures and sends the evidence to the owner through the
repository; it fixes only its own harness.

The default Workspace root user needs mount/unshare, Git, make, GCC/binutils,
Clang/LLVM 19, Rust/bindgen and the kernel prerequisites listed in the trim
report, QEMU/KVM, and `/workspaces/venvs/serve`. The pinned CPU environment
uses Torch 2.8.0+cpu, Transformers 4.51.3, safetensors 0.5.3, numpy 2.2.6 and
huggingface-hub 0.30.2. The checkpoint cache under
`/workspaces/models/qwen3-0.6b/hf` and the Linux Git object store under
`/workspaces/src/linux` must exist. To provision an empty Workspace, follow
the existing [serve reproduction](minimal-serve/README.md#reproduce-and-lifecycle)
and [fork instructions](kernel-trim/README.md#public-fork-publication-quote-30) first.
The runner fails visibly on missing prerequisites; it does not install host
drivers or invent a replacement model/source version.

Every invocation creates a clean detached snapshot of the recorded project
commit and fresh source/build/model-output directories under
`/workspaces/build/tests/<run>/`. A private mount namespace maps that snapshot
to the existing scripts' fixed `/workspaces` paths. Existing `kernel/` and
`serve/` scripts run unchanged: their reports/config writes go to the
snapshot, preserving other lanes' working trees and VMs. The checkpoint
cache is copied, and the installed Python environment is mounted read-only.
The original model flat file, compiled kernels and prior inference results
are not reused. The Linux fork pin comes from `kernel/sources.env`; the serve
builder reconstructs its separately recorded upstream-plus-patches source.
Source downloads may be cached; compilation and model export/reference
inference are fresh. A successful run stops its serving VM through QMP.

Builds default to `JOBS=4`, allow 1 through 8, and run sequentially. CPU
kernel guests use 1 GiB and four vCPUs; the serving guest uses 4 GiB and four
vCPUs. Tests never start a GPU guest as part of `all`. Retained sandboxes
are evidence/debug artifacts, not additional Coder Workspaces or services.

## Levels and exact acceptance

| Level / suite | What runs | Required result and what it proves |
| --- | --- | --- |
| Unit / `unit` | `serve/prepare_model.py`, the unchanged C engine via `tests/engine_probe.c`, then `serve/check_host.py` | Regenerate independent HF FP32/eager reference from checkpoint revision `c1899de289a04d12100db370d81485cdf75e47ca`; checkpoint and exported flat hashes, prompts and expected tokens must match the recorded reference. All 320 greedy tokens and the one-token BOS smoke agree. |
| Engine numerics / `unit` | `tests/numerics.py` links `serve/qwen_fp.c` and includes the actual `qwen.h`; HF hooks capture each transformer layer | For the first three prompt positions, compare all 1024 hidden values after all 28 layers, at arena capacities 3, 64 and 256: 252 comparisons. Require finite/allclose outputs with absolute and relative tolerance 0.0005, exact argmax IDs, and maximum-logit absolute error at most 0.005. Record actual errors. This covers nonzero-position RoPE and KV history; it is not exhaustive numerical verification of every input or every logit. |
| Arena primitive / `unit` | Same actual header/layout and engine calls | Arena bytes equal real scratch size plus `2 * 28 * capacity * 1024 * sizeof(float)`; a 64-byte trailing canary remains intact across all layer calls at each tested capacity. No copied inference or allocator implementation. |
| Request lifecycle / `integration` | Existing real kernel domain scheduler through `serve/client.py --test` | Admission, READY/BUSY/DONE, cancellation, invalid-budget rejection, descriptor release and arena counters are observed on the real kernel. There is currently no standalone host domain-unit API: these checks are integration coverage, not a claim of isolated lifecycle unit coverage or exhaustive race/fault coverage. |
| Kernel image / `kernel` | Fresh `kernel/build.sh` for `modelos-trim-cpu` and `modelos-trim-cpu-rust`; existing `kernel/audit-entry.py`; `kernel/boot.sh` under KVM | Both images compile from the fork pin, boot without initrd/rootfs/user init, reach four workers at CPL 0 with `mm=none`, pass kthread stop/return 37, remain busy through 20 seconds, and quit via QMP at 30 seconds. Config and ELF checks remove user executable formats and user-entry/exec symbols; the existing audit additionally requires zero user GDT entries and zero syscall/sysenter/sysret/sysexit instructions. |
| Image regression / `kernel`, `integration` | Measure actual bzImage/ELF and config/image SHA256 | CPU C/Rust bzImage at most 708608 bytes (recorded 644096 + 10%, rounded up to 512 bytes); serve at most 1510503 bytes (recorded 1373184 + 10%, rounded up). Report exact bytes and hashes. A threshold violation fails the suite for owner review; thresholds are size budgets, not proof of semantic minimality or resident-memory use. |
| Serve correctness / `integration` | Fresh `serve/build.sh`, the same `kernel/audit-entry.py` used for the trim images, `serve/boot.py`, `serve/client.py --test`, QMP stop | Five prompts × 64 greedy tokens exactly equal the newly regenerated FP32 reference. All four worker contexts are CPL 0 / `mm=none`; task scans report zero user address spaces. Serve config disables initramfs and executable formats; the common entry audit requires absent user-entry/exec/user-MM symbols, zero user GDT entries and zero syscall return instructions. A static failure does not skip the independent runtime checks, but still fails integration overall. |
| Concurrency/cancellation / `integration` | Same existing acceptance client | Four simultaneous 64-token streams match exactly; a fifth cancels after at least four matching prefix tokens and before 64. Peak active domains is at least five. All arenas/descriptors/bytes return to zero and admitted equals released. Cancellation may race with already transmitted tokens. |
| Reclamation / `integration` | Same existing client's 100 additional one-token requests | After those requests, 110 admitted / 110 released cumulatively, with zero active arenas, live descriptors and requested arena bytes. After all checks, the same zero-live/balanced invariants hold and every worker has executed steps. This is domain accounting, not a general kernel-allocation leak detector. |

Static absence checks are bounded by their symbol/opcode patterns and linked
image. Together with source deletion history and runtime evidence they
support the no-user-execution claim. They do not prove that Linux task structs,
kernel page tables, internal allocators or housekeeping scheduling disappeared.
The C CPU prototype also does not establish the planned Rust/GPU architecture.

## GPU suites: GPU owners only

Run these only in `yunwei356/modelos-vfio`, on g485. The test lane does not
run them. Every suite holds `/workspaces/gpu.lock` for its device experiment,
checks the existing stop marker and current VFIO bindings, and records
before/after vendor/driver/IOMMU enumeration. No suite rebinds, resets, or
recovers the host. A vendor read of `0xffff` means stop and report for
operator recovery. Enumeration alone is not GPU compute acceptance.

```sh
tests/run.sh gpu-vfio
tests/run.sh gpu-reference
# When each owner has its acceptance command, execute it through the wrapper:
tests/run.sh gpu-l1 -- <L1-owner-command>
tests/run.sh gpu-l2 -- <L2-owner-command>
tests/run.sh gpu-k -- <K-owner-command>
```

`gpu-reference` wraps the existing preparation and Python reference runner.
The existing shell runner is not nested because it already takes the same
GPU lock. `tests/bin/qemu-system-x86_64` caps the old recipe's 8-GiB default
to 4096 MiB and four vCPUs; the actual argument vector is recorded in the
console log. This 4-GiB rerun is a new acceptance attempt, not a reuse of the
historical 8-GiB result. Builds remain at four jobs. Other GPU owner commands
must launch QEMU through PATH so the same adapter enforces the lab limits;
they must not take a nested GPU lock already held by the wrapper.

| Suite / owner | Acceptance boundary |
| --- | --- |
| `gpu-vfio` / GPU lanes | All four assigned functions (GPU, audio, two Thunderbolt functions) exist, use vfio-pci and have IOMMU groups; GPU vendor is 0x10de. This checks Workspace-visible host assignment. Guest enumeration/usable GPU is established by the reference suite. |
| `gpu-reference` / reference/L1 lane | Stock Linux guest initializes source-built 615.78.08 driver, loads precompiled sm_120 smoke cubin, launches 32 threads and checks every `3 * thread_id + 7` output (first 7, last 100); guest exit 0 and healthy post-exit GPU vendor. This explicitly uses guest user space/libcuda and proves only the reference. |
| `gpu-l1` / L1 lane | Per design §8 and [the L1 report](gpu-serve/l1.md): raw ioctl/mmap/submission-memory recording; symbolic handles/addresses; tested trace reduction; fresh kernel-only replay through built-in RM without ioctl/libcuda; checked cubin output/completion; persistent request queue; Qwen decode token comparison and request buffer/cancel/reclamation checks. Each intermediate stage is separately reported; reference success cannot imply L1 acceptance. |
| `gpu-l2` / L2 lane | Per [its report](gpu-serve/l2.md): GSP RPC/MMIO and initialization memory captured and symbolized, dynamic responses handled; first require standalone guest replay without nvidia.ko and checked 32-word GPU output/completion, then fresh kernel-only ModelOS integration, persistent workload/token correctness and resource reclamation. Record capture gaps, dropped events, firmware/driver/VBIOS/trace hashes, linked RM removal and literal failures; compiled replay code is not acceptance. |
| `gpu-k` / K lane | Per design §8 and [its report](gpu-serve/kexec.md): stock Linux prepares the device/model, then actually kexecs into kernel-only ModelOS. Treat stock-to-stock RAM/KHO continuity as a prerequisite only. Report K1 shutdown/reinitialize and K2 live-GSP/context adoption independently, with exact failed stage/status where unsuccessful. Prove CPL 0/no user execution after transition, real post-kexec GPU completion/model correctness, exactly which weights/context/KV bytes survive, and teardown/error behavior. Measure first-token recovery only once GPU decoding works. One successful K variant does not pass the other. |

L1/L2/K have no unified owner executable yet. With no supplied command the
wrapper records **pending** and exits 2; it does not invent an implementation
or run the reference instead. An owner command writes its real acceptance
JSON to `$MODELOS_TEST_RESULT` with `suite`, `pass`, and nonempty `evidence`
linking the fresh raw logs, checked outputs and the owner-defined substage
results. Exit 0 alone is insufficient. The wrapper preserves that JSON and
does not turn incomplete substages into full milestone acceptance.

## Milestones and runners

| Design milestone | Required evidence | Runner / current boundary |
| --- | --- | --- |
| M0: credible kernel and GPU path | Both CPU image profiles pass clean build/static/KVM checks; literature/path decisions remain in their owning reports | Trim lane runs kernel after source changes; test lane runs the full CPU suite and records results. CPU bootstrap acceptance is distinct from the research decision. |
| CPU serving checkpoint (functional prerequisite to M1/M2) | Unit + kernel + integration all pass, including fresh reference, ring 0, 5×64, concurrent cancel and 100-request balance | Serve lane runs integration after engine/domain changes; test lane reruns all for an acceptance snapshot. This C/CPU checkpoint is not the design's Rust + mature GPU megakernel M1 or M2. |
| M1: Linux Core/backend service and baseline | Same model/backend, real batching/cancel/streaming, validated correctness and reproducible Linux configuration | Runtime/GPU owner plus test lane; pending until that implementation exists. |
| M2: same Core/backend under ModelOS | GPU reference plus the chosen L1/L2/K path's real kernel-only compute and serving acceptance; CPU/domain checks still pass; same-backend comparison protocol below | GPU owners execute device suites in modelos-vfio. A built-in driver or stock guest smoke alone cannot pass M2. |
| M3: KHO preservation and protection | Byte/object integrity across real kexec, recovery time, adversarial cross-request memory checks and fault injection with checked outcomes | K/runtime owners implement and run; no present CPU success implies C2/C3. |
| M4: training, failover, soak | Real training-domain workloads, four-Spark failover and prolonged load with bounded admission, cancellation, error recovery and no resource growth | Training/fleet owners run on the declared hardware; pending. |

## Performance protocol (later; no current performance acceptance)

Functional rates emitted by the existing client include prefill and TCP,
exclude model loading/boot/tokenization, and come from a shared host. They
are diagnostic observations only. Do not interpret them as an OS speedup.

Before measuring design claims, freeze hardware/firmware, model/tokenizer and
precision, prompts/arrival trace, context/output distributions, batch/admission
policy, SLO and failure accounting. Compare tuned Linux (isolcpus, nohz_full,
SCHED_FIFO/cgroups as appropriate) and **Linux with the same Core and the
same backend/megakernel** against ModelOS. Keep weights, kernels, math mode,
request load and usable device memory equal, and report any differences.
Measure warmup separately, repeat independent runs, randomize comparison
order, retain raw timestamps and report spread/confidence intervals. Record
TTFT, inter-token latency, P50/P95/P99, throughput, goodput at the same SLO,
CPU/device utilization, resident/model/KV memory, admission failures and
cancellations. Separate loading, steady state, interference, restart and
kexec recovery; use ablations to isolate the OS contribution from backend
fusion. Run on declared hardware with interference/power/thermal state
controlled or recorded. Select repetition counts and SLOs before examining
outcomes. No threshold or performance result is claimed by this harness.

## Result format and failure handling

`docs/test-results/<LA-date>-<suite>.json` is the latest dated result;
`<date>-<suite>.md` is its short summary. Each timestamped run directory
retains immutable per-run JSON, command/build/client/serial logs, fresh
reference, numerics, hashes, counters and summary. Large logs use `.log.gz`.
`run.json` records the exact project/source pins, Workspace identity,
resource limits and elapsed results; each suite is pass/fail, never inferred
from old reports. GPU suites additionally support pending (exit 2).

If compilation or a product assertion fails, preserve the full log and
literal failure, name the owning lane and leave its code alone. If a wrapper
misreads a marker/path or handles its own lifecycle incorrectly, fix the
harness and rerun the affected suite, retaining the failed attempt. Missing
tools, access or pinned inputs are prerequisite failures, not product
acceptance. Do not silently skip failures. Review actual JSON and raw logs
before declaring a milestone accepted.
