# ModelOS

ModelOS is a research prototype of a **model-specialized operating system**.
It starts from Linux source and aims to make model instances, inference
requests and training jobs the objects that own machine resources, replacing
the usual general-purpose OS plus model-serving runtime stack.

The target service runs in ring 0 in one privileged address space, without
user processes, POSIX or per-process virtual memory. Hardware page tables,
interrupts, physical memory allocation and driver mechanisms remain as needed.
The design calls for load-time compilation with a mature megakernel backend,
a Rust core and direct submission through a modified NVIDIA driver, without
libcuda or CUDA user space in ModelOS. These are design goals; the current
CPU prototype and GPU experiments below implement only parts of them.

Read the [design](docs/design.md), the governing
[operator instructions](docs/user-instruction.md), and the
[documentation index](docs/README.md).

The current goal is best-in-class performance with a significant advantage
over existing systems; isolation is deferred under the
[performance-first design](docs/design.md#0-performance-focus-quote-41-2026-11-01).
A matched performance advantage has not yet been demonstrated.
Captured kernel-node Graphs and ordinary GPU fixtures run under ModelOS. The
new 170-CTA decoder passes 896 reference tokens across Graph and persistent
modes; finite Graph is faster under the recorded conditions. The earlier
one-warp resident variants tied. The new decoder still trails tuned Linux
serving substantially and does not replace the TCP consumer; optimized-backend
and end-to-end acceptance remain open ([measured selection](docs/gpu-serve/l1.md#multi-cta-decoder-and-measured-selection-quote-45-step-4)).

The [current evaluation scope](docs/design.md#where-a-win-can-come-from-and-what-counts-as-an-os-win-quote-46)
accounts for arithmetic, copies, launch/submission, scheduling, TCP/request
handling and allocation. It separates better-kernel gains from OS gains with
same-kernel/same-engine controls, and includes prefill-heavy, concurrent/mixed
and CPU-offload workloads. These directions do not establish measured wins. The adopted
[execution-engine choice](docs/design.md#0-performance-focus-quote-41-2026-11-01)
prefers a qualified mature megakernel framework, or a standard fast-kernel set
under CUDA Graph; hand-written kernels remain functional and size controls.

## Current status

This is an early research system, not a production runtime. The following
records describe completed runs; they do not imply a service is currently up.

| Track | Recorded result and boundary | Evidence |
| --- | --- | --- |
| Kernel trimming | The latest checkpoint removes event/Netlink user inputs and thermal Netlink management interfaces: 15 core patches / 16 with KHO. C/Rust remain 623,616 bytes; CPU TCP is 984,064 bytes. Internal Netlink, thermal consumers and TCP remain. GPU acceptance is separate. | [Measured checkpoint](docs/kernel-trim/README.md#current-checkpoint-event-input-and-thermal-management-removal), [sizes and hashes](docs/kernel-trim/events/summary.json), [consumer classification](docs/kernel-trim/events.md) |
| CPU serving | The latest trim-owned TCP run checks 320/320 tokens, concurrency/cancellation and 115/115 request releases at 984,064 image bytes. The latest published independent full suite also passes the fifteen-patch export at its own recorded pins. The former four-symbol static failure is resolved. | [Trim TCP result](docs/kernel-trim/events/control/serve-client.json), [Latest complete suite](docs/test-results/2026-11-01-002819Z-2312034/summary.md), [source freshness](docs/test-results/2026-11-01-002819Z-2312034/source-provenance.json) |
| GPU reference | An ordinary Linux guest with the full NVIDIA stack passes a checked RTX 5090 cubin computation. This validates the reference environment, not ModelOS GPU inference. | [Report](docs/gpu-serve/README.md), [result](docs/gpu-serve/reference-result.json), [console](docs/gpu-serve/reference-boot.log) |
| L1 GPU replay and TCP | Kernel-only GPU TCP serving passes five 64-token comparisons, four concurrent streams plus cancellation, 115/115 request releases and checked drain/RM free. Earlier symbolic resource replay also passes two guest layouts. These are bounded functional tests, not a general CUDA ABI or performance qualification. | [GPU TCP acceptance](docs/gpu-serve/l1.md#tcp-acceptance-and-remaining-work), [independent check](docs/gpu-serve/l1-tcp-checked.json), [replay matrix](docs/gpu-serve/l1-replay-matrix.json) |
| CUDA Graph subset | Captured three-node graphs execute in a kernel-only guest: the arithmetic smoke checks 96 words and Qwen checks 320/320 tokens over 441 graph launches. This does not establish a generic CUDA Graph ABI, device-side graph launch or an optimized launch winner. Exact image/ELF/config retention for the earlier three-node/smoke acceptances remains an open audit finding. | [Artifact-retention audit](docs/audit/2026-11-01-graph-pat.md#findings-and-exact-handoffs), [Native graph report](docs/gpu-serve/l1.md#captured-cuda-graph-kernel-only-execution-passed), [independent graph check](docs/gpu-serve/l1-launch-graph-checked.json) |
| Native launch controls | 120 checked fixed-position Qwen decode samples compare four native launch mechanisms. Graph-aware persistent and persistent tie; code generation, unlocked clocks and timing-clock skew limit attribution. Device-side CUDA Graph passes on stock Linux but is rejected by the native loader before submission. | [Measured controls and boundaries](docs/gpu-serve/l1.md#matched-launch-measurements-quote-45-step-2), [native device-graph status](docs/gpu-serve/l1-device-graph-status.json) |
| Ordinary GPU kernel fixtures | WMMA BF16 GEMM, tiled online-softmax attention and overlapping streams pass bounded output checks; the corrected five-node chain now passes. Paged-KV code executes, but audit A18 finds the oracle cannot distinguish wrong page selection, so mapping qualification remains open. These fixtures do not establish production-kernel performance. | [Fixture report](docs/gpu-serve/l1.md#ordinary-performance-kernels-quote-45-step-3), [independent audit and A18](docs/audit/2026-11-01-optim-cpu.md) |
| Multi-CTA model decoder | Graph and persistent modes each pass 448 tokens, including a 128/128 request: 896/896 total. Finite Graph is preferred in this bounded run. Its 7.980 output tokens/s at 128/128 is far below the 757.306 tuned-Linux target; arithmetic, prefill and protocol differ, so this is not OS attribution or SLO acceptance. | [Decoder acceptance and comparison](docs/gpu-serve/l1.md#multi-cta-decoder-and-measured-selection-quote-45-step-4), [checked measurements](docs/gpu-serve/l1-parallel-measurements.json) |
| Same-arithmetic throughput control | Stock CUDA passes the same 448 outputs/696 steps. Its 128/128 GPU decode body is 91.963 ms versus ModelOS 91.516 ms; unlocked clocks and one pass do not qualify an OS speedup. The old ModelOS loop omitted TCP. Whole-path HTTP/SSE workloads and goldens are prepared; their serving results remain unmeasured. | [Control and protocol](docs/gpu-serve/l1.md#throughput-recovery-whole-path-protocol-and-same-arithmetic-control), [checked decomposition](docs/gpu-serve/l1-throughput-baseline.json) |
| L2 GSP/MMIO replay | CPU graphics class removal and public-pin cold replay pass. A direct BAR0 doorbell variant replaces C661 and uses 102 CPU instances; a separate explicit-FECS variant uses 103. Both pass cubin, watchdog 2D and root free with 64 GSP allocations. They are not yet combined; RM bootstrap, GPU memory/page tables and context lifetime remain. | [Independent doorbell/FECS results](docs/gpu-serve/l2.md#continuation-direct-doorbell-and-explicit-fecs-ownership), [remaining dependencies](docs/gpu-serve/l2.md#reproduction-and-remaining-dependency-boundary), [artifact inventory](serve/gpu-l2/results/README.md) |
| Kexec/KHO | K1 now restores actual GPU-generated KV/cursor after normal context teardown: 12 guests check 96 successor tokens, and corrupted state rejects. Full pause medians are 6.024/6.234 s, above the 5-s target; optimized-backend/gateway qualification remains open. K2 live-context adoption still fails. Corrected PAT controls invalidate the old cold-copy advantage. | [Request-state acceptance](docs/gpu-serve/kexec.md#actual-request-state-continuation-through-k1), [complete-pause results](serve/gpu-kexec/experiments/request-state/results.md), [cache controls](docs/gpu-serve/kexec.md#cache-state-attribution-and-corrected-gpu-default) |
| CPU test acceptance | Full run `2026-11-01-002819Z-2312034`: **PASS** for unit, fifteen-patch C/Rust source/build/static/KVM and serving static/runtime checks at project `5529a4d`, serving source `805e7ba2`. Test-series CPU images are 644,096 bytes; serving is 1,057,792 bytes. The reconstructed fifteen-patch source tree matches the trim record. Exact source/build hashes remain distinct from trim full-fork measurements. Earlier failures are historical. | [Immutable run](docs/test-results/2026-11-01-002819Z-2312034/summary.md), [kernel checks](docs/test-results/2026-11-01-002819Z-2312034/kernel.json), [serving checks](docs/test-results/2026-11-01-002819Z-2312034/integration.json) |
| Performance controls | Tuned ordinary-Linux serving baselines and diagnostic profiles are measured. The custom Linux SM120 megakernel fails independent token checks and is excluded from eligible wins. Matched ModelOS/parallel-backend and SLO-controlled advantages are not established. | [Baseline report](docs/perf/baselines.md), [measured breakdown](docs/perf/breakdown.md), [graph controls](docs/perf/graph-controls.md) |
| Engineering audit | Independent CPU reproduction and open conformance/reproducibility findings are recorded. Historical findings retain their snapshot; Graph/launch/PAT, multi-CTA output and retained CPU/L2 evidence are independently checked, and legacy-anchor/digest findings are closed. Accepted GPU binary retention and the paged-KV oracle defect remain open alongside other owner findings. | [Audit entrypoint](docs/audit/README.md), [repo repair scope](docs/repo-layout.md#navigation-and-artifact-audit) |
| Research | The literature audit is retained. Mature optimized SM120 whole-model backend qualification, same-backend OS attribution, a demonstrated ModelOS performance advantage and production training remain open; isolation is deferred. | [Research snapshot](docs/research/README.md), [current measurements](docs/perf/README.md) |

The original [design proposal](docs/proposals/design-draft.md) is retained as
provenance for the coordinator-adopted [design](docs/design.md). Its original
status snapshot may precede later results; use the evidence-linked track
reports above for current acceptance.

## Evidence and results

| Demonstration | One evidence entrypoint |
| --- | --- |
| Kernel-only C/Rust boot; latest trim CPU bzImages are 623,616 bytes, with source/ELF checks | [Trim size and acceptance record](docs/kernel-trim/events/summary.json) |
| CPU Qwen3-0.6B serving, 320 reference tokens, concurrency/cancellation and reclamation on the latest trim checkpoint | [Trim CPU runtime record](docs/kernel-trim/events/control/serve-client.json) |
| GPU bring-up replay and TCP Qwen3: 320/320 tokens, concurrency/cancel and checked request release | [Independent GPU TCP check](docs/gpu-serve/l1-tcp-checked.json) |
| Multi-CTA Qwen decoder under ModelOS: Graph/persistent 896/896 reference tokens | [Checked decoder measurements](docs/gpu-serve/l1-parallel-measurements.json) |
| Single-request GPU KV/cursor restore across K1: 96 checked successor tokens; no live-context adoption | [Request-state continuation](serve/gpu-kexec/experiments/request-state/results.md) |
| g485 GPU/audio/Thunderbolt passthrough setup exercised by a checked stock guest | [Assignment and reference manifest](docs/gpu-serve/reference-result.json) |
| Complete CPU unit/kernel/integration retry passes, including source-deletion static audit | [CPU retry acceptance](docs/test-results/2026-11-01-002819Z-2312034/summary.md) |

## Repository layout

```text
docs/                   documentation index, design and evidence
  kernel-trim/          trimming reports and recorded measurements
  minimal-serve/        CPU serving report and evidence
  gpu-serve/            stock GPU reference and GPU-path reports
  proposals/            retained design proposal and new review proposals
  research/             literature audit, mechanisms and scoped numbers
  references/           original reference material
  test-results/         test-lane run records
  perf/                 measured controls, diagnostics and run evidence
  audit/                engineering audit reports and bounded evidence
kernel/                 source pins, configs, build/boot and audit tools
serve/                  CPU serving prototype and GPU experiments
tests/                  test-lane entrypoints
```

See the [documentation index](docs/README.md) for every document and evidence
inventory. `docs/design/` is reserved for coordinator-authored detail and is
not yet present. See
[repo-layout.md](docs/repo-layout.md) for current ownership, naming conventions
and the owner-applied migration list. Large source trees, model weights,
firmware, traces, VM disks and build outputs stay outside this repository.

## Build and boot

Run commands from `/workspaces/repository` inside the development Workspace.
The recorded environment is Debian 13 with GCC/binutils, make, flex, bison,
bc, libelf/libssl development headers, Python 3 and QEMU x86 with KVM access.
Current trim profiles also use Clang/LLVM 19; Rust builds used Rust 1.85.1
and bindgen 0.71.1. The [kernel report](docs/kernel-trim/README.md) contains
the profile-specific prerequisites and historical checkpoints.

```sh
JOBS=4 kernel/build.sh modelos-trim-cpu
BOOT_TIMEOUT=30 kernel/boot.sh modelos-trim-cpu
python3 kernel/audit-entry.py /workspaces/build/modelos-trim-cpu/vmlinux
```

For the Rust profile, use `modelos-trim-cpu-rust`. The build helper clones
missing Linux sources outside Git, checks the revision in
[`kernel/sources.env`](kernel/sources.env), and writes to
`/workspaces/build/<profile>`. Preserve an existing source checkout if its
revision differs; do not reset another lane's work to satisfy the helper.
The boot helper runs an isolated four-vCPU, 1-GiB guest without GPU, disk or
network and ends it via QMP. It does not install a host kernel.

Canonical source branches are public:

| Source | Branch | Reproducible pin |
| --- | --- | --- |
| [yunwei37/linux](https://github.com/yunwei37/linux/tree/modelos/v6.18.57) | `modelos/v6.18.57` | [sources.env](kernel/sources.env) |
| [yunwei37/open-gpu-kernel-modules](https://github.com/yunwei37/open-gpu-kernel-modules/tree/modelos/615.78.08) | `modelos/615.78.08` | [sources.env](kernel/sources.env) |

The [fork guide](kernel/patches/README.md) explains the source boundary.
Trim/driver and active serving implementations live in those forks. Tested
trim and serving pins can differ; advancing branch heads do not supersede
the immutable source and artifact hashes of a recorded run. The
CPU application has its own [source pin](serve/sources.env). Retained
`kernel/patches/serve-*` files are historical provenance; the active public-fork
builder no longer applies them.

## Serve and test

The CPU and GPU paths both have tested request-domain TCP profiles. For the
CPU quickstart below, follow the exact pinned dependencies,
model preparation, host-reference check and build in the
[minimal serving reproduction guide](docs/minimal-serve/README.md#reproduce-and-lifecycle).
It uses a separate Linux tree, a CPU Python environment and model artifacts
on the Workspace PVC. `serve/build.sh` checks the public application pin in
`serve/sources.env`; it does not reconstruct the historical local patch stack. After preparation and a successful `serve/build.sh`,
use separate terminals in the same Workspace:

```sh
# Terminal 1: keep this controller running until the guest is stopped.
python3 serve/boot.py
```

```sh
# Terminal 2: wait for SERVE_READY in /workspaces/logs/serve/boot.log.
/workspaces/venvs/serve/bin/python serve/client.py --test
/workspaces/venvs/serve/bin/python serve/client.py --prompt 'Explain what a kernel does in one sentence.' --budget 64
/workspaces/venvs/serve/bin/python serve/client.py --stop
```

Use a fresh guest for the recorded counter checks. The client connects to a
temporary Workspace-local endpoint; tokenization runs outside the guest.
This is not an OpenAI-compatible API or a deployed public service. The
[test plan](docs/test-plan.md) now defines the clean-snapshot suites and
prerequisites. Run `tests/run.sh all`, or select `unit`, `kernel` or
`integration`. Integration regenerates its reference dependency and checks
the actual image's common static audit as well as runtime behavior. The
[latest complete CPU retry](docs/test-results/2026-11-01-002819Z-2312034/summary.md) passes.
The [preceding infrastructure failure](docs/test-results/2026-11-01-215247Z-1647057/summary.md)
stopped before integration guest startup and remains a separate failed attempt.
Pre-rebase static failures also remain historical. These documentation
changes do not constitute a new CPU/GPU test run.

For GPU work, start with the
[stock reference guide](docs/gpu-serve/README.md#reproduce-the-reference).
The GPU TCP path has its own [build and acceptance recipe](docs/gpu-serve/l1.md#in-guest-tcp-with-replayed-gpu-bring-up),
alongside the earlier [Qwen validation recipe](docs/gpu-serve/l1.md#reproduce-qwen).
GPU guests belong in the VFIO Workspace and share `/workspaces/gpu.lock`.
The accepted protocol is a bounded test service with no production authentication
or complete fault recovery. Performance qualification, broader model/context
coverage and end-to-end ModelOS graph/hybrid comparisons remain open. Use the separate
[L2](docs/gpu-serve/l2.md), [kexec](docs/gpu-serve/kexec.md) and
[performance reproduction](docs/perf/reproduce.md) guides for those tracks.

## Workspaces and machines

| Environment | Role |
| --- | --- |
| `yunwei356/modelos-dev` on `lab` | Repository, CPU kernel builds and KVM tests; no assigned GPU. Checkout: `/workspaces/repository`. |
| `yunwei356/modelos-vfio` on `g485` | GPU experiments through the `vfio-dev` Coder template, with RTX 5090 and Thunderbolt passthrough resources. Serve, L2, kexec and performance lanes share the one GPU. |
| DGX Spark / GB10 machines | Planned unified-memory and later multi-node evaluation targets in the design; no ModelOS serving acceptance is claimed. |

Keep existing Workspaces, PVCs, source trees, running guests and lane owners
intact. The infrastructure operator manages host binding and recovery;
repository instructions do not authorize host changes. No credentials or
machine addresses are needed in this documentation.

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md) for the main-only workflow and
evidence rules. ModelOS is currently private and has no selected project
license. The public Linux and NVIDIA forks retain their upstream licensing;
their publication does not assign a license to this repository.
