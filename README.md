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
Captured kernel-node Graphs, ordinary GPU fixtures and the DPS whole-request
engine run under ModelOS. The clean-public fast TCP profile checks 13,784
outputs, with measured throughput and SLO tails. DPS qualifies its original
six-case numerical contract and has same-cubin OS controls, but a broader-input
witness rejects direct service substitution. These results establish bounded
functionality and engine progress; best-system performance and production
lifecycle acceptance remain open ([TCP results](docs/gpu-serve/l1.md#final-clean-public-source-verification),
[DPS port](docs/megakernel/native.md),
[broader-input rejection](docs/gpu-serve/l1.md#mature-backend-substitution-new-input-rejection)).

The [current evaluation scope](docs/design.md#where-a-win-can-come-from-and-what-counts-as-an-os-win-quote-46)
accounts for arithmetic, copies, launch/submission, scheduling, TCP/request
handling and allocation. It separates better-kernel gains from OS gains with
same-kernel/same-engine controls, and includes prefill-heavy, concurrent/mixed
and CPU-offload workloads. These directions do not establish measured wins. The adopted
[execution-engine choice](docs/design.md#0-performance-focus-quote-41-2026-11-01)
selects qualified DPS as the reference engine, with a standard fast-kernel Graph
path as an alternative. Hand-written kernels remain functional and size controls;
production-kernel reuse requires upstream licenses and exact binary provenance.

## Current status

This is an early research system, not a production runtime. The following
records describe completed runs; they do not imply a service is currently up.

| Track | Recorded result and boundary | Evidence |
| --- | --- | --- |
| Kernel trimming | Latest source removes Generic Netlink consumers/framework, ACPI userspace events and socket diagnostics: 23 core patches / 24 with KHO. C/Rust remain 623,616 bytes; trim CPU TCP is 939,008 bytes. Kernel TCP/cache, page-pool and thermal/notifier consumers remain. No throughput benefit or dedicated GPU NVTEST PASS is inferred. | [Current checkpoint](docs/kernel-trim/README.md#current-checkpoint-generic-netlink-consumers-acpi-events-and-diagnostics), [sizes/hashes](docs/kernel-trim/genl/summary.json), [consumer report](docs/kernel-trim/genl.md) |
| CPU serving | Trim-owned latest-source TCP checks 320/320 tokens, concurrency/cancel and 115/115 releases. Latest published independent full suite fails before serving compilation on a source/pin mismatch; its unit/kernel checks pass. The committed source fix passes the unchanged official unit/integration suites in a private sandbox; post-fix full kernel/CPU-suite acceptance is pending. Historical four-symbol failures remain resolved at their accepted pins. | [Trim runtime](docs/kernel-trim/genl/framework/serve-client.json), [Published failure](docs/test-results/2026-11-01-052518Z-3081974/summary.md), [source fix and official integration PASS](docs/gpu-serve/l1.md#canonical-cpu-service-source-sync-official-integration-rerun) |
| GPU reference | An ordinary Linux guest with the full NVIDIA stack passes a checked RTX 5090 cubin computation. This validates the reference environment, not ModelOS GPU inference. | [Report](docs/gpu-serve/README.md), [result](docs/gpu-serve/reference-result.json), [console](docs/gpu-serve/reference-boot.log) |
| L1 GPU replay and TCP | Clean public fast image releases 302/302 requests and checks 13,784 outputs, concurrency/cancel and reuse. Warm 128/128 B1 is 192.15–192.36 output tok/s including gateway/TCP/drain. Four-stream SLO goodput is 233.11–272.27 tok/s; TTFT/ITL tails miss the declared limits. No production or OS-speedup qualification follows. Earlier 320/320 and symbolic replay remain accepted at their pins. | [Public-image results and SLO](docs/gpu-serve/l1.md#final-clean-public-source-verification), [checked counters](docs/gpu-serve/l1-throughput-tcp-fast-final-public-checked.json), [complete requests](docs/gpu-serve/l1-throughput-tcp-fast-final-public-acceptance.json) |
| CUDA Graph subset | Captured three-node graphs execute in a kernel-only guest: the arithmetic smoke checks 96 words and Qwen checks 320/320 tokens over 441 graph launches. This does not establish a generic CUDA Graph ABI, device-side graph launch or an optimized launch winner. Exact image/ELF/config retention for the earlier three-node/smoke acceptances remains an open audit finding. | [Artifact-retention audit](docs/audit/2026-11-01-graph-pat.md#findings-and-exact-handoffs), [Native graph report](docs/gpu-serve/l1.md#captured-cuda-graph-kernel-only-execution-passed), [independent graph check](docs/gpu-serve/l1-launch-graph-checked.json) |
| Native launch controls | 120 checked fixed-position Qwen decode samples compare four native launch mechanisms. Graph-aware persistent and persistent tie; code generation, unlocked clocks and timing-clock skew limit attribution. Device-side CUDA Graph passes on stock Linux but is rejected by the native loader before submission. | [Measured controls and boundaries](docs/gpu-serve/l1.md#matched-launch-measurements-quote-45-step-2), [native device-graph status](docs/gpu-serve/l1-device-graph-status.json) |
| Ordinary GPU kernel fixtures | WMMA BF16 GEMM, tiled online-softmax attention and overlapping streams pass bounded output checks; the corrected five-node chain now passes. Paged-KV code executes, but audit A18 finds the oracle cannot distinguish wrong page selection, so mapping qualification remains open. These fixtures do not establish production-kernel performance. | [Fixture report](docs/gpu-serve/l1.md#ordinary-performance-kernels-quote-45-step-3), [independent audit and A18](docs/audit/2026-11-01-optim-cpu.md) |
| Historical multi-CTA decoder | Graph and persistent modes each pass 448 tokens, including a 128/128 request: 896/896 total. Finite Graph is preferred in this bounded run. Its 7.980 output tokens/s at 128/128 is far below the 757.306 tuned-Linux target; arithmetic, prefill and protocol differ, so this is not OS attribution or SLO acceptance. | [Decoder acceptance and comparison](docs/gpu-serve/l1.md#multi-cta-decoder-and-measured-selection-quote-45-step-4), [checked measurements](docs/gpu-serve/l1-parallel-measurements.json) |
| Same-arithmetic throughput control | The original slow body reproduces on both OSes. The optimized selected cubin passes 448 stock-CUDA outputs with 5.040-ms mean decode; the native random-input matrix is about 5.01 ms/step. Input sets differ. Whole-path TCP/SLO is now measured, while a matched strongest-engine OS advantage remains unproved. | [Public TCP and identical-cubin control](docs/gpu-serve/l1.md#final-clean-public-source-verification), [stock receipt](docs/gpu-serve/l1-throughput-selected-pool-reference-result.json) |
| DPS whole-request engine | Original Linux engine qualifies at 511.241 tok/s; port-compatible identical cubin checks 1,792 outputs on each OS at 357.607/360.061 tok/s. The +0.686% observation does not establish OS causality. A new broader-input witness rejects this pinned cubin for service substitution; its precision/engine cause is unresolved. | [Native qualification and pair](docs/megakernel/native.md), [broader-input witness](docs/gpu-serve/l1.md#mature-backend-substitution-new-input-rejection) |
| L2 GSP/MMIO replay | Composed direct doorbell/FECS/VA ownership and a reduced firmware profile pass fixed cubin, watchdog 2D and root cleanup. Latest profile retains 101 ResourceServer creations / 21 classes, 62 function-103 allocations and 2,959,999 named RM text bytes (10.83% reduction). Firmware selection separately saves 16,674,816 compressed bytes. Actual dispatch census observes 18 CPU calls / 11 pairs; 47 unexecuted export wrappers are removed while metadata remains. FIFO API 17 versus wire 21 replies remains unresolved. RM-free bootstrap remains unimplemented. | [Firmware and dependency boundary](docs/gpu-serve/l2.md#firmware-profile-for-the-tested-gpu), [actual dispatch](docs/gpu-serve/l2.md#actual-cpu-dispatch-census-dispatch-census), [inventory](serve/gpu-l2/results/README.md) |
| Kexec/KHO | Reconstructed KV/cursor passes 120 successor tokens in 15 matched positive guests. Stronger Linux profile median pause is 8.167 s versus ModelOS 6.030 s at the 8-output checkpoint; every ModelOS sample still misses 5 s. Separately, a resident functional kernel continues 24 tokens and selected DPS/TMA checks 21,504 tokens (10,752 after kexec). Live data-plane continuity preserves old mappings/in-use RAM. A later buddy-free policy returns median 12.811 GiB and checks an 8-GiB arena during DPS execution; GPU/control-page ownership and reusable RM/request/job/gateway recovery remain open. | [Matched reconstruction](serve/gpu-kexec/experiments/linux-handoff/results.md), [resident continuity](serve/gpu-kexec/experiments/resident/README.md), [DPS/TMA continuity](serve/gpu-kexec/experiments/dps/README.md), [RAM reuse](serve/gpu-kexec/experiments/buddy/README.md) |
| CPU test acceptance | Latest published run `2026-11-01-052518Z-3081974` at `90197e5`: overall FAIL; unit and twenty-patch source/build/static/KVM PASS, integration FAIL at source equality before any serving ELF/guest. C/Rust test images are 644,096 bytes. Historical complete PASS `022031Z` uses seventeen patches and serving `805e7ba2`; neither qualifies the current twenty-three-patch/default-source combination. Post-fix retry remains unpublished. | [Latest failed suite](docs/test-results/2026-11-01-052518Z-3081974/summary.md), [source/no-guest proof](docs/test-results/2026-11-01-052518Z-3081974/source-provenance.json), [prior complete PASS](docs/test-results/2026-11-01-022031Z-2705975/summary.md) |
| Performance controls | Exact-flags stock SGLang measures 759.01 tok/s at 128/128 B1 and 179.52 at 64/1 B1, but its unchanged BF16 engine passes only 2/5 strict CPU/FP32 short streams. All 512 tested long-case IDs match. Performance quality and strict numerical qualification remain distinct; native copied-kernel Qwen acceptance is pending. Existing Linux sweeps and diagnostic profiles retain their own gates. | [Measured baseline and numerical failure](docs/kernels/BASELINE.md), [production-kernel provenance](docs/kernels/PROVENANCE.md), [historical controls](docs/perf/README.md) |
| Engineering audit | Independent CPU publication, receive-slot exhaustion, DPS continuity and L2 firmware/source checks are recorded. Audit A10 flags stale root status; this update reconciles it without closing the owner finding. A02 source-binding failure has a subsequent official unit/integration PASS; fresh full-suite acceptance remains pending. Final-public vmlinux is unavailable after cache loss; its earlier hash/audit remain recorded. Paged-KV oracle, section labels, script/source bindings and capture-metadata ambiguity (A21) remain open. | [Audit findings](docs/audit/README.md#current-findings), [latest frozen audit](docs/audit/2026-11-01-throughput-numerics.md), [repo repair scope](docs/repo-layout.md#navigation-and-artifact-audit) |
| Research | The literature snapshot is retained. DPS is selected for bounded optimization; stock static scheduling reaches 585.071 tok/s (1.1445x over 511.2) with unchanged arithmetic, below the 1.3x target. Its new native pair, broader-input eligibility, best-system OS advantage, NVFP4/offload and training remain open; isolation is deferred. | [Research snapshot](docs/research/README.md), [DPS tuning ledger](docs/megakernel/optimization/README.md), [backend qualification](docs/megakernel/README.md) |

The original [design proposal](docs/proposals/design-draft.md) is retained as
provenance for the coordinator-adopted [design](docs/design.md). Its original
status snapshot may precede later results; use the evidence-linked track
reports above for current acceptance.

## Evidence and results

| Demonstration | One evidence entrypoint |
| --- | --- |
| Kernel-only C/Rust boot; latest trim CPU bzImages are 623,616 bytes, with source/ELF checks | [Trim size and acceptance record](docs/kernel-trim/genl/summary.json) |
| CPU Qwen3-0.6B serving, 320 reference tokens, concurrency/cancellation and reclamation on the latest trim checkpoint | [Trim CPU runtime record](docs/kernel-trim/genl/framework/serve-client.json) |
| GPU bring-up replay and TCP Qwen3: 320/320 tokens, concurrency/cancel and checked request release | [Independent GPU TCP check](docs/gpu-serve/l1-tcp-checked.json) |
| Multi-CTA Qwen decoder under ModelOS: Graph/persistent 896/896 reference tokens | [Checked decoder measurements](docs/gpu-serve/l1-parallel-measurements.json) |
| Single-request GPU KV/cursor restore across K1: 96 checked successor tokens; no live-context adoption | [Request-state continuation](serve/gpu-kexec/experiments/request-state/results.md) |
| Clean-public fast GPU TCP image: 302 requests, 13,784 checked outputs and measured SLO tails | [Public TCP acceptance](docs/gpu-serve/l1.md#final-clean-public-source-verification) |
| DPS/TMA live data-plane through kexec: 21,504 comparisons, including 10,752 after handoff; quarantined lifecycle | [Selected-backend continuity](serve/gpu-kexec/experiments/dps/README.md) |
| Source-free RAM reuse across kexec: median 12.811 GiB returned; 8-GiB arena intact during DPS requests, with fail-closed controls | [RAM capacity experiment](serve/gpu-kexec/experiments/buddy/README.md) |
| g485 GPU/audio/Thunderbolt passthrough setup exercised by a checked stock guest | [Assignment and reference manifest](docs/gpu-serve/reference-result.json) |
| Latest CPU full suite: unit/kernel PASS, integration publication FAIL before runtime; source fix awaits fresh acceptance | [CPU result and owner handoff](docs/test-results/2026-11-01-052518Z-3081974/summary.md) |

## Repository layout

```text
docs/                   documentation index, design and evidence
  kernel-trim/          trimming reports and recorded measurements
  minimal-serve/        CPU serving report and evidence
  gpu-serve/            stock GPU reference and GPU-path reports
  megakernel/           DPS/framework qualification, native port and tuning
  kernels/              production-kernel provenance and baseline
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
[latest published full CPU suite](docs/test-results/2026-11-01-052518Z-3081974/summary.md)
fails the source-equality gate before serving compilation. The subsequent
[source synchronization](https://github.com/yunwei37/modelos/commit/9483b042113e75e276a41d6a83329680269fa198)
has since passed the [official unit/integration sandbox](docs/gpu-serve/l1.md#canonical-cpu-service-source-sync-official-integration-rerun); fresh full-suite acceptance remains pending. The
[prior complete PASS](docs/test-results/2026-11-01-022031Z-2705975/summary.md),
[ENOSPC failure](docs/test-results/2026-11-01-215247Z-1647057/summary.md) and
pre-rebase static failures remain separate historical records. These documentation
changes do not constitute a new CPU/GPU test run.

For GPU work, start with the
[stock reference guide](docs/gpu-serve/README.md#reproduce-the-reference).
The GPU TCP path has its own [build and acceptance recipe](docs/gpu-serve/l1.md#in-guest-tcp-with-replayed-gpu-bring-up),
alongside the earlier [Qwen validation recipe](docs/gpu-serve/l1.md#reproduce-qwen).
GPU guests belong in the VFIO Workspace and share `/workspaces/gpu.lock`.
The accepted protocol is a bounded test service with no production authentication
or complete fault recovery. Performance qualification, broader model/context
coverage and end-to-end ModelOS graph/hybrid comparisons remain open. The
[fast TCP recipe](serve/gpu-l1/throughput/README.md),
[DPS native recipe](serve/megakernel/README.md) and
[production-kernel guide](docs/kernels/README.md) have their own numerical,
artifact and lifecycle prerequisites. Use the separate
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
their publication does not assign a license to this repository. Copied production
kernels retain their upstream notices and package-specific licenses under
`serve/kernels/upstream/`; see [provenance](docs/kernels/PROVENANCE.md).
