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
engine run under ModelOS. The latest clean-public TCP profile checks 13,852
outputs, with every observed request meeting its declared warm-session SLO. Optimized DPS passes its
six-case numerical contract and a same-cubin OS pair. A broader-input witness
rejects an earlier DPS cubin; the optimized variant still needs qualification on
the actual serving corpus. These results establish bounded
functionality and engine progress; best-system performance and production
lifecycle acceptance remain open ([TCP results](docs/gpu-serve/l1.md#final-d6deb5692-public-image-and-tcp-acceptance),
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
| CPU serving | Latest independent full suite passes the 23-patch export and serving d6deb5692: exact source binding, static checks, 320 tokens, four concurrent streams/cancel and 115/115 releases. Test-series C/Rust images are 644,096 bytes; serving is 1,008,640 bytes. Trim full-fork sizes are separate. Prior source-publication/static/storage failures retain their verdicts. | [Latest full PASS](docs/test-results/2026-11-01-061439Z-3240235/summary.md), [source/runtime proof](docs/test-results/2026-11-01-061439Z-3240235/source-provenance.json), [trim runtime](docs/kernel-trim/genl/framework/serve-client.json) |
| GPU reference | An ordinary Linux guest with the full NVIDIA stack passes a checked RTX 5090 cubin computation. This validates the reference environment, not ModelOS GPU inference. | [Report](docs/gpu-serve/README.md), [result](docs/gpu-serve/reference-result.json), [console](docs/gpu-serve/reference-boot.log) |
| L1 GPU replay and TCP | Clean public d6deb5692 image releases 304/304 requests and checks 13,852 outputs, including concurrency/cancel, immediate same-session reuse and arena/RM drain. Warm 128/128 B1 is 192.61–192.75 output tok/s; B4 output/SLO goodput is 328.40–333.28. All observed requests meet TTFT <=1 s and ITL <=50 ms. Three closed-loop repeats do not establish open-loop capacity, energy or an OS speedup. | [Clean-public acceptance](docs/gpu-serve/l1.md#final-d6deb5692-public-image-and-tcp-acceptance), [checked counters](docs/gpu-serve/l1-throughput-tcp-persistent-public-checked.json), [all host events](docs/gpu-serve/l1-throughput-tcp-persistent-public-acceptance.json) |
| Persistent-session TCP acceptance | Fair prefill/decode turns and four reused sessions now pass the strict public builder with no Linux patch, final static audit and actual GPU workload. The matching public CPU unit/integration sandbox and independent full CPU suite also pass. Earlier private and a2ee clean-public runs remain separate historical records; the new warm boundary excludes startup handshakes. | [Public build/runtime and protocol boundary](docs/gpu-serve/l1.md#final-d6deb5692-public-image-and-tcp-acceptance), [full CPU suite](docs/test-results/2026-11-01-061439Z-3240235/summary.md) |
| CUDA Graph subset | Captured three-node graphs execute in a kernel-only guest: the arithmetic smoke checks 96 words and Qwen checks 320/320 tokens over 441 graph launches. This does not establish a generic CUDA Graph ABI, device-side graph launch or an optimized launch winner. Exact image/ELF/config retention for the earlier three-node/smoke acceptances remains an open audit finding. | [Artifact-retention audit](docs/audit/2026-11-01-graph-pat.md#findings-and-exact-handoffs), [Native graph report](docs/gpu-serve/l1.md#captured-cuda-graph-kernel-only-execution-passed), [independent graph check](docs/gpu-serve/l1-launch-graph-checked.json) |
| Native launch controls | 120 checked fixed-position Qwen decode samples compare four native launch mechanisms. Graph-aware persistent and persistent tie; code generation, unlocked clocks and timing-clock skew limit attribution. Device-side CUDA Graph passes on stock Linux but is rejected by the native loader before submission. | [Measured controls and boundaries](docs/gpu-serve/l1.md#matched-launch-measurements-quote-45-step-2), [native device-graph status](docs/gpu-serve/l1-device-graph-status.json) |
| Ordinary GPU kernel fixtures | WMMA BF16 GEMM, tiled online-softmax attention and overlapping streams pass bounded output checks; the corrected five-node chain now passes. Paged-KV code executes, but audit A18 finds the oracle cannot distinguish wrong page selection, so mapping qualification remains open. These fixtures do not establish production-kernel performance. | [Fixture report](docs/gpu-serve/l1.md#ordinary-performance-kernels-quote-45-step-3), [independent audit and A18](docs/audit/2026-11-01-optim-cpu.md) |
| Historical multi-CTA decoder | Graph and persistent modes each pass 448 tokens, including a 128/128 request: 896/896 total. Finite Graph is preferred in this bounded run. Its 7.980 output tokens/s at 128/128 is far below the 757.306 tuned-Linux target; arithmetic, prefill and protocol differ, so this is not OS attribution or SLO acceptance. | [Decoder acceptance and comparison](docs/gpu-serve/l1.md#multi-cta-decoder-and-measured-selection-quote-45-step-4), [checked measurements](docs/gpu-serve/l1-parallel-measurements.json) |
| Same-arithmetic throughput control | The selected final cubin passes the same 53 serving input sequences on stock CUDA: 7,920/7,920 tokens, 159 requests and 8,688 submissions. Stock/native GPU decode is 5.024/5.004 ms at 128/128 and 15.752/15.678 ms at 1024/16. This closes the prior input mismatch; stock has no TCP endpoint or B4 measurement. Sequential unlocked-clock differences do not establish OS causality. | [Exact-input body control](docs/gpu-serve/l1.md#exact-input-selected-cubin-cuda-control), [checked inputs and phases](docs/gpu-serve/l1-throughput-matched-selected-checked.json) |
| DPS whole-request engine | Static/layer-major prefill reaches 740.884 stock-Linux tok/s, 1.4493x over the original 511.2 engine. The native-compatible identical cubin passes 1,792 tokens per OS at 546.170 Linux / 550.292 ModelOS tok/s. The observed +0.755% is not causal OS evidence; the 26.3% compatibility-path cost also exists on Linux. Broader serving-corpus and TCP qualification remain open; the earlier rejection concerns a different pinned cubin. | [Completed tuning](docs/megakernel/optimization/README.md), [matched native pair](docs/megakernel/optimization/native.md), [earlier broader-input witness](docs/gpu-serve/l1.md#mature-backend-substitution-new-input-rejection) |
| L2 GSP/MMIO replay | Latest unqueried-table profile passes cubin/2D/VA/root checks after pruning 19 unused tables: 9 nonempty tables, 65 metadata rows and 11 potential CPU handlers remain. Named RM text is 2,724,087 bytes, 17.94% below native0; 82.06% remains. FIFO reply replay and optional crash-buffer removal leave 178/194 messages and 58 control opcodes. Counts are 101 ResourceServer creations / 21 classes and 62 function-103 allocations. RM-free bootstrap and fault recovery remain unimplemented. | [Latest checkpoint](docs/gpu-serve/l2.md#unlinking-unqueried-tables-unqueried-controls-latest-accepted-boundary), [remaining replay work](docs/gpu-serve/l2.md#reproduce-the-latest-checkpoint-and-the-remaining-replay-work), [inventory](serve/gpu-l2/results/README.md) |
| Kexec/KHO | Reconstructed KV/cursor passes 120 successor tokens in 15 matched positive guests. Stronger Linux profile median pause is 8.167 s versus ModelOS 6.030 s at the 8-output checkpoint; every ModelOS sample still misses 5 s. Separately, a resident functional kernel continues 24 tokens and selected DPS/TMA checks 21,504 tokens (10,752 after kexec). Live data-plane continuity preserves old mappings/in-use RAM. A later buddy-free policy returns median 12.811 GiB and checks an 8-GiB arena during DPS execution; GPU/control-page ownership and reusable RM/request/job/gateway recovery remain open. | [Matched reconstruction](serve/gpu-kexec/experiments/linux-handoff/results.md), [resident continuity](serve/gpu-kexec/experiments/resident/README.md), [DPS/TMA continuity](serve/gpu-kexec/experiments/dps/README.md), [RAM reuse](serve/gpu-kexec/experiments/buddy/README.md) |
| Selected-DPS Request continuation | Six retained request arenas continue across one planned kexec at 8/32-output boundaries without prefix replay: 1,968 genuinely resumed tokens across six positive guests. A checksum-valid inconsistent cursor rejects before submission. About 0.403 s kexec-to-console-token medians have 100-ms polling resolution. Old compatible mappings/in-use RAM remain; external recovery, reusable RM ownership and arbitrary-failure handling remain open. | [Request-state result](serve/gpu-kexec/experiments/continuation/README.md), [all sample summary](serve/gpu-kexec/experiments/continuation/summary.json) |
| CPU test acceptance | Latest complete run 2026-11-01-061439Z-3240235 at c8fdd469: unit/kernel/integration PASS. All 23 patch hashes and reconstructed tree fcc8d67c match the trim record; serving d6deb5692 passes source comparisons and static/runtime gates at 1,008,640 bytes. Later storage failure and unit-only retries are separate scopes. No GPU or performance claim follows. | [Complete PASS](docs/test-results/2026-11-01-061439Z-3240235/summary.md), [source/counters](docs/test-results/2026-11-01-061439Z-3240235/source-provenance.json), [run navigation](docs/test-results/README.md) |
| Performance controls | Stock SGLang exact-flags baseline measures 759.01 tok/s at 128/128 B1 and 179.52 at 64/1 B1, while its unchanged BF16 engine fails 3/5 strict short FP32 streams. Exact production small-copy runs natively with 96 checked words per repetition; attention fails Xid 13/timeout despite the same binary passing under stock CUDA. Composed copied-kernel Qwen serving and same-engine six-layer OS attribution remain unqualified. | [Baseline/numerics](docs/kernels/BASELINE.md), [native copy and attention results](docs/kernels/NATIVE.md), [layer-accounting limits](docs/kernels/BREAKDOWN.md) |
| Engineering audit | Independent CPU publication, receive-slot exhaustion, DPS continuity and L2 firmware/source checks are recorded. Audit A10 flags stale root status; this update reconciles it without closing the owner finding. A02 source-binding failure now has subsequent full CPU PASS at recorded twenty-three-patch/d6deb5692 inputs; the independent audit owner decides closure. Final-public vmlinux is unavailable after cache loss; its earlier hash/audit remain recorded. Paged-KV oracle, section labels, script/source bindings and capture-metadata ambiguity (A21) remain open. | [Audit findings](docs/audit/README.md#current-findings), [latest frozen audit](docs/audit/2026-11-01-throughput-numerics.md), [repo repair scope](docs/repo-layout.md#navigation-and-artifact-audit) |
| Research | Literature snapshots remain distinct from later measurements. DPS tuning exceeds its local 664.56-tok/s engine target at 740.884; the compatible native pair reaches 550.292. This is engine progress, not a best-system OS advantage. Broader-input/production backend, long context, NVFP4/offload and training remain open; isolation is deferred. | [Research snapshot](docs/research/README.md), [tuning](docs/megakernel/optimization/README.md), [native pair](docs/megakernel/optimization/native.md) |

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
| Clean-public GPU TCP image: 304 requests, 13,852 checked outputs; all observed warm-request SLOs pass | [Public TCP acceptance](docs/gpu-serve/l1.md#final-d6deb5692-public-image-and-tcp-acceptance) |
| DPS/TMA live data-plane through kexec: 21,504 comparisons, including 10,752 after handoff; quarantined lifecycle | [Selected-backend continuity](serve/gpu-kexec/experiments/dps/README.md) |
| Source-free RAM reuse across kexec: median 12.811 GiB returned; 8-GiB arena intact during DPS requests, with fail-closed controls | [RAM capacity experiment](serve/gpu-kexec/experiments/buddy/README.md) |
| Selected DPS Request KV/cursor survives planned kexec: six arenas and 1,968 genuinely resumed tokens | [Request continuation](serve/gpu-kexec/experiments/continuation/README.md) |
| g485 GPU/audio/Thunderbolt passthrough setup exercised by a checked stock guest | [Assignment and reference manifest](docs/gpu-serve/reference-result.json) |
| Complete 23-patch CPU unit/kernel/integration PASS at serving d6deb5692 | [Full CPU acceptance](docs/test-results/2026-11-01-061439Z-3240235/summary.md) |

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
[latest complete CPU suite](docs/test-results/2026-11-01-061439Z-3240235/summary.md)
passes the 23-patch export and d6deb5692 serving source, including unchanged
source-equality, static and runtime checks. Later unit-only retries and the
storage failure have their own scopes in [test navigation](docs/test-results/README.md). The
[prior source-publication FAIL](docs/test-results/2026-11-01-052518Z-3081974/summary.md),
[older complete PASS](docs/test-results/2026-11-01-022031Z-2705975/summary.md),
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
