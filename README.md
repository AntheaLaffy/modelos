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
six-case numerical contract and a same-cubin OS pair, but both static and
parallel-prefill variants fail the larger 53-input serving corpus. An
AlpinDale FP32 alternative passes that entire corpus on stock Linux; native
loading and TCP integration are still pending. These results establish bounded
functionality and engine progress; best-system performance and production
lifecycle acceptance remain open ([TCP results](docs/gpu-serve/l1.md#final-d6deb5692-public-image-and-tcp-acceptance),
[DPS port](docs/megakernel/native.md),
[serving-corpus gates](docs/gpu-serve/l1.md#mature-dps-eligibility-on-the-actual-serving-corpus)).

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
| Kernel trimming | Latest source cuts kobject sysfs dispatch, uevent producers and unused thermal user interfaces: 26 core patches / 27 with KHO. C/Rust remain 623,616 bytes; trim CPU TCP is 934,912 bytes. Every cut passes six builds, KVM, 320-token serving and warm KHO. A matched fake-sensor thermal probe preserves real core behavior; physical sensors/emergency poweroff are not tested. Independent full-suite acceptance of this new export is pending. | [Current checkpoint](docs/kernel-trim/README.md#current-checkpoint-kobject-events-and-thermal-user-interfaces), [sizes/source proof](docs/kernel-trim/notifications/summary.json), [consumer/probe scope](docs/kernel-trim/notifications.md) |
| CPU serving | Latest independent full suite passes the 23-patch export and serving d6deb5692: exact source binding, static checks, 320 tokens, four concurrent streams/cancel and 115/115 releases. Test-series C/Rust images are 644,096 bytes; serving is 1,008,640 bytes. Trim full-fork sizes are separate. Prior source-publication/static/storage failures retain their verdicts. | [Latest full PASS](docs/test-results/2026-11-01-072903Z-3482952/summary.md), [source/runtime proof](docs/test-results/2026-11-01-072903Z-3482952/source-provenance.json), [latest trim runtime](docs/kernel-trim/notifications/thermal/serve-client.json) |
| GPU reference | An ordinary Linux guest with the full NVIDIA stack passes a checked RTX 5090 cubin computation. This validates the reference environment, not ModelOS GPU inference. | [Report](docs/gpu-serve/README.md), [result](docs/gpu-serve/reference-result.json), [console](docs/gpu-serve/reference-boot.log) |
| L1 GPU replay and TCP | Clean public d6deb5692 image releases 304/304 requests and checks 13,852 outputs, including concurrency/cancel, immediate same-session reuse and arena/RM drain. Warm 128/128 B1 is 192.61–192.75 output tok/s; B4 output/SLO goodput is 328.40–333.28. All observed requests meet TTFT <=1 s and ITL <=50 ms. Three closed-loop repeats do not establish open-loop capacity, energy or an OS speedup. | [Clean-public acceptance](docs/gpu-serve/l1.md#final-d6deb5692-public-image-and-tcp-acceptance), [checked counters](docs/gpu-serve/l1-throughput-tcp-persistent-public-checked.json), [all host events](docs/gpu-serve/l1-throughput-tcp-persistent-public-acceptance.json) |
| Persistent-session TCP acceptance | Fair prefill/decode turns and four reused sessions now pass the strict public builder with no Linux patch, final static audit and actual GPU workload. The matching public CPU unit/integration sandbox and independent full CPU suite also pass. Earlier private and a2ee clean-public runs remain separate historical records; the new warm boundary excludes startup handshakes. | [Public build/runtime and protocol boundary](docs/gpu-serve/l1.md#final-d6deb5692-public-image-and-tcp-acceptance), [full CPU suite](docs/test-results/2026-11-01-072903Z-3482952/summary.md) |
| CUDA Graph subset | Captured three-node graphs execute in a kernel-only guest: the arithmetic smoke checks 96 words and Qwen checks 320/320 tokens over 441 graph launches. This does not establish a generic CUDA Graph ABI, device-side graph launch or an optimized launch winner. Exact image/ELF/config retention for the earlier three-node/smoke acceptances remains an open audit finding. | [Artifact-retention audit](docs/audit/2026-11-01-graph-pat.md#findings-and-exact-handoffs), [Native graph report](docs/gpu-serve/l1.md#captured-cuda-graph-kernel-only-execution-passed), [independent graph check](docs/gpu-serve/l1-launch-graph-checked.json) |
| Native launch controls | 120 checked fixed-position Qwen decode samples compare four native launch mechanisms. Graph-aware persistent and persistent tie; code generation, unlocked clocks and timing-clock skew limit attribution. Device-side CUDA Graph passes on stock Linux but is rejected by the native loader before submission. | [Measured controls and boundaries](docs/gpu-serve/l1.md#matched-launch-measurements-quote-45-step-2), [native device-graph status](docs/gpu-serve/l1-device-graph-status.json) |
| Ordinary GPU kernel fixtures | WMMA BF16 GEMM, tiled online-softmax attention and overlapping streams pass bounded output checks; the corrected five-node chain now passes. Paged-KV code executes, but audit A18 finds the oracle cannot distinguish wrong page selection, so mapping qualification remains open. These fixtures do not establish production-kernel performance. | [Fixture report](docs/gpu-serve/l1.md#ordinary-performance-kernels-quote-45-step-3), [independent audit and A18](docs/audit/2026-11-01-optim-cpu.md) |
| Historical multi-CTA decoder | Graph and persistent modes each pass 448 tokens, including a 128/128 request: 896/896 total. Finite Graph is preferred in this bounded run. Its 7.980 output tokens/s at 128/128 is far below the 757.306 tuned-Linux target; arithmetic, prefill and protocol differ, so this is not OS attribution or SLO acceptance. | [Decoder acceptance and comparison](docs/gpu-serve/l1.md#multi-cta-decoder-and-measured-selection-quote-45-step-4), [checked measurements](docs/gpu-serve/l1-parallel-measurements.json) |
| Same-arithmetic throughput control | The selected final cubin passes the same 53 serving input sequences on stock CUDA: 7,920/7,920 tokens, 159 requests and 8,688 submissions. Stock/native GPU decode is 5.024/5.004 ms at 128/128 and 15.752/15.678 ms at 1024/16. This closes the prior input mismatch; stock has no TCP endpoint or B4 measurement. Sequential unlocked-clock differences do not establish OS causality. | [Exact-input body control](docs/gpu-serve/l1.md#exact-input-selected-cubin-cuda-control), [checked inputs and phases](docs/gpu-serve/l1-throughput-matched-selected-checked.json) |
| DPS whole-request engine | Narrow six-case stock tuning remains 740.884 tok/s, with identical compatible-cubin OS medians 546.170 Linux / 550.292 ModelOS; +0.755% is not causal OS evidence. On all 53 actual serving inputs, unchanged static and parallel-prefill extensions each pass only 51/53; an FP32-final-logits candidate passes 50/53. No eligible service rate follows. The original two divergences remain unexplained by the precision controls. | [Serving-corpus rejection and precision controls](docs/gpu-serve/l1.md#mature-dps-eligibility-on-the-actual-serving-corpus), [narrow matched pair](docs/megakernel/optimization/native.md) |
| FP32 mature-backend alternative | Producer AlpinDale code/extension with BF16 weights and FP32 activations/KV/RoPE passes 53/53 complete inputs and 2,640/2,640 outputs, including all DPS witnesses and long cases. This stock numerical gate measures no eligible throughput and has no ModelOS/TCP result yet. | [Input gate and provenance](docs/gpu-serve/l1.md#fp32-mature-backend-alternative-full-input-gate), [all checked outputs](docs/gpu-serve/l1-throughput-alpin-fp32-inputs-checked.json) |
| L2 GSP/MMIO replay | Guarded BIF reply replay removes one more live query: 177/193 lifecycle messages, 57 opcodes; 101 ResourceServer creations / 21 classes and 62 function-103 allocations remain. Guards add 152 named-text bytes, leaving 2,724,239 bytes (17.93% removed). BAR2 observation joins live PDE/root values but removes no dependency; addresses are not replay constants. Independent RM-free bootstrap, page-table ownership and recovery remain open. | [BIF replay](docs/gpu-serve/l2.md#bif-replay-accepted-replacement-of-one-query-dependency), [BAR2 observation](docs/gpu-serve/l2.md#continuation-bar2-page-table-bridge-observation), [inventory](serve/gpu-l2/results/README.md) |
| Kexec/KHO | Reconstructed KV/cursor passes 120 successor tokens in 15 matched positive guests. Stronger Linux profile median pause is 8.167 s versus ModelOS 6.030 s at the 8-output checkpoint; every ModelOS sample still misses 5 s. Separately, a resident functional kernel continues 24 tokens and selected DPS/TMA checks 21,504 tokens (10,752 after kexec). Live data-plane continuity preserves old mappings/in-use RAM. A later buddy-free policy returns median 12.811 GiB and checks an 8-GiB arena during DPS execution; GPU/control-page ownership and reusable RM/request/job/gateway recovery remain open. | [Matched reconstruction](serve/gpu-kexec/experiments/linux-handoff/results.md), [resident continuity](serve/gpu-kexec/experiments/resident/README.md), [DPS/TMA continuity](serve/gpu-kexec/experiments/dps/README.md), [RAM reuse](serve/gpu-kexec/experiments/buddy/README.md) |
| Selected-DPS Request continuation | Six retained request arenas continue across one planned kexec at 8/32-output boundaries without prefix replay: 1,968 genuinely resumed tokens across six positive guests. A checksum-valid inconsistent cursor rejects before submission. About 0.403 s kexec-to-console-token medians have 100-ms polling resolution. Old compatible mappings/in-use RAM remain; external recovery, reusable RM ownership and arbitrary-failure handling remain open. | [Request-state result](serve/gpu-kexec/experiments/continuation/README.md), [all sample summary](serve/gpu-kexec/experiments/continuation/summary.json) |
| Client-visible TCP recovery | Three ModelOS and three same-core Linux successors finish 36 retained requests: 2,688 exact logical tokens, 1,536 newly generated receiver tokens, 12 intentional retransmissions deduplicated and stale generation rejected before submission. Client handoff pause medians are 0.475/1.355 s; all-request completion is 2.560/2.860 s, below a 1.3x gain. Verbose boot, retry differences and slower later ModelOS commands limit attribution. Reusable RM lifecycle/arbitrary-failure service acceptance remain open. | [External recovery and matched control](serve/gpu-kexec/experiments/tcp/README.md), [complete sample matrix](serve/gpu-kexec/experiments/tcp/summary.json) |
| CPU test acceptance | Latest complete run 2026-11-01-072903Z-3482952 at 3179efb: unit/kernel/integration PASS. All 23 patch hashes and reconstructed tree fcc8d67c match the trim record; serving d6deb5692 passes source comparisons and static/runtime gates at 1,008,640 bytes. The newer 26-patch export needs its own full suite; later storage failure and unit-only retries have separate scopes. No GPU or performance claim follows. | [Complete PASS](docs/test-results/2026-11-01-072903Z-3482952/summary.md), [source/counters](docs/test-results/2026-11-01-072903Z-3482952/source-provenance.json), [run navigation](docs/test-results/README.md) |
| Performance controls | Stock SGLang exact-flags baseline measures 759.01 tok/s at 128/128 B1 and 179.52 at 64/1 B1, while its unchanged BF16 engine fails 3/5 strict short FP32 streams. Exact production small-copy runs natively with 96 checked words per repetition; attention fails Xid 13/timeout despite the same binary passing under stock CUDA. Composed copied-kernel Qwen serving and same-engine six-layer OS attribution remain unqualified. | [Baseline/numerics](docs/kernels/BASELINE.md), [native copy and attention results](docs/kernels/NATIVE.md), [layer-accounting limits](docs/kernels/BREAKDOWN.md) |
| Engineering audit | Independent 23-patch/default-service reproduction closes A02 at snapshot 91236bd; historical source failures remain valid. A10 is partial: root status now reflects later CPU/K/L2 evidence, while only Claude updates protected design. Accepted-artifact availability, page-selection oracle, section labels, tested receiver/script bindings and capture metadata retain A17/A18/A13/A19/A20/A21 limits. The earlier a2ee final-public vmlinux loss remains an explicit historical boundary. | [Audit findings](docs/audit/README.md#current-findings), [latest frozen audit](docs/audit/2026-11-01-reclaim-controls.md), [repo scope](docs/repo-layout.md#navigation-and-artifact-audit) |
| Research | Literature snapshots remain distinct from later measurements. DPS tuning exceeds its local engine target on six cases, but broader serving-corpus numerics reject the measured variants. AlpinDale FP32 clears that stock input gate; native/TCP and best-system OS qualification remain pending. B1/B4/B16/long-context DPS work is in progress, with no final batch results. NVFP4/offload and training remain open; isolation is deferred. | [Research snapshot](docs/research/README.md), [actual-input gates](docs/gpu-serve/l1.md#fp32-mature-backend-alternative-full-input-gate), [batching scope](docs/megakernel/batching/README.md) |

The original [design proposal](docs/proposals/design-draft.md) is retained as
provenance for the coordinator-adopted [design](docs/design.md). Its original
status snapshot may precede later results; use the evidence-linked track
reports above for current acceptance.

## Evidence and results

| Demonstration | One evidence entrypoint |
| --- | --- |
| Kernel-only C/Rust boot; latest trim CPU bzImages are 623,616 bytes, with source/ELF checks | [Trim size and acceptance record](docs/kernel-trim/notifications/summary.json) |
| CPU Qwen3-0.6B serving, 320 reference tokens, concurrency/cancellation and reclamation on the latest trim checkpoint | [Trim CPU runtime record](docs/kernel-trim/notifications/thermal/serve-client.json) |
| GPU bring-up replay and TCP Qwen3: 320/320 tokens, concurrency/cancel and checked request release | [Independent GPU TCP check](docs/gpu-serve/l1-tcp-checked.json) |
| Multi-CTA Qwen decoder under ModelOS: Graph/persistent 896/896 reference tokens | [Checked decoder measurements](docs/gpu-serve/l1-parallel-measurements.json) |
| Single-request GPU KV/cursor restore across K1: 96 checked successor tokens; no live-context adoption | [Request-state continuation](serve/gpu-kexec/experiments/request-state/results.md) |
| Clean-public GPU TCP image: 304 requests, 13,852 checked outputs; all observed warm-request SLOs pass | [Public TCP acceptance](docs/gpu-serve/l1.md#final-d6deb5692-public-image-and-tcp-acceptance) |
| DPS/TMA live data-plane through kexec: 21,504 comparisons, including 10,752 after handoff; quarantined lifecycle | [Selected-backend continuity](serve/gpu-kexec/experiments/dps/README.md) |
| Source-free RAM reuse across kexec: median 12.811 GiB returned; 8-GiB arena intact during DPS requests, with fail-closed controls | [RAM capacity experiment](serve/gpu-kexec/experiments/buddy/README.md) |
| Selected DPS Request KV/cursor survives planned kexec: six arenas and 1,968 genuinely resumed tokens | [Request continuation](serve/gpu-kexec/experiments/continuation/README.md) |
| Client-visible planned TCP recovery: 2,688 logical tokens, replay deduplication and stale-generation rejection on ModelOS and same-core Linux | [External recovery matrix](serve/gpu-kexec/experiments/tcp/README.md) |
| g485 GPU/audio/Thunderbolt passthrough setup exercised by a checked stock guest | [Assignment and reference manifest](docs/gpu-serve/reference-result.json) |
| Complete 23-patch CPU unit/kernel/integration PASS at serving d6deb5692; newer 26-patch export pending | [Full CPU acceptance](docs/test-results/2026-11-01-072903Z-3482952/summary.md) |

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
[latest complete CPU suite](docs/test-results/2026-11-01-072903Z-3482952/summary.md)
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
