# Implementation status

Updated during the one-system merge, 2026-11-05. The
[Target OS](design.md#target-os-quotes-96-to-99-2026-11-05) takes precedence over
older design status prose. This table describes the merged source and bounded
qualification, not completion of M5 or final evaluation. The
[earlier source audit](../experiments/pre-one-system/STATUS.md) is historical.

**Implemented and measured** means code plus an executed bounded witness;
**implemented** means code without production qualification; **partial** means
only part of the contract exists; **designed only** means no implementation.
Fixture tests establish contracts, not model arithmetic or performance. Every
number below is diagnostic before M5, under the frozen setup, with no final
Q1–Q6 acceptance.

| Design / milestone element | Status | Implementation | Evidence and limit |
|---|---|---|---|
| Image identity, bounds and initial placement | partial | `serve/core/src/objects.rs`, `serve/platform/image.c` | Core identity/bounds tests; disk CRC and range checks. Full portable input-bundle validation is unfinished. |
| Instance exclusive Engine and request lifetime | implemented and measured | `serve/core/src/objects.rs` | Existing ownership, cancellation, generation, drain and quarantine tests; one live GPU image, no general reset recovery. |
| Request admission, output budget, acknowledgement and cancellation | implemented and measured | `objects.rs`, `kernel.rs`, `http-owner.c` | Core tests; exact HTTP/SSE Qwen gates. Production disconnect/drain cases still need migration into the unified suite. |
| Round-built Step and post/poll Ops | implemented and measured | `serve/core/src/step.rs`, generic GPU Op, owner | Core Step tests and asynchronous GPU execution under the owner; no immutable whole-model DAG assumption. |
| Training Job, forward/backward/optimizer and checkpoint lifecycle | designed only | No training Job/Engine implementation | CPU dispatch work items are not training Jobs. |
| Session/generation checked handles | implemented and measured | `objects.rs`, `memory.rs` | Stale-handle and lifetime tests; trusted sessions, no tenant authentication or isolation claim. |
| Image/Instance/Request state machines and uncertain completion | partial | `objects.rs`, `step.rs` | Existing state/fence tests; generic device-reset epoch and reusable rollback are absent. |
| Dynamic batch membership, deadline policy and chunk selection | implemented and measured | `objects.rs`, `generic/engine.h` | Core tests and earlier serve-lane M1 gates; the current combined asset has a smaller qualified shape set. |
| Prefix reuse | partial | `objects.rs`, `generic/engine.h` | Single-prefix ownership tests and earlier qualified separate asset. Full combined chunk/prefix asset and radix cache are unfinished. |
| B24/B48 physical program buckets | partial | `generic/engine.h`, captured programs | Earlier separate-asset gates exist. Integration is compiling complete paired programs; not yet qualified in this image. |
| No user process, Linux tasks or scheduler | implemented and measured | Pinned Linux role entry, `kernel/modelos.config` | Same-image CPU/GPU boots; conformance reports all specified task/scheduler symbols absent, meaning gone or inlined with LTO. |
| No periodic tick, softirq, RCU/workqueue threads | implemented and measured | Role entry, mailbox loops, owner NIC poll | Eight-core idle/NMI witness; TCP uses one-shot wake deadlines. One-second zero host-tick observations are bounded samples. |
| One direct map, object allocation instead of buddy/SLUB/vmap | implemented and measured | Linux role map, `serve/core/src/memory.rs` | Object allocator tests, above-4-GiB RAM probe and fenced 137-byte CPU moves. GPU hardware PTE granularity is private to its adapter. |
| Changeable CPU roles and FPU enabled once | implemented and measured | Role mailbox/IPI API, `worker.rs` | Worker changes role at completed Step boundaries, copies and releases an object, then sleeps. Full load-adaptive M5 policy is unfinished. |
| Object allocation, moves and freeing in RAM/VRAM | partial | `memory.rs`, `kernel/role/runtime.rs`, `gpu.rs` | Common allocator tests; real RAM moves. Production GPU inherited allocations are not yet registered as a relocatable object population. |
| Runtime GPU page-table writer | implemented and measured | `serve/hw/runtime`, `kernel/role/gpu.rs`, `platform/objects.h` | Underlying standalone cubin mapping/rebinding, four Rust tests and twenty-one actual-API host geometries. Producer-reserved64-MiB VRAM/low-VA owner is activated; native program and coherent-RAM mappings execute, retire and reuse backing through fences. Live Qwen KV/expert moves remain open. |
| Native cubin loading, QMD and channel post/poll | partial | `serve/gpu-native`, shared object/PTE owner and exclusive channel lease | Source83fe6269 passes source-compiled affine1739/1739 and uncaptured B3 production attention12288/12288 bytes against identical-cubin CUDA. Qwen itself still executes captured programs; full M6 is not complete. |
| RM-free GPU bring-up and GSP path | implemented and measured | `serve/hw/m3/boot.c`, canonical restore adapter | Fresh bring-up: 254 sends / 270 checked replies, followed by complete Qwen text gates. GSP firmware stays; host RM is not linked. |
| Polled NIC, TCP stack, no Linux socket path | implemented and measured | Linux role NIC, `serve/net`, owner `mos_net_flush` | Combined GPU and CPU exact HTTP/SSE gates over tap/vhost-net. The full CPU suite includes 5% packet loss, reconnect/stream checks and malformed/absent Image cases. |
| HTTP/tokenizer/decoder in owner loop | implemented and measured | `http-owner.c`, `serve/platform/text.c`, `serve/cpu-text` AOT | Independent final-text and output-ID gates; CPU arithmetic is a recorded fixture when GPU absent. No external serving gateway. |
| Image read from disk, no QEMU loader | implemented and measured | `serve/platform/image.c`, `serve/core/strata-storage.c` | Combined image reads tokenizer, original GPU payload and bring-up tape through polled virtio-blk. Frozen comparator still uses its original loader. |
| Exceptions/NMI print and halt | implemented and measured | Role IDT/IST | CPU suite NMI prints and halts all eight cores. No Linux panic stub is used as a replacement for a removed service. |
| Stable device ownership, memory fences and cancellation | partial | Core leases/Step fences, GPU MMU API | Existing unit/standalone hardware witnesses; no comprehensive arbitrary-GPU-fault recovery or hostile isolation. |
| Image activation, parking and restoration | partial | Initial disk load; historical multi-model work archived | Initial activation works. Multiple live models and load-driven replacement must return through this engine at M5. |
| Strata CPU/GPU/move Ops and offload | partial | `step.rs`, `strata-dispatch-role`, production math/capture tools | Component byte-parity and worker-role witnesses; no full-model Step-engine exact 128-output qualification. Old native image is not a supported variant. |
| One Linux branch, pin, build, image | partial | `serve/sources.env`, `./modelos build`, `serve/build.py` | One combined image qualified; source-built text is in the dependency graph. Parallel production/engine/native/perf launchers are archived; portable assets and remaining retirement audit are incomplete. |
| One test framework and GPU runner | partial | `./modelos test unit/cpu/gpu/perf`, shared launcher | Repo lane owns consolidation and CI. Unit, full CPU and exact GPU suites pass; the shared perf adapter uses the compiled generator and recorded-arrival replay. The complete scene matrix is not run; CPU remains a local post-push acceptance check pending portable assets. |
| Conformance and source attribution | implemented and measured | `kernel/conformance.py`, `docs/conformance.md` | Exclusive symbol heuristics reconcile executable bytes; absent symbols can be inlined. Reports do not gate. |
| Stock-Linux baselines | implemented and measured | Retained SGLang/vLLM/TensorRT-LLM/Strata harnesses | Frozen setups and tuning unchanged; their earlier results do not become new-image final tables. |
| Complete request, pair and cold diagnostic | implemented and measured | Shared launcher and oracle | Canonical gate checks 16,644 IDs/text; latest qualified KV reuse pair adds fifty default complete requests per shape, separate profiles and five alternating cold runs per side. Boundary and source hashes in the merge report. |
| Final SLO/goodput, causal OS gain and plan scenes | partial | Existing profiling and baseline infrastructure | No final table or OS-exclusive gain established. Latest qualified KV reuse pair has no slower medians at the four required warm shapes or resume; no final table or causal OS-exclusive gain established. |
| Generality, training, bare metal and other GPUs | designed only | Current target is Qwen BF16 / RTX 5090 KVM/VFIO | CPU fixture is not cross-device model generality; no Spark/GB10/bare-metal qualification. |

The exact first-image pair and cold boundaries are in
[one-system merge evidence](proposals/one-system-merge.md). Raw logs and run data
stay outside Git. Later source changes require rebuilding and requalification;
merging a handoff does not transfer its old image's qualification automatically.

Latest qualified performance boundary: source `c33f97a`, kernel `6bf4b19c`,
Linux `6636bb507`; full results and identities are in the merge report and
conformance. The first KV-index candidate passed correctness but failed its reuse mechanism
check. Its actual-write-invalidation follow-up now passes full CPU/GPU gates,
fifty requests per shape, separate mechanism counters and five cold pairs.
Explicit reserved VRAM/VA activation and two native launch gates now pass on source83fe6269; full native Qwen and live KV/expert placement remain open. The combined source15097b81 passes the updated warm/cold control pair, with native gates repeated on each new-image boot.

Latest combined qualification is source15097b81/kernel5c65b7c6: full CPU, Qwen
16644-ID/text and exact native-kernel gates, plus50 complete requests per shape
and5 alternating cold starts per side. All warm/resume medians are no slower
in that diagnostic pair. This supersedes the older performance-source note
above only for the combined image; its raw evidence remains in its own scope.


Current phase-0 serving qualification (2026-11-06, local-NVMe session):
sourcef8b104bd/kernel3263b81d/Linux93d7dcd7 passes full CPU, Qwen16644-ID/text
and native affine/B3-stage2/B5-WMMA gates. Fifty default complete batch
requests per required shape and five cold first-ID checks have no slower
warm/resume medians against the unchanged same-session control. Full identities
and boundaries are in the merge report/conformance. Required handoffs are
merged into main and historical heads have archive tags. This does not qualify
full native Qwen: CPU constructor coverage15/371 and three native components
are distinct from executing a complete uncaptured decode/prefill Step. That is
the next ordered item; live GPU movement, M5, the remaining goal and portable
bootstrap remain unfinished.
