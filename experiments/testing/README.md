# Historical testing framework

The legacy test plan describes separate CPU/native/RM profiles before the
one-system merge. Its checks are being migrated to `./modelos test`; see
[the current test plan](../../docs/test-plan.md). Historical qualification and
failed/not_run observations remain evidence, not passes for the merged image.
Cited harnesses are archived here only after replacement checks and reference
checks pass. A script here is historical source, not an alternate supported CLI.

| Retired source | Current check | Acceptance / end state |
|---|---|---|
| `loadgen-smoke.py` (formerly `serve/eval/loadgen/smoke.py`) | `./modelos test unit` → `tests/test_loadgen.py` | Existing split-write, wrong/short and TRT-text fixtures passed for all three protocols in unit-r3. New unit fixture affinity is explicitly diagnostic. No active code or queued job imports the retired file; the similarly named core smoke script is a different file |

The old direct `guest.py --command-json` CLI has no tracked code caller and
was removed. `guest.py` remains the shared launcher library; VM work enters
through `./modelos test`, its one queue and job markers. Historical CLI source
remains available at commit 943b763, not as another maintained runner.

The former `tests/run.sh`, `run.py` and `sandbox.sh` formed a separate mount-
namespace runner. They are retained here with their inputs (`gpu.py`,
`gpu-vfio-init.sh`, `kernel_series.py`, `numerics.py`, `engine_probe.c`,
`protocol.py`). Their last source state before retirement is commit 38b846b.
Their relative commands describe that historical checkout and are not runnable
against today's retired profiles. No queued/running job or remaining active
code imports this closure; archive citations still resolve here.

| Historical check | Disposition in the one system |
|---|---|
| Hand-written C FP32 layers against Hugging Face, five 64-token persistent-decode fixtures | That implementation is retired with its system source. Historical checks retained; not advertised as current BF16 layer numerics |
| Separate CPU/C/Rust kernel profiles and patch-series reconstruction | Replaced by the pinned canonical `./modelos build`, one CPU boot and malformed-image checks. Builds must not silently substitute an old profile |
| VFIO enumeration and stock CUDA witness | Shared launcher checks actual PCI configuration; unified runner owns the stock health witness and stop policy |
| RM/L1/L2/kexec service acceptance | Those service variants are retired. Current GPU gate checks full production tokens and text over TCP; it does not resurrect their mechanisms |
| Old performance/isolation protocol emitter | Superseded by plan v3; never measured. No old protocol cell is silently relabelled as a completed plan table |
| CPU HTTP/TCP, moves/roles/idle/NMI | Migrated into `./modelos test cpu`; repo-merged-cpu-r1 and loss-r2 passed against the canonical image |

The archive keeps checks for removed implementations reviewable. It is not a
claim that the new framework ran checks against source that no longer exists.

`tests/run.sh` temporarily contains only a failing referral, because the
protected design still links it. It runs no suite. Once the coordinator targets
that link to the current test plan or this archive, remove the referral too.

| Retired eval source | Migration / end state |
|---|---|
| `production.py`, `production-client.py` | Accepted baseline command definitions remain in `serve/eval/baselines.py`; original stock preparation moved without setup changes to `stock.py`. The closed/open workload and all exact/mismatch checks are `perf_client.py` through one job runner; `tests/test_boundary.py` verifies the actual upstream adapters before any perf VM |
| `client-smoke.py` | `tests/test_boundary.py`, run on the pinned SGLang environment without a VM: SGLang, vLLM and TRT text fixtures and short-stream rejection all passed (repo-boundary-r1). This compatibility fixture runs during perf preflight rather than requiring the entire engine environment on hosted unit CI |
| `async-owner.py` | The separate threaded/synchronous pair is a retired system comparison. Post/poll/cancel/fence contracts are in Rust unit tests; the canonical GPU gate tests the one owner implementation |
| `check-pair.py` | Old same-kernel Linux/ModelOS setup pair is historical, superseded by the one-image merge and the plan's unchanged production baselines. No old ratio becomes a final table |
| `prepare-image.py` | Retired variant-specific builder; only `./modelos build` creates the canonical image. System acceptance is merge-gpu-r6/first-pass.json (bcc1091, 811ce03a, exact full-token/text gate); the framework's earlier own acceptance is repo-framework-gpu-r1 |

These six scripts have no remaining active code import or queued input. Their
cited source stays here unchanged; the old captured source in completed or
queued jobs is independent of this checkout. No baseline flags or setup changed.

| Preserved owner/capture source | State after consolidation |
|---|---|
| `owner.py`, `owner-client.py` | Independent owner/threaded-image launcher retired after the canonical owner component passed merge-gpu-r6. All numerical, prefix, cancel/survivor, idle and drain checks are retained in `tests/owner.py` under `./modelos test gpu --config`. Basic merged HTTP/token/text is accepted; B24/B48/prefix adapter scenarios remain **not_run**, not silently qualified |
| `owner-oracle.py` | Profile-specific independent-worker oracle acquisition source retained here; the current build supplies a pinned oracle manifest, and perf acquires each baseline's own worker references. New capture profiles must go through the canonical build, not this old per-lane controller |
| `chunks.py` | Old standalone capture/compile controller retained here. Canonical `serve/image/programs.py` owns compilation; old paired assets and the excluded incomplete prefix program remain evidence. This retirement is not acceptance of that missing capability |

These are **moves preserving the complete cited harness source**, not deletion
of unaccepted checks. No active code or queued job imports their former paths.
Their unsupported scenarios remain available in the new adapter and fail or
stay not_run until the merged system implements them. There is one supported
VM runner; no historical launcher is a second development path.
