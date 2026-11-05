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
