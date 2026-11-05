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
