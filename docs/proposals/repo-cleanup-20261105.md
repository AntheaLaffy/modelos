# Repo cleanup handoff to the coordinator — 2026-11-05

Protected files were not edited. Proposed targeted changes below require the
coordinator to check the linked implementation snapshot, not regenerate design.

| Protected source | Existing link | Canonical destination |
|---|---|---|
| `docs/design.md` | `../serve/gpu-kexec/results/ram-result.json` | `../results/archive/experiments/gpu-kexec/results/ram-result.json` |
| `docs/design.md` | `../serve/gpu-kexec/results/modelos-build-result.json` | `../results/archive/experiments/gpu-kexec/results/modelos-build-result.json` |
| `docs/design.md` | `test-results/2026-11-02-summary.md` | `../results/archive/docs/test-results/2026-11-02-summary.md` |

Specific content reconciliation proposed (no lane decision replaces the design):

| Sentence/contract | Evidence | Proposed targeted correction / reversal |
|---|---|---|
| Design §5 says GPU work has not run on the trimmed image | `docs/STATUS.md`, L1 native gates, generic Engine and production runner | Name the later ring-0 bounded native execution; retain RM/firmware and lifecycle limits. Reverse on inability to reproduce the exact pinned image. |
| Design §6 assigns tokenizer/text HTTP to an external gateway | `serve/cpu-text`, `serve/gpu-l1/production/run.py`, plan-v2 requirements | Preserve this as the current default, add the implemented optional native text path and pending qualification. Promote only after a full GPU-backed gate. |
| Design §7 contains old backend candidates and asks for operator clarification | Existing generic capture/replay compiler, production Engine, plan-v2 dropped work | Point to accepted production capture path and exact unsupported features; coordinator decides from evidence. Reverse if selected engine fails its own original-worker oracle. |
| Old narrative treats DPS/Alpin/L2/kexec work as current serving candidates | Plan-v2 §3 and retired-code READMEs | Mark these historical controls and preserve their results, including failures. Reactivate only by a recorded coordinator decision. |

Release findings to decide: two cited selected-DPS queue-poll cubins remain in
the archived evidence; do not delete them or change their licenses without a
provenance/retention decision. Historical metadata often lacks date/source pin/
exact command/raw location; the numeric index preserves that absence. The
prepared-Workspace GPU bootstrap is still not a clean-machine installer.

Validation: no GPU jobs or new test suites; existing Rust unit tests and CPU
CI commands pass. Core style-only change is a separate commit. Archive moves
retain filesystem aliases and immutable prior commits. The shared dirty checkout
was not modified; it still contains other lanes' uncommitted work.

## Coordinator decisions, 2026-11-05

- The three links and the four design sentences above are applied as targeted edits in `docs/design.md`. Native HTTP and tokenizer is the configuration of the final tables under plan version 2, and stays opt-in in code until the other shapes pass.
- The two cubins in `results/archive/experiments/gpu-kexec/runs/queue-poll/artifacts/` stay in this private repository as cited evidence, with no licence change and no history rewrite. A public release does not carry them: it is an export of the tree, not this history, which replaces them with their SHA-256 and rebuild command. Publishing itself still needs the operator's word.
- Missing date, source pin, command or raw location in historical records stays recorded as missing. Do not reconstruct it.
- The clean-machine GPU bootstrap and the export script are the next repository work, in `docs/osdi/plan.md` section 6.
