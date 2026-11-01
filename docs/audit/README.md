# Engineering audit

Audit date: **2026-11-01 (America/Los_Angeles)**. Owner: local Codex audit lane.
Governing direction: operator quote 43, [design](../design.md) sections 0–16,
[test plan](../test-plan.md), and [contribution rules](../../CONTRIBUTING.md).

The independently rebuilt CPU service remains **FAIL**: numerical/runtime checks
pass, but its ELF retains four forbidden user-entry/user-MM symbols. The clean
trim CPU image and the offline L1 Qwen image build successfully. No GPU was used
by this audit. C1/C2 and production GPU serving remain unqualified; C3 is deferred.

## Audits and evidence

- [Design and implementation](2026-11-01-design-conformance.md): source-level
  conformance matrix, error paths, destination gaps and owner instructions.
- [Clean build reproduction](2026-11-01-reproducibility.md): exact revisions,
  clean workspace views, elapsed times, results and prerequisite failures.
- [Reports, links and repository hygiene](2026-11-01-documentation.md): checked
  numerics, JSON/log hashes, commit existence, links, status drift and duplicates.
- [Bounded machine-readable evidence](evidence/2026-11-01-checks.json),
  [fresh CPU run](evidence/2026-11-01-cpu-run.json),
  [fresh serving ELF audit](evidence/2026-11-01-serve-entry.json),
  [fresh runtime result](evidence/2026-11-01-runtime.json), and
  [build outcomes](evidence/2026-11-01-builds.tsv).

The reproducible baseline is project `8f15de15f2d6466264242fb7372368e9fc254cb5`.
Later changes through `9981f57` were inspected separately, including `755785f`,
`6806168`, `7e71dd5` and the quote-45 design update `335169e`. Findings
against uncommitted perf files explicitly name their SHA256; they are not
attributed to the committed baseline. Reports retain their snapshot boundaries.

## Current findings

Severity measures impact on the design/artifact contract, not an observed exploit.
The baseline found **2 high, 9 medium and 1 low** issues. **A04 was closed by
the owning lane's later source change**; **2 high, 8 medium and 1 low remain
open**, with A10 partially resolved. Open target milestones are
listed separately from defects in the existing implementation.

| ID | Severity | Owner and paths | Required result / current state |
| --- | --- | --- | --- |
| A01 | High | serve; `serve/build.sh`, `serve/client.py`, `kernel/patches/serve-*`, `docs/minimal-serve/` | Remove the four retained user-entry/user-MM roots; use the common ELF audit before claiming complete acceptance. Fresh runtime PASS does not close this. |
| A02 | High | serve; `serve/build.sh:10-13`, CPU reproduction guide | Make the documented clean public-source bootstrap obtain its required upstream revision/tag without an undocumented prepopulated local ref. Clean direct build exits 128. |
| A03 | Medium | serve/L1; public Linux `init/modelos_l1/replay.c:115-119`, `serve/gpu-l1/image.py` | Validate the complete selected image/layout/platform contract before resource acquisition; current header check covers only magic/byte count. |
| A04 | Medium, closed | serve/L1; public Linux `init/modelos_l1/replay.c:115-124` at the baseline | Later `bb3f4e4:replay.c:183-196` performs resource allocation before memremap; this specific early-return mapping leak is removed. |
| A05 | Medium | serve/L1; public Linux `init/modelos_l1/probe.c:61-64` | Retain ownership when recursive RM free fails; do not release adapter/stack as if free succeeded. |
| A06 | Medium | serve; `serve/serve_core.c:74-87,285-307,416-429` | Bound incomplete-frame/idle connection lifetime so 16 open connections cannot indefinitely consume all control slots. |
| A07 | Medium | perf; uncommitted `serve/perf/bench.py:97-99,129-135` | Report TTFT from actual submission; retain arrival/dispatch delay as a distinct metric. |
| A08 | Medium | perf; uncommitted `serve/perf/bench.py:193-198,216-228` | Use the declared offered-arrival window for open-loop goodput; report drain-inclusive throughput separately. |
| A09 | Medium | perf; uncommitted `serve/perf/trace.py:24-43` | Clip overlapping CPU/CUDA intervals to the declared GPU span and include intervals crossing its start. |
| A10 | Medium, partial | Claude; `docs/design.md` | Repo/kexec current-status repairs landed in `ee3e2d3`, `6806168`, `9981f57`. Protected design still needs static CPU FAIL, consolidated tests, the passing receiver, resolved D1 and deferred isolation reconciled. |
| A11 | Medium | repo + Claude; protected design links, proposal links, reference navigation | Resolve/document five inaccessible external links for artifact readers; distinguish private 404, publisher 403 and TLS failure. No nonexistent commit was established. |
| A12 | Low | serve/L1 + trim + test + repo; generated candidate, dense measurements and duplicate logs | Apply the existing owner migration plan when updating producers; retain provenance. No other lane's artifacts were deleted. |

Detailed evidence and one outcome instruction per finding are in the linked audits.
A03–A06 were source-reviewed failure/validation gaps, not GPU fault experiments.
The later generalized L1 source and its two historical result sets were also
checked: both 320-token arrays and console/manifest hashes agree. This closes
A04 and broadens the resource-replay evidence; it does not establish arbitrary
CUDA replay, graph/hybrid execution or production serving.

## Destination gaps and owners

| Owner | Still required by the design | Present evidence boundary |
| --- | --- | --- |
| serve / perf | Rust object core, mature compiled backend, complete Image/Instance/Request/Job/Task lifetimes; same-backend Linux control, real LoRA, and quote-45 graph/persistent/hybrid plus standard GPU techniques | C CPU domains and custom sequential L1 kernel are working partial implementations. No C1 or 1.3x result; graph/hybrid execution is not yet qualified. |
| l2 | A symbolized RM-free replayer with real GPU-written output, then separately kernel-only integration | Seven checked stock-driver captures; missing launch inputs; RM removal zero. |
| kexec / trim | Retained model/code/KV/request manifest, reconstructed execution and checked first token; live-context adoption separately | New ModelOS warm RAM continuity closes the old receiver-link prerequisite only. C2 model recovery is not demonstrated. |
| serve / Claude | Native arm64 GB10 port and a measured shared-physical-memory contract; separate RTX host/VRAM accounting | Current accepted paths are x86/RTX; no GB10 acceptance or deduplicated memory-capacity claim. |

## Fixes and delivery

This audit adds its index, evidence-backed status, three dated audits and bounded
evidence. It changes no protected design/operator files or other lane's product
code. Existing dirty work, guests, source trees and PVCs were preserved. No safe
unowned broken local link or stray compiled binary was found to delete.

Owner messages are queued in the existing controller's `logs/` and Workspace
`/workspaces/logs/` as `audit-handoff-20261101-<owner>.md` for `serve`, `perf`,
`trim`, `l2`, `kexec`, `repo` and `claude`. The committed index is also the durable
repository handoff. **Consumption/acknowledgement is unverified**: this session
has no live thread-message transport. No active lane was interrupted or resumed
concurrently, and no replacement agent was started.
