# Documentation

One current document answers each question below. Everything else under
`docs/` is a dated record: it describes its own date, never the current tree,
and it is not evidence of where things stand now.

## Current

| Question | Document |
|---|---|
| What the operator said (the raw record; never rewritten) | the operator's instruction log (private) |
| What the system must be | [design.md](design.md) |
| Where the code stands against the design, and every gap | [design-status.md](design-status.md) |
| What happens next, in order | [todo.md](todo.md) |
| How our algorithms compare with the best frameworks' | [algorithms.md](algorithms.md) |
| The ten numbers and their receipts | [numbers.md](numbers.md) |
| The paper's story | [osdi/story.md](osdi/story.md) |
| The code's form and layout | [engineering.md](engineering.md), [repo-layout.md](repo-layout.md) |
| How to build, boot and run | [getting-started.md](getting-started.md), [environment.md](environment.md), [bring-up.md](bring-up.md) |

A receipt is a job directory under the `jobs` root set in `paths.toml` and its
line in `results/index.jsonl`; `numbers.md` names the one each number comes from.

## Dated records

| Where | What it holds |
|---|---|
| [history/](history/) | The 2026-11-01 design (`design-2026-11-01.md`), the todo's dispatch notes to 11-22 (`todo-to-2026-11-22.md`), design-status's earlier part 0 (`design-status-part0-2026-11-22.md`), and decisions moved from the server manager |
| [osdi/](osdi/) other than `story.md` | Evaluation plans, scene notes and the Strata baseline study as of their dates. The order is `todo.md`; the numbers are `numbers.md` |
| [proposals/](proposals/) | Design proposals and reviews from before the design was adopted |
| [audit/](audit/) | Control and reproduction audits of 2026-11-01 and 11-02 |
| [reports/](reports/) | What a guest or a lane proved on its date, with its evidence |
| [research/](research/), [references/](references/), [related-work.md](related-work.md) | Surveys, closest work and source material |
| [kernel-trim/](kernel-trim/), [kernels/](kernels/), [conformance.md](conformance.md), [bare-metal.md](bare-metal.md) | The Linux trimming series, kernel provenance, text accounting and machine notes |
| [maintenance/](maintenance/), [release-export.md](release-export.md) | Directory inventory, move receipts and the release export |
