# Contributing

Read [AGENTS.md](AGENTS.md), the governing
[operator instructions](docs/user-instruction.md), and the
[design](docs/design.md) before making changes. Check the
[ownership and migration list](docs/repo-layout.md) before touching another
lane's files. Existing writers, source trees, guests and dirty work must be
preserved.

Publish to `main` in small coherent commits. Active lanes use private worktrees
based on `origin/main`; do not manipulate another lane's index or dirty checkout.
A detached worktree publishes with `git push origin HEAD:main`. Run
`git pull --rebase origin main` before each commit, stage explicit owned paths,
inspect the staged diff and push normally. If main advances, rebase unpublished
work and retry; never force-push or rewrite published history. Do not stash,
reset or resolve another lane's work, and never delete its index lock.

Until the 2026-11-24 code freeze, do not move/rename `serve/core`,
`serve/gpu-l1/generic`, `serve/kernels`, `serve/engine`, `serve/gpu`,
`serve/multi`, `serve/hw`, or their dependencies. See the
[directory consumers](docs/maintenance/directories.md) and
[deferred commands](tools/freeze_moves.py). Match bare names across all tracked
files before retiring a path. Keep compatibility for queued jobs and check
old-path reads after each move. A retired control can still be an active import.

Validate the change at its actual boundary, using the
[test plan](docs/test-plan.md) when available and the relevant lane guide.
Documentation changes need link, factual-support and diff checks; do not
start hardware experiments solely to tidy prose. Record source revisions,
configuration/artifact hashes, commands, environment, results and cleanup
for experiments. Keep bounded evidence with its report; put weights, disks,
firmware, builds and large raw traces outside Git. Never commit credentials.
Literature findings, compile/link success, stock-driver execution and
ModelOS runtime acceptance are separate results. Label unknown, pending,
failed and superseded work explicitly; do not promote a proposal or a green
build into a working-system claim.

Only Claude edits `docs/user-instruction.md`, `docs/design.md` and
`docs/design/`. Claude records only the operator's **own words** verbatim,
numbered newest last, preserving spelling and punctuation. Agent/lane briefs,
handoffs, summaries and paraphrases are not operator words. Other lanes put
proposed design changes in their own reports or `docs/proposals/`; the
coordinator reconciles them with the governing record.

Original ModelOS contributions use [MIT](LICENSE); retain every explicit GPL
and upstream exception in [NOTICE](NOTICE). Do not commit vendor binaries,
firmware, models, credentials, private paths or unbounded raw data. Report
existing questionable assets to the coordinator; do not silently delete cited
evidence or rewrite history.

Use Rust 1.98.1 and the root rustfmt/Clippy settings. Run `./modelos test unit`
before publishing; changes to boot/transport additionally require
`./modelos build` then `./modelos test cpu --wait` on the same image. CI uses
GitHub-hosted Ubuntu for unit/lint. CPU is a required local pre-push gate until
the same full image can be built/fetched without private Workspace assets.
Use `git -c core.hooksPath="$PWD/tools/git-hooks" push origin HEAD:main` in the
prepared Workspace; it runs unit, the canonical build and CPU acceptance.
No persistent/shared Git configuration is changed. Do not register a self-hosted
runner or request a GitHub token: those account actions belong to the operator.
See [the current test plan](docs/test-plan.md) for the missing inputs.
Python lint/format covers tools and the migrated framework; immutable evidence
and archived harnesses retain their historical formatting. Keep style-only
changes in separate commits. Do not add tests merely to verify reversible cleanup. Core and hardware-memory
Clippy checks pass with `-D warnings`; do not reintroduce the old blanket exceptions.

New GPU gates and benchmarks enter through `./modelos test gpu|perf`, one queue
under `/workspaces/modelos/jobs`, and `flock /workspaces/gpu.lock`. Legacy system runners outside this framework remain to be retired by their
system owner; see review rev-eng #11 and docs/handoff/tests.md. They are not
qualified entry points for new work. Each job freezes its inputs and source and writes `done.json`
on success or failure. Lanes wait through their `.wait` end marker and the waker.
Short/failed streams never count as goodput; original-worker references are per
engine. Label fixtures and incomplete migrations diagnostic. Do not remove a
harness until the replacement checks pass on the merged image, its system owner
reports acceptance, and no live imports or queued inputs need the old path.
Archive cited scripts with their end state and repair unprotected links; send
protected-document link changes to the coordinator instead of editing them.

Commit **one JSONL line per measured result** to `results/index.jsonl` plus its
plan table. Include source commit, UTC date, exact command, boundary, configuration,
raw-data location/hash and current/superseded/void status. Missing historical
provenance stays missing; the document's Git commit is not an experiment pin.
See [results rules](results/README.md). All pre-v2 numbers are measured under
the old setup. The product build/run interface is the existing `modelos` CLI;
new control scripts do not become alternate user entry points.
