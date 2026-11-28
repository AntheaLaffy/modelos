# Contributing

Read [`AGENTS.md`](AGENTS.md), the operator's
the operator's instruction log (private) and the [design](docs/design.md) first.
`AGENTS.md` holds the rules that override everything else in this repository.

## One tree

- One checkout, `/workspaces/repository`, on `main`. **No worktrees or clones** —
  a second tree of the same project is forbidden (operator quotes 207, 208, 290).
- No branches and no stashes (operator quote 321: "c不许分支、不许 stash, 不许 revert 我说的"; quote 319: "不许分支、不许 stash 我说的"; operator, 2026-11-09, in the kprog session: "以后禁止切换branch 和开不同的 tree").
- Never revert a commit; fix forward with a new commit (operator quote 288:
  "不许 revert 提交"; quote 321: "c不许分支、不许 stash, 不许 revert 我说的").
- One kernel source, one build directory, one Image, one boot base. A new build
  replaces the previous Image; a second copy is never kept.
- Raw data is never deleted: job directories, `results/`, captures and
  measurement outputs stay. Builds, images, caches and copies of sources may go.

## Changing code

```sh
git pull --rebase origin main
# edit, build, test
git add <explicit paths>        # never `git add -A`: peers are dirty in this tree
git commit -m "What the change does, and why"
git push origin main
```

- Stage only your own paths. Announce an edit to another lane's file in
  `COORDINATION.md`.
- Verify with the narrowest check that exercises the change:

  ```sh
  ./modelos test unit     # cargo test --lib over os/ — the runtime's own tests
  ./modelos build         # one kernel and one Image
  ```

  The canonical Cargo target directory is set in `.cargo/config.toml`; do not
  override it.
- A commit that breaks the build is fixed in the next commit, before other work.

## Where things live

[Repository layout](docs/repo-layout.md) lists every directory with its owner
and its one public interface. A directory's README says what the module does,
what it depends on and how to test it; public Rust items carry `///` doc
comments and every module file opens with `//!`.

## Editing the design

Only the coordinator edits the operator's instruction log (private), `docs/design.md` and
`docs/design/`, by targeted change: a quote verbatim, or the one sentence a new
fact affects, with its evidence and reversal condition. Other lanes put
proposed design changes in their own reports or `docs/proposals/`.

## Measurements

A measured result is one JSONL line in `results/index.jsonl` plus its plan
table: source commit, UTC date, exact command, boundary, configuration,
raw-data location and status (current, superseded or void). Keep bounded
evidence with its report; weights, disks, firmware, builds and large traces
stay outside Git. Never commit credentials, vendor binaries or unbounded raw
data. Label unknown, pending and superseded work as such, and do not promote a
green build into a working-system claim.

## Licensing

Original ModelOS code is [MIT](LICENSE); GPL and third-party exceptions are
listed in [NOTICE](NOTICE) and retained.
