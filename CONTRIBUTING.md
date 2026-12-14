# Contributing

Welcome! Read [`AGENTS.md`](AGENTS.md) and the [design](docs/design.md) first.
`AGENTS.md` holds the rules that override everything else in this repository.

## Workspace resources

- `/workspaces/repository` remains the shared checkout on `main`; never edit it
  directly. Develop in a short-lived feature worktree under
  `/workspaces/worktrees/`, with a TTL strictly `<3h`, and remove it once the PR
  is opened or updated. No clones, copied source trees, or stashes.
- Never revert a commit; fix forward with a new commit (operator quote 288:
  "不许 revert 提交"; quote 321: "c不许分支、不许 stash, 不许 revert 我说的").
- One kernel source, one build directory, one Image, one boot base. A new build
  replaces the previous Image; a second copy is never kept.
- Raw data is never deleted: job directories, `results/`, captures and
  measurement outputs stay. Builds, images, caches and copies of sources may go.

## Changing code

Every code, documentation, or CI change uses a feature branch from `origin/main`
named `fix/*`, `perf/*`, `feat/*`, `chore/*`, or `docs/*` and a Pull Request against
`main`.

```sh
git -C /workspaces/repository fetch origin main
git -C /workspaces/repository worktree add -b fix/short-description /workspaces/worktrees/short-description origin/main
cd /workspaces/worktrees/short-description
# edit, build, test
unset RUST_MIN_STACK
git add <explicit paths>
git commit -m "What the change does, and why"
git fetch origin main
git rebase origin/main
git push -u origin fix/short-description
gh pr create --base main
```

Use [the PR template](.github/pull_request_template.md) to describe the problem,
necessity, exact production/test/documentation line deltas, and verification.
Keep one independent root cause or cohesive capability per PR and net Rust test
lines `<= 0` unless explicitly approved; avoid fake mocks and unrelated refactors.
Once the PR is opened or updated, leave the worktree and remove it:

```sh
cd /workspaces
git -C /workspaces/repository worktree remove /workspaces/worktrees/short-description
```

Ensure `ModelOS tests` (`unit`) CI passes. Same-repository PRs run unit CI;
fork PRs do not automatically run on the self-hosted runner. Maintainers review
and land changes by squash or rebase merge onto `main`, keeping linear history
without merge commits. Never push directly to, force-push, or revert `main`.

- Stage only your own paths. Announce an edit to another lane's file in
  `COORDINATION.md`.
- Verify with the narrowest check that exercises the change:

  ```sh
  unset RUST_MIN_STACK   # default thread stack, matching unit CI
  ./modelos test unit     # cargo test --lib over os/ — the runtime's own tests
  ./modelos build         # one kernel and one Image
  ```

  The canonical Cargo target directory is set in `.cargo/config.toml`; do not
  override it.
- Require zero new compiler warnings. Distinguish host unit checks from hardware
  benchmark receipts; host-only tests do not establish hardware latency gains.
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
