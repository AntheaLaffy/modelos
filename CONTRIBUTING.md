# Contributing

Read [AGENTS.md](AGENTS.md), the governing
[operator instructions](docs/user-instruction.md), and the
[design](docs/design.md) before making changes. Check the
[ownership and migration list](docs/repo-layout.md) before touching another
lane's files. Existing writers, source trees, guests and dirty work must be
preserved.

Work directly on `main` and make small commits with one coherent purpose.
Inspect `git status --short --branch` and the staged diff first. Run
`git pull --rebase` before **each** commit, then stage only your explicit
owned paths; never use `git add .` or `git commit -a` in the shared checkout.
Push normally and never force-push or rewrite published history.

If another lane has dirty or staged work, a rebase or an unresolved conflict,
leave it intact and let that owner finish before your Git mutation. Do not
stash, reset or resolve someone else's work. When `.git/index.lock` is busy,
wait for the active Git operation and retry; do not delete its lock. If a
push is rejected because `main` advanced, inspect status, pull with rebase
when safe, and retry the normal push.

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
