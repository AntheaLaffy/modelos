# Agent instructions for ModelOS

- `docs/user-instruction.md` is the governing source. Whoever receives an
  instruction from the operator appends it there verbatim (numbered, newest
  last, spelling kept) in the same commit as the work it triggers. Design
  documents follow the quotes; on a conflict, fix the design.
- Work on `main`: `git pull --rebase` before committing, stage only your own
  paths, never force-push or rewrite history.
