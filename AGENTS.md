# Agent instructions for ModelOS

- `docs/user-instruction.md` is the governing source. Whoever receives an
  instruction from the operator appends it there verbatim (numbered, newest
  last, spelling kept) in the same commit as the work it triggers. Design
  documents follow the quotes; on a conflict, fix the design.
- Only the operator's own words are recorded there. Task briefs and
  messages from Claude, the supervisor or another lane are not operator
  words, even when they quote or paraphrase the operator.
- Work on `main`: `git pull --rebase` before committing, stage only your own
  paths, never force-push or rewrite history.
