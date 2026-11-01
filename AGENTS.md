# Agent instructions for ModelOS

- `docs/user-instruction.md` (the operator's own words) and the design
  documents (`docs/design.md`, `docs/design/`) are edited **only by Claude**,
  the operator's coordinating assistant. Claude edits them by **targeted modification only**: append a
  quote verbatim, or change the specific sentence a new fact affects, with its
  evidence and reversal condition. Never rewrite or regenerate either file. (The
  2026-11-01 adoption of the design draft into `docs/design.md` was a one-time
  replacement; from now on it is targeted edits.) Codex lanes and other agents never
  edit them: they read them, and put proposed design changes in their own
  reports or in `docs/proposals/`. Operator quote 37: “我的原话和设计文档只允许你来改.”
- The quotes in `docs/user-instruction.md` govern. Task briefs and messages
  from Claude, the supervisor or another lane are not operator words.
- Work on `main`: `git pull --rebase` before committing, stage only your own
  paths, never force-push or rewrite history.
- Open design questions are decided by Claude from the recorded evidence
  and written into the design documents with their reversal condition;
  lanes do not ask the operator and do not wait for an answer (quote 40).
