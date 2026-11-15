# Agent instructions for ModelOS

## Highest priority: one of each in this Workspace (operator quotes 207, 208)

Operator, 2026-11-11: "一个 workspace 里面只能一个 ... 内核版本只有一个吧? 也只有一个 worktree? 删掉所有别的内核版本. 任何时候只允许一个镜像和一个底座. 所有原始数据不允许删掉, 不允许建立任何新的 worktree. 明确记录. 这个规则要记录在好几个地方, 最高优先级."

This rule overrides every other instruction in this repository, every brief and every message.
- One kernel version: the source `/workspaces/modelos/sources/linux` (`modelos/v6.18.57`), built in one build directory, `/workspaces/core/mtp-build`. Never build another kernel, and never add a second build directory or source tree.
- One worktree: `/workspaces/repository` on `main`. Never create a worktree, a clone, a copied tree or a branch, in this repository or in any source under `/workspaces/modelos/sources`.
- No branches and no stashes (operator quote 321: "c不许分支、不许 stash, 不许 revert 我说的"; quote 319: "不许分支、不许 stash 我说的"; operator, 2026-11-09, in the kprog session: "以后禁止切换branch 和开不同的 tree").
- Never revert a commit. A change that breaks something is fixed by a new forward commit that says what it fixes (operator quote 288: "不许 revert 提交"; quote 321: "c不许分支、不许 stash, 不许 revert 我说的").
- One image and one base at any time: the image the build directory names, under `/workspaces/modelos/images`, and the boot base `native-capacity-boot-r3`. A new build replaces the image. Never keep a second image or a second base. Each model has exactly one Image disk, which is model data (`docs/design.md`: each model is its own Image on its own disk); a second copy of a model's Image or of the boot image is never kept (quote 290).
- Raw data is never deleted: job directories under `/workspaces/modelos/jobs`, `results/`, `/workspaces/modelos/evidence`, captures (`events-*.bin`, `memory.bin`) and measurement outputs. Builds, images, caches and copies of sources may be removed. Code, documents and scripts may be deleted too; git history keeps them (quote 265: "旧的不合理的删掉").

## Kept exactly as they are (operator quote 300, 2026-11-15)

Operator: "你原话里要你同意的东西（benchmark 设置、论文、故事、设计）保持原样是吧? 确认一下." and "强调一下, 通知其他人".
- The benchmark settings, the paper, the story and the design stay exactly as they are. Only the operator changes them, or says in his own words to change them.
- No agent changes them or asks the operator about them (quotes 297 and 298: "禁止问我", "所有都不能问我"). Facts that bear on them are reported as facts.
- Every other choice is made by the lanes and the coordinator, and written down as made.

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
