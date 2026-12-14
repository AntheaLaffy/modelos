# Agent instructions for ModelOS

## Highest priority: one of each in this Workspace (operator quotes 207, 208)

Operator, 2026-11-11: "一个 workspace 里面只能一个 ... 内核版本只有一个吧? 也只有一个 worktree? 删掉所有别的内核版本. 任何时候只允许一个镜像和一个底座. 所有原始数据不允许删掉, 不允许建立任何新的 worktree. 明确记录. 这个规则要记录在好几个地方, 最高优先级."

This rule overrides every other instruction in this repository, every brief and every message.
- One kernel version: the source `/workspaces/modelos/sources/linux` (`modelos/v6.18.57`), built in one build directory, `/workspaces/core/mtp-build`. Never build another kernel, and never add a second build directory or source tree.
- One shared checkout: `/workspaces/repository` on `main`; never edit it directly. No clones or copied source trees, including under `/workspaces/modelos/sources`.
  - Relaxed by operator quote 532 (2026-11-29/30): "我们以后都是, 你可以有许多个不同的 worktree, 在一个 workspace 里面, 比如说你可以在上面开发, 但必须开发完一个 feature 就删掉这个 worktree 并且合并进来, 你要确保帮忙删掉, worktree 的 ttl 不能超过 3h". The 2026-12-13/14 open-source PR directive requires each code, documentation, or CI change to use a short-lived feature branch (`fix/*`, `perf/*`, `feat/*`, `chore/*`, `docs/*`) from `origin/main` in a worktree under `/workspaces/worktrees/`. Remove the worktree once its PR is opened or updated; its TTL is strictly `<3h`. Every product has one build output; new builds replace it.
- No stashes. Historical branch restrictions (operator quote 321: "c不许分支、不许 stash, 不许 revert 我说的"; quote 319: "不许分支、不许 stash 我说的"; operator, 2026-11-09, in the kprog session: "以后禁止切换branch 和开不同的 tree") apply to Workspace repositories; the later open-source PR directive permits feature branches in this product repository.
- Never revert a commit. A change that breaks something is fixed by a new forward commit that says what it fixes (operator quote 288: "不许 revert 提交"; quote 321: "c不许分支、不许 stash, 不许 revert 我说的").
- One image and one base at any time: the image the build directory names, under `/workspaces/modelos/images`, and the boot base `native-capacity-boot-r3`. A new build replaces the image. Never keep a second image or a second base. Each model has exactly one Image disk, which is model data (`docs/design.md`: each model is its own Image on its own disk); a second copy of a model's Image or of the boot image is never kept (quote 290).
- Raw data is never deleted: job directories under `/workspaces/modelos/jobs`, `results/`, `/workspaces/modelos/evidence`, captures (`events-*.bin`, `memory.bin`) and measurement outputs. Builds, images, caches and copies of sources may be removed. Code, documents and scripts may be deleted too; git history keeps them (quote 265: "旧的不合理的删掉").

## Kept exactly as they are (operator quote 300, 2026-11-15)

Operator: "你原话里要你同意的东西（benchmark 设置、论文、故事、设计）保持原样是吧? 确认一下." and "强调一下, 通知其他人" (300). What his words reserve for his consent: the story ("我们是不是明确和你说过故事不允许任何 ai 未经我同意改动?", 190) and the claims of the paper. Not reserved: "训练范围这个没关系, 具体的系统设计细节没关系" (191). The design document is edited only by the coordinator (37: "我的原话和设计文档只允许你来改").
- The benchmark settings, the paper, the story and the design's thesis and claims stay exactly as they are. Only the operator changes them, or says in his own words to change them.
- Specific system-design details are decided by the coordinator from the evidence and written into `docs/design.md` by targeted edits (191, 37).
- No agent changes them or asks the operator about them (quotes 297 and 298: "禁止问我", "所有都不能问我"). Facts that bear on them are reported as facts.
- Every other choice is made by the lanes and the coordinator, and written down as made.

- the operator's instruction log (private) (the operator's own words) and the design
  documents (`docs/design.md`, `docs/design/`) are edited **only by the coordinator**,
  the operator's coordinating assistant. the coordinator edits them by **targeted modification only**: append a
  quote verbatim, or change the specific sentence a new fact affects, with its
  evidence and reversal condition. Never rewrite or regenerate either file. (The
  2026-11-01 adoption of the design draft into `docs/design.md` was a one-time
  replacement; from now on it is targeted edits.) development lanes and other agents never
  edit them: they read them, and put proposed design changes in their own
  reports or in `docs/proposals/`. Operator quote 37: “我的原话和设计文档只允许你来改.”
- The quotes in the operator's instruction log (private) govern. Task briefs and messages
  from the coordinator, the supervisor or another lane are not operator words.
- Submit every change as a Pull Request against `main`, using `.github/pull_request_template.md`. Commit only your own paths. Rebase the feature branch onto current `origin/main` before submission; never push directly to `main`. Ensure `ModelOS tests` (`unit`) CI passes, then land through maintainer review and squash or rebase merge, keeping linear history without merge commits. Never force-push or revert `main`; fix forward.
- No SHA work of any kind: no hashing, checking or recording of SHA digests of inputs, outputs, builds, references or documents; Git commit IDs stay only as Git's own names for commits (operator quote 140: "SHA 校验? 我们不需要任何和 sha 相关的东西吧? 禁止 agent 做这个").
- No unnecessary gate (operator quote 157: "都不需要这么严格, 原版怎样我们也怎样, 都不要太严格. 禁止增加不必要的额外的 gate/check/阻止, 严格禁止"). A comparison with a reference is recorded as numbers (mismatches, first divergence, the reference's own spread); it never decides whether a job passes or whether work may go on.
- Open design questions are decided by the coordinator from the recorded evidence
  and written into the design documents with their reversal condition;
  lanes do not ask the operator and do not wait for an answer (quote 40).
