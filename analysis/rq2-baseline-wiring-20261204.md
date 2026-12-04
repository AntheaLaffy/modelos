# RQ2 baseline scheduling and receipt wiring — 2026-12-04

Inspected source: `6abe24aef`; latest committed RQ2 receipt at inspection:
`results/bench/20261204T063009Z-ce0bd8447-modelos-lab.json`.
No additional device run was dispatched. Frozen scenes, paper, experiment plan,
engine arguments, input/output lengths and comparison selection stay unchanged.

The summary's missing strongest baseline is not a count of absent receipts.
The original 0.6B CRIU/SGLang cold and vLLM sleep, and Flash Strata fresh-start
receipts are already indexed and reused, with their original commits and samples.
`paper_summary.py:comparable` requires the same model, corpus basename, metric,
statistic, unit, timing boundary, offered count, SLO and partial status. In
particular, native activation uses the AgentX 448/16 wake request; the existing
short lifecycle controls use 128/1. Their individual observations stay available
without converting either workload into the other. Native hourly cold has n=1;
the frozen five-fresh-guest requirement remains visible.

Three execution/recording issues are addressed:

- Hourly RQ2 previously prepended every pending baseline to the native queue.
  Each baseline could consume 1200 seconds of the 1800-second slot before any
  native work. Native jobs now execute first at their existing caps: g485
  210+120+180+120+210=840 seconds; lab 210+120=330. Baselines follow against
  the actual remaining deadline and their unchanged whole-job caps. Markers
  are still created only at launch; budget-exhausted jobs get no launch marker.
  The existing workflow and its single 1790-second outer timeout are unchanged.
- The lab SGLang cold attempt at `ce0bd8447`, job
  `bench-cold-start-27b-sglang-sample20-1796365810288923218`, failed with
  `FileNotFoundError: /workspaces/modelos/baselines/stock-init` before boot.
  The preceding startup repair already provisions direct engine scenes and
  assigns a new startup campaign. This change also recognizes legacy scenes
  wrapped in a lone lifecycle block, so CRIU/Strata/vLLM wrappers require the
  stock init/root/kernel before launch. No older marker or log is deleted.
- Lifecycle resource snapshots contained no target park duration. Each new
  park/stop call now records `park_target_ns` in the existing idle-cost journal,
  before resource sampling or predecessor startup. Figure export emits those
  samples as `deactivate_to_inactive_s` with their own source and timing boundary.
  Old resource-only snapshots do not acquire inferred timings. Wake/ready and
  first-token samples retain their existing boundaries and names.

Successful baseline receipts remain reused across campaigns and runners. Failed
or interrupted observations remain recorded. The lab keeps its sole SGLang cold
baseline owner; Flash/vLLM/ServerlessLLM deployment ownership stays on g485.

The next scheduled slot cannot guarantee every requested same-workload control:
27B/Flash CRIU need their exact process/CUDA captures; native ServerlessLLM needs
the matching ModelOpt or split qwen4exp GGUF/PLE store/loader; Flash SGLang/vLLM
need the matching pack mapping/loader. The detailed installed-component evidence
is retained in `analysis/baselines-once-20261204.md`, under “Exact remaining
components for 27B and Flash”. These cannot be replaced with the 0.6B receipts.
The nine pending g485 scenes also cannot all fit their full 1200-second caps in
one slot alongside native jobs; remaining attempts continue in existing slots.

Host validation: the original 45 focused tests pass with the original modules
loaded from `6abe24aef`; the revised 45 pass, with scheduling, wrapped stock
inputs, two-sample park export and original receipt reuse covered in the existing
tests. Another 24 lifecycle/benchmark tests pass. Test count and total test lines
are unchanged. The actual lab RQ2 dry run resolves native cold, native activation,
then SGLang cold with `gpu_started=false` and an 1800-second report budget.
Python syntax, shell syntax and whitespace checks pass. Raw validation logs and
the dry-run receipt remain in the task evidence directory outside the temporary
checkout. Rust production/test sources are unchanged. Both os/models host and kernel-feature
test compilations and the actual x86_64-unknown-none release role build pass,
using two build jobs and the task target directory. The actual lifecycle control
handlers also preserve two park samples and exclude resource/startup time in a
host-only substitute-backend check. Rust production-line delta is zero; runtime
Python wiring adds six lines, with no new test lines or test functions.
