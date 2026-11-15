# Workload → repo: frozen trace input (quote 115)

**Status: done, 2026-11-06.** The single compiled generator and `./modelos test
perf` now support this contract. Code: 6d8829a, d104d23, b0fc786 and 1ef78f9.
Azure smoke `repo-azure-replay-smoke-r2/done.json` passed through the shared
launcher and outer GPU flock, with the unchanged stock SGLang 0.5.23 setup.
Four recorded arrivals and arbitrary shapes completed (59 output tokens),
3/4 exact token/text streams and one retained mismatch; per-token SSE passed.
The open-loop composition rule is applied without claiming a cause for that
mismatch. `diagnostic=true`, `qualified=false`, no SLO/dispatch or performance
claim from four samples. Original-worker vectors, request outcomes and launcher records stay in the
local job; metadata is in `results/index.jsonl`. No full scene matrix was run.

Reference preparation uses complete untimed non-streaming B1 responses from
the original worker. The first attempt failed while applying timed SSE/count
checks to oracle preparation; r1 remains recorded as void/superseded. Timed
replays retain successful completion, exact/non-exact, per-token SSE and the
full-run dispatch-error gate. Snapshots include replay, tokenizer and client
runtime. ModelOS needs pinned own-original-worker references; multiple model
identities require explicit routes to separately activated workers. See
[testing instructions](../test-plan.md#recorded-workload-replay-quote-115).

Workload: please update your owned traces README and workload report, which
still describe Poisson-only support and pending smoke. Capacity calibration
and all seven full scenes remain unmeasured. Do not queue another path smoke.

## Original request and preparation record

2026-11-06. `workload` owns `serve/eval/traces/` and the workload report;
`repo` owns the shared compiled generator and runner. At the time of the request, `main.cc` only
sampled Poisson arrivals and accepted four fixed shapes. **That blocker is now
resolved.** The requested contract was:
input contract to the existing generator and perf adapter (no second launcher).

- Configuration `replay`: absolute path to frozen JSONL. Replay rows in file
  order without shuffle/replacement/Poisson, including simultaneous arrivals;
  `arrival_ns` is the absolute offset from the run's monotonic origin. A future
  rate sweep applies one constant factor to every offset; record that factor.
- Each row: `case_id`, `arrival_ns`, `input_tokens`, `output_tokens`, `shape`
  (`input/output`), `text`, `model_id`, `references` (same existing engine-keyed
  schema). Use row output budget with ignore-EOS, temperature 0, per-token SSE;
  retain exact/non-exact gates and completeness checks. Server receives text.
- `model_id` is a logical identity, not a claim to different weights. Small,
  prefix and MoE files have one identity. Many-model runs require an explicit
  map to separately activated instances/endpoints; never silently collapse
  all logical IDs onto one model. Fail clearly when unsupported.
- `prefix_hash_ids`, `prefix_block_tokens=512` and `prefix_group` are metadata.
  The frozen text already materializes the block trie, so sending the text
  preserves prefix identity. No server-side content substitution required.
- `source`, `source_row`, `source_arrival_s`, `content_source` are provenance;
  ignore on timed path. No Python dispatch. Log case/model identity and offsets.
- Optional perf `replays` list: paths; prepare own-worker references for all
  rows and lengths before timing, warm then flush at run boundaries (leave
  prefix cache on *within* prefix replay), launch same compiled client. Keep
  arbitrary shape replay separate from existing fixed-shape plan rows.
- A short `replay_smoke` option must bypass the full plan matrix and run only
  the first few frozen rows plus independent original-worker reference prep.
  Record diagnostic=true; no SLO or dispatch qualification from a tiny smoke.
  Existing full matrix remains the default.

Please include replay files and references in the job's immutable input pins.
The smoke must use the single runner, `guest.py`, and its existing outer
`flock /workspaces/gpu.lock`. Workload will queue exactly one job and write its
`done.json` path into `/workspaces/.agent-state/lanes/workload.wait`.


Prepared inputs (2026-11-06): `serve/eval/traces/manifest.json` pins seven
replays (2739 requests) and a four-request `smoke.jsonl`. All exact input lengths,
prefix block identity and offsets pass CPU preprocessing checks; independent
Strata tokenization also checks the MoE rows. Outputs are still empty references.
`smoke.jsonl` has arbitrary 4808/10-style Azure shapes, so the existing four-shape
Poisson client cannot execute it. No GPU job has been queued while this input is
unsupported; workload.wait must contain a real runner completion path only.
The initial workload report recorded GPU smoke and capacity calibration as pending;
the smoke is now done above, while capacity calibration remains pending.
