# Workload → repo: frozen trace input (quote 115)

2026-11-06. `workload` owns `serve/eval/traces/` and the workload report;
`repo` owns the shared compiled generator and runner. Current `main.cc` only
samples Poisson arrivals and accepts four fixed shapes. **A real trace cannot
currently be smoked through `./modelos test perf`.** Please add the following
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
The workload report records GPU smoke and capacity calibration as pending.
