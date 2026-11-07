# Frozen public workload replays

Selection, papers read, dataset terms, rescaling, limitations and optimization
priorities: [workload report](../../../docs/osdi/workload.md).
Generator/runner support request: [repo handoff](../../../docs/handoff/workload.md).
This directory contains **inputs**, not measured performance results.

`manifest.json` pins every frozen file. `sources.json` pins bounded downloaded
inputs under `/workspaces/datasets/traces/`, the existing ShareGPT parent, and
two production tokenizers. Never send input IDs instead of text. MoE text uses
the production Flash-Next GGUF vocabulary; many-model prompts use the tokenizer
of their selected Qwen3-0.6B or Qwen3.8-Flash-Next model; other scenes use Qwen3. Every output count is fixed, with ignore-EOS.

```sh
python3 serve/eval/traces/fetch.py --unrar /path/to/rar5-capable/unrar
/workspaces/venvs/perf-sglang/bin/python serve/eval/traces/build.py
python3 serve/eval/traces/analyze.py --output /workspaces/datasets/traces/analysis.json
# Repeat with --source-time for original seconds, especially parking analysis.
```

`fetch.py` needs ijson only when regenerating the ShareGPT subset, as does the
shared `corpus.py`. Existing workspace installation is under
`/workspaces/serve/loadgen-tools/root/usr/lib/python3/dist-packages`; add it to
`PYTHONPATH` if needed. No account or token is used. It streams the first 20,000
BurstGPT physical rows and the first 6,000 ShareGPT prompts. Functions is decoded
twice from the 18 MB RAR to select the first day; no full decoded CSV is retained.

Rows are JSONL with `arrival_ns`, `input_tokens`, `output_tokens`, `shape`, `text`,
`model_id`, `case_id`, `source_row`, `source_arrival_s`, `content_source`, and
`references`. Prefix rows additionally retain every `prefix_hash_ids` entry
and `prefix_block_tokens=512`. Text materializes the complete prefix trie,
including partial final blocks; a single `prefix_group` alone cannot represent
this trie. Distinct nodes have explicit markers to prevent accidental equality.
**That structural text is unsuitable for MoE routing evaluation.**

`references={}` is intentional: only an independently run original worker may
supply output token vectors and text. `smoke.jsonl` is the first four Azure code
rows, with original lengths and exactly the same rescaled offsets. It must use
the shared compiled client, runner and launcher once replay support lands; the
current Poisson implementation cannot read these schedules. No Python replay
client or private QEMU launcher is supplied.

Frozen rates (4/1/0.25 rps) are conservative path-development rates, **not
measured RTX 5090 capacities**. For a final scene, first measure stock capacity
on its exact mixed shapes/model/precision and frozen setup, then freeze
0.25/0.5/0.75/1/1.25 of that capacity using:

```sh
python3 serve/eval/traces/rescale.py serve/eval/traces/azure-code.jsonl \
  --capacity-rps "$MEASURED_CAPACITY" --load 0.5 \
  --capacity-evidence "$MEASUREMENT" \
  --output /workspaces/datasets/traces/calibrated-azure-code.jsonl
```

Uniform dilation retains all gap ratios, idle intervals, ties and ordering. This
follows the capacity-relative *goal* used by BlitzScale, but does not implement
its TraceUpscaler method or copy a cluster GPU-count ratio. Compare every system
on the same frozen rate, never normalize each system against itself.

Tiny files qualify no P99.9 latency statement and no SLO result. The 8192 total
context eligibility filter and first-window selection are explicit in the
manifest; these fixtures do not represent a complete production day or the
full Mooncake long-context distribution. The many-model file keeps *all* 1331
arrivals of a declared 32-function low-rate pool across day one (compressed to
5320 s), retains each original function in `source_function_id`, and binds sorted function
identities alternately to Qwen3-0.6B and Qwen3.8-Flash-Next IQ3_S. This is two
real model Images, not32 different models. Each text round-trips to128 tokens
under its selected tokenizer. The128/128 shape is synthetic because FaaS has
no LLM token counts. Model identity must never be silently dropped. Exact
references remain empty until the two original workers supply their outputs.
