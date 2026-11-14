# eval

One-off evaluation scripts and the recorded traces they replay. Distinct from
`bench/`: a bench scene is part of the manifest and writes an indexed job,
while a script here answers one question and keeps its trace as raw data.

- `replay/` — Step replay on a null GPU: reads a recorded Flash job, fits
  what each Op cost, and re-prices the job with no device. `./modelos replay
  <job>`. It is the design's cost table, not a measurement of a live GPU.
- `strata/bench.py` — drive the packaged engine over HTTP for a baseline, or
  emit an untimed token reference for comparison. It does not mount an image
  of its own; it talks to a booted one.
- `strata/observe.py`, `strata/http_client.py` — the client side of that
  comparison.
- `qwen4-trace-hour.jsonl` — a recorded hour of request shapes (case id,
  model id, input/output token counts, text), used to replay a realistic mix
  rather than a synthetic one.
- `vllm-qwen4-trace.json` — the same mix in the comparator's format.

A trace here is evidence: the shapes a claim was measured on. Keep it if a
result cites it, even after the script that wrote it is replaced.