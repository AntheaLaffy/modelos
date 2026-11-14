# Stock-Linux baseline workers

Frozen stock-Linux SGLang, vLLM and TensorRT-LLM workers and preparers stay here unchanged. Submit their
pinned workload and server artifacts with ./modelos test perf --config MANIFEST through the shared
queue/launcher/gate. The former standalone guest, run.sh and ModelOS native-image variants are historical
source under experiments/pre-one-system/serve/perf (since deleted). Old reports do not qualify the new
system.

These workers live in `eval/workers/` because they are the evaluation side (`docs/todo.md`, quote 281: one
entry point, no bench scripts beside it). The former `serve/perf/` path is the one `results/perf/` evidence
and the audit notes still cite.

Recorded GPU capture postprocessors live in
[experiments/profile-analysis](../../experiments/profile-analysis/README.md). Current serving pairs use
`./modelos perf --compare`; shared counters are defined in `os/platform/profile.h`.

Uncalled historical ledger runners and report generators were retired. Their completed reports, raw
evidence and source revisions remain retained; current measurements and pair tables use the shared
evaluation entry points.