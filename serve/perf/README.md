# Stock-Linux baseline workers

Frozen stock-Linux SGLang, vLLM and TensorRT-LLM workers and preparers stay here unchanged. Submit their pinned workload and server artifacts with ./modelos test perf --config MANIFEST through the shared queue/launcher/gate. The former standalone guest, run.sh and ModelOS native-image variants are historical source under experiments/pre-one-system/serve/perf (since deleted). Old reports do not qualify the new system.

Recorded GPU capture postprocessors live in [experiments/profile-analysis](../../experiments/profile-analysis/README.md). Current serving pairs use `./modelos perf --compare`; shared counters are defined in `serve/platform/profile.h`.

Uncalled historical ledger runners and report generators were retired. Their completed reports, raw evidence and source revisions remain retained; current measurements and pair tables use the shared evaluation entry points.
