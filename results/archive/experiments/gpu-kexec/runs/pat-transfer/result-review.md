# Result review

Self-review only; the lane brief forbids additional agents. No independent
review is claimed. This review does not broaden the experiment.

- Completion: all four planned cells have three valid independent guests;
  the separate preflights include a rejected setup and are excluded explicitly.
- Recompute: copied raw JSON/console timestamps independently reproduce all
  twelve copy intervals and host first-token deltas in samples.csv. Each
  target hash matches its frozen variant artifact; controls share source,
  cubin, model, prompt, copy algorithm and producer, differing in cache config.
- Correctness: all tokens equal the independent frozen CPU reference59039;
  all full payload checks pass; K1 checks smoke, releases CUDA context normally
  and logs shutdown keep=0. Every persistent launch releases, RM free succeeds,
  kernel-only context markers remain, all own guests exit, vendor remains 10de.
- Mechanism: original warm has PAT disabled yet a WC-capable inherited table;
  original cold lacks WC. Enabling normal setup yields WC on both paths. Source
  RAM remains WB; actual PTE/MSR observations support the attribution rather
  than an expectation embedded in an acceptance check.
- Scope/fairness: nokaslr is a recorded preflight fixture correction applied
  to all final cells. Three samples support a large local mechanism contrast,
  not P99/SLO estimates. Host cold/K1 boundaries differ, so target-relative
  times and full-preparation times are also reported. The deliberately broken
  original profile is an ablation, never a strongest-Linux baseline.
- Limitations: shared-host clocks/power are uncontrolled; full copy+barrier
  timing is not a DMA completion benchmark; only the first prompt/token is
  exercised. No retained KV, general request resume, K2 adoption, mature-backend
  qualification or external-system superiority is shown.

Run status: valid. Tested hypothesis: supported at this configuration boundary.
Research value: supporting control repair, not an independent contribution.
Paper impact: mechanism/workload boundary and startup measurements recorded
under their cache setup. Next decision: adopt correct cache setup as baseline; evaluate
actual retained request state against it before a C2 recovery advantage claim.

The public-recipe rebuilt default also passes a separate full payload, token
and drain/free cold acceptance. Its result is retained separately and adds
no row to the predeclared 12-sample comparison.
