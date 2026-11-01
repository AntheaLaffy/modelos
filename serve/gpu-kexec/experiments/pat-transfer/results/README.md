# PAT transfer evidence

Owner report: [measured result](../results.md), [plan/deviations](../plan.md),
[self-review](../result-review.md).

- [samples.csv](samples.csv): all 12 final samples, raw PVC paths, actual PAT
  observations, copy/first-token intervals and timing boundaries.
- [artifacts.json](artifacts.json): source/input pins, frozen image/config/disk
  hashes, compiler and platform; [config-diff.txt](config-diff.txt): treatment.
- [summary.txt](summary.txt): recomputable medians and ranges.
- [runs/](runs/): byte-preserved result.json and bounded console excerpts for
  each final guest. Full logs remain at the CSV's immutable raw paths.
- [preflight/](preflight/): original success, fixed payload rejection and
  diagnostic success, excluded before the final matrix and retained explicitly.

All final samples validate the real model/cubin, first token, drain/free and
post-exit GPU state. This supports the cache-state attribution; it is not a
comparison with tuned Linux or evidence of resumed request/KV state.

[default-acceptance/](default-acceptance/) records the separate public-recipe
rebuild acceptance. It is not an additional performance repetition.

During the subsequent request-state experiment, the shared PVC reached99%.
The owner removed only its two completed PAT staging disk clones after their
hashes had been recorded. Frozen target kernels, configs, all raw logs and
common immutable model/cubin/base-disk inputs remain. `pat-transfer.sh run`
reconstructs those staging disks; bit-identical filesystem images are not
promised. No other lane's data was cleaned.
