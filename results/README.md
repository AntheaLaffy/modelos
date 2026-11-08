# Results and provenance

**No final plan-v2 table has been measured.** Existing performance numbers are
**measured under the old setup**. Four-vCPU/user-network/noisy-host observations,
ID-only controls, component checks and full text HTTP requests have different
boundaries. Do not combine their rates or claim an OS gain from them.

| Index | Contents / authority |
|---|---|
| [historical.jsonl](historical.jsonl) | 10,624 numeric report rows at `ef8171b`: every numeric Markdown table/prose row in 378 project reports/guides; exact source line and all numeric tokens |
| [artifacts.jsonl](artifacts.jsonl) | 2,403 retained JSON artifacts: canonical/original path, every numeric leaf covered, and direct metadata pointers where present |
| [reports.json](reports.json) | Per-report table boundary/provenance fields, source snapshot/content commit, status and explicit missing fields |
| [index.jsonl](index.jsonl) | Append-only lane measurements going forward; initially empty |
| [dispositions.json](dispositions.json) | Explicit superseded/void claim boundaries; failure counts remain valid observations |
| [archive](archive/README.md) | Retained test/audit/kernel/L2/kexec records, including FAIL/not_run |
| [migration receipts](../docs/maintenance/evidence-moves.json) | Where records moved; old filesystem paths still resolve |

To look up a historical number, search `historical.jsonl` for its numeric token,
join `report` to `reports.json`, then open the exact original line using
`git show ef8171b:SOURCE_PATH`. `content_commit` identifies a document blob,
**not the experiment's source revision**. Table/section headings are retained.
Source text remains in Git instead of being duplicated into this metadata index.
`artifacts.jsonl` complements the human report index: command/configuration and
qualification fields use exact JSON pointers into the retained artifact, while
date/source commit remain null unless explicitly present. Numeric token arrays
are covered by their artifact and leaf count, not copied into a second raw dump.
Raw token arrays, timestamps and profiler dumps are evidence, not independent
headline claims; use each report's linked JSON/manifest for those values.
Literature, operator words, design targets and proposals are excluded and listed
explicitly in `reports.json`. Numbers added after this audit need lane entries.

Every report record has `boundary`, `date`, `commit`, `command`,
`configuration`, `raw_data`, `status` and `setup`. **Null means provenance is
missing or has not been transcribed from the owner evidence.** This audit does
not certify historical reproducibility. In particular, a document date or
Git blob commit is never substituted for the measurement date/source commit.
Follow the owner's exact PASS/FAIL/not_run verdict and stated limitations.
`superseded` by the v2 protocol means reruns are pending, not that a replacement
measurement already exists. Failed numerical gates cannot supply serving rates.

## Final result destinations

These files are empty (`rows: []`, `status: not_run`) on purpose. Their rows
must obey [row-schema.json](tables/row-schema.json) and the coordinator's
[plan v2](../docs/osdi/plan.md); the plan wins over this index.

| Plan table | Destination | Required boundary |
|---|---|---|
| Q1 serving | [q1-serving.json](tables/q1-serving.json) | Complete text HTTP/SSE, same production client, exact gates, closed/open loop and SLO goodput |
| Q2 time | [q2-gpu-time.json](tables/q2-gpu-time.json) | Common-clock GPU and CPU account; overlapping intervals remain overlapping |
| Q3 lifecycle | [q3-lifecycle.json](tables/q3-lifecycle.json) | Cold start, serving-to-activation, RAM/disk and idle cost, each separately defined |
| Q4 offload | [q4-offload.json](tables/q4-offload.json) | 32 GiB RAM + 32 GiB VRAM; resident experts, cold n-gram disk; quality and zero expert reads |
| Q5 generality | [q5-generality.json](tables/q5-generality.json) | Per-model/engine full serving gate, including Qwen3-8B |
| Q6 layers | [q6-attribution.json](tables/q6-attribution.json) | Final same Image/engine Linux control and kernel-alone attribution |

## Register one result per line

Each lane commits **one JSON object per result** to `index.jsonl`, together
with the matching table row. Use these fields:

```json
{"id":"UTC-lane-shape-repeat","table":"q1-serving","boundary":"exact measured endpoints","date":"UTC timestamp","commit":"40-hex source revision","command":["exact","argv"],"configuration":{"plan_version":2,"model":"...","guest":"...","launcher_manifest":"...","quiet_host_receipt":"..."},"raw_data":[{"location":"durable path or URL"}],"status":"current","setup":"plan-v2","values":{"metric":0}}
```

The snippet is a field example, not a measurement. Include client dispatch
error, actual vCPU/I/O placement, environment/model/image paths and producer commits, repeats,
token failures and literal qualification status where required. All final rows
need the shared launcher and quiet-host receipts. Use `superseded` with
`superseded_by` pointing to the replacement **result id**, or `void` with
`void_reason`; preserve the original number. Do not rewrite another lane's row
to disguise a failed stream, changed setup or missing raw artifact. Large data
stays outside Git, with durable locations and producer commits in the row.

`tools/index_results.py` reproduces the frozen historical numeric inventory;
it does not generate experimental provenance or promote a result. Input-bearing
`docs/perf/results`, megakernel/kernel-trim evidence and selected GPU records
remain where frozen code reads them, as explained in the archive index.

## Unified test records

`./modelos test unit|cpu|gpu|perf` writes the versioned envelope defined in
`serve/eval/result.py`; see [the test plan](../docs/test-plan.md). Run
`python3 tools/index_result.py /path/to/done.json --table conformance` to print
one small metadata line for `index.jsonl`. Include that line in the lane commit;
raw responses, console logs, disks and per-run evidence stay outside Git.
The commit/configuration records distinguish framework source from system-image
source and retain input paths and producing commits. Pre-M5 runs stay **diagnostic** and do not
populate final plan tables. A failed gate remains a failed observation even if
a subsequent stock CUDA health guest passes. Hosted unit/lint and required local CPU acceptance are separate receipts.

CPU-accounting correction (rev-eng #9): version 2 counts each process Tgid once.
Earlier explicit-PID costs that summed QEMU plus its CLONE_THREAD vhost TIDs are
**void for CPU cost**. Preserve their raw records; exact-token/text gates and
latencies are separate observations. Cgroup `usage_usec` accounting is unaffected.
Any new CPU-cost pair must use version 2 on both systems; no GPU speedup is inferred
from the host-only regression fixture.

## Daily audit 2026-11-06

Diagnostic only; [full audit](../docs/perf/daily/2026-11-06.md). One numeric statistic per line; full source/boundary/qualification is in `index.jsonl` and the raw receipt. Current-image, frozen-control, old-image component and failed-gate observations remain separate.

| Statistic | Value | Unit | Raw receipt | Qualified at stated diagnostic boundary |
|---|---:|---|---|---|
| `closed-main-128-128-1.median` | 170.019620011 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `closed-main-128-128-1.minimum` | 169.845091994 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `closed-main-128-128-1.maximum` | 178.700292978 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `closed-control-128-128-1.median` | 171.295776992 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `closed-control-128-128-1.minimum` | 170.919541008 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `closed-control-128-128-1.maximum` | 173.665818991 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `closed-main-128-128-4.median` | 180.764130986 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `closed-main-128-128-4.minimum` | 180.591939978 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `closed-main-128-128-4.maximum` | 182.083296997 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `closed-main-128-128-16.median` | 207.357601001 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `closed-main-128-128-16.minimum` | 207.093559991 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `closed-main-128-128-16.maximum` | 208.906676999 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `closed-main-128-128-32.median` | 264.466740016 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `closed-main-128-128-32.minimum` | 264.217824006 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `closed-main-128-128-32.maximum` | 265.943017002 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `closed-main-128-128-64.median` | 352.99375598 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `closed-main-128-128-64.minimum` | 351.837816997 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `closed-main-128-128-64.maximum` | 354.203878 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `closed-control-128-128-64.median` | 356.826984993 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `closed-control-128-128-64.minimum` | 356.226040982 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `closed-control-128-128-64.maximum` | 360.616174992 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `closed-stock-128-128-64.median` | 372.62332 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-stock-final-b64-r1/done.json` | true |
| `closed-stock-128-128-64.minimum` | 371.868230985 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-stock-final-b64-r1/done.json` | true |
| `closed-stock-128-128-64.maximum` | 375.289860996 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-stock-final-b64-r1/done.json` | true |
| `closed-main-64-1-1.median` | 2.27991800057 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `closed-main-64-1-1.minimum` | 2.07791398861 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `closed-main-64-1-1.maximum` | 2.70246301079 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `closed-main-512-1-1.median` | 5.03184300032 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `closed-main-512-1-1.minimum` | 4.92834701436 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `closed-main-512-1-1.maximum` | 8.5344070103 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `closed-main-1024-1-1.median` | 9.10485599888 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `closed-main-1024-1-1.minimum` | 8.83171497844 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `closed-main-1024-1-1.maximum` | 9.42363598733 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `cold-before-main-qemu_to_first_token_s.median` | 12.386619767 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r2/cold-0-modelos/done.json` | true |
| `cold-before-main-qemu_to_first_token_s.minimum` | 12.281387933 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r2/cold-0-modelos/done.json` | true |
| `cold-before-main-qemu_to_first_token_s.maximum` | 15.50252433 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r2/cold-0-modelos/done.json` | true |
| `cold-before-main-resume_to_first_token_s.median` | 8.426223284 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r2/cold-0-modelos/done.json` | true |
| `cold-before-main-resume_to_first_token_s.minimum` | 8.251071329 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r2/cold-0-modelos/done.json` | true |
| `cold-before-main-resume_to_first_token_s.maximum` | 8.577947405 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r2/cold-0-modelos/done.json` | true |
| `cold-before-control-qemu_to_first_token_s.median` | 17.165645548 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r2/cold-0-current/done.json` | true |
| `cold-before-control-qemu_to_first_token_s.minimum` | 16.323838938 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r2/cold-0-current/done.json` | true |
| `cold-before-control-qemu_to_first_token_s.maximum` | 26.140302895 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r2/cold-0-current/done.json` | true |
| `cold-before-control-resume_to_first_token_s.median` | 5.934019274 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r2/cold-0-current/done.json` | true |
| `cold-before-control-resume_to_first_token_s.minimum` | 5.777046468 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r2/cold-0-current/done.json` | true |
| `cold-before-control-resume_to_first_token_s.maximum` | 5.94337514 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r2/cold-0-current/done.json` | true |
| `cold-overlap-main-qemu_to_first_token_s.median` | 11.537827248 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-cold-after-r1/cold-0-modelos/done.json` | true |
| `cold-overlap-main-qemu_to_first_token_s.minimum` | 10.228249745 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-cold-after-r1/cold-0-modelos/done.json` | true |
| `cold-overlap-main-qemu_to_first_token_s.maximum` | 16.366165359 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-cold-after-r1/cold-0-modelos/done.json` | true |
| `cold-overlap-main-resume_to_first_token_s.median` | 6.657859441 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-cold-after-r1/cold-0-modelos/done.json` | true |
| `cold-overlap-main-resume_to_first_token_s.minimum` | 6.625491631 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-cold-after-r1/cold-0-modelos/done.json` | true |
| `cold-overlap-main-resume_to_first_token_s.maximum` | 6.768320017 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-cold-after-r1/cold-0-modelos/done.json` | true |
| `cold-overlap-control-qemu_to_first_token_s.median` | 14.749421948 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-cold-after-r1/cold-0-current/done.json` | true |
| `cold-overlap-control-qemu_to_first_token_s.minimum` | 13.403701045 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-cold-after-r1/cold-0-current/done.json` | true |
| `cold-overlap-control-qemu_to_first_token_s.maximum` | 16.490907863 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-cold-after-r1/cold-0-current/done.json` | true |
| `cold-overlap-control-resume_to_first_token_s.median` | 5.949915247 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-cold-after-r1/cold-0-current/done.json` | true |
| `cold-overlap-control-resume_to_first_token_s.minimum` | 5.760061684 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-cold-after-r1/cold-0-current/done.json` | true |
| `cold-overlap-control-resume_to_first_token_s.maximum` | 5.990356932 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-cold-after-r1/cold-0-current/done.json` | true |
| `cold-final-main-qemu_to_first_token_s.median` | 12.685152711 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-cold-final-r1/cold-0-modelos/done.json` | true |
| `cold-final-main-qemu_to_first_token_s.minimum` | 11.382044437 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-cold-final-r1/cold-0-modelos/done.json` | true |
| `cold-final-main-qemu_to_first_token_s.maximum` | 14.61329793 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-cold-final-r1/cold-0-modelos/done.json` | true |
| `cold-final-main-resume_to_first_token_s.median` | 5.754822934 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-cold-final-r1/cold-0-modelos/done.json` | true |
| `cold-final-main-resume_to_first_token_s.minimum` | 5.742341329 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-cold-final-r1/cold-0-modelos/done.json` | true |
| `cold-final-main-resume_to_first_token_s.maximum` | 5.930827165 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-cold-final-r1/cold-0-modelos/done.json` | true |
| `cold-final-control-qemu_to_first_token_s.median` | 23.132133653 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-cold-final-r1/cold-0-current/done.json` | true |
| `cold-final-control-qemu_to_first_token_s.minimum` | 18.349775791 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-cold-final-r1/cold-0-current/done.json` | true |
| `cold-final-control-qemu_to_first_token_s.maximum` | 26.856462443 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-cold-final-r1/cold-0-current/done.json` | true |
| `cold-final-control-resume_to_first_token_s.median` | 5.915605133 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-cold-final-r1/cold-0-current/done.json` | true |
| `cold-final-control-resume_to_first_token_s.minimum` | 5.810111689 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-cold-final-r1/cold-0-current/done.json` | true |
| `cold-final-control-resume_to_first_token_s.maximum` | 5.949155966 | s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-cold-final-r1/cold-0-current/done.json` | true |
| `open-main-ttft_p50_ms.median` | 3.062618 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `open-main-ttft_p50_ms.minimum` | 3.051887 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `open-main-ttft_p50_ms.maximum` | 3.08151 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `open-main-ttft_p99_ms.median` | 5.300296 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `open-main-ttft_p99_ms.minimum` | 5.283335 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `open-main-ttft_p99_ms.maximum` | 5.606024 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `open-main-tpot_p50_ms.median` | 1.68238111811 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `open-main-tpot_p50_ms.minimum` | 1.67502688976 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `open-main-tpot_p50_ms.maximum` | 1.69193635433 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `open-main-tpot_p99_ms.median` | 1.81074688189 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `open-main-tpot_p99_ms.minimum` | 1.80712098425 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `open-main-tpot_p99_ms.maximum` | 1.81107329921 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `open-main-dispatch_p999_us.median` | 8.888 | us | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `open-main-dispatch_p999_us.minimum` | 7.558 | us | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `open-main-dispatch_p999_us.maximum` | 10.913 | us | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `open-main-mismatch_rate_complete.median` | 0.65005192108 | fraction | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `open-main-mismatch_rate_complete.minimum` | 0.646221248631 | fraction | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `open-main-mismatch_rate_complete.maximum` | 0.65848452508 | fraction | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `open-main-guest_host_cpu_seconds_per_1000_output_tokens.median` | 0.259971985059 | CPU s/1000 completed output tokens | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `open-main-guest_host_cpu_seconds_per_1000_output_tokens.minimum` | 0.252871884735 | CPU s/1000 completed output tokens | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `open-main-guest_host_cpu_seconds_per_1000_output_tokens.maximum` | 0.26749041621 | CPU s/1000 completed output tokens | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/done.json` | true |
| `open-main-interactive-exact.median` | 10.7666666667 | requests/s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/client-done.json` | true |
| `open-main-interactive-exact.minimum` | 10.6666666667 | requests/s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/client-done.json` | true |
| `open-main-interactive-exact.maximum` | 11.2333333333 | requests/s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/client-done.json` | true |
| `open-main-interactive-nonexact.median` | 31.2333333333 | requests/s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/client-done.json` | true |
| `open-main-interactive-nonexact.minimum` | 30.4333333333 | requests/s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/client-done.json` | true |
| `open-main-interactive-nonexact.maximum` | 32.1 | requests/s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/client-done.json` | true |
| `open-control-ttft_p50_ms.median` | 3.24732 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `open-control-ttft_p50_ms.minimum` | 3.243523 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `open-control-ttft_p50_ms.maximum` | 3.28228 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `open-control-ttft_p99_ms.median` | 5.876038 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `open-control-ttft_p99_ms.minimum` | 5.546869 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `open-control-ttft_p99_ms.maximum` | 5.949895 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `open-control-tpot_p50_ms.median` | 1.69970411024 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `open-control-tpot_p50_ms.minimum` | 1.69083250394 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `open-control-tpot_p50_ms.maximum` | 1.70641738583 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `open-control-tpot_p99_ms.median` | 1.82666233858 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `open-control-tpot_p99_ms.minimum` | 1.82472364567 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `open-control-tpot_p99_ms.maximum` | 1.82759677953 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `open-control-dispatch_p999_us.median` | 10.627 | us | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `open-control-dispatch_p999_us.minimum` | 7.307 | us | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `open-control-dispatch_p999_us.maximum` | 10.728 | us | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `open-control-mismatch_rate_complete.median` | 0.653167185877 | fraction | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `open-control-mismatch_rate_complete.minimum` | 0.648411829135 | fraction | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `open-control-mismatch_rate_complete.maximum` | 0.654215581644 | fraction | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `open-control-guest_host_cpu_seconds_per_1000_output_tokens.median` | 0.306663553895 | CPU s/1000 completed output tokens | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `open-control-guest_host_cpu_seconds_per_1000_output_tokens.minimum` | 0.299763110073 | CPU s/1000 completed output tokens | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `open-control-guest_host_cpu_seconds_per_1000_output_tokens.maximum` | 0.315067086528 | CPU s/1000 completed output tokens | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/done.json` | true |
| `open-control-interactive-exact.median` | 10.8 | requests/s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/client-done.json` | true |
| `open-control-interactive-exact.minimum` | 10.7 | requests/s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/client-done.json` | true |
| `open-control-interactive-exact.maximum` | 11.1333333333 | requests/s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/client-done.json` | true |
| `open-control-interactive-nonexact.median` | 31.2333333333 | requests/s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/client-done.json` | true |
| `open-control-interactive-nonexact.minimum` | 30.4333333333 | requests/s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/client-done.json` | true |
| `open-control-interactive-nonexact.maximum` | 32.1 | requests/s | `/workspaces/modelos/jobs/perfaudit-2026-11-06-control-after-r1/client-done.json` | true |
| `idle-main.median` | 20.109446 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/idle-0-samples.json` | true |
| `idle-main.minimum` | 3.146736 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/idle-0-samples.json` | true |
| `idle-main.maximum` | 22.680346 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/idle-0-samples.json` | true |
| `idle-main.p99_nearest_rank` | 22.134438 | ms | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/idle-0-samples.json` | true |
| `profile-main-B1.gpu_decode_ms_per_step` | 1.31832289764 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |
| `profile-main-B1.gpu_total_ms_per_output_token` | 1.3226625 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |
| `profile-main-B1.owner_active_us_per_output_token` | 1267.00782031 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |
| `profile-main-B1.tcp_poll_us_per_output_token` | 272.609328125 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |
| `profile-main-B1.send_us_per_output_token` | 193.162867188 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |
| `profile-main-B1.receive_us_per_output_token` | 298.431070313 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |
| `profile-main-B1.flush_us_per_output_token` | 2.1377421875 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |
| `profile-main-B1.tokenizer_us_per_output_token` | 1.34059375 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |
| `profile-main-B1.detokenizer_us_per_output_token` | 1.274234375 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |
| `profile-main-B1.serialize_us_per_output_token` | 1.3947890625 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |
| `profile-main-B1.handoff_us_per_output_token` | 0.863515625 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |
| `profile-main-B1.index_bytes_written` | 2040 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |
| `profile-main-B1.index_bytes_reused` | 193032 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |
| `profile-main-B64.gpu_decode_ms_per_step` | 2.3357167874 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |
| `profile-main-B64.gpu_total_ms_per_output_token` | 0.041323234375 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |
| `profile-main-B64.owner_active_us_per_output_token` | 41.0594664307 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |
| `profile-main-B64.tcp_poll_us_per_output_token` | 7.97774951172 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |
| `profile-main-B64.send_us_per_output_token` | 5.80230834961 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |
| `profile-main-B64.receive_us_per_output_token` | 8.83887573242 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |
| `profile-main-B64.flush_us_per_output_token` | 0.273270751953 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |
| `profile-main-B64.tokenizer_us_per_output_token` | 0.893698730469 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |
| `profile-main-B64.detokenizer_us_per_output_token` | 1.06291833496 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |
| `profile-main-B64.serialize_us_per_output_token` | 1.33558959961 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |
| `profile-main-B64.handoff_us_per_output_token` | 0.00170434570312 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |
| `profile-main-B64.index_bytes_written` | 12291576 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |
| `profile-main-B64.index_bytes_reused` | 193032 | unit encoded in metric name | `/workspaces/modelos/jobs/perfaudit-2026-11-06-lifecycle-r3/component-profiles.json` | true |

## 2026-11-07 dual-path restoration

128/128 complete text HTTP/SSE, exact gates, five repeats; pre-M5 diagnostic, direct-kernel boot. [Daily report](../docs/perf/daily/2026-11-07.md). Native optimization and the remaining daily matrix are pending.

| Result metric | Value | Unit | Raw data | Qualified |
|---|---:|---|---|---|
| `perfaudit-20261107-before-native-legacy-native-B1.latency_median_ms` | 8489.117689023 | ms | `/workspaces/modelos/jobs/perfaudit-native-20261107-native-before-r1/client-done.json` | true |
| `perfaudit-20261107-before-native-legacy-native-B1.latency_min_ms` | 8480.272248999 | ms | `/workspaces/modelos/jobs/perfaudit-native-20261107-native-before-r1/client-done.json` | true |
| `perfaudit-20261107-before-native-legacy-native-B1.latency_max_ms` | 12118.422533997 | ms | `/workspaces/modelos/jobs/perfaudit-native-20261107-native-before-r1/client-done.json` | true |
| `perfaudit-20261107-before-native-legacy-native-B64.latency_median_ms` | 5612.100344995 | ms | `/workspaces/modelos/jobs/perfaudit-native-20261107-native-before-r1/client-done.json` | true |
| `perfaudit-20261107-before-native-legacy-native-B64.latency_min_ms` | 5610.472256027 | ms | `/workspaces/modelos/jobs/perfaudit-native-20261107-native-before-r1/client-done.json` | true |
| `perfaudit-20261107-before-native-legacy-native-B64.latency_max_ms` | 10959.126012021 | ms | `/workspaces/modelos/jobs/perfaudit-native-20261107-native-before-r1/client-done.json` | true |
| `perfaudit-20261107-before-control-control-B1.latency_median_ms` | 170.721199975 | ms | `/workspaces/modelos/jobs/perfaudit-native-20261107-control-before-r1/client-done.json` | true |
| `perfaudit-20261107-before-control-control-B1.latency_min_ms` | 170.568958012 | ms | `/workspaces/modelos/jobs/perfaudit-native-20261107-control-before-r1/client-done.json` | true |
| `perfaudit-20261107-before-control-control-B1.latency_max_ms` | 172.486519994 | ms | `/workspaces/modelos/jobs/perfaudit-native-20261107-control-before-r1/client-done.json` | true |
| `perfaudit-20261107-before-control-control-B64.latency_median_ms` | 357.854659989 | ms | `/workspaces/modelos/jobs/perfaudit-native-20261107-control-before-r1/client-done.json` | true |
| `perfaudit-20261107-before-control-control-B64.latency_min_ms` | 356.005182985 | ms | `/workspaces/modelos/jobs/perfaudit-native-20261107-control-before-r1/client-done.json` | true |
| `perfaudit-20261107-before-control-control-B64.latency_max_ms` | 362.500924006 | ms | `/workspaces/modelos/jobs/perfaudit-native-20261107-control-before-r1/client-done.json` | true |
| `perfaudit-20261107-dual-captured-B1.latency_median_ms` | 169.990714989 | ms | `/workspaces/modelos/jobs/perfaudit-dual-perf-20261107-r3/client-done.json` | true |
| `perfaudit-20261107-dual-captured-B1.latency_min_ms` | 169.764974999 | ms | `/workspaces/modelos/jobs/perfaudit-dual-perf-20261107-r3/client-done.json` | true |
| `perfaudit-20261107-dual-captured-B1.latency_max_ms` | 178.840715991 | ms | `/workspaces/modelos/jobs/perfaudit-dual-perf-20261107-r3/client-done.json` | true |
| `perfaudit-20261107-dual-captured-B64.latency_median_ms` | 351.301003015 | ms | `/workspaces/modelos/jobs/perfaudit-dual-perf-20261107-r3/client-done.json` | true |
| `perfaudit-20261107-dual-captured-B64.latency_min_ms` | 350.982923002 | ms | `/workspaces/modelos/jobs/perfaudit-dual-perf-20261107-r3/client-done.json` | true |
| `perfaudit-20261107-dual-captured-B64.latency_max_ms` | 358.313890989 | ms | `/workspaces/modelos/jobs/perfaudit-dual-perf-20261107-r3/client-done.json` | true |
| `perfaudit-20261107-dual-native-B1.latency_median_ms` | 8377.139054006 | ms | `/workspaces/modelos/jobs/perfaudit-dual-perf-20261107-r3/client-done.json` | true |
| `perfaudit-20261107-dual-native-B1.latency_min_ms` | 8369.366333995 | ms | `/workspaces/modelos/jobs/perfaudit-dual-perf-20261107-r3/client-done.json` | true |
| `perfaudit-20261107-dual-native-B1.latency_max_ms` | 9683.315125993 | ms | `/workspaces/modelos/jobs/perfaudit-dual-perf-20261107-r3/client-done.json` | true |
| `perfaudit-20261107-dual-native-B64.latency_median_ms` | 5675.479169993 | ms | `/workspaces/modelos/jobs/perfaudit-dual-perf-20261107-r3/client-done.json` | true |
| `perfaudit-20261107-dual-native-B64.latency_min_ms` | 5631.549283018 | ms | `/workspaces/modelos/jobs/perfaudit-dual-perf-20261107-r3/client-done.json` | true |
| `perfaudit-20261107-dual-native-B64.latency_max_ms` | 7215.529704001 | ms | `/workspaces/modelos/jobs/perfaudit-dual-perf-20261107-r3/client-done.json` | true |
| `perfaudit-20261107-control-control-B1.latency_median_ms` | 171.028131997 | ms | `/workspaces/modelos/jobs/perfaudit-dual-control-20261107-r3/client-done.json` | true |
| `perfaudit-20261107-control-control-B1.latency_min_ms` | 170.721161994 | ms | `/workspaces/modelos/jobs/perfaudit-dual-control-20261107-r3/client-done.json` | true |
| `perfaudit-20261107-control-control-B1.latency_max_ms` | 181.933187996 | ms | `/workspaces/modelos/jobs/perfaudit-dual-control-20261107-r3/client-done.json` | true |
| `perfaudit-20261107-control-control-B64.latency_median_ms` | 356.226167001 | ms | `/workspaces/modelos/jobs/perfaudit-dual-control-20261107-r3/client-done.json` | true |
| `perfaudit-20261107-control-control-B64.latency_min_ms` | 355.742376007 | ms | `/workspaces/modelos/jobs/perfaudit-dual-control-20261107-r3/client-done.json` | true |
| `perfaudit-20261107-control-control-B64.latency_max_ms` | 362.474103982 | ms | `/workspaces/modelos/jobs/perfaudit-dual-control-20261107-r3/client-done.json` | true |

### Default UEFI restoration revalidation (r6)

Five repetitions through the default OVMF/NVMe launcher, same exact gates. Source08f28432, lane-owned build pinned at submission.

| Metric | Value (ms) | Raw data | Qualified |
|---|---:|---|---|
| `perfaudit-20261107-uefi-r6-captured-B1.latency_median_ms` | 169.863662974 | `/workspaces/modelos/jobs/perfaudit-dual-default-uefi-perf-20261107-r6/done.json` | true |
| `perfaudit-20261107-uefi-r6-captured-B1.latency_min_ms` | 169.659901992 | `/workspaces/modelos/jobs/perfaudit-dual-default-uefi-perf-20261107-r6/done.json` | true |
| `perfaudit-20261107-uefi-r6-captured-B1.latency_max_ms` | 206.348437001 | `/workspaces/modelos/jobs/perfaudit-dual-default-uefi-perf-20261107-r6/done.json` | true |
| `perfaudit-20261107-uefi-r6-captured-B64.latency_median_ms` | 355.861135002 | `/workspaces/modelos/jobs/perfaudit-dual-default-uefi-perf-20261107-r6/done.json` | true |
| `perfaudit-20261107-uefi-r6-captured-B64.latency_min_ms` | 351.912279002 | `/workspaces/modelos/jobs/perfaudit-dual-default-uefi-perf-20261107-r6/done.json` | true |
| `perfaudit-20261107-uefi-r6-captured-B64.latency_max_ms` | 359.874171991 | `/workspaces/modelos/jobs/perfaudit-dual-default-uefi-perf-20261107-r6/done.json` | true |
| `perfaudit-20261107-uefi-r6-native-B1.latency_median_ms` | 8391.464526008 | `/workspaces/modelos/jobs/perfaudit-dual-default-uefi-perf-20261107-r6/done.json` | true |
| `perfaudit-20261107-uefi-r6-native-B1.latency_min_ms` | 8386.407303973 | `/workspaces/modelos/jobs/perfaudit-dual-default-uefi-perf-20261107-r6/done.json` | true |
| `perfaudit-20261107-uefi-r6-native-B1.latency_max_ms` | 9668.231026008 | `/workspaces/modelos/jobs/perfaudit-dual-default-uefi-perf-20261107-r6/done.json` | true |
| `perfaudit-20261107-uefi-r6-native-B64.latency_median_ms` | 5652.849468985 | `/workspaces/modelos/jobs/perfaudit-dual-default-uefi-perf-20261107-r6/done.json` | true |
| `perfaudit-20261107-uefi-r6-native-B64.latency_min_ms` | 5649.291281996 | `/workspaces/modelos/jobs/perfaudit-dual-default-uefi-perf-20261107-r6/done.json` | true |
| `perfaudit-20261107-uefi-r6-native-B64.latency_max_ms` | 7246.000173996 | `/workspaces/modelos/jobs/perfaudit-dual-default-uefi-perf-20261107-r6/done.json` | true |

### Native composition baseline

Five uninstrumented repetitions, then separately gated component requests. CPU counters are decode-only; emit nests in compose, poll overlaps GPU waiting. Native GPU clocks were invalid and are not reported as execution durations.

| Metric | Value | Raw data | Qualified |
|---|---:|---|---|
| `perfaudit-20261107-component-before-captured-B1.latency_median_ms` | 169.824989018 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-captured-B1.latency_min_ms` | 169.582533999 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-captured-B1.latency_max_ms` | 213.705100003 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-captured-B64.latency_median_ms` | 352.490269986 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-captured-B64.latency_min_ms` | 351.782727987 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-captured-B64.latency_max_ms` | 356.058276986 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-B1.latency_median_ms` | 8396.516943991 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-B1.latency_min_ms` | 8371.518625994 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-B1.latency_max_ms` | 9652.969051007 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B1.post_to_observed_ns_per_step` | 64425999.023622051 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B1.metadata_cpu_ns_per_step` | 1595.259842520 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B1.compose_cpu_ns_per_step` | 309151.433070866 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B1.emit_cpu_ns_per_step` | 270415.110236220 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B1.post_cpu_ns_per_step` | 3362.976377953 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B1.poll_cpu_ns_per_step` | 2805166.661417323 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B1.kernels_per_step` | 342.000000000 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B1.dma_bytes_per_step` | 2052.000000000 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B1.acquires_per_step` | 343.000000000 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B1.move_elapsed_ns` | 1039212760.000000000 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B1.move_bytes` | 1213403136.000000000 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B1.valid_gpu_samples` | 0.000000000 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B1.invalid_gpu_samples` | 127.000000000 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-B64.latency_median_ms` | 5630.807995010 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-B64.latency_min_ms` | 5602.001975989 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-B64.latency_max_ms` | 7225.099268981 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B64.post_to_observed_ns_per_step` | 42994815.480314963 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B64.metadata_cpu_ns_per_step` | 9154.228346457 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B64.compose_cpu_ns_per_step` | 379602.314960630 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B64.emit_cpu_ns_per_step` | 326624.149606299 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B64.post_cpu_ns_per_step` | 3308.401574803 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B64.poll_cpu_ns_per_step` | 1248750.818897638 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B64.kernels_per_step` | 398.000000000 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B64.dma_bytes_per_step` | 131072.000000000 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B64.acquires_per_step` | 461.000000000 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B64.move_elapsed_ns` | 1036246793.000000000 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B64.move_bytes` | 1213403136.000000000 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B64.valid_gpu_samples` | 0.000000000 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-component-before-native-profile-B64.invalid_gpu_samples` | 127.000000000 | `/workspaces/modelos/jobs/perfaudit-component-before-perf-20261107-r1/done.json` | true |

### Immutable native program VRAM pair

Default OVMF/NVMe, same exact gates. Timings exclude optional diagnostics; component GPU interval includes kernels, semaphore/memory stalls and one8-byte diagnostic tail copy/acquire.

| Metric | Value | Raw data | Qualified |
|---|---:|---|---|
| `perfaudit-20261107-vram-r1-captured-B1.latency_median_ms` | 170.018316014 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-captured-B1.latency_min_ms` | 169.799930009 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-captured-B1.latency_max_ms` | 254.553901992 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-captured-B64.latency_median_ms` | 351.971107011 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-captured-B64.latency_min_ms` | 351.429909992 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-captured-B64.latency_max_ms` | 398.310144985 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-B1.latency_median_ms` | 5178.986632003 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-B1.latency_min_ms` | 5177.553507005 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-B1.latency_max_ms` | 6463.768810994 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B1.post_to_observed_ns_per_step` | 39617397.708661415 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B1.metadata_cpu_ns_per_step` | 1519.062992126 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B1.compose_cpu_ns_per_step` | 310523.322834646 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B1.emit_cpu_ns_per_step` | 271350.118110236 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B1.post_cpu_ns_per_step` | 3289.803149606 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B1.poll_cpu_ns_per_step` | 2345461.543307086 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B1.kernels_per_step` | 342.000000000 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B1.dma_bytes_per_step` | 2060.000000000 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B1.acquires_per_step` | 344.000000000 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B1.gpu_interval_ns_per_step` | 39620368.881889760 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B1.move_elapsed_ns` | 1039645796.000000000 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B1.move_bytes` | 1213403136.000000000 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B1.valid_gpu_samples` | 127.000000000 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B1.invalid_gpu_samples` | 0.000000000 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-B64.latency_median_ms` | 2134.799734020 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-B64.latency_min_ms` | 2133.628451993 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-B64.latency_max_ms` | 3699.677230004 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B64.post_to_observed_ns_per_step` | 15855758.385826772 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B64.metadata_cpu_ns_per_step` | 8988.629921260 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B64.compose_cpu_ns_per_step` | 388045.921259843 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B64.emit_cpu_ns_per_step` | 334215.984251969 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B64.post_cpu_ns_per_step` | 3279.401574803 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B64.poll_cpu_ns_per_step` | 716558.196850394 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B64.kernels_per_step` | 398.000000000 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B64.dma_bytes_per_step` | 131080.000000000 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B64.acquires_per_step` | 462.000000000 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B64.gpu_interval_ns_per_step` | 15854855.811023623 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B64.move_elapsed_ns` | 1035780397.000000000 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B64.move_bytes` | 1213403136.000000000 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B64.valid_gpu_samples` | 127.000000000 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-vram-r1-native-profile-B64.invalid_gpu_samples` | 0.000000000 | `/workspaces/modelos/jobs/perfaudit-component-vram-perf-20261107-r1/done.json` | true |


### Retained native wait/frame pairs after single-tree integration

Existing measured values, fixed raw paths and their producing commits. Latency metrics are ms; component metric names state ns, bytes or counts.

| Metric | Value | Raw data | Qualified |
|---|---:|---|---|
| `perfaudit-20261107-wait-r3-captured-B1.latency_median_ms` | 169.965893001 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-captured-B1.latency_min_ms` | 169.766858016 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-captured-B1.latency_max_ms` | 218.669250986 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-captured-B64.latency_median_ms` | 351.588099991 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-captured-B64.latency_min_ms` | 351.331065991 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-captured-B64.latency_max_ms` | 360.105065978 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-B1.latency_median_ms` | 5054.067448014 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-B1.latency_min_ms` | 5050.226880994 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-B1.latency_max_ms` | 6417.028071999 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B1.post_to_observed_ns_per_step` | 38634269.779527560 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B1.metadata_cpu_ns_per_step` | 1652.472440945 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B1.compose_cpu_ns_per_step` | 310799.322834646 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B1.emit_cpu_ns_per_step` | 271734.929133858 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B1.post_cpu_ns_per_step` | 3484.165354331 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B1.poll_cpu_ns_per_step` | 3419433.913385827 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B1.kernels_per_step` | 342.000000000 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B1.dma_bytes_per_step` | 2060.000000000 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B1.acquires_per_step` | 344.000000000 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B1.gpu_interval_ns_per_step` | 38633513.826771654 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B1.move_elapsed_ns` | 1040413843.000000000 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B1.move_bytes` | 1213403136.000000000 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B1.valid_gpu_samples` | 127.000000000 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B1.invalid_gpu_samples` | 0.000000000 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-B64.latency_median_ms` | 1988.726045005 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-B64.latency_min_ms` | 1979.495601001 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-B64.latency_max_ms` | 3558.515691024 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B64.post_to_observed_ns_per_step` | 14658675.669291338 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B64.metadata_cpu_ns_per_step` | 9018.204724409 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B64.compose_cpu_ns_per_step` | 383097.732283465 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B64.emit_cpu_ns_per_step` | 329800.196850394 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B64.post_cpu_ns_per_step` | 3288.811023622 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B64.poll_cpu_ns_per_step` | 862133.968503937 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B64.kernels_per_step` | 398.000000000 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B64.dma_bytes_per_step` | 131080.000000000 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B64.acquires_per_step` | 462.000000000 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B64.gpu_interval_ns_per_step` | 14656335.370078741 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B64.move_elapsed_ns` | 1037176583.000000000 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B64.move_bytes` | 1213403136.000000000 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B64.valid_gpu_samples` | 127.000000000 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-wait-r3-native-profile-B64.invalid_gpu_samples` | 0.000000000 | `/workspaces/modelos/jobs/perfaudit-component-wait-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-fresh-control-control-B1.latency_median_ms` | 171.024537995 | `/workspaces/modelos/jobs/perfaudit-vram-control-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-fresh-control-control-B1.latency_min_ms` | 170.568336995 | `/workspaces/modelos/jobs/perfaudit-vram-control-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-fresh-control-control-B1.latency_max_ms` | 176.988408988 | `/workspaces/modelos/jobs/perfaudit-vram-control-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-fresh-control-control-B64.latency_median_ms` | 359.612731001 | `/workspaces/modelos/jobs/perfaudit-vram-control-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-fresh-control-control-B64.latency_min_ms` | 355.668279983 | `/workspaces/modelos/jobs/perfaudit-vram-control-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-fresh-control-control-B64.latency_max_ms` | 361.461299995 | `/workspaces/modelos/jobs/perfaudit-vram-control-perf-20261107-r3/done.json` | true |
| `perfaudit-20261107-frame-before-captured-B1.latency_median_ms` | 170.007428009 | `/workspaces/modelos/jobs/perfaudit-component-frame-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-frame-before-captured-B1.latency_min_ms` | 169.773932023 | `/workspaces/modelos/jobs/perfaudit-component-frame-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-frame-before-captured-B1.latency_max_ms` | 171.696247999 | `/workspaces/modelos/jobs/perfaudit-component-frame-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-frame-before-captured-B64.latency_median_ms` | 353.422979999 | `/workspaces/modelos/jobs/perfaudit-component-frame-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-frame-before-captured-B64.latency_min_ms` | 351.461754006 | `/workspaces/modelos/jobs/perfaudit-component-frame-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-frame-before-captured-B64.latency_max_ms` | 355.774630007 | `/workspaces/modelos/jobs/perfaudit-component-frame-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-frame-before-native-B1.latency_median_ms` | 4921.161459992 | `/workspaces/modelos/jobs/perfaudit-component-frame-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-frame-before-native-B1.latency_min_ms` | 4917.055212019 | `/workspaces/modelos/jobs/perfaudit-component-frame-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-frame-before-native-B1.latency_max_ms` | 5061.713358009 | `/workspaces/modelos/jobs/perfaudit-component-frame-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-frame-before-native-B64.latency_median_ms` | 1947.938144993 | `/workspaces/modelos/jobs/perfaudit-component-frame-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-frame-before-native-B64.latency_min_ms` | 1943.990892993 | `/workspaces/modelos/jobs/perfaudit-component-frame-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-frame-before-native-B64.latency_max_ms` | 2090.509898000 | `/workspaces/modelos/jobs/perfaudit-component-frame-before-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-frame-after-captured-B1.latency_median_ms` | 170.208998985 | `/workspaces/modelos/jobs/perfaudit-component-frame-after-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-frame-after-captured-B1.latency_min_ms` | 169.945817994 | `/workspaces/modelos/jobs/perfaudit-component-frame-after-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-frame-after-captured-B1.latency_max_ms` | 174.715459027 | `/workspaces/modelos/jobs/perfaudit-component-frame-after-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-frame-after-captured-B64.latency_median_ms` | 352.702183998 | `/workspaces/modelos/jobs/perfaudit-component-frame-after-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-frame-after-captured-B64.latency_min_ms` | 351.624648989 | `/workspaces/modelos/jobs/perfaudit-component-frame-after-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-frame-after-captured-B64.latency_max_ms` | 355.897126981 | `/workspaces/modelos/jobs/perfaudit-component-frame-after-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-frame-after-native-B1.latency_median_ms` | 4767.981918005 | `/workspaces/modelos/jobs/perfaudit-component-frame-after-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-frame-after-native-B1.latency_min_ms` | 4765.073670977 | `/workspaces/modelos/jobs/perfaudit-component-frame-after-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-frame-after-native-B1.latency_max_ms` | 4902.083846013 | `/workspaces/modelos/jobs/perfaudit-component-frame-after-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-frame-after-native-B64.latency_median_ms` | 1666.916456015 | `/workspaces/modelos/jobs/perfaudit-component-frame-after-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-frame-after-native-B64.latency_min_ms` | 1662.710928998 | `/workspaces/modelos/jobs/perfaudit-component-frame-after-perf-20261107-r1/done.json` | true |
| `perfaudit-20261107-frame-after-native-B64.latency_max_ms` | 1809.879921988 | `/workspaces/modelos/jobs/perfaudit-component-frame-after-perf-20261107-r1/done.json` | true |

Owner control acceptance (item 10, diagnostic): the CPU `uefi-mgmt-cpu-r1`
receipt covers both fixture boots, exact token/text traffic, drain under 64
backpressured streams and 32 reloads per boot. The rebased
`uefi-mgmt-b64-candidate-r2` GPU receipt covers 33,288 standard exact output IDs
and final texts across captured/native providers, followed by three reload
cycles with 16,644 exact IDs and final texts per provider in every cycle.
Each cycle returns from 654 unloaded objects to 690 loaded objects and restores
all per-kind/per-tier byte counts. The retained 654 objects belong to shared
Image/bootstrap/system state; dynamic Instance objects are retired. These
checks qualify reload of the one admitted model, not concurrent multi-model M5.

The fixed-parent native B64 comparison uses 30 existing-client samples per
image: baseline `100380b8` 2103.118 ms, control-enabled `2da655bc` 2104.628 ms
(+0.072%). The within-image before/after medians are 2102.052/2103.494 ms.
This pair did not resolve added counter cost above sample variation. The first
pair had a timing-window shift and is superseded for overhead attribution;
its exact/lifecycle results remain valid. See the indexed receipts and
`/workspaces/uefi/mgmt-counter-pair-summary.json` for the sample resampling
interval and limits. These are diagnostic observations, not final quiet-host
performance results. Current integrated-source unit/build/CPU/GPU publication
gates remain separate from these pinned measurements.


Item 10 shared-tree acceptance at `ccae7fa9`: `uefi-single-tree-cpu-r2` passes both CPU boots, 32 reloads each and all seven rejected-image cases. `uefi-single-tree-gpu-r2` passes 33,288 standard exact IDs/final texts and three reloads, each with 16,644 exact IDs/text through each provider. Each reload restores 691 loaded objects from 654 shared unloaded objects and identical tier/kind bytes. Native B64 within-image medians are 1657.571/1657.777 ms; 30 capability samples have median 1659.182 ms. These qualify the one-model owner control interface, not multi-model M5 or a final performance table. Later descriptor changes have their own subsequent gates.

- `perfaudit-20261107-single-tree-r6-captured-B1`: complete HTTP/SSE128/128 170.306504 ms [169.955945, 176.949801], five exact-gated repeats; raw `/workspaces/modelos/jobs/perfaudit-single-tree-perf-20261107-r6/done.json`, runtime `21e80fa2`, framework `ccae7fa9`.

- `perfaudit-20261107-single-tree-r6-captured-B64`: complete HTTP/SSE128/128 351.832055 ms [351.741774, 364.070383], five exact-gated repeats; raw `/workspaces/modelos/jobs/perfaudit-single-tree-perf-20261107-r6/done.json`, runtime `21e80fa2`, framework `ccae7fa9`.

- `perfaudit-20261107-single-tree-r6-native-B1`: complete HTTP/SSE128/128 4770.253570 ms [4768.369581, 4916.163237], five exact-gated repeats; raw `/workspaces/modelos/jobs/perfaudit-single-tree-perf-20261107-r6/done.json`, runtime `21e80fa2`, framework `ccae7fa9`.

- `perfaudit-20261107-single-tree-r6-native-B64`: complete HTTP/SSE128/128 1663.976082 ms [1655.427879, 1833.393969], five exact-gated repeats; raw `/workspaces/modelos/jobs/perfaudit-single-tree-perf-20261107-r6/done.json`, runtime `21e80fa2`, framework `ccae7fa9`.


## Owner idle diagnostic (item 4)

The same EFI Image (`0e27d600`) passed CPU `uefi-idle-cpu-r3` and GPU
`uefi-idle-gpu-r4` through the canonical suites; framework `3209bb10` and its
full unit suite passed. The owner and retained workers use HLT only when quiet,
with the existing vector `0xf1`; busy completion remains polled. Each 60-second
window was repeated three times. CPU HLT consumed 0.01/0/0 vCPU seconds against
spin 119.92/119.85/119.91; GPU HLT consumed 0/0/0 against 59.86/58.84/59.91.
CPU first-token HLT medians after 1/10/60 seconds idle were
8.410/12.071/5.954 ms; GPU auto-path medians were 3.843/39.829/38.848 ms.
All responses passed exact token and text checks.

| GPU path / batch | Spin TPOT median (ms) | HLT TPOT median (ms) | Total request median change |
|---|---:|---:|---:|
| captured / B1 | 1.316737 | 1.317627 | +0.029% |
| captured / B64 | 2.372835 | 2.376019 | +0.300% |
| native / B1 | 3.343012 | 3.342018 | -0.047% |
| native / B64 | 12.615056 | 12.540451 | -0.512% |

Five loaded repeats per mode/path/batch are diagnostic. Captured TPOT difference
intervals include zero; no busy-decode regression was detected in this pair.
The small increase in captured total request time includes waking between
requests. Native improvement is not assigned to HLT. Neither the small sample
nor the sequential noisy-host pair establishes a tail or final performance
bound. Both GPU modes passed 33,288 standard exact tokens/text, each passed
fenced park/load with 1,214,251,008 tensor bytes moved each way, and HLT also
passed three reload cycles. The index rows retain these boundaries and link
all raw measurements, including earlier failed attempts.

- `perfaudit-20261107-retained-weights-captured-B1`: complete HTTP/SSE128/128 170.531077 ms [170.093654, 172.870670], five exact-gated repeats; raw `/workspaces/modelos/jobs/perfaudit-weights-perf-20261107-r4/done.json`, runtime `c84b1f01`, framework `88458411`.

- `perfaudit-20261107-retained-weights-captured-B64`: complete HTTP/SSE128/128 355.045955 ms [351.879729, 368.751292], five exact-gated repeats; raw `/workspaces/modelos/jobs/perfaudit-weights-perf-20261107-r4/done.json`, runtime `c84b1f01`, framework `88458411`.

- `perfaudit-20261107-retained-weights-native-B1`: complete HTTP/SSE128/128 425.672004 ms [425.370612, 554.093057], five exact-gated repeats; raw `/workspaces/modelos/jobs/perfaudit-weights-perf-20261107-r4/done.json`, runtime `c84b1f01`, framework `88458411`.

- `perfaudit-20261107-retained-weights-native-B64`: complete HTTP/SSE128/128 1661.501568 ms [1660.419895, 1670.482605], five exact-gated repeats; raw `/workspaces/modelos/jobs/perfaudit-weights-perf-20261107-r4/done.json`, runtime `c84b1f01`, framework `88458411`.

- `perfaudit-20261107-qmd-chain-captured-B1`: complete HTTP/SSE128/128 169.931362 ms [169.883710, 173.097557], five exact repeats; raw `/workspaces/modelos/jobs/perfaudit-chain-perf-20261107-r3/done.json`, runtime `4f8bc533`, framework `530555dd`.

- `perfaudit-20261107-qmd-chain-captured-B64`: complete HTTP/SSE128/128 355.585575 ms [352.362233, 361.966745], five exact repeats; raw `/workspaces/modelos/jobs/perfaudit-chain-perf-20261107-r3/done.json`, runtime `4f8bc533`, framework `530555dd`.

- `perfaudit-20261107-qmd-chain-native-B1`: complete HTTP/SSE128/128 345.177619 ms [343.914288, 472.198624], five exact repeats; raw `/workspaces/modelos/jobs/perfaudit-chain-perf-20261107-r3/done.json`, runtime `4f8bc533`, framework `530555dd`.

- `perfaudit-20261107-qmd-chain-native-B64`: complete HTTP/SSE128/128 1578.542707 ms [1574.765757, 1589.823350], five exact repeats; raw `/workspaces/modelos/jobs/perfaudit-chain-perf-20261107-r3/done.json`, runtime `4f8bc533`, framework `530555dd`.

- `perfaudit-20261107-gpu-dependency-scope-captured-B1`: complete HTTP/SSE128/128 170.298788 ms [169.999102, 172.087029], five exact repeats; raw `/workspaces/modelos/jobs/perfaudit-scope-perf-20261107-r2/done.json`, runtime/framework `5a0756fd`.

- `perfaudit-20261107-gpu-dependency-scope-captured-B64`: complete HTTP/SSE128/128 353.997254 ms [352.180471, 358.662922], five exact repeats; raw `/workspaces/modelos/jobs/perfaudit-scope-perf-20261107-r2/done.json`, runtime/framework `5a0756fd`.

- `perfaudit-20261107-gpu-dependency-scope-native-B1`: complete HTTP/SSE128/128 336.488517 ms [334.799869, 463.709073], five exact repeats; raw `/workspaces/modelos/jobs/perfaudit-scope-perf-20261107-r2/done.json`, runtime/framework `5a0756fd`.

- `perfaudit-20261107-gpu-dependency-scope-native-B64`: complete HTTP/SSE128/128 1575.718813 ms [1571.357094, 1577.241338], five exact repeats; raw `/workspaces/modelos/jobs/perfaudit-scope-perf-20261107-r2/done.json`, runtime/framework `5a0756fd`.

- `perfaudit-20261107-instruction-cache-captured-B1`: 128/128 complete HTTP/SSE captured B1, median 170.492734 ms [169.714390, 172.732817], five uninstrumented exact-gated repeats; runtime/framework3d84732b; raw `/workspaces/modelos/jobs/perfaudit-icache-perf-20261107-r1/done.json`.

- `perfaudit-20261107-instruction-cache-captured-B64`: 128/128 complete HTTP/SSE captured B64, median 354.446118 ms [352.386799, 364.404031], five uninstrumented exact-gated repeats; runtime/framework3d84732b; raw `/workspaces/modelos/jobs/perfaudit-icache-perf-20261107-r1/done.json`.

- `perfaudit-20261107-instruction-cache-native-B1`: 128/128 complete HTTP/SSE native B1, median 340.641972 ms [339.323024, 467.991314], five uninstrumented exact-gated repeats; runtime/framework3d84732b; raw `/workspaces/modelos/jobs/perfaudit-icache-perf-20261107-r1/done.json`.

- `perfaudit-20261107-instruction-cache-native-B64`: 128/128 complete HTTP/SSE native B64, median 1559.860841 ms [1558.942853, 1563.321629], five uninstrumented exact-gated repeats; runtime/framework3d84732b; raw `/workspaces/modelos/jobs/perfaudit-icache-perf-20261107-r1/done.json`.

- `perfaudit-20261107-role-profile-captured-B1`: {"latency_median_ms":169.95298501569778,"latency_min_ms":169.86850398825482,"latency_max_ms":171.952873992268}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-role-perf-20261107-r1/done.json`; runtime/framework1f122f0f.

- `perfaudit-20261107-role-profile-captured-B64`: {"latency_median_ms":355.1569339761045,"latency_min_ms":352.6047259801999,"latency_max_ms":356.19891301030293}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-role-perf-20261107-r1/done.json`; runtime/framework1f122f0f.

- `perfaudit-20261107-role-profile-native-B1`: {"latency_median_ms":337.53549098037183,"latency_min_ms":336.3262630009558,"latency_max_ms":471.52340700267814}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-role-perf-20261107-r1/done.json`; runtime/framework1f122f0f.

- `perfaudit-20261107-role-profile-native-B64`: {"latency_median_ms":1561.1394729930907,"latency_min_ms":1557.1493689785711,"latency_max_ms":1569.0174709889106}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-role-perf-20261107-r1/done.json`; runtime/framework1f122f0f.

- `perfaudit-20261107-role-profile-attention-B1`: {"attention_completion_ms_per_step":0.7982732598425196,"fraction_of_all_kernel_completion_deltas":0.34841526797477623}; Separate 127-Step exact diagnostic; role completion deltas include dependency scheduling, preceding copies and added timestamp releases; not pure kernel arithmetic; raw `/workspaces/modelos/jobs/perfaudit-role-perf-20261107-r1/guest/eval-boot.log`; runtime/framework1f122f0f.

- `perfaudit-20261107-role-profile-attention-B64`: {"attention_completion_ms_per_step":9.200245921259842,"fraction_of_all_kernel_completion_deltas":0.8106688158113105}; Separate 127-Step exact diagnostic; role completion deltas include dependency scheduling, preceding copies and added timestamp releases; not pure kernel arithmetic; raw `/workspaces/modelos/jobs/perfaudit-role-perf-20261107-r1/guest/eval-boot.log`; runtime/framework1f122f0f.

- `perfaudit-20261107-cached-attention-captured-B1`: {"latency_median_ms":170.12154398253188,"latency_min_ms":169.69272200367413,"latency_max_ms":315.7783530186862}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-attention-perf-20261107-r1/done.json`; runtimed62a6d4f, framework4cb28e79.

- `perfaudit-20261107-cached-attention-captured-B64`: {"latency_median_ms":352.1581089880783,"latency_min_ms":351.99559599277563,"latency_max_ms":355.8558629883919}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-attention-perf-20261107-r1/done.json`; runtimed62a6d4f, framework4cb28e79.

- `perfaudit-20261107-cached-attention-native-B1`: {"latency_median_ms":263.43316401471384,"latency_min_ms":261.8923039990477,"latency_max_ms":395.2155180159025}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-attention-perf-20261107-r1/done.json`; runtimed62a6d4f, framework4cb28e79.

- `perfaudit-20261107-cached-attention-native-B64`: {"latency_median_ms":549.5013940089848,"latency_min_ms":546.4857360057067,"latency_max_ms":550.0214220082853}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-attention-perf-20261107-r1/done.json`; runtimed62a6d4f, framework4cb28e79.

- `perfaudit-20261107-cached-attention-profile-B1`: {"attention_completion_ms_per_step":0.20530141732283463,"cpu_compose_ms_per_step":0.34875857480314965,"device_interval_ms_per_step":1.7038410078740158}; Separate 127-Step exact diagnostic; completion deltas include scheduling, preceding copies and timestamp release overhead; not pure arithmetic; raw `/workspaces/modelos/jobs/perfaudit-attention-perf-20261107-r1/guest/eval-boot.log`; runtimed62a6d4f, framework4cb28e79.

- `perfaudit-20261107-cached-attention-profile-B64`: {"attention_completion_ms_per_step":1.2043308346456691,"cpu_compose_ms_per_step":0.4298353937007874,"device_interval_ms_per_step":3.360498645669291}; Separate 127-Step exact diagnostic; completion deltas include scheduling, preceding copies and timestamp release overhead; not pure arithmetic; raw `/workspaces/modelos/jobs/perfaudit-attention-perf-20261107-r1/guest/eval-boot.log`; runtimed62a6d4f, framework4cb28e79.

- `perfaudit-20261107-word-qmd-captured-B1`: {"latency_median_ms":169.86920102499425,"latency_min_ms":169.6847400162369,"latency_max_ms":181.82076403172687}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-word-perf-20261107-r1/done.json`; runtime40ff3265, framework7b6c6388.

- `perfaudit-20261107-word-qmd-captured-B64`: {"latency_median_ms":351.75140300998464,"latency_min_ms":351.46335198078305,"latency_max_ms":357.38039697753266}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-word-perf-20261107-r1/done.json`; runtime40ff3265, framework7b6c6388.

- `perfaudit-20261107-word-qmd-native-B1`: {"latency_median_ms":243.64099703961983,"latency_min_ms":242.65830701915547,"latency_max_ms":371.1032729479484}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-word-perf-20261107-r1/done.json`; runtime40ff3265, framework7b6c6388.

- `perfaudit-20261107-word-qmd-native-B64`: {"latency_median_ms":526.7149009741843,"latency_min_ms":522.580744989682,"latency_max_ms":547.0099440426566}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-word-perf-20261107-r1/done.json`; runtime40ff3265, framework7b6c6388.

- `perfaudit-20261107-cached-token-inputs-captured-B1`: {"latency_median_ms":169.85575400758535,"latency_min_ms":169.60001399274915,"latency_max_ms":172.81542404089123}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-inputs-perf-20261107-r1/done.json`; runtime6945aa45, framework45e96484.

- `perfaudit-20261107-cached-token-inputs-captured-B64`: {"latency_median_ms":352.3439739947207,"latency_min_ms":351.60649701720104,"latency_max_ms":355.89566797716543}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-inputs-perf-20261107-r1/done.json`; runtime6945aa45, framework45e96484.

- `perfaudit-20261107-cached-token-inputs-native-B1`: {"latency_median_ms":239.71049598185346,"latency_min_ms":239.0582209918648,"latency_max_ms":380.8537249569781}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-inputs-perf-20261107-r1/done.json`; runtime6945aa45, framework45e96484.

- `perfaudit-20261107-cached-token-inputs-native-B64`: {"latency_median_ms":505.1933919894509,"latency_min_ms":504.9349300097674,"latency_max_ms":511.4076090394519}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-inputs-perf-20261107-r1/done.json`; runtime6945aa45, framework45e96484.

- `perfaudit-20261107-kernel-qmd-template-captured-B1`: {"latency_median_ms":170.15184799674898,"latency_min_ms":169.62315095588565,"latency_max_ms":172.11894498905167}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-template-perf-20261107-r1/done.json`; runtimee96a21b7, framework90b8c859.

- `perfaudit-20261107-kernel-qmd-template-captured-B64`: {"latency_median_ms":351.724534004461,"latency_min_ms":351.39200097182766,"latency_max_ms":355.7007299968973}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-template-perf-20261107-r1/done.json`; runtimee96a21b7, framework90b8c859.

- `perfaudit-20261107-kernel-qmd-template-native-B1`: {"latency_median_ms":236.70197400497273,"latency_min_ms":235.8950799680315,"latency_max_ms":366.0397100029513}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-template-perf-20261107-r1/done.json`; runtimee96a21b7, framework90b8c859.

- `perfaudit-20261107-kernel-qmd-template-native-B64`: {"latency_median_ms":500.9414690430276,"latency_min_ms":500.70542498724535,"latency_max_ms":567.3189960070886}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-template-perf-20261107-r1/done.json`; runtimee96a21b7, framework90b8c859.

- `perfaudit-20261107-dependent-constants-captured-B1`: {"latency_median_ms":176.2624399852939,"latency_min_ms":170.2981509733945,"latency_max_ms":409.7571980091743}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-constant-perf-20261107-r1/done.json`; runtime5a0cfc36, framework7c30345a.

- `perfaudit-20261107-dependent-constants-captured-B64`: {"latency_median_ms":352.1889229887165,"latency_min_ms":351.83840297395363,"latency_max_ms":357.65984799945727}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-constant-perf-20261107-r1/done.json`; runtime5a0cfc36, framework7c30345a.

- `perfaudit-20261107-dependent-constants-native-B1`: {"latency_median_ms":237.06151801161468,"latency_min_ms":236.03072302648798,"latency_max_ms":364.87563903210685}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-constant-perf-20261107-r1/done.json`; runtime5a0cfc36, framework7c30345a.

- `perfaudit-20261107-dependent-constants-native-B64`: {"latency_median_ms":502.9358679894358,"latency_min_ms":500.8691950351931,"latency_max_ms":510.8437619637698}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-constant-perf-20261107-r1/done.json`; runtime5a0cfc36, framework7c30345a.

- `perfaudit-20261107-coalesced-selection-captured-B1`: {"latency_median_ms":170.98567698849365,"latency_min_ms":170.10307498276234,"latency_max_ms":172.79113898985088}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-coalesce-perf-20261107-r1/done.json`; runtime20018b7b, frameworkecbae46f.

- `perfaudit-20261107-coalesced-selection-captured-B64`: {"latency_median_ms":356.3854800304398,"latency_min_ms":353.14604197628796,"latency_max_ms":424.48894103290513}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-coalesce-perf-20261107-r1/done.json`; runtime20018b7b, frameworkecbae46f.

- `perfaudit-20261107-coalesced-selection-native-B1`: {"latency_median_ms":236.88360798405483,"latency_min_ms":236.23333196155727,"latency_max_ms":365.87615101598203}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-coalesce-perf-20261107-r1/done.json`; runtime20018b7b, frameworkecbae46f.

- `perfaudit-20261107-coalesced-selection-native-B64`: {"latency_median_ms":484.41057396121323,"latency_min_ms":483.4349349839613,"latency_max_ms":486.3588979933411}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-coalesce-perf-20261107-r1/done.json`; runtime20018b7b, frameworkecbae46f.

- `perfaudit-20261107-active-split-grid-captured-B1`: {"latency_median_ms":169.79243501555175,"latency_min_ms":169.69362896634266,"latency_max_ms":429.914750973694}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-split-grid-perf-20261107-r1/done.json`; runtime113994da, framework7d8ab5fe.

- `perfaudit-20261107-active-split-grid-captured-B64`: {"latency_median_ms":352.12450299877673,"latency_min_ms":351.9175709807314,"latency_max_ms":356.1660930281505}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-split-grid-perf-20261107-r1/done.json`; runtime113994da, framework7d8ab5fe.

- `perfaudit-20261107-active-split-grid-native-B1`: {"latency_median_ms":236.41008703270927,"latency_min_ms":235.71724898647517,"latency_max_ms":363.92431700369343}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-split-grid-perf-20261107-r1/done.json`; runtime113994da, framework7d8ab5fe.

- `perfaudit-20261107-active-split-grid-native-B64`: {"latency_median_ms":483.21401001885533,"latency_min_ms":482.9586270498112,"latency_max_ms":483.56715799309313}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-split-grid-perf-20261107-r1/done.json`; runtime113994da, framework7d8ab5fe.

- `perfaudit-20261107-dependent-prefetch-captured-B1`: {"latency_median_ms":170.18052301136777,"latency_min_ms":169.94822002016008,"latency_max_ms":171.74573702504858}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-prefetch-perf-20261107-r1/done.json`; runtime09489c6e, frameworkdd96bfb0.

- `perfaudit-20261107-dependent-prefetch-captured-B64`: {"latency_median_ms":353.2354420167394,"latency_min_ms":352.327969041653,"latency_max_ms":361.7094930377789}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-prefetch-perf-20261107-r1/done.json`; runtime09489c6e, frameworkdd96bfb0.

- `perfaudit-20261107-dependent-prefetch-native-B1`: {"latency_median_ms":217.17775199795142,"latency_min_ms":217.04910602420568,"latency_max_ms":347.52832795493305}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-prefetch-perf-20261107-r1/done.json`; runtime09489c6e, frameworkdd96bfb0.

- `perfaudit-20261107-dependent-prefetch-native-B64`: {"latency_median_ms":459.5120769809,"latency_min_ms":450.6522300071083,"latency_max_ms":461.54858299996704}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-prefetch-perf-20261107-r1/done.json`; runtime09489c6e, frameworkdd96bfb0.

- `perfaudit-20261107-compact-frames-captured-B1`: {"latency_median_ms":170.08000699570403,"latency_min_ms":169.83755596447736,"latency_max_ms":175.64630298875272}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-compact-perf-20261107-r1/done.json`; runtime84cbabb8, framework84cbabb8.

- `perfaudit-20261107-compact-frames-captured-B64`: {"latency_median_ms":351.68972302926704,"latency_min_ms":351.65205894736573,"latency_max_ms":357.32927499338984}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-compact-perf-20261107-r1/done.json`; runtime84cbabb8, framework84cbabb8.

- `perfaudit-20261107-compact-frames-native-B1`: {"latency_median_ms":213.41648901579902,"latency_min_ms":212.9373139468953,"latency_max_ms":342.3942189547233}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-compact-perf-20261107-r1/done.json`; runtime84cbabb8, framework84cbabb8.

- `perfaudit-20261107-compact-frames-native-B64`: {"latency_median_ms":446.500021032989,"latency_min_ms":445.7415830111131,"latency_max_ms":456.9295510300435}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-compact-perf-20261107-r1/done.json`; runtime84cbabb8, framework84cbabb8.

- `perfaudit-20261107-shared-capacity-pre-start-disk`: pre-start free86271512576 bytes, required86500000000 bytes to preserve guest snapshot headroom; no job started/no performance sample; raw `/workspaces/perfaudit/native-2026-11-07/shared-r1-admission.json`.

- `perfaudit-20261107-shared-capacity-captured-B1`: {"latency_median_ms":169.7834890219383,"latency_min_ms":169.728786975611,"latency_max_ms":384.0880269999616}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, initial request retained, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-shared-perf-20261107-r1/done.json`; runtime2525b0d4, frameworke4031736.

- `perfaudit-20261107-shared-capacity-captured-B64`: {"latency_median_ms":354.29624299285933,"latency_min_ms":352.7021540212445,"latency_max_ms":366.91444099415094}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, initial request retained, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-shared-perf-20261107-r1/done.json`; runtime2525b0d4, frameworke4031736.

- `perfaudit-20261107-shared-capacity-native-B1`: {"latency_median_ms":214.29308300139382,"latency_min_ms":213.32578401779756,"latency_max_ms":341.9707440189086}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, initial request retained, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-shared-perf-20261107-r1/done.json`; runtime2525b0d4, frameworke4031736.

- `perfaudit-20261107-shared-capacity-native-B64`: {"latency_median_ms":413.85040001478046,"latency_min_ms":410.5850880150683,"latency_max_ms":423.40264399535954}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, initial request retained, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-shared-perf-20261107-r1/done.json`; runtime2525b0d4, frameworke4031736.

- `perfaudit-20261107-large-frame-backing-captured-B1`: {"latency_median_ms":169.93508901214227,"latency_min_ms":169.8262129793875,"latency_max_ms":172.76382801355794}; 128/128 complete HTTP/SSE, five uninstrumented exact repeats with initial request retained; raw `/workspaces/modelos/jobs/perfaudit-large-frames-perf-20261107-r1/done.json`; runtime443190d3, frameworkc27c19bf; actual frame mapping4KiB, no established gain.

- `perfaudit-20261107-large-frame-backing-captured-B64`: {"latency_median_ms":355.5331010138616,"latency_min_ms":351.55202000169083,"latency_max_ms":365.18891900777817}; 128/128 complete HTTP/SSE, five uninstrumented exact repeats with initial request retained; raw `/workspaces/modelos/jobs/perfaudit-large-frames-perf-20261107-r1/done.json`; runtime443190d3, frameworkc27c19bf; actual frame mapping4KiB, no established gain.

- `perfaudit-20261107-large-frame-backing-native-B1`: {"latency_median_ms":213.2979939924553,"latency_min_ms":213.1570099736564,"latency_max_ms":342.78240299317986}; 128/128 complete HTTP/SSE, five uninstrumented exact repeats with initial request retained; raw `/workspaces/modelos/jobs/perfaudit-large-frames-perf-20261107-r1/done.json`; runtime443190d3, frameworkc27c19bf; actual frame mapping4KiB, no established gain.

- `perfaudit-20261107-large-frame-backing-native-B64`: {"latency_median_ms":410.5993310222402,"latency_min_ms":409.4997400534339,"latency_max_ms":421.48099502082914}; 128/128 complete HTTP/SSE, five uninstrumented exact repeats with initial request retained; raw `/workspaces/modelos/jobs/perfaudit-large-frames-perf-20261107-r1/done.json`; runtime443190d3, frameworkc27c19bf; actual frame mapping4KiB, no established gain.

- `perfaudit-20261107-step-local-op-record-captured-B1`: {"latency_median_ms":170.03529600333422,"latency_min_ms":169.8205469874665,"latency_max_ms":172.17033205088228}; 128/128 complete HTTP/SSE, five uninstrumented exact repeats with initial request retained; raw `/workspaces/modelos/jobs/perfaudit-op-record-perf-20261107-r1/done.json`; runtimef1882014, frameworkbdbf6596.

- `perfaudit-20261107-step-local-op-record-captured-B64`: {"latency_median_ms":352.57256601471454,"latency_min_ms":351.90303198760375,"latency_max_ms":358.5183579707518}; 128/128 complete HTTP/SSE, five uninstrumented exact repeats with initial request retained; raw `/workspaces/modelos/jobs/perfaudit-op-record-perf-20261107-r1/done.json`; runtimef1882014, frameworkbdbf6596.

- `perfaudit-20261107-step-local-op-record-native-B1`: {"latency_median_ms":213.59798999037594,"latency_min_ms":212.59870199719444,"latency_max_ms":342.5818069954403}; 128/128 complete HTTP/SSE, five uninstrumented exact repeats with initial request retained; raw `/workspaces/modelos/jobs/perfaudit-op-record-perf-20261107-r1/done.json`; runtimef1882014, frameworkbdbf6596.

- `perfaudit-20261107-step-local-op-record-native-B64`: {"latency_median_ms":413.0193640012294,"latency_min_ms":411.14321001805365,"latency_max_ms":417.57634200621396}; 128/128 complete HTTP/SSE, five uninstrumented exact repeats with initial request retained; raw `/workspaces/modelos/jobs/perfaudit-op-record-perf-20261107-r1/done.json`; runtimef1882014, frameworkbdbf6596.

- `perfaudit-20261107-dependent-text-fetch-captured-B1`: {"latency_median_ms":170.28110200772062,"latency_min_ms":170.16137397149578,"latency_max_ms":172.2715609939769}; 128/128 complete HTTP/SSE, five uninstrumented exact repeats, initial request retained; raw `/workspaces/modelos/jobs/perfaudit-text-fetch-perf-20261107-r1/done.json`; runtime/framework0af555e7; no benefit, candidate withdrawn.

- `perfaudit-20261107-dependent-text-fetch-captured-B64`: {"latency_median_ms":354.3951619649306,"latency_min_ms":352.0456969854422,"latency_max_ms":357.4960959958844}; 128/128 complete HTTP/SSE, five uninstrumented exact repeats, initial request retained; raw `/workspaces/modelos/jobs/perfaudit-text-fetch-perf-20261107-r1/done.json`; runtime/framework0af555e7; no benefit, candidate withdrawn.

- `perfaudit-20261107-dependent-text-fetch-native-B1`: {"latency_median_ms":214.41546501591802,"latency_min_ms":214.0343869687058,"latency_max_ms":343.064688029699}; 128/128 complete HTTP/SSE, five uninstrumented exact repeats, initial request retained; raw `/workspaces/modelos/jobs/perfaudit-text-fetch-perf-20261107-r1/done.json`; runtime/framework0af555e7; no benefit, candidate withdrawn.

- `perfaudit-20261107-dependent-text-fetch-native-B64`: {"latency_median_ms":418.41703897807747,"latency_min_ms":416.9510459760204,"latency_max_ms":426.8393950187601}; 128/128 complete HTTP/SSE, five uninstrumented exact repeats, initial request retained; raw `/workspaces/modelos/jobs/perfaudit-text-fetch-perf-20261107-r1/done.json`; runtime/framework0af555e7; no benefit, candidate withdrawn.

- `perfaudit-20261107-row-view-build-r1`: unit passed; full build failed on missing Expert set declarations; no CPU/GPU/perf sample; fixed include before retry; raw `/workspaces/perfaudit/native-2026-11-07/row-view-r1-failure.json`.

- `perfaudit-20261107-existing-stock-short-64`: {"reported_latency_ms":5.44,"minimum_ms":null,"maximum_ms":null,"repeats":null,"statistic":"rounded historical latency; aggregation unavailable"}; complete text HTTP/SSE/TCP frozen setup; accepted different sessions, no rerun; stock source `docs/osdi/plan.md` at dac307db, original raw intervals unavailable; diagnostic.

- `perfaudit-20261107-existing-short-ratio-64`: {"modelos_median_ms":2.2799180005677044,"modelos_min_ms":2.077913988614455,"modelos_max_ms":2.702463010791689,"stock_reported_ms":5.44,"stock_min_ms":null,"stock_max_ms":null,"approx_speedup":2.386050725791642}; complete text HTTP/SSE/TCP frozen setup; accepted different sessions, no rerun; stock source `docs/osdi/plan.md` at dac307db, original raw intervals unavailable; diagnostic.

- `perfaudit-20261107-existing-stock-short-512`: {"reported_latency_ms":8.52,"minimum_ms":null,"maximum_ms":null,"repeats":null,"statistic":"rounded historical latency; aggregation unavailable"}; complete text HTTP/SSE/TCP frozen setup; accepted different sessions, no rerun; stock source `docs/osdi/plan.md` at dac307db, original raw intervals unavailable; diagnostic.

- `perfaudit-20261107-existing-short-ratio-512`: {"modelos_median_ms":5.031843000324443,"modelos_min_ms":4.9283470143564045,"modelos_max_ms":8.534407010301948,"stock_reported_ms":8.52,"stock_min_ms":null,"stock_max_ms":null,"approx_speedup":1.6932165807738133}; complete text HTTP/SSE/TCP frozen setup; accepted different sessions, no rerun; stock source `docs/osdi/plan.md` at dac307db, original raw intervals unavailable; diagnostic.

- `perfaudit-20261107-existing-stock-short-1024`: {"reported_latency_ms":13.76,"minimum_ms":null,"maximum_ms":null,"repeats":null,"statistic":"rounded historical latency; aggregation unavailable"}; complete text HTTP/SSE/TCP frozen setup; accepted different sessions, no rerun; stock source `docs/osdi/plan.md` at dac307db, original raw intervals unavailable; diagnostic.

- `perfaudit-20261107-existing-short-ratio-1024`: {"modelos_median_ms":9.104855998884887,"modelos_min_ms":8.831714978441596,"modelos_max_ms":9.42363598733209,"stock_reported_ms":13.76,"stock_min_ms":null,"stock_max_ms":null,"approx_speedup":1.5112814526320075}; complete text HTTP/SSE/TCP frozen setup; accepted different sessions, no rerun; stock source `docs/osdi/plan.md` at dac307db, original raw intervals unavailable; diagnostic.

- `perfaudit-20261107-contiguous-row-view-captured-B1`: {"latency_median_ms":169.8721430147998,"latency_min_ms":169.73357502138242,"latency_max_ms":176.3268270296976}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-row-view-perf-20261107-r2/done.json`.

- `perfaudit-20261107-contiguous-row-view-captured-B64`: {"latency_median_ms":352.2588069899939,"latency_min_ms":351.52109095361084,"latency_max_ms":358.26252796687186}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-row-view-perf-20261107-r2/done.json`.

- `perfaudit-20261107-contiguous-row-view-native-B1`: {"latency_median_ms":213.26085599139333,"latency_min_ms":212.24643400637433,"latency_max_ms":342.38405898213387}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-row-view-perf-20261107-r2/done.json`.

- `perfaudit-20261107-contiguous-row-view-native-B64`: {"latency_median_ms":411.5577199845575,"latency_min_ms":409.631616959814,"latency_max_ms":414.4280379987322}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-row-view-perf-20261107-r2/done.json`.

- `perfaudit-20261107-row-view-decode-components-captured-B1`: {"device_interval_ms_per_decode_step":1.3181238425196848,"pure_arithmetic_ms":null,"exclusive_copy_ms":null}; Separate untimed diagnostic over127 decode Steps; common GPU clock interval includes dependencies/memory/copies, CPU emit nested in compose and poll overlaps GPU; detailed role timestamps on one Step; no isolated arithmetic attribution; raw `/workspaces/modelos/jobs/perfaudit-row-view-perf-20261107-r2/component-captured-B1.json`.

- `perfaudit-20261107-row-view-decode-components-captured-B64`: {"device_interval_ms_per_decode_step":2.336148409448819,"pure_arithmetic_ms":null,"exclusive_copy_ms":null}; Separate untimed diagnostic over127 decode Steps; common GPU clock interval includes dependencies/memory/copies, CPU emit nested in compose and poll overlaps GPU; detailed role timestamps on one Step; no isolated arithmetic attribution; raw `/workspaces/modelos/jobs/perfaudit-row-view-perf-20261107-r2/component-captured-B64.json`.

- `perfaudit-20261107-row-view-decode-components-native-B1`: {"device_interval_ms_per_decode_step":1.5134485669291338,"pure_arithmetic_ms":null,"exclusive_copy_ms":null,"cpu_compose_ms_per_step":0.1486375039370079,"cpu_emit_ms_nested_in_compose":0.1101655748031496,"cpu_post_ms_per_step":0.003251803149606299,"cpu_poll_ms_overlapping_device":0.0888917401574803,"metadata_cpu_ms_per_step":0.0014983149606299213,"dma_bytes_per_step":877120.0,"acquires_per_step":11.0,"move_bytes":0,"valid_clocks":127,"invalid_clocks":0}; Separate untimed diagnostic over127 decode Steps; common GPU clock interval includes dependencies/memory/copies, CPU emit nested in compose and poll overlaps GPU; detailed role timestamps on one Step; no isolated arithmetic attribution; raw `/workspaces/modelos/jobs/perfaudit-row-view-perf-20261107-r2/component-native-B1.json`.

- `perfaudit-20261107-row-view-decode-components-native-B64`: {"device_interval_ms_per_decode_step":2.595528818897638,"pure_arithmetic_ms":null,"exclusive_copy_ms":null,"cpu_compose_ms_per_step":0.19795756692913388,"cpu_emit_ms_nested_in_compose":0.14633438582677163,"cpu_post_ms_per_step":0.0032964409448818896,"cpu_poll_ms_overlapping_device":0.1672723779527559,"metadata_cpu_ms_per_step":0.008577661417322835,"dma_bytes_per_step":1119764.0,"acquires_per_step":9.0,"move_bytes":0,"valid_clocks":127,"invalid_clocks":0}; Separate untimed diagnostic over127 decode Steps; common GPU clock interval includes dependencies/memory/copies, CPU emit nested in compose and poll overlaps GPU; detailed role timestamps on one Step; no isolated arithmetic attribution; raw `/workspaces/modelos/jobs/perfaudit-row-view-perf-20261107-r2/component-native-B64.json`.

- `uefi-training-lora-strided-native-r2`: full CPU/GPU suites pass, Image `0ecd0f2c`, GPU framework `1a1a5cc7`; retained component fixture qualifies 840 native training operations including 56 in-place q/v updates, actual q output feeds v, unchanged columns/guards and stock CUDA output exact. This does not qualify an owner-bound full LoRA forward, backbone backward, or eight native losses. Raw `/workspaces/modelos/jobs/uefi-training-lora-strided-native-gpu-r2/done.json`.

- `uefi-paper-q3-ram-r1`: full CPU pass; GPU capability fails before guest launch with `Missing declared Python interpreter`. No activation timing sample exists. Raw `/workspaces/modelos/jobs/uefi-paper-q3-ram-gpu-r1/done.json`; next configuration explicitly declares the already pinned interpreter.

- `perfaudit-20261107-prepare-cache-captured-B1`: {"latency_median_ms":169.94382004486397,"latency_min_ms":169.89544301759452,"latency_max_ms":173.2005089870654}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, initial request included; diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-prepare-cache-perf-20261107-r1/perf-done.json`.

- `perfaudit-20261107-prepare-cache-components-captured-B1`: {"device_interval_ms_per_decode_step":1.3192544251968505,"pure_arithmetic_ms":null,"exclusive_copy_ms":null}; Separate untimed diagnostic over127 decode Steps; instrumentation forces fresh CPU preparation and disables reuse, so CPU compose is NOT cache-hit cost; common GPU clock includes dependencies/memory/copies; CPU emit nested in compose and poll overlaps device; detailed role timestamps on one Step; raw `/workspaces/modelos/jobs/perfaudit-prepare-cache-perf-20261107-r1/component-captured-B1.json`.

- `perfaudit-20261107-prepare-cache-captured-B64`: {"latency_median_ms":352.45065699564293,"latency_min_ms":352.27065201615915,"latency_max_ms":356.6604640218429}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, initial request included; diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-prepare-cache-perf-20261107-r1/perf-done.json`.

- `perfaudit-20261107-prepare-cache-components-captured-B64`: {"device_interval_ms_per_decode_step":2.337008125984252,"pure_arithmetic_ms":null,"exclusive_copy_ms":null}; Separate untimed diagnostic over127 decode Steps; instrumentation forces fresh CPU preparation and disables reuse, so CPU compose is NOT cache-hit cost; common GPU clock includes dependencies/memory/copies; CPU emit nested in compose and poll overlaps device; detailed role timestamps on one Step; raw `/workspaces/modelos/jobs/perfaudit-prepare-cache-perf-20261107-r1/component-captured-B64.json`.

- `perfaudit-20261107-prepare-cache-native-B1`: {"latency_median_ms":195.88335597654805,"latency_min_ms":195.6171439960599,"latency_max_ms":324.53170098597184}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, initial request included; diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-prepare-cache-perf-20261107-r1/perf-done.json`.

- `perfaudit-20261107-prepare-cache-components-native-B1`: {"device_interval_ms_per_decode_step":1.5153526929133858,"pure_arithmetic_ms":null,"exclusive_copy_ms":null,"cpu_compose_ms_per_step":0.14130358267716536,"cpu_emit_ms_nested_in_compose":0.10279652755905512,"cpu_post_ms_per_step":0.0032763385826771654,"cpu_poll_ms_overlapping_device":0.074374968503937,"metadata_cpu_ms_per_step":0.0014994803149606297,"dma_bytes_per_step":877120.0,"acquires_per_step":11.0,"move_bytes":0,"valid_clocks":127,"invalid_clocks":0}; Separate untimed diagnostic over127 decode Steps; instrumentation forces fresh CPU preparation and disables reuse, so CPU compose is NOT cache-hit cost; common GPU clock includes dependencies/memory/copies; CPU emit nested in compose and poll overlaps device; detailed role timestamps on one Step; raw `/workspaces/modelos/jobs/perfaudit-prepare-cache-perf-20261107-r1/component-native-B1.json`.

- `perfaudit-20261107-prepare-cache-native-B64`: {"latency_median_ms":390.71464800508693,"latency_min_ms":388.850133982487,"latency_max_ms":392.0478919753805}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, initial request included; diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-prepare-cache-perf-20261107-r1/perf-done.json`.

- `perfaudit-20261107-prepare-cache-components-native-B64`: {"device_interval_ms_per_decode_step":2.599225952755906,"pure_arithmetic_ms":null,"exclusive_copy_ms":null,"cpu_compose_ms_per_step":0.168525,"cpu_emit_ms_nested_in_compose":0.1188461811023622,"cpu_post_ms_per_step":0.0033032755905511814,"cpu_poll_ms_overlapping_device":0.1569825905511811,"metadata_cpu_ms_per_step":0.008286763779527558,"dma_bytes_per_step":1119764.0,"acquires_per_step":9.0,"move_bytes":0,"valid_clocks":127,"invalid_clocks":0}; Separate untimed diagnostic over127 decode Steps; instrumentation forces fresh CPU preparation and disables reuse, so CPU compose is NOT cache-hit cost; common GPU clock includes dependencies/memory/copies; CPU emit nested in compose and poll overlaps device; detailed role timestamps on one Step; raw `/workspaces/modelos/jobs/perfaudit-prepare-cache-perf-20261107-r1/component-native-B64.json`.

- `uefi-q4-strata-http-r1`: unit78/build/fullCPU/fullGPU PASS; Image `ee2ef469`, GPU framework `0f349a4e`. Real Flash-Next mixed IQ3_S/IQ4_NL, 32GiB RAM, 4x8K slots, production Strata chat HTTP/SSE over canonical tap/vhost. Three-repeat throughput medians 281.775,255.075,14.555 output tok/s for128/128 C1,C4 and2048/16 C4; independent B1 original-worker native IDs and HTTP final text exact, zero expert-file-read increments. Observer instrumentation retained; no response-ID/per-token SSE gate, quality or quiet-window qualification. Diagnostic only, no ModelOS ratio. Raw `/workspaces/modelos/jobs/uefi-paper-q4-strata-gpu-r1/done.json`.

- `perfaudit-20261107-frame-sections-captured-B1`: {"latency_median_ms":170.32439104514197,"latency_min_ms":169.74607901647687,"latency_max_ms":420.7187810097821}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, initial request included; diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-frame-sections-perf-20261107-r1/perf-done.json`.

- `perfaudit-20261107-frame-sections-components-captured-B1`: {"device_interval_ms_per_decode_step":1.3188681574803152,"pure_arithmetic_ms":null,"exclusive_copy_ms":null}; Separate untimed diagnostic over127 decode Steps; instrumentation forces fresh CPU preparation and disables reuse, so CPU compose is NOT cache-hit cost; common GPU clock includes dependencies/memory/copies; CPU emit nested in compose and poll overlaps device; detailed role timestamps on one Step; raw `/workspaces/modelos/jobs/perfaudit-frame-sections-perf-20261107-r1/component-captured-B1.json`.

- `perfaudit-20261107-frame-sections-captured-B64`: {"latency_median_ms":355.1142439828254,"latency_min_ms":351.7113230191171,"latency_max_ms":361.7671059910208}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, initial request included; diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-frame-sections-perf-20261107-r1/perf-done.json`.

- `perfaudit-20261107-frame-sections-components-captured-B64`: {"device_interval_ms_per_decode_step":2.3357870866141734,"pure_arithmetic_ms":null,"exclusive_copy_ms":null}; Separate untimed diagnostic over127 decode Steps; instrumentation forces fresh CPU preparation and disables reuse, so CPU compose is NOT cache-hit cost; common GPU clock includes dependencies/memory/copies; CPU emit nested in compose and poll overlaps device; detailed role timestamps on one Step; raw `/workspaces/modelos/jobs/perfaudit-frame-sections-perf-20261107-r1/component-captured-B64.json`.

- `perfaudit-20261107-frame-sections-native-B1`: {"latency_median_ms":185.24020200129598,"latency_min_ms":185.16106001334265,"latency_max_ms":319.01300698518753}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, initial request included; diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-frame-sections-perf-20261107-r1/perf-done.json`.

- `perfaudit-20261107-frame-sections-components-native-B1`: {"device_interval_ms_per_decode_step":1.5207367559055118,"pure_arithmetic_ms":null,"exclusive_copy_ms":null,"cpu_compose_ms_per_step":0.16175366929133858,"cpu_emit_ms_nested_in_compose":0.12113866929133858,"cpu_post_ms_per_step":0.0032877952755905513,"cpu_poll_ms_overlapping_device":0.0762392598425197,"metadata_cpu_ms_per_step":0.0015108503937007875,"dma_bytes_per_step":1225280.0,"acquires_per_step":11.0,"move_bytes":0,"valid_clocks":127,"invalid_clocks":0}; Separate untimed diagnostic over127 decode Steps; instrumentation forces fresh CPU preparation and disables reuse, so CPU compose is NOT cache-hit cost; common GPU clock includes dependencies/memory/copies; CPU emit nested in compose and poll overlaps device; detailed role timestamps on one Step; raw `/workspaces/modelos/jobs/perfaudit-frame-sections-perf-20261107-r1/component-native-B1.json`.

- `perfaudit-20261107-frame-sections-native-B64`: {"latency_median_ms":386.500027962029,"latency_min_ms":386.4589249715209,"latency_max_ms":389.602717012167}; 128/128 complete upstream-client HTTP/SSE; exact IDs/final text/terminal/per-token SSE; five uninstrumented repeats, initial request included; diagnostic samples excluded; raw `/workspaces/modelos/jobs/perfaudit-frame-sections-perf-20261107-r1/perf-done.json`.

- `perfaudit-20261107-frame-sections-components-native-B64`: {"device_interval_ms_per_decode_step":2.601288062992126,"pure_arithmetic_ms":null,"exclusive_copy_ms":null,"cpu_compose_ms_per_step":0.18868190551181102,"cpu_emit_ms_nested_in_compose":0.1387086377952756,"cpu_post_ms_per_step":0.0032743385826771655,"cpu_poll_ms_overlapping_device":0.15345161417322836,"metadata_cpu_ms_per_step":0.008596212598425195,"dma_bytes_per_step":1353236.0,"acquires_per_step":9.0,"move_bytes":0,"valid_clocks":127,"invalid_clocks":0}; Separate untimed diagnostic over127 decode Steps; instrumentation forces fresh CPU preparation and disables reuse, so CPU compose is NOT cache-hit cost; common GPU clock includes dependencies/memory/copies; CPU emit nested in compose and poll overlaps device; detailed role timestamps on one Step; raw `/workspaces/modelos/jobs/perfaudit-frame-sections-perf-20261107-r1/component-native-B64.json`.

- `perfaudit-20261107-remaining-native-closed-r1-preflight-failure`: guest_runs=0, performance_samples=0; submission preparation failed with `FileNotFoundError(2, 'No such file or directory')`, runner missed prepared mkfs.vfat PATH; raw `/workspaces/modelos/jobs/perfaudit-remaining-native-closed-20261107-r1/done.json`. No runtime timing/gate failure is inferred.

- `uefi-q4-strata-quality-r1`: CPU PASS, GPU quality exact-own-worker FAIL at the second integer case: first cold prompt output differs from repeat with24 prefix tokens reused; first completed case is integer-correct but not BF16-token-exact. Preserve failure, no full quality score. Framework `cdb951c2`, raw `/workspaces/modelos/jobs/uefi-paper-q4-strata-quality-gpu-r1/done.json`; retry uses packaged public `--prompt-cache 0` for independent fresh-prompt quality only. Matrix rates retain the original reuse policy.

- `uefi-training-lora-image-programs-r1`: unit/build/fullCPU/fullGPU PASS; Image `b475a521`, GPU framework `13b344b3`. Actual source owner loads30 roles including q/v LoRA programs, each8192B with48B parameter ABI; default serving exact checks and lifecycle retirement pass. This qualifies module loading and ordinary forward, not owner-bound LoRA execution, backbone backward, Job updates or eight native losses. Raw `/workspaces/modelos/jobs/uefi-training-lora-image-programs-gpu-r1/done.json`.

- `perfaudit-20261107-remaining-native-128-128-B4`: {"qualified":true,"repeats":5,"exact_streams_per_repeat":[4,4,4,4,4],"total_streams_per_repeat":4,"latency_median_ms":237.9359580227174,"latency_min_ms":237.69142397213727,"latency_max_ms":631.9358029868454,"captured_reference_id":"perfaudit-20261106-closed-main-128-128-4","captured_median_ms":180.7641309860628,"captured_min_ms":180.59193997760303,"captured_max_ms":182.08329699700698,"native_gap_percent":31.627860419422827}; Complete upstream HTTP/SSE/TCP, five uninstrumented repeats including initial promotion; batch-matched independent worker IDs/text/per-token SSE; failed exact rows are observations only and not qualified performance; raw `/workspaces/modelos/jobs/perfaudit-remaining-native-closed-20261107-r2/client-done.json` and `closed-gates.jsonl`.

- `perfaudit-20261107-remaining-native-128-128-B16`: {"qualified":false,"repeats":5,"exact_streams_per_repeat":[7,7,7,7,7],"total_streams_per_repeat":16,"observed_unqualified_latency_median_ms":326.7646009917371,"observed_unqualified_latency_min_ms":326.0702950065024,"observed_unqualified_latency_max_ms":329.9675580346957,"captured_reference_id":"perfaudit-20261106-closed-main-128-128-16","captured_median_ms":207.35760100069456,"captured_min_ms":207.0935599913355,"captured_max_ms":208.90667699859478}; Complete upstream HTTP/SSE/TCP, five uninstrumented repeats including initial promotion; batch-matched independent worker IDs/text/per-token SSE; failed exact rows are observations only and not qualified performance; raw `/workspaces/modelos/jobs/perfaudit-remaining-native-closed-20261107-r2/client-done.json` and `closed-gates.jsonl`.

- `perfaudit-20261107-remaining-native-128-128-B32`: {"qualified":false,"repeats":5,"exact_streams_per_repeat":[14,14,14,14,14],"total_streams_per_repeat":32,"observed_unqualified_latency_median_ms":375.94443099806085,"observed_unqualified_latency_min_ms":375.8022839901969,"observed_unqualified_latency_max_ms":377.05036002444103,"captured_reference_id":"perfaudit-20261106-closed-main-128-128-32","captured_median_ms":264.46674001635984,"captured_min_ms":264.21782400575466,"captured_max_ms":265.94301700242795}; Complete upstream HTTP/SSE/TCP, five uninstrumented repeats including initial promotion; batch-matched independent worker IDs/text/per-token SSE; failed exact rows are observations only and not qualified performance; raw `/workspaces/modelos/jobs/perfaudit-remaining-native-closed-20261107-r2/client-done.json` and `closed-gates.jsonl`.

- `perfaudit-20261107-remaining-native-64-1-B1`: {"qualified":true,"repeats":5,"exact_streams_per_repeat":[1,1,1,1,1],"total_streams_per_repeat":1,"latency_median_ms":2.484855998773128,"latency_min_ms":2.353198011405766,"latency_max_ms":2.827802032697946,"captured_reference_id":"perfaudit-20261106-closed-main-64-1-1","captured_median_ms":2.2799180005677044,"captured_min_ms":2.077913988614455,"captured_max_ms":2.702463010791689,"native_gap_percent":8.988831973535593}; Complete upstream HTTP/SSE/TCP, five uninstrumented repeats including initial promotion; batch-matched independent worker IDs/text/per-token SSE; failed exact rows are observations only and not qualified performance; raw `/workspaces/modelos/jobs/perfaudit-remaining-native-closed-20261107-r2/client-done.json` and `closed-gates.jsonl`.

- `perfaudit-20261107-remaining-native-512-1-B1`: {"qualified":true,"repeats":5,"exact_streams_per_repeat":[1,1,1,1,1],"total_streams_per_repeat":1,"latency_median_ms":5.695994012057781,"latency_min_ms":5.522582039702684,"latency_max_ms":6.2917660106904805,"captured_reference_id":"perfaudit-20261106-closed-main-512-1-1","captured_median_ms":5.031843000324443,"captured_min_ms":4.9283470143564045,"captured_max_ms":8.534407010301948,"native_gap_percent":13.198961328692382}; Complete upstream HTTP/SSE/TCP, five uninstrumented repeats including initial promotion; batch-matched independent worker IDs/text/per-token SSE; failed exact rows are observations only and not qualified performance; raw `/workspaces/modelos/jobs/perfaudit-remaining-native-closed-20261107-r2/client-done.json` and `closed-gates.jsonl`.

- `perfaudit-20261107-remaining-native-1024-1-B1`: {"qualified":true,"repeats":5,"exact_streams_per_repeat":[1,1,1,1,1],"total_streams_per_repeat":1,"latency_median_ms":9.951631014700979,"latency_min_ms":9.764560963958502,"latency_max_ms":10.629736992996186,"captured_reference_id":"perfaudit-20261106-closed-main-1024-1-1","captured_median_ms":9.104855998884887,"captured_min_ms":8.831714978441596,"captured_max_ms":9.42363598733209,"native_gap_percent":9.300257092696484}; Complete upstream HTTP/SSE/TCP, five uninstrumented repeats including initial promotion; batch-matched independent worker IDs/text/per-token SSE; failed exact rows are observations only and not qualified performance; raw `/workspaces/modelos/jobs/perfaudit-remaining-native-closed-20261107-r2/client-done.json` and `closed-gates.jsonl`.

- `perfaudit-20261107-plan-matmul-r1-unit-contract-failure`: GPU jobs=0; expanded75-shape inventory hit the old57-shape unit fixture, corrected without relaxing missing-shape/argument rejection; raw `/workspaces/perfaudit/native-2026-11-07/unit-plan-matmul-r1/result.json`.

- `uefi-training-lora-private-stream-unit-r1`: full unit run FAIL before C owner/GPU gates; Rust inventory fixture still expected57 shapes while the concurrent Python inventory required75. Current `0867f9d2` updates that fixture to75. Preserve `/workspaces/uefi/unit-training-lora-private-stream-r1/result.json`; retry tests the corrected current main, no GPU measurement was produced.

- `perfaudit-20261107-plan-matmul-r2-owner-fixture-compile-failure`: GPU jobs=0; uefi35d98627 changed QMD offset to require an Instance, four main-fixture calls retained an undefined `model`; raw `/workspaces/perfaudit/native-2026-11-07/unit-plan-matmul-r2/result.json`.

- `uefi-training-lora-private-stream-unit-r2`: full unit FAIL in host C fixture compilation: two main-scope QMD-offset assertions used an undeclared local `model` after the helper gained an Instance argument. Fixed to the actual `source_model` instance. No build/CPU/GPU work was started by this wrapper. Raw `/workspaces/uefi/unit-training-lora-private-stream-r2/result.json`.

- `perfaudit-20261107-plan-matmul-r3-unit-pass-disk-defer`: unit pass,79 framework tests,GPU jobs=0; disk-headroom gate before submission; raw `/workspaces/perfaudit/native-2026-11-07/unit-plan-matmul-r3/result.json`.

- `uefi-training-lora-private-stream-unit-r3`: 79 full unit checks PASS after the inventory contract and fixture Instance fixes. Actual owner host checks stage512 ordinary/1024 paired-training frames and reject overflow before any GPU post; CUDA arithmetic is mocked. GPU qualification of the larger private stream remains pending. Raw `/workspaces/uefi/unit-training-lora-private-stream-r3/result.json`.

- `perfaudit-20261107-plan-matmul-75-shape-inventory`:75 original Torch linear shapes,91 launches,56762855 inventory bytes; canonical GPU suite passes; dispatch/ABI only, no native model/speed qualification; raw `/workspaces/modelos/jobs/perfaudit-plan-matmul-20261107-r4/native-cuda/data/matmul-inventory/inventory.json`.

- `uefi-q4-strata-quality-r2`: fresh-prompt control still FAILS the exact own-worker gate on second case, both requests reused0 prompt tokens; native offloaded work changes1203 to786. This disproves prefix reuse as the sole explanation; adaptive mixed CPU/GPU arithmetic is not yet proven as the cause. Preserve `/workspaces/modelos/jobs/uefi-paper-q4-strata-quality-gpu-r2/done.json`. Next diagnostic retains all quality cases then still returns FAIL on any mismatch; no exact gate relaxed.

- `uefi-training-lora-private-stream-r3`: fullCPU/GPU PASS, Image `41891f88`, GPU framework `37481351`; paired Image actual1024-frame CB/QMD/command/signal geometry plus ordinary serving exact/lifecycle checks pass. LoRA arithmetic/Job/full backward/eight losses remain pending. Raw `/workspaces/modelos/jobs/uefi-training-lora-private-stream-gpu-r3/done.json`.

- `perfaudit-20261107-plan-dispatch-r1-catalog-count-unit-failure`: original75-shape parameter and dispatch tests pass; full unit fails old29-program count (now30), GPU jobs=0; raw `/workspaces/perfaudit/native-2026-11-07/unit-plan-dispatch-r1/result.json`.

- `perfaudit-20261107-plan-dispatch-r2-catalog-c-fixture-failure`: GPU jobs=0; emitted-header C fixture retained29 programs after Python expected30; raw `/workspaces/perfaudit/native-2026-11-07/unit-plan-dispatch-r2/result.json`.

- `perfaudit-20261107-plan-dispatch-host-qualified-input-prepared`: unit passes80 framework tests and75 original matmul shape contracts; semantic input has30 programs,1296367616 bytes; no corrected model/speed claim; raw `/workspaces/perfaudit/native-2026-11-07/unit-plan-dispatch-r3/result.json` and `plan-kernel-repack.json`.

- `perfaudit-20261107-plan-dispatch-r4-unit-pass-build-disk-defer`: {"unit_pass":true,"framework_tests":80,"programs_count":30,"original_matmul_shapes":75,"guest_runs":0,"workspace_free_before":52546740224,"workspace_free_after":53129728000,"floor_bytes":50000000000,"guest_headroom_need_bytes":56500000000}; build not started, no guest/performance sample; raw `/workspaces/perfaudit/native-2026-11-07/unit-plan-dispatch-r4/result.json` and `plan-dispatch-disk-block.json`.

- `uefi-q4-strata-quality-r3`: complete24case diagnostic; integer QA10/12 correct, full BF16-sequence matches1/12 QA and5/12 generation. Own-original-worker repeated outputs mismatch1/12 QA and3/12 generation, so the canonical GPU task remains FAIL; CPU passes. Fresh prompt/cache0 and batch-disabled EOG-ban policy, native IDs from observer, retained BF16 producer unknown. No broad quality or ModelOS ratio claim. Raw `/workspaces/modelos/jobs/uefi-paper-q4-strata-quality-gpu-r3/strata-baseline/done.json`.

- `perfaudit-20261107-plan-dispatch-native-128-128-B1`: {"qualified":true,"latency_median_ms":185.80352701246738,"latency_min_ms":185.48589100828394,"latency_max_ms":328.73785600531846,"captured_reference_id":"perfaudit-20261106-closed-main-128-128-1","captured_median_ms":170.01962001086213,"captured_min_ms":169.8450919939205,"captured_max_ms":178.70029297773726,"native_gap_percent":9.283579742500825}; Complete upstream HTTP/SSE/TCP with server text; five uninstrumented exact token/text/terminal/per-token-SSE repeats including initial promotion; raw `/workspaces/modelos/jobs/perfaudit-plan-dispatch-perf-20261107-r5/client-done.json` and `closed-gates.jsonl`.

- `perfaudit-20261107-plan-dispatch-native-128-128-B4`: {"qualified":true,"latency_median_ms":237.78279800899327,"latency_min_ms":237.40308301057667,"latency_max_ms":240.4889960307628,"captured_reference_id":"perfaudit-20261106-closed-main-128-128-4","captured_median_ms":180.7641309860628,"captured_min_ms":180.59193997760303,"captured_max_ms":182.08329699700698,"native_gap_percent":31.543131212976473}; Complete upstream HTTP/SSE/TCP with server text; five uninstrumented exact token/text/terminal/per-token-SSE repeats including initial promotion; raw `/workspaces/modelos/jobs/perfaudit-plan-dispatch-perf-20261107-r5/client-done.json` and `closed-gates.jsonl`.

- `perfaudit-20261107-plan-dispatch-native-128-128-B16`: {"qualified":true,"latency_median_ms":303.99835895514116,"latency_min_ms":302.8932820307091,"latency_max_ms":305.60084397438914,"captured_reference_id":"perfaudit-20261106-closed-main-128-128-16","captured_median_ms":207.35760100069456,"captured_min_ms":207.0935599913355,"captured_max_ms":208.90667699859478,"native_gap_percent":46.605842992041026}; Complete upstream HTTP/SSE/TCP with server text; five uninstrumented exact token/text/terminal/per-token-SSE repeats including initial promotion; raw `/workspaces/modelos/jobs/perfaudit-plan-dispatch-perf-20261107-r5/client-done.json` and `closed-gates.jsonl`.

- `perfaudit-20261107-plan-dispatch-native-128-128-B32`: {"qualified":true,"latency_median_ms":294.15351600619033,"latency_min_ms":293.8649490242824,"latency_max_ms":295.0373550411314,"captured_reference_id":"perfaudit-20261106-closed-main-128-128-32","captured_median_ms":264.46674001635984,"captured_min_ms":264.21782400575466,"captured_max_ms":265.94301700242795,"native_gap_percent":11.225145357784537}; Complete upstream HTTP/SSE/TCP with server text; five uninstrumented exact token/text/terminal/per-token-SSE repeats including initial promotion; raw `/workspaces/modelos/jobs/perfaudit-plan-dispatch-perf-20261107-r5/client-done.json` and `closed-gates.jsonl`.

- `perfaudit-20261107-plan-dispatch-native-128-128-B64`: {"qualified":true,"latency_median_ms":388.85664800181985,"latency_min_ms":386.4382230094634,"latency_max_ms":403.5434660036117,"captured_reference_id":"perfaudit-20261106-closed-main-128-128-64","captured_median_ms":352.9937559796963,"captured_min_ms":351.8378169974312,"captured_max_ms":354.2038779996801,"native_gap_percent":10.159639204549077}; Complete upstream HTTP/SSE/TCP with server text; five uninstrumented exact token/text/terminal/per-token-SSE repeats including initial promotion; raw `/workspaces/modelos/jobs/perfaudit-plan-dispatch-perf-20261107-r5/client-done.json` and `closed-gates.jsonl`.

- `perfaudit-20261107-plan-dispatch-native-64-1-B1`: {"qualified":true,"latency_median_ms":2.570284006651491,"latency_min_ms":2.3712730035185814,"latency_max_ms":4.355850978754461,"captured_reference_id":"perfaudit-20261106-closed-main-64-1-1","captured_median_ms":2.2799180005677044,"captured_min_ms":2.077913988614455,"captured_max_ms":2.702463010791689,"native_gap_percent":12.7358091831147}; Complete upstream HTTP/SSE/TCP with server text; five uninstrumented exact token/text/terminal/per-token-SSE repeats including initial promotion; raw `/workspaces/modelos/jobs/perfaudit-plan-dispatch-perf-20261107-r5/client-done.json` and `closed-gates.jsonl`.

- `perfaudit-20261107-plan-dispatch-native-512-1-B1`: {"qualified":true,"latency_median_ms":5.967771983705461,"latency_min_ms":5.665259028319269,"latency_max_ms":6.24580099247396,"captured_reference_id":"perfaudit-20261106-closed-main-512-1-1","captured_median_ms":5.031843000324443,"captured_min_ms":4.9283470143564045,"captured_max_ms":8.534407010301948,"native_gap_percent":18.600122923562434}; Complete upstream HTTP/SSE/TCP with server text; five uninstrumented exact token/text/terminal/per-token-SSE repeats including initial promotion; raw `/workspaces/modelos/jobs/perfaudit-plan-dispatch-perf-20261107-r5/client-done.json` and `closed-gates.jsonl`.

- `perfaudit-20261107-plan-dispatch-native-1024-1-B1`: {"qualified":true,"latency_median_ms":9.987064986489713,"latency_min_ms":9.850375005044043,"latency_max_ms":10.420945007354021,"captured_reference_id":"perfaudit-20261106-closed-main-1024-1-1","captured_median_ms":9.104855998884887,"captured_min_ms":8.831714978441596,"captured_max_ms":9.42363598733209,"native_gap_percent":9.689433723200835}; Complete upstream HTTP/SSE/TCP with server text; five uninstrumented exact token/text/terminal/per-token-SSE repeats including initial promotion; raw `/workspaces/modelos/jobs/perfaudit-plan-dispatch-perf-20261107-r5/client-done.json` and `closed-gates.jsonl`.

- `perfaudit-20261107-warm-profile-r1-disk-defer`: unit/build pass; guest runs=0; stopped before admission by legacy56.5GB preflight, current floor40GB; raw `/workspaces/perfaudit/native-2026-11-07/warm-profile-r1-disk-defer.json`. No new serving/performance claim.

- `perfaudit-20261107-warm-v6-components-captured-B1`: {"device_interval_ms_per_decode_step":1.318634834645669,"pure_arithmetic_ms":null,"exclusive_copy_ms":null,"interval_min_ms":null,"interval_max_ms":null}; Separate exact-warmed diagnostic over127 decode Steps; native v6 includes one fresh detailed Step and one counted rebuild, then warm preparation/CB0 reuse. Device interval includes dependencies/memory/copies; emit nested in compose; poll overlaps GPU. Role deltas include preceding copies and SYS timestamp overhead. No exclusive arithmetic/TCP or additive partition; no min-max population.; raw `/workspaces/modelos/jobs/perfaudit-warm-profile-perf-20261107-r1/component-captured-B1.json`.

- `perfaudit-20261107-warm-v6-components-native-B1`: {"device_interval_ms_per_decode_step":1.4330459212598425,"pure_arithmetic_ms":null,"exclusive_copy_ms":null,"interval_min_ms":null,"interval_max_ms":null,"cpu_metadata_us_per_step":1.4953149606299212,"cpu_compose_us_per_step":4.946779527559055,"cpu_emit_nested_us_per_step":2.8040944881889764,"cpu_submission_doorbell_us_per_step":3.3281732283464565,"cpu_poll_overlapping_device_us_per_step":67.8071653543307,"placement_elapsed_ns":0,"placement_bytes":0,"kernels_per_step":342.0,"dma_bytes_per_step":193217.00787401575,"acquires_per_step":11.0,"valid_device_clocks":127,"invalid_device_clocks":0,"detailed_single_step_roles":{"embedding":{"kernels":1,"completion_delta_ns":54496,"valid_steps":1,"invalid_steps":0},"rms_norm":{"kernels":1,"completion_delta_ns":1760,"valid_steps":1,"invalid_steps":0},"qk_norm":{"kernels":28,"completion_delta_ns":39040,"valid_steps":1,"invalid_steps":0},"rope":{"kernels":28,"completion_delta_ns":36640,"valid_steps":1,"invalid_steps":0},"kv_store":{"kernels":28,"completion_delta_ns":31584,"valid_steps":1,"invalid_steps":0},"attention1":{"kernels":28,"completion_delta_ns":147040,"valid_steps":1,"invalid_steps":0},"attention2":{"kernels":28,"completion_delta_ns":42432,"valid_steps":1,"invalid_steps":0},"add_rms_norm":{"kernels":56,"completion_delta_ns":80704,"valid_steps":1,"invalid_steps":0},"silu":{"kernels":28,"completion_delta_ns":35008,"valid_steps":1,"invalid_steps":0},"metadata":{"kernels":1,"completion_delta_ns":4384,"valid_steps":1,"invalid_steps":0},"argmax":{"kernels":1,"completion_delta_ns":19616,"valid_steps":1,"invalid_steps":0},"cast":{"kernels":1,"completion_delta_ns":2976,"valid_steps":1,"invalid_steps":0},"gemv":{"kernels":113,"completion_delta_ns":1032576,"valid_steps":1,"invalid_steps":0}}}; Separate exact-warmed diagnostic over127 decode Steps; native v6 includes one fresh detailed Step and one counted rebuild, then warm preparation/CB0 reuse. Device interval includes dependencies/memory/copies; emit nested in compose; poll overlaps GPU. Role deltas include preceding copies and SYS timestamp overhead. No exclusive arithmetic/TCP or additive partition; no min-max population.; raw `/workspaces/modelos/jobs/perfaudit-warm-profile-perf-20261107-r1/component-native-B1.json`.

- `perfaudit-20261107-warm-v6-components-captured-B4`: {"device_interval_ms_per_decode_step":1.384728440944882,"pure_arithmetic_ms":null,"exclusive_copy_ms":null,"interval_min_ms":null,"interval_max_ms":null}; Separate exact-warmed diagnostic over127 decode Steps; native v6 includes one fresh detailed Step and one counted rebuild, then warm preparation/CB0 reuse. Device interval includes dependencies/memory/copies; emit nested in compose; poll overlaps GPU. Role deltas include preceding copies and SYS timestamp overhead. No exclusive arithmetic/TCP or additive partition; no min-max population.; raw `/workspaces/modelos/jobs/perfaudit-warm-profile-perf-20261107-r1/component-captured-B4.json`.

- `perfaudit-20261107-warm-v6-components-native-B4`: {"device_interval_ms_per_decode_step":1.8217506771653544,"pure_arithmetic_ms":null,"exclusive_copy_ms":null,"interval_min_ms":null,"interval_max_ms":null,"cpu_metadata_us_per_step":2.87240157480315,"cpu_compose_us_per_step":5.179834645669292,"cpu_emit_nested_us_per_step":3.0111338582677165,"cpu_submission_doorbell_us_per_step":4.91140157480315,"cpu_poll_overlapping_device_us_per_step":96.46464566929133,"placement_elapsed_ns":0,"placement_bytes":0,"kernels_per_step":370.0,"dma_bytes_per_step":212277.00787401575,"acquires_per_step":9.0,"valid_device_clocks":127,"invalid_device_clocks":0,"detailed_single_step_roles":{"embedding":{"kernels":1,"completion_delta_ns":53152,"valid_steps":1,"invalid_steps":0},"rms_norm":{"kernels":1,"completion_delta_ns":1472,"valid_steps":1,"invalid_steps":0},"gemm":{"kernels":113,"completion_delta_ns":1264768,"valid_steps":1,"invalid_steps":0},"qk_norm":{"kernels":28,"completion_delta_ns":38752,"valid_steps":1,"invalid_steps":0},"rope":{"kernels":28,"completion_delta_ns":36928,"valid_steps":1,"invalid_steps":0},"kv_store":{"kernels":28,"completion_delta_ns":34176,"valid_steps":1,"invalid_steps":0},"attention1":{"kernels":28,"completion_delta_ns":162880,"valid_steps":1,"invalid_steps":0},"attention2":{"kernels":28,"completion_delta_ns":42720,"valid_steps":1,"invalid_steps":0},"add_rms_norm":{"kernels":56,"completion_delta_ns":83104,"valid_steps":1,"invalid_steps":0},"silu":{"kernels":28,"completion_delta_ns":38528,"valid_steps":1,"invalid_steps":0},"splitk":{"kernels":28,"completion_delta_ns":37664,"valid_steps":1,"invalid_steps":0},"metadata":{"kernels":1,"completion_delta_ns":4480,"valid_steps":1,"invalid_steps":0},"argmax":{"kernels":1,"completion_delta_ns":22304,"valid_steps":1,"invalid_steps":0},"cast":{"kernels":1,"completion_delta_ns":3200,"valid_steps":1,"invalid_steps":0}}}; Separate exact-warmed diagnostic over127 decode Steps; native v6 includes one fresh detailed Step and one counted rebuild, then warm preparation/CB0 reuse. Device interval includes dependencies/memory/copies; emit nested in compose; poll overlaps GPU. Role deltas include preceding copies and SYS timestamp overhead. No exclusive arithmetic/TCP or additive partition; no min-max population.; raw `/workspaces/modelos/jobs/perfaudit-warm-profile-perf-20261107-r1/component-native-B4.json`.

- `perfaudit-20261107-warm-v6-components-captured-B16`: {"device_interval_ms_per_decode_step":1.5115230236220472,"pure_arithmetic_ms":null,"exclusive_copy_ms":null,"interval_min_ms":null,"interval_max_ms":null}; Separate exact-warmed diagnostic over127 decode Steps; native v6 includes one fresh detailed Step and one counted rebuild, then warm preparation/CB0 reuse. Device interval includes dependencies/memory/copies; emit nested in compose; poll overlaps GPU. Role deltas include preceding copies and SYS timestamp overhead. No exclusive arithmetic/TCP or additive partition; no min-max population.; raw `/workspaces/modelos/jobs/perfaudit-warm-profile-perf-20261107-r1/component-captured-B16.json`.

- `perfaudit-20261107-warm-v6-components-native-B16`: {"device_interval_ms_per_decode_step":2.246696062992126,"pure_arithmetic_ms":null,"exclusive_copy_ms":null,"interval_min_ms":null,"interval_max_ms":null,"cpu_metadata_us_per_step":3.029535433070866,"cpu_compose_us_per_step":4.9657795275590555,"cpu_emit_nested_us_per_step":2.8233700787401577,"cpu_submission_doorbell_us_per_step":3.2658740157480315,"cpu_poll_overlapping_device_us_per_step":126.58888188976378,"placement_elapsed_ns":0,"placement_bytes":0,"kernels_per_step":342.0,"dma_bytes_per_step":216853.00787401575,"acquires_per_step":9.0,"valid_device_clocks":127,"invalid_device_clocks":0,"detailed_single_step_roles":{"embedding":{"kernels":1,"completion_delta_ns":62560,"valid_steps":1,"invalid_steps":0},"rms_norm":{"kernels":1,"completion_delta_ns":1504,"valid_steps":1,"invalid_steps":0},"gemm":{"kernels":112,"completion_delta_ns":1399520,"valid_steps":1,"invalid_steps":0},"qk_norm":{"kernels":28,"completion_delta_ns":40672,"valid_steps":1,"invalid_steps":0},"rope":{"kernels":28,"completion_delta_ns":36288,"valid_steps":1,"invalid_steps":0},"kv_store":{"kernels":28,"completion_delta_ns":34688,"valid_steps":1,"invalid_steps":0},"attention1":{"kernels":28,"completion_delta_ns":238080,"valid_steps":1,"invalid_steps":0},"attention2":{"kernels":28,"completion_delta_ns":44448,"valid_steps":1,"invalid_steps":0},"add_rms_norm":{"kernels":56,"completion_delta_ns":88032,"valid_steps":1,"invalid_steps":0},"silu":{"kernels":28,"completion_delta_ns":40928,"valid_steps":1,"invalid_steps":0},"metadata":{"kernels":1,"completion_delta_ns":4512,"valid_steps":1,"invalid_steps":0},"argmax":{"kernels":1,"completion_delta_ns":22336,"valid_steps":1,"invalid_steps":0},"cast":{"kernels":1,"completion_delta_ns":6752,"valid_steps":1,"invalid_steps":0},"gemm_w16_stage1":{"kernels":1,"completion_delta_ns":187168,"valid_steps":1,"invalid_steps":0}}}; Separate exact-warmed diagnostic over127 decode Steps; native v6 includes one fresh detailed Step and one counted rebuild, then warm preparation/CB0 reuse. Device interval includes dependencies/memory/copies; emit nested in compose; poll overlaps GPU. Role deltas include preceding copies and SYS timestamp overhead. No exclusive arithmetic/TCP or additive partition; no min-max population.; raw `/workspaces/modelos/jobs/perfaudit-warm-profile-perf-20261107-r1/component-native-B16.json`.

- `perfaudit-20261107-warm-v6-components-captured-B32`: {"device_interval_ms_per_decode_step":1.8522932913385828,"pure_arithmetic_ms":null,"exclusive_copy_ms":null,"interval_min_ms":null,"interval_max_ms":null}; Separate exact-warmed diagnostic over127 decode Steps; native v6 includes one fresh detailed Step and one counted rebuild, then warm preparation/CB0 reuse. Device interval includes dependencies/memory/copies; emit nested in compose; poll overlaps GPU. Role deltas include preceding copies and SYS timestamp overhead. No exclusive arithmetic/TCP or additive partition; no min-max population.; raw `/workspaces/modelos/jobs/perfaudit-warm-profile-perf-20261107-r1/component-captured-B32.json`.

- `perfaudit-20261107-warm-v6-components-native-B32`: {"device_interval_ms_per_decode_step":2.064775811023622,"pure_arithmetic_ms":null,"exclusive_copy_ms":null,"interval_min_ms":null,"interval_max_ms":null,"cpu_metadata_us_per_step":4.760590551181102,"cpu_compose_us_per_step":5.69003937007874,"cpu_emit_nested_us_per_step":3.2972047244094487,"cpu_submission_doorbell_us_per_step":3.263267716535433,"cpu_poll_overlapping_device_us_per_step":107.53195275590551,"placement_elapsed_ns":0,"placement_bytes":0,"kernels_per_step":398.0,"dma_bytes_per_step":270741.0078740158,"acquires_per_step":9.0,"valid_device_clocks":127,"invalid_device_clocks":0,"detailed_single_step_roles":{"embedding":{"kernels":1,"completion_delta_ns":74240,"valid_steps":1,"invalid_steps":0},"rms_norm":{"kernels":1,"completion_delta_ns":1568,"valid_steps":1,"invalid_steps":0},"qk_norm":{"kernels":28,"completion_delta_ns":40416,"valid_steps":1,"invalid_steps":0},"rope":{"kernels":28,"completion_delta_ns":40864,"valid_steps":1,"invalid_steps":0},"kv_store":{"kernels":28,"completion_delta_ns":37696,"valid_steps":1,"invalid_steps":0},"attention1":{"kernels":28,"completion_delta_ns":388128,"valid_steps":1,"invalid_steps":0},"attention2":{"kernels":28,"completion_delta_ns":45664,"valid_steps":1,"invalid_steps":0},"add_rms_norm":{"kernels":56,"completion_delta_ns":88928,"valid_steps":1,"invalid_steps":0},"silu":{"kernels":28,"completion_delta_ns":40768,"valid_steps":1,"invalid_steps":0},"splitk":{"kernels":56,"completion_delta_ns":85952,"valid_steps":1,"invalid_steps":0},"metadata":{"kernels":1,"completion_delta_ns":4480,"valid_steps":1,"invalid_steps":0},"argmax":{"kernels":1,"completion_delta_ns":22752,"valid_steps":1,"invalid_steps":0},"cast":{"kernels":1,"completion_delta_ns":11072,"valid_steps":1,"invalid_steps":0},"gemm_w32_k128":{"kernels":113,"completion_delta_ns":1088480,"valid_steps":1,"invalid_steps":0}}}; Separate exact-warmed diagnostic over127 decode Steps; native v6 includes one fresh detailed Step and one counted rebuild, then warm preparation/CB0 reuse. Device interval includes dependencies/memory/copies; emit nested in compose; poll overlaps GPU. Role deltas include preceding copies and SYS timestamp overhead. No exclusive arithmetic/TCP or additive partition; no min-max population.; raw `/workspaces/modelos/jobs/perfaudit-warm-profile-perf-20261107-r1/component-native-B32.json`.

- `perfaudit-20261107-warm-v6-components-captured-B64`: {"device_interval_ms_per_decode_step":2.33656062992126,"pure_arithmetic_ms":null,"exclusive_copy_ms":null,"interval_min_ms":null,"interval_max_ms":null}; Separate exact-warmed diagnostic over127 decode Steps; native v6 includes one fresh detailed Step and one counted rebuild, then warm preparation/CB0 reuse. Device interval includes dependencies/memory/copies; emit nested in compose; poll overlaps GPU. Role deltas include preceding copies and SYS timestamp overhead. No exclusive arithmetic/TCP or additive partition; no min-max population.; raw `/workspaces/modelos/jobs/perfaudit-warm-profile-perf-20261107-r1/component-captured-B64.json`.

- `perfaudit-20261107-warm-v6-components-native-B64`: {"device_interval_ms_per_decode_step":2.577411275590551,"pure_arithmetic_ms":null,"exclusive_copy_ms":null,"interval_min_ms":null,"interval_max_ms":null,"cpu_metadata_us_per_step":8.671692913385826,"cpu_compose_us_per_step":5.56948031496063,"cpu_emit_nested_us_per_step":3.158692913385827,"cpu_submission_doorbell_us_per_step":3.2776299212598423,"cpu_poll_overlapping_device_us_per_step":140.995937007874,"placement_elapsed_ns":0,"placement_bytes":0,"kernels_per_step":398.0,"dma_bytes_per_step":321173.0078740158,"acquires_per_step":9.0,"valid_device_clocks":127,"invalid_device_clocks":0,"detailed_single_step_roles":{"embedding":{"kernels":1,"completion_delta_ns":86752,"valid_steps":1,"invalid_steps":0},"rms_norm":{"kernels":1,"completion_delta_ns":2080,"valid_steps":1,"invalid_steps":0},"qk_norm":{"kernels":28,"completion_delta_ns":49280,"valid_steps":1,"invalid_steps":0},"rope":{"kernels":28,"completion_delta_ns":45792,"valid_steps":1,"invalid_steps":0},"kv_store":{"kernels":28,"completion_delta_ns":65824,"valid_steps":1,"invalid_steps":0},"attention1":{"kernels":28,"completion_delta_ns":671296,"valid_steps":1,"invalid_steps":0},"attention2":{"kernels":28,"completion_delta_ns":53280,"valid_steps":1,"invalid_steps":0},"add_rms_norm":{"kernels":56,"completion_delta_ns":94976,"valid_steps":1,"invalid_steps":0},"silu":{"kernels":28,"completion_delta_ns":44032,"valid_steps":1,"invalid_steps":0},"splitk":{"kernels":56,"completion_delta_ns":89920,"valid_steps":1,"invalid_steps":0},"metadata":{"kernels":1,"completion_delta_ns":4800,"valid_steps":1,"invalid_steps":0},"argmax":{"kernels":1,"completion_delta_ns":27552,"valid_steps":1,"invalid_steps":0},"cast":{"kernels":1,"completion_delta_ns":21056,"valid_steps":1,"invalid_steps":0},"prefill_output_gemm":{"kernels":28,"completion_delta_ns":162816,"valid_steps":1,"invalid_steps":0},"gemm_w32_k128":{"kernels":28,"completion_delta_ns":264576,"valid_steps":1,"invalid_steps":0},"gemm_t64_k32_s6":{"kernels":56,"completion_delta_ns":486048,"valid_steps":1,"invalid_steps":0},"gemm_t128x64_k64":{"kernels":1,"completion_delta_ns":191552,"valid_steps":1,"invalid_steps":0}}}; Separate exact-warmed diagnostic over127 decode Steps; native v6 includes one fresh detailed Step and one counted rebuild, then warm preparation/CB0 reuse. Device interval includes dependencies/memory/copies; emit nested in compose; poll overlaps GPU. Role deltas include preceding copies and SYS timestamp overhead. No exclusive arithmetic/TCP or additive partition; no min-max population.; raw `/workspaces/modelos/jobs/perfaudit-warm-profile-perf-20261107-r1/component-native-B64.json`.

- `perfaudit-20261107-small-row-matrix-r1`: {"production_factory_cases":75,"production_factory_exact_cases":75,"candidate_cases":184,"candidate_bit_exact_cases":65,"full_model_speedup_qualified":false}; Existing production Rust factories on random BF16 data through stock CUDA;28 distinct layer weights or one head weight; component CUDA graph device samples, not serving latency or a model token gate. Only bit-exact intermediates were timed in r1; other candidate performance unknown. Canonical B4 down16 baseline omitted. Raw `/workspaces/modelos/jobs/perfaudit-matrix-candidates-gpu-20261107-r1/native-cuda/data/linear-check/matrix-candidates.json`.

- `perfaudit-20261107-matrix-r2-B4-qkv`: {"canonical":{"kind":"qkv","shape":[4,4096,1024],"role":"canonical_forward","splits":null,"actual_roles":["gemm"],"weight_rotations":28,"elements":458752,"mismatches":0,"exact_bf16":true,"finite":true,"device_ms_median":0.007882285863161087,"device_ms_min":0.007836571229355676,"device_ms_max":0.007926857365029199,"device_ms_samples":[0.007926857365029199,0.007882285863161087,0.007867428341082163,0.007905142647879464,0.007836571229355676]},"fastest_candidate":{"kind":"qkv","shape":[4,4096,1024],"role":"gemm_w32_k128","splits":1,"actual_roles":["gemm_w32_k128"],"weight_rotations":28,"elements":458752,"mismatches":0,"exact_bf16":true,"finite":true,"device_ms_median":0.007749714489494052,"device_ms_min":0.007693714329174587,"device_ms_max":0.007785143064601081,"device_ms_samples":[0.007785143064601081,0.00770171412399837,0.007773714406149728,0.007693714329174587,0.007749714489494052]},"serving_trial_candidate":null,"full_model_speedup_qualified":false}; Isolated existing Rust matrix factories on random BF16 tensors through stock CUDA;28 distinct layer weights or one head weight; five CUDA graph device samples per candidate, not serving/native-OS latency. Intermediate differences retained; full-model token/text qualification pending. Raw `/workspaces/modelos/jobs/perfaudit-matrix-candidates-gpu-20261107-r2/native-cuda/data/linear-check/matrix-candidates.json`.

- `perfaudit-20261107-matrix-r2-B4-output`: {"canonical":{"kind":"output","shape":[4,1024,2048],"role":"canonical_forward","splits":null,"actual_roles":["gemm"],"weight_rotations":28,"elements":114688,"mismatches":0,"exact_bf16":true,"finite":true,"device_ms_median":0.01212685661656516,"device_ms_min":0.012081143047128404,"device_ms_max":0.012163428323609489,"device_ms_samples":[0.012163428323609489,0.012152000197342463,0.012081143047128404,0.012085714510508947,0.01212685661656516]},"fastest_candidate":{"kind":"output","shape":[4,1024,2048],"role":"gemm_w32_k64","splits":8,"actual_roles":["gemm_w32_k64","splitk"],"weight_rotations":28,"elements":114688,"mismatches":47073,"exact_bf16":false,"finite":true,"device_ms_median":0.0052148572036198205,"device_ms_min":0.0051748571651322505,"device_ms_max":0.005276571427072797,"device_ms_samples":[0.005276571427072797,0.0052148572036198205,0.005242285451718739,0.00520914260830198,0.0051748571651322505]},"serving_trial_candidate":null,"full_model_speedup_qualified":false}; Isolated existing Rust matrix factories on random BF16 tensors through stock CUDA;28 distinct layer weights or one head weight; five CUDA graph device samples per candidate, not serving/native-OS latency. Intermediate differences retained; full-model token/text qualification pending. Raw `/workspaces/modelos/jobs/perfaudit-matrix-candidates-gpu-20261107-r2/native-cuda/data/linear-check/matrix-candidates.json`.

- `perfaudit-20261107-matrix-r2-B4-gate_up`: {"canonical":{"kind":"gate_up","shape":[4,6144,1024],"role":"canonical_forward","splits":null,"actual_roles":["gemm"],"weight_rotations":28,"elements":688128,"mismatches":0,"exact_bf16":true,"finite":true,"device_ms_median":0.00975085688488824,"device_ms_min":0.009509714586394174,"device_ms_max":0.009812571108341217,"device_ms_samples":[0.009812571108341217,0.00975085688488824,0.009686857461929321,0.009509714586394174,0.009770285870347704]},"fastest_candidate":{"kind":"gate_up","shape":[4,6144,1024],"role":"gemm_t64_k32_s6","splits":1,"actual_roles":["gemm_t64_k32_s6"],"weight_rotations":28,"elements":688128,"mismatches":0,"exact_bf16":true,"finite":true,"device_ms_median":0.009674286203724998,"device_ms_min":0.009621713842664446,"device_ms_max":0.009689142661435264,"device_ms_samples":[0.009689142661435264,0.009674286203724998,0.009683428066117423,0.009621713842664446,0.009669714740344457]},"serving_trial_candidate":null,"full_model_speedup_qualified":false}; Isolated existing Rust matrix factories on random BF16 tensors through stock CUDA;28 distinct layer weights or one head weight; five CUDA graph device samples per candidate, not serving/native-OS latency. Intermediate differences retained; full-model token/text qualification pending. Raw `/workspaces/modelos/jobs/perfaudit-matrix-candidates-gpu-20261107-r2/native-cuda/data/linear-check/matrix-candidates.json`.

- `perfaudit-20261107-matrix-r2-B4-down`: {"canonical":{"kind":"down","shape":[4,1024,3072],"role":"canonical_forward","splits":null,"actual_roles":["gemm","splitk"],"weight_rotations":28,"elements":114688,"mismatches":0,"exact_bf16":true,"finite":true,"device_ms_median":0.007090285952602114,"device_ms_min":0.007045714450734002,"device_ms_max":0.007129142859152385,"device_ms_samples":[0.007128000259399414,0.007129142859152385,0.007089142820664814,0.007045714450734002,0.007090285952602114]},"fastest_candidate":{"kind":"down","shape":[4,1024,3072],"role":"gemm_w32_k64","splits":16,"actual_roles":["gemm_w32_k64","splitk"],"weight_rotations":28,"elements":114688,"mismatches":0,"exact_bf16":true,"finite":true,"device_ms_median":0.006549714399235589,"device_ms_min":0.0065302859459604535,"device_ms_max":0.006564571389130184,"device_ms_samples":[0.006549714399235589,0.006543999803917748,0.0065531427306788305,0.006564571389130184,0.0065302859459604535]},"serving_trial_candidate":null,"full_model_speedup_qualified":false}; Isolated existing Rust matrix factories on random BF16 tensors through stock CUDA;28 distinct layer weights or one head weight; five CUDA graph device samples per candidate, not serving/native-OS latency. Intermediate differences retained; full-model token/text qualification pending. Raw `/workspaces/modelos/jobs/perfaudit-matrix-candidates-gpu-20261107-r2/native-cuda/data/linear-check/matrix-candidates.json`.

- `perfaudit-20261107-matrix-r2-B4-head`: {"canonical":{"kind":"head","shape":[4,151936,1024],"role":"canonical_forward","splits":null,"actual_roles":["gemm"],"weight_rotations":1,"elements":607744,"mismatches":0,"exact_bf16":true,"finite":true,"device_ms_median":0.19040000438690186,"device_ms_min":0.18982400000095367,"device_ms_max":0.19225600361824036,"device_ms_samples":[0.19225600361824036,0.18982400000095367,0.19040000438690186,0.19123199582099915,0.1900160014629364]},"fastest_candidate":{"kind":"head","shape":[4,151936,1024],"role":"gemm_w16_stage1","splits":1,"actual_roles":["gemm_w16_stage1"],"weight_rotations":1,"elements":607744,"mismatches":0,"exact_bf16":true,"finite":true,"device_ms_median":0.18857599794864655,"device_ms_min":0.18825599551200867,"device_ms_max":0.1897280067205429,"device_ms_samples":[0.18966400623321533,0.18835200369358063,0.18825599551200867,0.1897280067205429,0.18857599794864655]},"serving_trial_candidate":null,"full_model_speedup_qualified":false}; Isolated existing Rust matrix factories on random BF16 tensors through stock CUDA;28 distinct layer weights or one head weight; five CUDA graph device samples per candidate, not serving/native-OS latency. Intermediate differences retained; full-model token/text qualification pending. Raw `/workspaces/modelos/jobs/perfaudit-matrix-candidates-gpu-20261107-r2/native-cuda/data/linear-check/matrix-candidates.json`.

- `perfaudit-20261107-matrix-r2-B16-qkv`: {"canonical":{"kind":"qkv","shape":[16,4096,1024],"role":"canonical_forward","splits":null,"actual_roles":["gemm"],"weight_rotations":28,"elements":1835008,"mismatches":0,"exact_bf16":true,"finite":true,"device_ms_median":0.00777942846928324,"device_ms_min":0.007699428392308099,"device_ms_max":0.007877714399780546,"device_ms_samples":[0.007877714399780546,0.007699428392308099,0.007844571556363786,0.00777942846928324,0.007771428674459457]},"fastest_candidate":{"kind":"qkv","shape":[16,4096,1024],"role":"gemm_w32_k128","splits":1,"actual_roles":["gemm_w32_k128"],"weight_rotations":28,"elements":1835008,"mismatches":0,"exact_bf16":true,"finite":true,"device_ms_median":0.007603428725685392,"device_ms_min":0.007552000028746468,"device_ms_max":0.007636571569102151,"device_ms_samples":[0.007636571569102151,0.007566857018641063,0.007603428725685392,0.007552000028746468,0.007618285715579987]},"serving_trial_candidate":null,"full_model_speedup_qualified":false}; Isolated existing Rust matrix factories on random BF16 tensors through stock CUDA;28 distinct layer weights or one head weight; five CUDA graph device samples per candidate, not serving/native-OS latency. Intermediate differences retained; full-model token/text qualification pending. Raw `/workspaces/modelos/jobs/perfaudit-matrix-candidates-gpu-20261107-r2/native-cuda/data/linear-check/matrix-candidates.json`.

- `perfaudit-20261107-matrix-r2-B16-output`: {"canonical":{"kind":"output","shape":[16,1024,2048],"role":"canonical_forward","splits":null,"actual_roles":["gemm"],"weight_rotations":28,"elements":458752,"mismatches":0,"exact_bf16":true,"finite":true,"device_ms_median":0.012200000030653817,"device_ms_min":0.012146285602024623,"device_ms_max":0.012267428849424635,"device_ms_samples":[0.012222857347556524,0.012200000030653817,0.012146285602024623,0.012267428849424635,0.01216685665505273]},"fastest_candidate":{"kind":"output","shape":[16,1024,2048],"role":"gemm_w32_k64","splits":8,"actual_roles":["gemm_w32_k64","splitk"],"weight_rotations":28,"elements":458752,"mismatches":190011,"exact_bf16":false,"finite":true,"device_ms_median":0.005292571548904691,"device_ms_min":0.005219428667000362,"device_ms_max":0.005318857197250638,"device_ms_samples":[0.005318857197250638,0.005219428667000362,0.005292571548904691,0.005276571427072797,0.005292571548904691]},"serving_trial_candidate":{"kind":"output","shape":[16,1024,2048],"role":"gemm_w32_k64","splits":8,"actual_roles":["gemm_w32_k64","splitk"],"weight_rotations":28,"elements":458752,"mismatches":190011,"exact_bf16":false,"finite":true,"device_ms_median":0.005292571548904691,"device_ms_min":0.005219428667000362,"device_ms_max":0.005318857197250638,"device_ms_samples":[0.005318857197250638,0.005219428667000362,0.005292571548904691,0.005276571427072797,0.005292571548904691]},"full_model_speedup_qualified":false}; Isolated existing Rust matrix factories on random BF16 tensors through stock CUDA;28 distinct layer weights or one head weight; five CUDA graph device samples per candidate, not serving/native-OS latency. Intermediate differences retained; full-model token/text qualification pending. Raw `/workspaces/modelos/jobs/perfaudit-matrix-candidates-gpu-20261107-r2/native-cuda/data/linear-check/matrix-candidates.json`.

- `perfaudit-20261107-matrix-r2-B16-gate_up`: {"canonical":{"kind":"gate_up","shape":[16,6144,1024],"role":"canonical_forward","splits":null,"actual_roles":["gemm"],"weight_rotations":28,"elements":2752512,"mismatches":0,"exact_bf16":true,"finite":true,"device_ms_median":0.009507428322519575,"device_ms_min":0.009451428694384438,"device_ms_max":0.009601142789636339,"device_ms_samples":[0.00953714336667742,0.009468571415969304,0.009451428694384438,0.009507428322519575,0.009601142789636339]},"fastest_candidate":{"kind":"gate_up","shape":[16,6144,1024],"role":"canonical_forward","splits":null,"actual_roles":["gemm"],"weight_rotations":28,"elements":2752512,"mismatches":0,"exact_bf16":true,"finite":true,"device_ms_median":0.009507428322519575,"device_ms_min":0.009451428694384438,"device_ms_max":0.009601142789636339,"device_ms_samples":[0.00953714336667742,0.009468571415969304,0.009451428694384438,0.009507428322519575,0.009601142789636339]},"serving_trial_candidate":null,"full_model_speedup_qualified":false}; Isolated existing Rust matrix factories on random BF16 tensors through stock CUDA;28 distinct layer weights or one head weight; five CUDA graph device samples per candidate, not serving/native-OS latency. Intermediate differences retained; full-model token/text qualification pending. Raw `/workspaces/modelos/jobs/perfaudit-matrix-candidates-gpu-20261107-r2/native-cuda/data/linear-check/matrix-candidates.json`.

- `perfaudit-20261107-matrix-r2-B16-down`: {"canonical":{"kind":"down","shape":[16,1024,3072],"role":"canonical_forward","splits":null,"actual_roles":["gemm"],"weight_rotations":28,"elements":458752,"mismatches":0,"exact_bf16":true,"finite":true,"device_ms_median":0.01746514333145959,"device_ms_min":0.017421713897160122,"device_ms_max":0.017589713845934187,"device_ms_samples":[0.017589713845934187,0.017523428159100667,0.017450285809380666,0.017421713897160122,0.01746514333145959]},"fastest_candidate":{"kind":"down","shape":[16,1024,3072],"role":"gemm_w32_k64","splits":16,"actual_roles":["gemm_w32_k64","splitk"],"weight_rotations":28,"elements":458752,"mismatches":193088,"exact_bf16":false,"finite":true,"device_ms_median":0.006705143089805331,"device_ms_min":0.006678856909275055,"device_ms_max":0.006772571376391819,"device_ms_samples":[0.006705143089805331,0.006709714021001544,0.006772571376391819,0.006687999836036137,0.006678856909275055]},"serving_trial_candidate":{"kind":"down","shape":[16,1024,3072],"role":"gemm_w32_k64","splits":8,"actual_roles":["gemm_w32_k64","splitk"],"weight_rotations":28,"elements":458752,"mismatches":190177,"exact_bf16":false,"finite":true,"device_ms_median":0.006738285933222089,"device_ms_min":0.006681142640965325,"device_ms_max":0.006766857313258308,"device_ms_samples":[0.006758856986250196,0.006766857313258308,0.006697142762797219,0.006681142640965325,0.006738285933222089]},"full_model_speedup_qualified":false}; Isolated existing Rust matrix factories on random BF16 tensors through stock CUDA;28 distinct layer weights or one head weight; five CUDA graph device samples per candidate, not serving/native-OS latency. Intermediate differences retained; full-model token/text qualification pending. Raw `/workspaces/modelos/jobs/perfaudit-matrix-candidates-gpu-20261107-r2/native-cuda/data/linear-check/matrix-candidates.json`.

- `perfaudit-20261107-matrix-r2-B16-head`: {"canonical":{"kind":"head","shape":[16,151936,1024],"role":"canonical_forward","splits":null,"actual_roles":["gemm_w16_stage1"],"weight_rotations":1,"elements":2430976,"mismatches":0,"exact_bf16":true,"finite":true,"device_ms_median":0.19139200448989868,"device_ms_min":0.18956799805164337,"device_ms_max":0.1931840032339096,"device_ms_samples":[0.1927040070295334,0.19139200448989868,0.18956799805164337,0.1931840032339096,0.19068799912929535]},"fastest_candidate":{"kind":"head","shape":[16,151936,1024],"role":"gemm_w32_k64","splits":1,"actual_roles":["gemm_w32_k64"],"weight_rotations":1,"elements":2430976,"mismatches":0,"exact_bf16":true,"finite":true,"device_ms_median":0.19017599523067474,"device_ms_min":0.18883199989795685,"device_ms_max":0.19088000059127808,"device_ms_samples":[0.19023999571800232,0.19017599523067474,0.1900160014629364,0.19088000059127808,0.18883199989795685]},"serving_trial_candidate":null,"full_model_speedup_qualified":false}; Isolated existing Rust matrix factories on random BF16 tensors through stock CUDA;28 distinct layer weights or one head weight; five CUDA graph device samples per candidate, not serving/native-OS latency. Intermediate differences retained; full-model token/text qualification pending. Raw `/workspaces/modelos/jobs/perfaudit-matrix-candidates-gpu-20261107-r2/native-cuda/data/linear-check/matrix-candidates.json`.

- `perfaudit-20261107-splitk-native-r1-build-failure`: unit passes; build fails on missing `role_strata_data_image_probe` declaration; guest runs=0, no new serving sample; raw `/workspaces/perfaudit/native-2026-11-07/splitk-native-pair-r1-build.log` and `unit-splitk-native-pair-r1/result.json`.

- `perfaudit-20261107-splitk-r2-cpu-source-slot-collision`: unit/build pass; CPU boot fails before serving, GPU runs=0; eight source descriptors consume slots0..7, while PLE scratch still requests slot7; raw `/workspaces/modelos/jobs/perfaudit-splitk-native-pair-cpu-20261107-r2/done.json`. No B16 token/performance conclusion.

- `perfaudit-20261107-scratch-r3-fixture-release-failure`: slot8 load/release and parked-source target checks pass; new fixture incorrectly releases an unfinished Move, rejected with-16; guest runs=0. Raw `/workspaces/perfaudit/native-2026-11-07/unit-splitk-native-pair-r3/result.json`.

- `perfaudit-20261107-splitk-trial-128-128-B1`: {"qualified":true,"exact_streams":5,"total_streams":5,"repeats":5,"latency_median_ms":185.77952904161066,"latency_min_ms":185.28606201289222,"latency_max_ms":331.3539639930241}; Complete upstream HTTP/SSE/TCP including server text; five uninstrumented repeats including initial promotion. B16 failed exact IDs/text and is not a speedup pair; all other shapes passed. Trial withdrawn. Raw `/workspaces/modelos/jobs/perfaudit-splitk-native-pair-perf-20261107-r5/client-done.json`.

- `perfaudit-20261107-splitk-trial-128-128-B4`: {"qualified":true,"exact_streams":20,"total_streams":20,"repeats":5,"latency_median_ms":238.44909598119557,"latency_min_ms":237.67396999755874,"latency_max_ms":240.23088900139555}; Complete upstream HTTP/SSE/TCP including server text; five uninstrumented repeats including initial promotion. B16 failed exact IDs/text and is not a speedup pair; all other shapes passed. Trial withdrawn. Raw `/workspaces/modelos/jobs/perfaudit-splitk-native-pair-perf-20261107-r5/client-done.json`.

- `perfaudit-20261107-splitk-trial-128-128-B16`: {"qualified":false,"exact_streams":35,"total_streams":80,"repeats":5,"observed_unqualified_latency_median_ms":244.2820099531673,"observed_unqualified_latency_min_ms":243.89958899701014,"observed_unqualified_latency_max_ms":247.85520299337804,"first_token_divergence":4}; Complete upstream HTTP/SSE/TCP including server text; five uninstrumented repeats including initial promotion. B16 failed exact IDs/text and is not a speedup pair; all other shapes passed. Trial withdrawn. Raw `/workspaces/modelos/jobs/perfaudit-splitk-native-pair-perf-20261107-r5/client-done.json`.

- `perfaudit-20261107-splitk-trial-128-128-B32`: {"qualified":true,"exact_streams":160,"total_streams":160,"repeats":5,"latency_median_ms":294.45613303687423,"latency_min_ms":294.2364320042543,"latency_max_ms":295.3872310463339}; Complete upstream HTTP/SSE/TCP including server text; five uninstrumented repeats including initial promotion. B16 failed exact IDs/text and is not a speedup pair; all other shapes passed. Trial withdrawn. Raw `/workspaces/modelos/jobs/perfaudit-splitk-native-pair-perf-20261107-r5/client-done.json`.

- `perfaudit-20261107-splitk-trial-128-128-B64`: {"qualified":true,"exact_streams":320,"total_streams":320,"repeats":5,"latency_median_ms":389.0054179937579,"latency_min_ms":386.07239798875526,"latency_max_ms":399.1292559658177}; Complete upstream HTTP/SSE/TCP including server text; five uninstrumented repeats including initial promotion. B16 failed exact IDs/text and is not a speedup pair; all other shapes passed. Trial withdrawn. Raw `/workspaces/modelos/jobs/perfaudit-splitk-native-pair-perf-20261107-r5/client-done.json`.

- `perfaudit-20261107-splitk-trial-64-1-B1`: {"qualified":true,"exact_streams":5,"total_streams":5,"repeats":5,"latency_median_ms":2.3857320193201303,"latency_min_ms":2.354466007091105,"latency_max_ms":3.0730810249224305}; Complete upstream HTTP/SSE/TCP including server text; five uninstrumented repeats including initial promotion. B16 failed exact IDs/text and is not a speedup pair; all other shapes passed. Trial withdrawn. Raw `/workspaces/modelos/jobs/perfaudit-splitk-native-pair-perf-20261107-r5/client-done.json`.

- `perfaudit-20261107-splitk-trial-512-1-B1`: {"qualified":true,"exact_streams":5,"total_streams":5,"repeats":5,"latency_median_ms":5.784731998573989,"latency_min_ms":5.5691960151307285,"latency_max_ms":7.284938998054713}; Complete upstream HTTP/SSE/TCP including server text; five uninstrumented repeats including initial promotion. B16 failed exact IDs/text and is not a speedup pair; all other shapes passed. Trial withdrawn. Raw `/workspaces/modelos/jobs/perfaudit-splitk-native-pair-perf-20261107-r5/client-done.json`.

- `perfaudit-20261107-splitk-trial-1024-1-B1`: {"qualified":true,"exact_streams":5,"total_streams":5,"repeats":5,"latency_median_ms":9.86714503960684,"latency_min_ms":9.625152975786477,"latency_max_ms":10.352801997214556}; Complete upstream HTTP/SSE/TCP including server text; five uninstrumented repeats including initial promotion. B16 failed exact IDs/text and is not a speedup pair; all other shapes passed. Trial withdrawn. Raw `/workspaces/modelos/jobs/perfaudit-splitk-native-pair-perf-20261107-r5/client-done.json`.

- `perfaudit-20261107-restored-B16-exact`: {"qualified":true,"exact_streams":16,"token_gate":"2048/2048","requests":1,"observed_single_cold_gate_request_ms":449.34431795263663,"latency_population":null}; One complete HTTP/SSE B16 128/128 correctness request after rollback, including first model promotion; not a repeated/warmed latency population or a regression/speedup pair. Raw `/workspaces/modelos/jobs/perfaudit-restore-dispatch-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-fp32-components-B4-output`: {"kind":"output","shape":[4,1024,2048],"parts":16,"tile_columns":64,"partial_dtype":"float32","weight_rotations":28,"elements":114688,"mismatches":118,"finite":true,"exact_bf16":false,"max_absolute_difference":0.5,"canonical_device":{"device_ms_median":0.012161143124103546,"device_ms_min":0.012094857437270028,"device_ms_max":0.012185142508574895,"device_ms_samples":[0.01216685665505273,0.012129142880439758,0.012185142508574895,0.012161143124103546,0.012094857437270028]},"device_ms_median":0.004981714167765209,"device_ms_min":0.0049805715680122375,"device_ms_max":0.005082285829952785,"programs":[{"file":"/workspaces/modelos/jobs/perfaudit-precision-splitk-gpu-20261107-r1/native-cuda/data/linear-check/precision-programs/B4-output-P16-N64-partial.cubin","entry":"partial_f32","bytes":47848,"parameters":[0,8,8,8,16,8,24,4,28,4,32,4,40,8,48,8],"registers":162,"static_shared":0,"dynamic_shared":10240,"num_warps":4,"handle_api":"cuFunc"},{"file":"/workspaces/modelos/jobs/perfaudit-precision-splitk-gpu-20261107-r1/native-cuda/data/linear-check/precision-programs/B4-output-P16-N64-reduce.cubin","entry":"reduce_f32","bytes":15792,"parameters":[0,8,8,8,16,4,24,8,32,8],"registers":40,"static_shared":0,"dynamic_shared":0,"num_warps":4,"handle_api":"cuFunc"}],"device_ms_samples":[0.005082285829952785,0.005011428679738726,0.0049805715680122375,0.0049805715680122375,0.004981714167765209]}; Random BF16 CUDA component;28 distinct layer weights; five graph device samples; intermediate mismatches retained. Source FP32 partials and final BF16 rounding, no native/full-model serving qualification. Raw `/workspaces/modelos/jobs/perfaudit-precision-splitk-gpu-20261107-r1/native-cuda/data/linear-check/precision-candidates.json`.

- `perfaudit-20261107-fp32-components-B4-down`: {"kind":"down","shape":[4,1024,3072],"parts":16,"tile_columns":64,"partial_dtype":"float32","weight_rotations":28,"elements":114688,"mismatches":48263,"finite":true,"exact_bf16":false,"max_absolute_difference":1.0,"canonical_device":{"device_ms_median":0.007081143025841031,"device_ms_min":0.007051428513867515,"device_ms_max":0.007123428796018873,"device_ms_samples":[0.007123428796018873,0.007077714162213462,0.007081143025841031,0.007051428513867515,0.0070982857474258965]},"device_ms_median":0.006347428475107465,"device_ms_min":0.0063188570950712475,"device_ms_max":0.006424000220639365,"programs":[{"file":"/workspaces/modelos/jobs/perfaudit-precision-splitk-gpu-20261107-r1/native-cuda/data/linear-check/precision-programs/B4-down-P16-N64-partial.cubin","entry":"partial_f32","bytes":47848,"parameters":[0,8,8,8,16,8,24,4,28,4,32,4,40,8,48,8],"registers":162,"static_shared":0,"dynamic_shared":10240,"num_warps":4,"handle_api":"cuFunc"},{"file":"/workspaces/modelos/jobs/perfaudit-precision-splitk-gpu-20261107-r1/native-cuda/data/linear-check/precision-programs/B4-down-P16-N64-reduce.cubin","entry":"reduce_f32","bytes":15792,"parameters":[0,8,8,8,16,4,24,8,32,8],"registers":40,"static_shared":0,"dynamic_shared":0,"num_warps":4,"handle_api":"cuFunc"}],"device_ms_samples":[0.006397714040109089,0.006347428475107465,0.006424000220639365,0.0063188570950712475,0.006341714411973953]}; Random BF16 CUDA component;28 distinct layer weights; five graph device samples; intermediate mismatches retained. Source FP32 partials and final BF16 rounding, no native/full-model serving qualification. Raw `/workspaces/modelos/jobs/perfaudit-precision-splitk-gpu-20261107-r1/native-cuda/data/linear-check/precision-candidates.json`.

- `perfaudit-20261107-fp32-components-B16-output`: {"kind":"output","shape":[16,1024,2048],"parts":16,"tile_columns":64,"partial_dtype":"float32","weight_rotations":28,"elements":458752,"mismatches":482,"finite":true,"exact_bf16":false,"max_absolute_difference":0.5,"canonical_device":{"device_ms_median":0.012152000197342463,"device_ms_min":0.01209257117339543,"device_ms_max":0.012188571904386793,"device_ms_samples":[0.012188571904386793,0.01209257117339543,0.012157714792660304,0.012152000197342463,0.012146285602024623]},"device_ms_median":0.005059428513050079,"device_ms_min":0.0050034283527306146,"device_ms_max":0.00513485712664468,"programs":[{"file":"/workspaces/modelos/jobs/perfaudit-precision-splitk-gpu-20261107-r1/native-cuda/data/linear-check/precision-programs/B16-output-P16-N64-partial.cubin","entry":"partial_f32","bytes":47848,"parameters":[0,8,8,8,16,8,24,4,28,4,32,4,40,8,48,8],"registers":162,"static_shared":0,"dynamic_shared":10240,"num_warps":4,"handle_api":"cuFunc"},{"file":"/workspaces/modelos/jobs/perfaudit-precision-splitk-gpu-20261107-r1/native-cuda/data/linear-check/precision-programs/B16-output-P16-N64-reduce.cubin","entry":"reduce_f32","bytes":15792,"parameters":[0,8,8,8,16,4,24,8,32,8],"registers":40,"static_shared":0,"dynamic_shared":0,"num_warps":4,"handle_api":"cuFunc"}],"device_ms_samples":[0.00513485712664468,0.0050034283527306146,0.005075428634881973,0.005059428513050079,0.005058285913297108]}; Random BF16 CUDA component;28 distinct layer weights; five graph device samples; intermediate mismatches retained. Source FP32 partials and final BF16 rounding, no native/full-model serving qualification. Raw `/workspaces/modelos/jobs/perfaudit-precision-splitk-gpu-20261107-r1/native-cuda/data/linear-check/precision-candidates.json`.

- `perfaudit-20261107-fp32-components-B16-down`: {"kind":"down","shape":[16,1024,3072],"parts":16,"tile_columns":64,"partial_dtype":"float32","weight_rotations":28,"elements":458752,"mismatches":760,"finite":true,"exact_bf16":false,"max_absolute_difference":1.0,"canonical_device":{"device_ms_median":0.017441142882619585,"device_ms_min":0.017428571624415263,"device_ms_max":0.017482286053044454,"device_ms_samples":[0.017428571624415263,0.017441142882619585,0.017435428287301744,0.017482286053044454,0.01744799954550607]},"device_ms_median":0.006419428757258824,"device_ms_min":0.006377142987080983,"device_ms_max":0.00647885724902153,"programs":[{"file":"/workspaces/modelos/jobs/perfaudit-precision-splitk-gpu-20261107-r1/native-cuda/data/linear-check/precision-programs/B16-down-P16-N64-partial.cubin","entry":"partial_f32","bytes":47848,"parameters":[0,8,8,8,16,8,24,4,28,4,32,4,40,8,48,8],"registers":162,"static_shared":0,"dynamic_shared":10240,"num_warps":4,"handle_api":"cuFunc"},{"file":"/workspaces/modelos/jobs/perfaudit-precision-splitk-gpu-20261107-r1/native-cuda/data/linear-check/precision-programs/B16-down-P16-N64-reduce.cubin","entry":"reduce_f32","bytes":15792,"parameters":[0,8,8,8,16,4,24,8,32,8],"registers":40,"static_shared":0,"dynamic_shared":0,"num_warps":4,"handle_api":"cuFunc"}],"device_ms_samples":[0.006398857172046389,0.00647885724902153,0.006419428757258824,0.006377142987080983,0.006451428468738284]}; Random BF16 CUDA component;28 distinct layer weights; five graph device samples; intermediate mismatches retained. Source FP32 partials and final BF16 rounding, no native/full-model serving qualification. Raw `/workspaces/modelos/jobs/perfaudit-precision-splitk-gpu-20261107-r1/native-cuda/data/linear-check/precision-candidates.json`.

- `perfaudit-20261107-fp32-trial-128-128-B1`: 185.769715 ms [185.679676,319.685662], five full HTTP/SSE requests; exact streams 5/5; exact; raw `/workspaces/modelos/jobs/perfaudit-fp32-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-fp32-trial-128-128-B4`: 237.816465 ms [237.641480,238.115140], five full HTTP/SSE requests; exact streams 20/20; exact; raw `/workspaces/modelos/jobs/perfaudit-fp32-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-fp32-trial-128-128-B16`: 240.098720 ms [240.016466,241.081455], five full HTTP/SSE requests; exact streams 35/80; UNQUALIFIED; FP32 dispatch withdrawn; raw `/workspaces/modelos/jobs/perfaudit-fp32-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-fp32-trial-128-128-B32`: 294.646554 ms [294.349510,295.440430], five full HTTP/SSE requests; exact streams 160/160; exact; raw `/workspaces/modelos/jobs/perfaudit-fp32-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-fp32-trial-128-128-B64`: 388.590490 ms [386.652444,389.780977], five full HTTP/SSE requests; exact streams 320/320; exact; raw `/workspaces/modelos/jobs/perfaudit-fp32-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-fp32-trial-64-1-B1`: 2.420780 ms [2.371952,2.752138], five full HTTP/SSE requests; exact streams 5/5; exact; raw `/workspaces/modelos/jobs/perfaudit-fp32-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-fp32-trial-512-1-B1`: 5.916567 ms [5.901385,6.363212], five full HTTP/SSE requests; exact streams 5/5; exact; raw `/workspaces/modelos/jobs/perfaudit-fp32-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-fp32-trial-1024-1-B1`: 9.786398 ms [9.736735,10.149384], five full HTTP/SSE requests; exact streams 5/5; exact; raw `/workspaces/modelos/jobs/perfaudit-fp32-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-restored-fp32-B16-exact`: one cold B16 correctness request 440.827180 ms,16/16 streams and2048/2048 tokens exact; no repeated/warmed timing claim. Unit/build/CPU/dualGPU pass; raw `/workspaces/modelos/jobs/perfaudit-restore-fp32-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-unsplit-r3-B4-output`: fastest runtime-dimension unsplit 16.616000 us [16.573714,16.693714], canonical 12.134857 us [12.080000,12.206857]; 0/114688 BF16 differences, five CUDA graph samples. Slower, not promoted; raw `/workspaces/modelos/jobs/perfaudit-unsplit-matrix-gpu-20261107-r3/native-cuda/data/linear-check/unsplit-candidates.json`.

- `perfaudit-20261107-unsplit-r3-B4-down`: fastest runtime-dimension unsplit 24.368001 us [24.323429,24.460571], canonical 7.101714 us [7.036572,7.149714]; 48262/114688 BF16 differences, five CUDA graph samples. Slower, not promoted; raw `/workspaces/modelos/jobs/perfaudit-unsplit-matrix-gpu-20261107-r3/native-cuda/data/linear-check/unsplit-candidates.json`.

- `perfaudit-20261107-unsplit-r3-B16-output`: fastest runtime-dimension unsplit 16.708571 us [16.694858,16.834286], canonical 12.121143 us [12.086858,12.182857]; 0/458752 BF16 differences, five CUDA graph samples. Slower, not promoted; raw `/workspaces/modelos/jobs/perfaudit-unsplit-matrix-gpu-20261107-r3/native-cuda/data/linear-check/unsplit-candidates.json`.

- `perfaudit-20261107-unsplit-r3-B16-down`: fastest runtime-dimension unsplit 24.504000 us [24.448001,24.533715], canonical 17.496000 us [17.492571,17.529143]; 0/458752 BF16 differences, five CUDA graph samples. Slower, not promoted; raw `/workspaces/modelos/jobs/perfaudit-unsplit-matrix-gpu-20261107-r3/native-cuda/data/linear-check/unsplit-candidates.json`.

- `perfaudit-20261107-static-unsplit-r5-B4-output`: 5.594285 us [5.563428,5.640000], canonical 12.174858 us [12.083428,12.213714], 0/114688 BF16 differences; five CUDA graph device samples, no native serving claim; raw `/workspaces/modelos/jobs/perfaudit-unsplit-matrix-gpu-20261107-r5/native-cuda/data/linear-check/unsplit-candidates.json`.

- `perfaudit-20261107-static-unsplit-r5-B4-down`: 7.962286 us [7.913143,7.995429], canonical 7.125715 us [7.060571,7.149714], 48262/114688 BF16 differences; five CUDA graph device samples, no native serving claim; raw `/workspaces/modelos/jobs/perfaudit-unsplit-matrix-gpu-20261107-r5/native-cuda/data/linear-check/unsplit-candidates.json`.

- `perfaudit-20261107-static-unsplit-r5-B16-output`: 5.649143 us [5.565714,5.716571], canonical 12.116572 us [12.075428,12.228572], 0/458752 BF16 differences; five CUDA graph device samples, no native serving claim; raw `/workspaces/modelos/jobs/perfaudit-unsplit-matrix-gpu-20261107-r5/native-cuda/data/linear-check/unsplit-candidates.json`.

- `perfaudit-20261107-static-unsplit-r5-B16-down`: 8.010286 us [7.936000,8.054857], canonical 17.506285 us [17.498286,17.540572], 0/458752 BF16 differences; five CUDA graph device samples, no native serving claim; raw `/workspaces/modelos/jobs/perfaudit-unsplit-matrix-gpu-20261107-r5/native-cuda/data/linear-check/unsplit-candidates.json`.

- `perfaudit-20261107-unsplit-native-128-128-B1`: 185.933773 ms [185.815816,321.468787], five full HTTP/SSE requests, all 5 streams exact; versus before 185.803527 ms (+0.07%, disjoint ranges=False); captured 170.019620 ms; raw `/workspaces/modelos/jobs/perfaudit-unsplit-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-unsplit-native-128-128-B4`: 213.850537 ms [213.352853,214.105145], five full HTTP/SSE requests, all 20 streams exact; versus before 237.782798 ms (-10.06%, disjoint ranges=True); captured 180.764131 ms; raw `/workspaces/modelos/jobs/perfaudit-unsplit-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-unsplit-native-128-128-B16`: 245.211289 ms [244.905939,246.430948], five full HTTP/SSE requests, all 80 streams exact; versus before 303.998359 ms (-19.34%, disjoint ranges=True); captured 207.357601 ms; raw `/workspaces/modelos/jobs/perfaudit-unsplit-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-unsplit-native-128-128-B32`: 294.227723 ms [293.985825,305.520290], five full HTTP/SSE requests, all 160 streams exact; versus before 294.153516 ms (+0.03%, disjoint ranges=False); captured 264.466740 ms; raw `/workspaces/modelos/jobs/perfaudit-unsplit-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-unsplit-native-128-128-B64`: 387.040500 ms [386.191842,388.921222], five full HTTP/SSE requests, all 320 streams exact; versus before 388.856648 ms (-0.47%, disjoint ranges=False); captured 352.993756 ms; raw `/workspaces/modelos/jobs/perfaudit-unsplit-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-unsplit-native-64-1-B1`: 2.390616 ms [2.352735,3.499493], five full HTTP/SSE requests, all 5 streams exact; versus before 2.570284 ms (-6.99%, disjoint ranges=False); captured 2.279918 ms; raw `/workspaces/modelos/jobs/perfaudit-unsplit-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-unsplit-native-512-1-B1`: 5.610323 ms [5.519111,6.270051], five full HTTP/SSE requests, all 5 streams exact; versus before 5.967772 ms (-5.99%, disjoint ranges=False); captured 5.031843 ms; raw `/workspaces/modelos/jobs/perfaudit-unsplit-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-unsplit-native-1024-1-B1`: 10.005636 ms [9.894630,10.357722], five full HTTP/SSE requests, all 5 streams exact; versus before 9.987065 ms (+0.19%, disjoint ranges=False); captured 9.104856 ms; raw `/workspaces/modelos/jobs/perfaudit-unsplit-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-remaining-matrix-r3-B4-qkv`: fastest 6.406857 us [6.344000,6.489143], canonical 7.973714 us [7.946286,8.026286], all 458752 BF16 elements exact, five CUDA graph samples; native model gate pending for QKV/gate-up, head unchanged; raw `/workspaces/modelos/jobs/perfaudit-remaining-matrix-gpu-20261107-r3/native-cuda/data/linear-check/unsplit-candidates.json`.

- `perfaudit-20261107-remaining-matrix-r3-B4-gate_up`: fastest 8.744000 us [8.699429,8.826286], canonical 9.683428 us [9.582857,9.712000], all 688128 BF16 elements exact, five CUDA graph samples; native model gate pending for QKV/gate-up, head unchanged; raw `/workspaces/modelos/jobs/perfaudit-remaining-matrix-gpu-20261107-r3/native-cuda/data/linear-check/unsplit-candidates.json`.

- `perfaudit-20261107-remaining-matrix-r3-B4-head`: fastest 187.199995 us [186.655998,189.760000], canonical 189.408004 us [188.160002,192.000002], all 607744 BF16 elements exact, five CUDA graph samples; native model gate pending for QKV/gate-up, head unchanged; raw `/workspaces/modelos/jobs/perfaudit-remaining-matrix-gpu-20261107-r3/native-cuda/data/linear-check/unsplit-candidates.json`.

- `perfaudit-20261107-remaining-matrix-r3-B16-qkv`: fastest 6.344000 us [6.294857,6.489143], canonical 7.820572 us [7.747429,7.849143], all 1835008 BF16 elements exact, five CUDA graph samples; native model gate pending for QKV/gate-up, head unchanged; raw `/workspaces/modelos/jobs/perfaudit-remaining-matrix-gpu-20261107-r3/native-cuda/data/linear-check/unsplit-candidates.json`.

- `perfaudit-20261107-remaining-matrix-r3-B16-gate_up`: fastest 8.798857 us [8.764571,8.858286], canonical 9.473143 us [9.448000,9.625143], all 2752512 BF16 elements exact, five CUDA graph samples; native model gate pending for QKV/gate-up, head unchanged; raw `/workspaces/modelos/jobs/perfaudit-remaining-matrix-gpu-20261107-r3/native-cuda/data/linear-check/unsplit-candidates.json`.

- `perfaudit-20261107-remaining-matrix-r3-B16-head`: fastest 189.408004 us [188.544005,194.399998], canonical 191.903993 us [191.456005,195.104003], all 2430976 BF16 elements exact, five CUDA graph samples; native model gate pending for QKV/gate-up, head unchanged; raw `/workspaces/modelos/jobs/perfaudit-remaining-matrix-gpu-20261107-r3/native-cuda/data/linear-check/unsplit-candidates.json`.

- `perfaudit-20261107-qkv-gate-native-128-128-B1`: 216.077454 ms [185.716398,383.589421], five full HTTP/SSE requests/all 5 streams exact; before 185.933773 ms (+16.21%, ranges disjoint=False), captured 170.019620 ms; raw `/workspaces/modelos/jobs/perfaudit-qkv-gate-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-qkv-gate-native-128-128-B4`: 204.659637 ms [204.335609,205.043456], five full HTTP/SSE requests/all 20 streams exact; before 213.850537 ms (-4.30%, ranges disjoint=True), captured 180.764131 ms; raw `/workspaces/modelos/jobs/perfaudit-qkv-gate-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-qkv-gate-native-128-128-B16`: 234.405767 ms [234.172498,235.496435], five full HTTP/SSE requests/all 80 streams exact; before 245.211289 ms (-4.41%, ranges disjoint=True), captured 207.357601 ms; raw `/workspaces/modelos/jobs/perfaudit-qkv-gate-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-qkv-gate-native-128-128-B32`: 294.496207 ms [294.010018,295.270378], five full HTTP/SSE requests/all 160 streams exact; before 294.227723 ms (+0.09%, ranges disjoint=False), captured 264.466740 ms; raw `/workspaces/modelos/jobs/perfaudit-qkv-gate-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-qkv-gate-native-128-128-B64`: 388.284773 ms [386.516166,390.304822], five full HTTP/SSE requests/all 320 streams exact; before 387.040500 ms (+0.32%, ranges disjoint=False), captured 352.993756 ms; raw `/workspaces/modelos/jobs/perfaudit-qkv-gate-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-qkv-gate-native-64-1-B1`: 2.387949 ms [2.353504,4.503351], five full HTTP/SSE requests/all 5 streams exact; before 2.390616 ms (-0.11%, ranges disjoint=False), captured 2.279918 ms; raw `/workspaces/modelos/jobs/perfaudit-qkv-gate-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-qkv-gate-native-512-1-B1`: 5.894790 ms [5.645853,9.712006], five full HTTP/SSE requests/all 5 streams exact; before 5.610323 ms (+5.07%, ranges disjoint=False), captured 5.031843 ms; raw `/workspaces/modelos/jobs/perfaudit-qkv-gate-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-qkv-gate-native-1024-1-B1`: 9.798499 ms [9.707342,10.635013], five full HTTP/SSE requests/all 5 streams exact; before 10.005636 ms (-2.07%, ranges disjoint=False), captured 9.104856 ms; raw `/workspaces/modelos/jobs/perfaudit-qkv-gate-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-post-matrix-profile-captured-B1`: device 1317.490646 us/Step over127 warmed decode Steps, no min/max population; exact diagnostic, GPU includes memory/fences/copies; raw `/workspaces/modelos/jobs/perfaudit-post-matrix-profile-perf-20261107-r1/component-captured-B1.json`.

- `perfaudit-20261107-post-matrix-profile-captured-B4`: device 1383.209827 us/Step over127 warmed decode Steps, no min/max population; exact diagnostic, GPU includes memory/fences/copies; raw `/workspaces/modelos/jobs/perfaudit-post-matrix-profile-perf-20261107-r1/component-captured-B4.json`.

- `perfaudit-20261107-post-matrix-profile-captured-B16`: device 1509.446047 us/Step over127 warmed decode Steps, no min/max population; exact diagnostic, GPU includes memory/fences/copies; raw `/workspaces/modelos/jobs/perfaudit-post-matrix-profile-perf-20261107-r1/component-captured-B16.json`.

- `perfaudit-20261107-post-matrix-profile-captured-B32`: device 1851.154394 us/Step over127 warmed decode Steps, no min/max population; exact diagnostic, GPU includes memory/fences/copies; raw `/workspaces/modelos/jobs/perfaudit-post-matrix-profile-perf-20261107-r1/component-captured-B32.json`.

- `perfaudit-20261107-post-matrix-profile-captured-B64`: device 2337.246236 us/Step over127 warmed decode Steps, no min/max population; exact diagnostic, GPU includes memory/fences/copies; raw `/workspaces/modelos/jobs/perfaudit-post-matrix-profile-perf-20261107-r1/component-captured-B64.json`.

- `perfaudit-20261107-post-matrix-profile-native-B1`: device 1431.026142 us/Step over127 warmed decode Steps, no min/max population; exact diagnostic, GPU includes memory/fences/copies; raw `/workspaces/modelos/jobs/perfaudit-post-matrix-profile-perf-20261107-r1/component-native-B1.json`.

- `perfaudit-20261107-post-matrix-profile-native-B4`: device 1557.045921 us/Step over127 warmed decode Steps, no min/max population; exact diagnostic, GPU includes memory/fences/copies; raw `/workspaces/modelos/jobs/perfaudit-post-matrix-profile-perf-20261107-r1/component-native-B4.json`.

- `perfaudit-20261107-post-matrix-profile-native-B16`: device 1701.933606 us/Step over127 warmed decode Steps, no min/max population; exact diagnostic, GPU includes memory/fences/copies; raw `/workspaces/modelos/jobs/perfaudit-post-matrix-profile-perf-20261107-r1/component-native-B16.json`.

- `perfaudit-20261107-post-matrix-profile-native-B32`: device 2062.859087 us/Step over127 warmed decode Steps, no min/max population; exact diagnostic, GPU includes memory/fences/copies; raw `/workspaces/modelos/jobs/perfaudit-post-matrix-profile-perf-20261107-r1/component-native-B32.json`.

- `perfaudit-20261107-post-matrix-profile-native-B64`: device 2577.442772 us/Step over127 warmed decode Steps, no min/max population; exact diagnostic, GPU includes memory/fences/copies; raw `/workspaces/modelos/jobs/perfaudit-post-matrix-profile-perf-20261107-r1/component-native-B64.json`.

- `perfaudit-20261107-pristine-qmd-128-128-B1`: 185.850086 ms [185.282482,323.136836], all 5 streams exact/five full HTTP/SSE requests; before 216.077454 ms, overlapping ranges/no attributed gain; pristine-QMD storage withdrawn; raw `/workspaces/modelos/jobs/perfaudit-pristine-qmd-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-pristine-qmd-128-128-B4`: 204.149317 ms [203.827673,204.747274], all 20 streams exact/five full HTTP/SSE requests; before 204.659637 ms, overlapping ranges/no attributed gain; pristine-QMD storage withdrawn; raw `/workspaces/modelos/jobs/perfaudit-pristine-qmd-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-pristine-qmd-128-128-B16`: 233.976533 ms [233.807499,235.203334], all 80 streams exact/five full HTTP/SSE requests; before 234.405767 ms, overlapping ranges/no attributed gain; pristine-QMD storage withdrawn; raw `/workspaces/modelos/jobs/perfaudit-pristine-qmd-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-pristine-qmd-128-128-B32`: 294.085960 ms [293.799058,295.188783], all 160 streams exact/five full HTTP/SSE requests; before 294.496207 ms, overlapping ranges/no attributed gain; pristine-QMD storage withdrawn; raw `/workspaces/modelos/jobs/perfaudit-pristine-qmd-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-pristine-qmd-128-128-B64`: 388.503380 ms [386.434099,397.745386], all 320 streams exact/five full HTTP/SSE requests; before 388.284773 ms, overlapping ranges/no attributed gain; pristine-QMD storage withdrawn; raw `/workspaces/modelos/jobs/perfaudit-pristine-qmd-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-pristine-qmd-64-1-B1`: 2.816966 ms [2.350975,3.831906], all 5 streams exact/five full HTTP/SSE requests; before 2.387949 ms, overlapping ranges/no attributed gain; pristine-QMD storage withdrawn; raw `/workspaces/modelos/jobs/perfaudit-pristine-qmd-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-pristine-qmd-512-1-B1`: 5.738916 ms [5.692202,6.358527], all 5 streams exact/five full HTTP/SSE requests; before 5.894790 ms, overlapping ranges/no attributed gain; pristine-QMD storage withdrawn; raw `/workspaces/modelos/jobs/perfaudit-pristine-qmd-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-pristine-qmd-1024-1-B1`: 9.908518 ms [9.751621,10.368283], all 5 streams exact/five full HTTP/SSE requests; before 9.798499 ms, overlapping ranges/no attributed gain; pristine-QMD storage withdrawn; raw `/workspaces/modelos/jobs/perfaudit-pristine-qmd-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-restored-qmd-B4-exact`: 4 streams/512/512 tokens exact, single correctness request 342.760150 ms; no latency population or speedup claim. Raw `/workspaces/modelos/jobs/perfaudit-restore-qmd-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-restored-qmd-B16-exact`: 16 streams/2048/2048 tokens exact, single correctness request 235.237381 ms; no latency population or speedup claim. Raw `/workspaces/modelos/jobs/perfaudit-restore-qmd-perf-20261107-r1/client-done.json`.

- `perfaudit-20261108-qkv-fusion-B1-fmad-1`: fused 2.034286 us [2.016000,2.112000], original 3.438857 us [3.421714,3.492571], five CUDA component samples; differences {'qkv': 1, 'k_cache': 0, 'v_cache': 0}, rates {'qkv': 8.719308035714285e-06, 'k_cache': 0.0, 'v_cache': 0.0}; no native request timing; raw `/workspaces/modelos/jobs/perfaudit-qkv-fusion-gpu-20261107-r4/native-cuda/data/linear-check/qkv-fusion-candidates.json`.

- `perfaudit-20261108-qkv-fusion-B1-fmad-0`: fused 2.076571 us [1.998857,2.091429], original 3.438857 us [3.421714,3.492571], five CUDA component samples; differences {'qkv': 1, 'k_cache': 0, 'v_cache': 0}, rates {'qkv': 8.719308035714285e-06, 'k_cache': 0.0, 'v_cache': 0.0}; no native request timing; raw `/workspaces/modelos/jobs/perfaudit-qkv-fusion-gpu-20261107-r4/native-cuda/data/linear-check/qkv-fusion-candidates.json`.

- `perfaudit-20261108-qkv-fusion-B4-fmad-1`: fused 2.300571 us [2.217143,2.304000], original 3.624000 us [3.621714,3.650286], five CUDA component samples; differences {'qkv': 4, 'k_cache': 0, 'v_cache': 0}, rates {'qkv': 8.719308035714285e-06, 'k_cache': 0.0, 'v_cache': 0.0}; no native request timing; raw `/workspaces/modelos/jobs/perfaudit-qkv-fusion-gpu-20261107-r4/native-cuda/data/linear-check/qkv-fusion-candidates.json`.

- `perfaudit-20261108-qkv-fusion-B4-fmad-0`: fused 2.228571 us [2.206857,2.288000], original 3.624000 us [3.621714,3.650286], five CUDA component samples; differences {'qkv': 5, 'k_cache': 1, 'v_cache': 0}, rates {'qkv': 1.0899135044642857e-05, 'k_cache': 2.0516018907563024e-06, 'v_cache': 0.0}; no native request timing; raw `/workspaces/modelos/jobs/perfaudit-qkv-fusion-gpu-20261107-r4/native-cuda/data/linear-check/qkv-fusion-candidates.json`.

- `perfaudit-20261108-qkv-fusion-B16-fmad-1`: fused 2.334857 us [2.290286,2.353143], original 3.693714 us [3.634286,3.721143], five CUDA component samples; differences {'qkv': 16, 'k_cache': 3, 'v_cache': 0}, rates {'qkv': 8.719308035714285e-06, 'k_cache': 1.97418295148248e-06, 'v_cache': 0.0}; no native request timing; raw `/workspaces/modelos/jobs/perfaudit-qkv-fusion-gpu-20261107-r4/native-cuda/data/linear-check/qkv-fusion-candidates.json`.

- `perfaudit-20261108-qkv-fusion-B16-fmad-0`: fused 2.302857 us [2.248000,2.334857], original 3.693714 us [3.634286,3.721143], five CUDA component samples; differences {'qkv': 23, 'k_cache': 7, 'v_cache': 0}, rates {'qkv': 1.2534005301339285e-05, 'k_cache': 4.606426886792453e-06, 'v_cache': 0.0}; no native request timing; raw `/workspaces/modelos/jobs/perfaudit-qkv-fusion-gpu-20261107-r4/native-cuda/data/linear-check/qkv-fusion-candidates.json`.

- `perfaudit-20261108-qkv-fusion-B32-fmad-1`: fused 2.315429 us [2.312000,2.364571], original 3.772571 us [3.698286,3.776000], five CUDA component samples; differences {'qkv': 32, 'k_cache': 7, 'v_cache': 0}, rates {'qkv': 8.719308035714285e-06, 'k_cache': 2.417233910891089e-06, 'v_cache': 0.0}; no native request timing; raw `/workspaces/modelos/jobs/perfaudit-qkv-fusion-gpu-20261107-r4/native-cuda/data/linear-check/qkv-fusion-candidates.json`.

- `perfaudit-20261108-qkv-fusion-B32-fmad-0`: fused 2.334857 us [2.292571,2.370286], original 3.772571 us [3.698286,3.776000], five CUDA component samples; differences {'qkv': 31, 'k_cache': 10, 'v_cache': 0}, rates {'qkv': 8.446829659598215e-06, 'k_cache': 3.4531913012729842e-06, 'v_cache': 0.0}; no native request timing; raw `/workspaces/modelos/jobs/perfaudit-qkv-fusion-gpu-20261107-r4/native-cuda/data/linear-check/qkv-fusion-candidates.json`.

- `perfaudit-20261108-qkv-fusion-B64-fmad-1`: fused 2.526857 us [2.522286,2.571428], original 4.065143 us [4.051429,4.083429], five CUDA component samples; differences {'qkv': 49, 'k_cache': 13, 'v_cache': 0}, rates {'qkv': 6.67572021484375e-06, 'k_cache': 2.301543237853517e-06, 'v_cache': 0.0}; no native request timing; raw `/workspaces/modelos/jobs/perfaudit-qkv-fusion-gpu-20261107-r4/native-cuda/data/linear-check/qkv-fusion-candidates.json`.

- `perfaudit-20261108-qkv-fusion-B64-fmad-0`: fused 2.525714 us [2.514286,2.534857], original 4.065143 us [4.051429,4.083429], five CUDA component samples; differences {'qkv': 76, 'k_cache': 20, 'v_cache': 0}, rates {'qkv': 1.0354178292410715e-05, 'k_cache': 3.5408357505438726e-06, 'v_cache': 0.0}; no native request timing; raw `/workspaces/modelos/jobs/perfaudit-qkv-fusion-gpu-20261107-r4/native-cuda/data/linear-check/qkv-fusion-candidates.json`.

- 2026-11-08 stock closed matrix r1: startup failed before requests (FlashInfer read-only /.cache); no timing row. Raw `/workspaces/modelos/jobs/perfaudit-stock-closed-20261108-r1`; [daily](../docs/perf/daily/2026-11-08.md).

- `perfaudit-20261108-stock-closed-128-128-B1`: 180.831 [180.670,181.301] ms, five full HTTP/SSE repeats, 5/5 streams complete, token/text mismatch0 against fresh same-stock reference; raw `/workspaces/modelos/jobs/perfaudit-stock-closed-20261108-r2/client-done.json`.
- `perfaudit-20261108-stock-closed-128-128-B4`: 228.566 [228.459,228.781] ms, five full HTTP/SSE repeats, 20/20 streams complete, token/text mismatch0 against fresh same-stock reference; raw `/workspaces/modelos/jobs/perfaudit-stock-closed-20261108-r2/client-done.json`.
- `perfaudit-20261108-stock-closed-128-128-B16`: 296.159 [295.842,296.190] ms, five full HTTP/SSE repeats, 80/80 streams complete, token/text mismatch0 against fresh same-stock reference; raw `/workspaces/modelos/jobs/perfaudit-stock-closed-20261108-r2/client-done.json`.
- `perfaudit-20261108-stock-closed-128-128-B32`: 282.297 [280.812,282.976] ms, five full HTTP/SSE repeats, 160/160 streams complete, token/text mismatch0 against fresh same-stock reference; raw `/workspaces/modelos/jobs/perfaudit-stock-closed-20261108-r2/client-done.json`.
- `perfaudit-20261108-stock-closed-128-128-B64`: 377.141 [376.626,377.378] ms, five full HTTP/SSE repeats, 320/320 streams complete, token/text mismatch0 against fresh same-stock reference; raw `/workspaces/modelos/jobs/perfaudit-stock-closed-20261108-r2/client-done.json`.
- `perfaudit-20261108-stock-closed-64-1-B1`: 7.522 [7.140,9.793] ms, five full HTTP/SSE repeats, 5/5 streams complete, token/text mismatch0 against fresh same-stock reference; raw `/workspaces/modelos/jobs/perfaudit-stock-closed-20261108-r2/client-done.json`.
- `perfaudit-20261108-stock-closed-512-1-B1`: 11.111 [10.198,11.600] ms, five full HTTP/SSE repeats, 5/5 streams complete, token/text mismatch0 against fresh same-stock reference; raw `/workspaces/modelos/jobs/perfaudit-stock-closed-20261108-r2/client-done.json`.
- `perfaudit-20261108-stock-closed-1024-1-B1`: 15.387 [14.880,15.519] ms, five full HTTP/SSE repeats, 5/5 streams complete, token/text mismatch0 against fresh same-stock reference; raw `/workspaces/modelos/jobs/perfaudit-stock-closed-20261108-r2/client-done.json`.
- `perfaudit-20261108-stock-closed-2048-128-B1`: 217.119 [216.547,217.238] ms, five full HTTP/SSE repeats, 5/5 streams complete, token/text mismatch0 against fresh same-stock reference; raw `/workspaces/modelos/jobs/perfaudit-stock-closed-20261108-r2/client-done.json`.
- `perfaudit-20261108-stock-closed-2048-128-B16`: 791.661 [791.421,796.946] ms, five full HTTP/SSE repeats, 80/80 streams complete, token/text mismatch0 against fresh same-stock reference; raw `/workspaces/modelos/jobs/perfaudit-stock-closed-20261108-r2/client-done.json`.

- `perfaudit-20261106-closed-main-128-128-1`: 170.020 [169.845,178.700] ms, historical five full HTTP/SSE samples now indexed beside stock, not rerun; raw `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/client-done.json`.
- `perfaudit-20261106-closed-main-128-128-4`: 180.764 [180.592,182.083] ms, historical five full HTTP/SSE samples now indexed beside stock, not rerun; raw `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/client-done.json`.
- `perfaudit-20261106-closed-main-128-128-16`: 207.358 [207.094,208.907] ms, historical five full HTTP/SSE samples now indexed beside stock, not rerun; raw `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/client-done.json`.
- `perfaudit-20261106-closed-main-128-128-32`: 264.467 [264.218,265.943] ms, historical five full HTTP/SSE samples now indexed beside stock, not rerun; raw `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/client-done.json`.
- `perfaudit-20261106-closed-main-128-128-64`: 352.994 [351.838,354.204] ms, historical five full HTTP/SSE samples now indexed beside stock, not rerun; raw `/workspaces/modelos/jobs/perfaudit-2026-11-06-matrix-final-r1/client-done.json`.

- `perfaudit-20261108-fusion-native-128-128-B1`: 180.431630 ms [180.054494,315.184047], before 216.077454 ms, delta -16.497%, captured gap +6.124%; five HTTP/SSE samples; token mismatch per repeat [0.8359375, 0.8359375, 0.8359375, 0.8359375, 0.8359375]; 5/5 complete; raw `/workspaces/modelos/jobs/perfaudit-fusion-native-pair-perf-20261107-r1/client-done.json`.
- `perfaudit-20261108-fusion-native-128-128-B4`: 196.913132 ms [196.647931,197.804551], before 204.659637 ms, delta -3.785%, captured gap +8.934%; five HTTP/SSE samples; token mismatch per repeat [0.5703125, 0.5703125, 0.5703125, 0.5703125, 0.5703125]; 20/20 complete; raw `/workspaces/modelos/jobs/perfaudit-fusion-native-pair-perf-20261107-r1/client-done.json`.
- `perfaudit-20261108-fusion-native-128-128-B16`: 226.217744 ms [225.842048,227.278978], before 234.405767 ms, delta -3.493%, captured gap +9.095%; five HTTP/SSE samples; token mismatch per repeat [0.4462890625, 0.4462890625, 0.4462890625, 0.4462890625, 0.4462890625]; 80/80 complete; raw `/workspaces/modelos/jobs/perfaudit-fusion-native-pair-perf-20261107-r1/client-done.json`.
- `perfaudit-20261108-fusion-native-128-128-B32`: 286.146991 ms [285.812972,288.305915], before 294.496207 ms, delta -2.835%, captured gap +8.198%; five HTTP/SSE samples; token mismatch per repeat [0.360107421875, 0.360107421875, 0.360107421875, 0.360107421875, 0.360107421875]; 160/160 complete; raw `/workspaces/modelos/jobs/perfaudit-fusion-native-pair-perf-20261107-r1/client-done.json`.
- `perfaudit-20261108-fusion-native-128-128-B64`: 377.704359 ms [377.244787,381.979012], before 388.284773 ms, delta -2.725%, captured gap +7.000%; five HTTP/SSE samples; token mismatch per repeat [0.3994140625, 0.3994140625, 0.3994140625, 0.3994140625, 0.3994140625]; 320/320 complete; raw `/workspaces/modelos/jobs/perfaudit-fusion-native-pair-perf-20261107-r1/client-done.json`.
- `perfaudit-20261108-fusion-native-64-1-B1`: 2.353204 ms [2.315484,2.611113], before 2.387949 ms, delta -1.455%, captured gap +3.214%; five HTTP/SSE samples; token mismatch per repeat [0.0, 0.0, 0.0, 0.0, 0.0]; 5/5 complete; raw `/workspaces/modelos/jobs/perfaudit-fusion-native-pair-perf-20261107-r1/client-done.json`.
- `perfaudit-20261108-fusion-native-512-1-B1`: 5.548315 ms [5.524327,6.195150], before 5.894790 ms, delta -5.878%, captured gap +10.264%; five HTTP/SSE samples; token mismatch per repeat [0.0, 0.0, 0.0, 0.0, 0.0]; 5/5 complete; raw `/workspaces/modelos/jobs/perfaudit-fusion-native-pair-perf-20261107-r1/client-done.json`.
- `perfaudit-20261108-fusion-native-1024-1-B1`: 9.720566 ms [9.642032,10.130767], before 9.798499 ms, delta -0.795%, captured gap +6.762%; five HTTP/SSE samples; token mismatch per repeat [0.0, 0.0, 0.0, 0.0, 0.0]; 5/5 complete; raw `/workspaces/modelos/jobs/perfaudit-fusion-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261108-fusion-full-B1-fmad`: 2.038857 us [1.989714,2.096000], five CUDA component samples with input reset; BF16 differences {'qkv': 1, 'k_cache': 0, 'v_cache': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-full-B1-no-fmad`: 2.045714 us [2.021714,2.080000], five CUDA component samples with input reset; BF16 differences {'qkv': 1, 'k_cache': 0, 'v_cache': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-full-B1-fmad-fast`: 2.046857 us [2.010286,2.062857], five CUDA component samples with input reset; BF16 differences {'qkv': 1, 'k_cache': 0, 'v_cache': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-norm-B1-fmad`: 1.795429 us [1.788571,1.818286], five CUDA component samples with input reset; BF16 differences {'qkv': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-norm-B1-no-fmad`: 1.805714 us [1.784000,1.824000], five CUDA component samples with input reset; BF16 differences {'qkv': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-norm-B1-fmad-fast`: 1.797714 us [1.779429,1.835429], five CUDA component samples with input reset; BF16 differences {'qkv': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-full-B4-fmad`: 2.275429 us [2.230857,2.288000], five CUDA component samples with input reset; BF16 differences {'qkv': 4, 'k_cache': 0, 'v_cache': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-full-B4-no-fmad`: 2.260571 us [2.236571,2.292571], five CUDA component samples with input reset; BF16 differences {'qkv': 5, 'k_cache': 1, 'v_cache': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-full-B4-fmad-fast`: 2.238857 us [2.227429,2.312000], five CUDA component samples with input reset; BF16 differences {'qkv': 4, 'k_cache': 0, 'v_cache': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-norm-B4-fmad`: 1.844571 us [1.804571,1.869714], five CUDA component samples with input reset; BF16 differences {'qkv': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-norm-B4-no-fmad`: 1.861714 us [1.795429,1.893714], five CUDA component samples with input reset; BF16 differences {'qkv': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-norm-B4-fmad-fast`: 1.804571 us [1.780571,1.849143], five CUDA component samples with input reset; BF16 differences {'qkv': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-full-B16-fmad`: 2.323429 us [2.281143,2.356572], five CUDA component samples with input reset; BF16 differences {'qkv': 16, 'k_cache': 3, 'v_cache': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-full-B16-no-fmad`: 2.309714 us [2.291428,2.333714], five CUDA component samples with input reset; BF16 differences {'qkv': 23, 'k_cache': 7, 'v_cache': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-full-B16-fmad-fast`: 2.326857 us [2.313143,2.344000], five CUDA component samples with input reset; BF16 differences {'qkv': 16, 'k_cache': 3, 'v_cache': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-norm-B16-fmad`: 1.866286 us [1.803429,1.884571], five CUDA component samples with input reset; BF16 differences {'qkv': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-norm-B16-no-fmad`: 1.869714 us [1.848000,1.896000], five CUDA component samples with input reset; BF16 differences {'qkv': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-norm-B16-fmad-fast`: 1.865143 us [1.822857,1.873143], five CUDA component samples with input reset; BF16 differences {'qkv': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-full-B32-fmad`: 2.325714 us [2.318857,2.376000], five CUDA component samples with input reset; BF16 differences {'qkv': 32, 'k_cache': 7, 'v_cache': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-full-B32-no-fmad`: 2.333714 us [2.266286,2.394286], five CUDA component samples with input reset; BF16 differences {'qkv': 31, 'k_cache': 10, 'v_cache': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-full-B32-fmad-fast`: 2.305143 us [2.284572,2.366857], five CUDA component samples with input reset; BF16 differences {'qkv': 32, 'k_cache': 7, 'v_cache': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-norm-B32-fmad`: 1.923429 us [1.893714,1.952000], five CUDA component samples with input reset; BF16 differences {'qkv': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-norm-B32-no-fmad`: 1.933714 us [1.929143,2.036571], five CUDA component samples with input reset; BF16 differences {'qkv': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-norm-B32-fmad-fast`: 1.899429 us [1.873143,1.930286], five CUDA component samples with input reset; BF16 differences {'qkv': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-full-B64-fmad`: 2.523429 us [2.517714,2.565714], five CUDA component samples with input reset; BF16 differences {'qkv': 49, 'k_cache': 13, 'v_cache': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-full-B64-no-fmad`: 2.526857 us [2.499428,2.619429], five CUDA component samples with input reset; BF16 differences {'qkv': 76, 'k_cache': 20, 'v_cache': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-full-B64-fmad-fast`: 2.531429 us [2.492572,2.549714], five CUDA component samples with input reset; BF16 differences {'qkv': 49, 'k_cache': 13, 'v_cache': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-norm-B64-fmad`: 2.162286 us [2.117714,2.166857], five CUDA component samples with input reset; BF16 differences {'qkv': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-norm-B64-no-fmad`: 2.153143 us [2.064000,2.181714], five CUDA component samples with input reset; BF16 differences {'qkv': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-norm-B64-fmad-fast`: 2.123429 us [2.094857,2.172571], five CUDA component samples with input reset; BF16 differences {'qkv': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-norm-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.

- `perfaudit-20261108-fusion-rope-B1-first`: 2.038857 us [2.018286,2.120000], five component samples; BF16 differences {'qkv': 1, 'k_cache': 0, 'v_cache': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-rope-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-rope-B1-second`: 2.082286 us [1.989714,2.098286], five component samples; BF16 differences {'qkv': 0, 'k_cache': 0, 'v_cache': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-rope-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-rope-B4-first`: 2.298286 us [2.220571,2.308571], five component samples; BF16 differences {'qkv': 4, 'k_cache': 0, 'v_cache': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-rope-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-rope-B4-second`: 2.294857 us [2.234286,2.309714], five component samples; BF16 differences {'qkv': 3, 'k_cache': 0, 'v_cache': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-rope-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-rope-B16-first`: 2.310857 us [2.290286,2.361143], five component samples; BF16 differences {'qkv': 16, 'k_cache': 3, 'v_cache': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-rope-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-rope-B16-second`: 2.310857 us [2.305143,2.379429], five component samples; BF16 differences {'qkv': 13, 'k_cache': 3, 'v_cache': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-rope-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-rope-B32-first`: 2.314286 us [2.299429,2.332571], five component samples; BF16 differences {'qkv': 32, 'k_cache': 7, 'v_cache': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-rope-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-rope-B32-second`: 2.326857 us [2.300571,2.374857], five component samples; BF16 differences {'qkv': 15, 'k_cache': 5, 'v_cache': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-rope-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-rope-B64-first`: 2.528000 us [2.501714,2.532572], five component samples; BF16 differences {'qkv': 49, 'k_cache': 13, 'v_cache': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-rope-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-rope-B64-second`: 2.536000 us [2.509714,2.641143], five component samples; BF16 differences {'qkv': 44, 'k_cache': 12, 'v_cache': 0}; raw `/workspaces/modelos/jobs/perfaudit-fusion-rope-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.

- `perfaudit-20261108-fusion-cosine-B1`: 2.037714 us [2.009143,2.140571], five CUDA graph component samples with input reset; QKV/K/V differences0; raw `/workspaces/modelos/jobs/perfaudit-fusion-cosine-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-cosine-B4`: 2.237714 us [2.219429,2.308571], five CUDA graph component samples with input reset; QKV/K/V differences0; raw `/workspaces/modelos/jobs/perfaudit-fusion-cosine-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-cosine-B16`: 2.314286 us [2.281143,2.336000], five CUDA graph component samples with input reset; QKV/K/V differences0; raw `/workspaces/modelos/jobs/perfaudit-fusion-cosine-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-cosine-B32`: 2.307429 us [2.293714,2.362286], five CUDA graph component samples with input reset; QKV/K/V differences0; raw `/workspaces/modelos/jobs/perfaudit-fusion-cosine-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
- `perfaudit-20261108-fusion-cosine-B64`: 2.532572 us [2.486857,2.553143], five CUDA graph component samples with input reset; QKV/K/V differences0; raw `/workspaces/modelos/jobs/perfaudit-fusion-cosine-gpu-20261108-r1/native-cuda/data/linear-check/qkv-fusion-candidates.json`.
