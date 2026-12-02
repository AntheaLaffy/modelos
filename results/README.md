# Results and provenance

**No final plan-v2 table has been measured.** Existing performance numbers are
**measured under the old setup**. Four-vCPU/user-network/noisy-host observations,
ID-only controls, component checks and full text HTTP requests have different
boundaries; each rate is recorded with its own setup.

| Index | Contents / authority |
|---|---|
| [historical.jsonl](historical.jsonl) | 10,624 numeric report rows at `ef8171b`: every numeric Markdown table/prose row in 378 project reports/guides; exact source line and all numeric tokens |
| [artifacts.jsonl](artifacts.jsonl) | 2,403 retained JSON artifacts: canonical/original path, every numeric leaf covered, and direct metadata pointers where present |
| [reports.json](reports.json) | Per-report table boundary/provenance fields, source snapshot/content commit, status and explicit missing fields |
| [index.jsonl](index.jsonl) | Append-only lane measurements going forward; initially empty |
| [dispositions.json](dispositions.json) | Setup and output conditions recorded beside groups of runs (old evaluation setup, numerical-check result, output token diversity); every run stays in the tables |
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
Historical v2 protocol labels remain attached to their original rows and
measurement conditions. Rows whose numerical gate failed are recorded with that gate result.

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
need the shared launcher and quiet-host receipts. Record a later
measurement under its own **result id** and condition in `setup`; preserve the
original number. Existing `superseded_by` links identify related result ids. Another lane's
row keeps its failed stream, changed setup or missing raw artifact as recorded. Large data
stays outside Git, with durable locations and producer commits in the row.

`tools/index_results.py` reproduces the frozen historical numeric inventory;
it does not generate experimental provenance or promote a result. Input-bearing
`results/perf/results`, megakernel/kernel-trim evidence and selected GPU records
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
Earlier explicit-PID costs summed QEMU plus its CLONE_THREAD vhost TIDs.
They stay as recorded with that accounting. Preserve their raw records; exact-token/text gates and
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

Five uninstrumented repetitions, then separately gated component requests. CPU counters are decode-only; emit nests in compose, poll overlaps GPU waiting. Native GPU clock samples are recorded as `invalid_gpu_samples` counts and are not reported as execution durations.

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
pair had a timing-window shift (recorded); the pair above is the later one, and
the first pair's exact/lifecycle results are recorded as measured. See the indexed receipts and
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

- `perfaudit-20261107-dependent-text-fetch-captured-B1`: {"latency_median_ms":170.28110200772062,"latency_min_ms":170.16137397149578,"latency_max_ms":172.2715609939769}; 128/128 complete HTTP/SSE, five uninstrumented exact repeats, initial request retained; raw `/workspaces/modelos/jobs/perfaudit-text-fetch-perf-20261107-r1/done.json`; runtime/framework0af555e7; no benefit, candidate not kept in the code.

- `perfaudit-20261107-dependent-text-fetch-captured-B64`: {"latency_median_ms":354.3951619649306,"latency_min_ms":352.0456969854422,"latency_max_ms":357.4960959958844}; 128/128 complete HTTP/SSE, five uninstrumented exact repeats, initial request retained; raw `/workspaces/modelos/jobs/perfaudit-text-fetch-perf-20261107-r1/done.json`; runtime/framework0af555e7; no benefit, candidate not kept in the code.

- `perfaudit-20261107-dependent-text-fetch-native-B1`: {"latency_median_ms":214.41546501591802,"latency_min_ms":214.0343869687058,"latency_max_ms":343.064688029699}; 128/128 complete HTTP/SSE, five uninstrumented exact repeats, initial request retained; raw `/workspaces/modelos/jobs/perfaudit-text-fetch-perf-20261107-r1/done.json`; runtime/framework0af555e7; no benefit, candidate not kept in the code.

- `perfaudit-20261107-dependent-text-fetch-native-B64`: {"latency_median_ms":418.41703897807747,"latency_min_ms":416.9510459760204,"latency_max_ms":426.8393950187601}; 128/128 complete HTTP/SSE, five uninstrumented exact repeats, initial request retained; raw `/workspaces/modelos/jobs/perfaudit-text-fetch-perf-20261107-r1/done.json`; runtime/framework0af555e7; no benefit, candidate not kept in the code.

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

- `uefi-q4-strata-quality-r2`: fresh-prompt control still FAILS the exact own-worker gate on second case, both requests reused0 prompt tokens; native offloaded work changes1203 to786. Prefix reuse alone does not account for it in this run; the cause is not yet determined. Preserve `/workspaces/modelos/jobs/uefi-paper-q4-strata-quality-gpu-r2/done.json`. Next diagnostic retains all quality cases then still returns FAIL on any mismatch; no exact gate relaxed.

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

- `perfaudit-20261107-splitk-trial-128-128-B1`: {"qualified":true,"exact_streams":5,"total_streams":5,"repeats":5,"latency_median_ms":185.77952904161066,"latency_min_ms":185.28606201289222,"latency_max_ms":331.3539639930241}; Complete upstream HTTP/SSE/TCP including server text; five uninstrumented repeats including initial promotion. B16 had 35 of 80 streams with exact IDs/text; all other shapes were exact. The split-K change was not kept in the code. Raw `/workspaces/modelos/jobs/perfaudit-splitk-native-pair-perf-20261107-r5/client-done.json`.

- `perfaudit-20261107-splitk-trial-128-128-B4`: {"qualified":true,"exact_streams":20,"total_streams":20,"repeats":5,"latency_median_ms":238.44909598119557,"latency_min_ms":237.67396999755874,"latency_max_ms":240.23088900139555}; Complete upstream HTTP/SSE/TCP including server text; five uninstrumented repeats including initial promotion. B16 had 35 of 80 streams with exact IDs/text; all other shapes were exact. The split-K change was not kept in the code. Raw `/workspaces/modelos/jobs/perfaudit-splitk-native-pair-perf-20261107-r5/client-done.json`.

- `perfaudit-20261107-splitk-trial-128-128-B16`: {"qualified":false,"exact_streams":35,"total_streams":80,"repeats":5,"observed_unqualified_latency_median_ms":244.2820099531673,"observed_unqualified_latency_min_ms":243.89958899701014,"observed_unqualified_latency_max_ms":247.85520299337804,"first_token_divergence":4}; Complete upstream HTTP/SSE/TCP including server text; five uninstrumented repeats including initial promotion. B16 had 35 of 80 streams with exact IDs/text; all other shapes were exact. The split-K change was not kept in the code. Raw `/workspaces/modelos/jobs/perfaudit-splitk-native-pair-perf-20261107-r5/client-done.json`.

- `perfaudit-20261107-splitk-trial-128-128-B32`: {"qualified":true,"exact_streams":160,"total_streams":160,"repeats":5,"latency_median_ms":294.45613303687423,"latency_min_ms":294.2364320042543,"latency_max_ms":295.3872310463339}; Complete upstream HTTP/SSE/TCP including server text; five uninstrumented repeats including initial promotion. B16 had 35 of 80 streams with exact IDs/text; all other shapes were exact. The split-K change was not kept in the code. Raw `/workspaces/modelos/jobs/perfaudit-splitk-native-pair-perf-20261107-r5/client-done.json`.

- `perfaudit-20261107-splitk-trial-128-128-B64`: {"qualified":true,"exact_streams":320,"total_streams":320,"repeats":5,"latency_median_ms":389.0054179937579,"latency_min_ms":386.07239798875526,"latency_max_ms":399.1292559658177}; Complete upstream HTTP/SSE/TCP including server text; five uninstrumented repeats including initial promotion. B16 had 35 of 80 streams with exact IDs/text; all other shapes were exact. The split-K change was not kept in the code. Raw `/workspaces/modelos/jobs/perfaudit-splitk-native-pair-perf-20261107-r5/client-done.json`.

- `perfaudit-20261107-splitk-trial-64-1-B1`: {"qualified":true,"exact_streams":5,"total_streams":5,"repeats":5,"latency_median_ms":2.3857320193201303,"latency_min_ms":2.354466007091105,"latency_max_ms":3.0730810249224305}; Complete upstream HTTP/SSE/TCP including server text; five uninstrumented repeats including initial promotion. B16 had 35 of 80 streams with exact IDs/text; all other shapes were exact. The split-K change was not kept in the code. Raw `/workspaces/modelos/jobs/perfaudit-splitk-native-pair-perf-20261107-r5/client-done.json`.

- `perfaudit-20261107-splitk-trial-512-1-B1`: {"qualified":true,"exact_streams":5,"total_streams":5,"repeats":5,"latency_median_ms":5.784731998573989,"latency_min_ms":5.5691960151307285,"latency_max_ms":7.284938998054713}; Complete upstream HTTP/SSE/TCP including server text; five uninstrumented repeats including initial promotion. B16 had 35 of 80 streams with exact IDs/text; all other shapes were exact. The split-K change was not kept in the code. Raw `/workspaces/modelos/jobs/perfaudit-splitk-native-pair-perf-20261107-r5/client-done.json`.

- `perfaudit-20261107-splitk-trial-1024-1-B1`: {"qualified":true,"exact_streams":5,"total_streams":5,"repeats":5,"latency_median_ms":9.86714503960684,"latency_min_ms":9.625152975786477,"latency_max_ms":10.352801997214556}; Complete upstream HTTP/SSE/TCP including server text; five uninstrumented repeats including initial promotion. B16 had 35 of 80 streams with exact IDs/text; all other shapes were exact. The split-K change was not kept in the code. Raw `/workspaces/modelos/jobs/perfaudit-splitk-native-pair-perf-20261107-r5/client-done.json`.

- `perfaudit-20261107-restored-B16-exact`: {"qualified":true,"exact_streams":16,"token_gate":"2048/2048","requests":1,"observed_single_cold_gate_request_ms":449.34431795263663,"latency_population":null}; One complete HTTP/SSE B16 128/128 correctness request after rollback, including first model promotion; not a repeated/warmed latency population or a regression/speedup pair. Raw `/workspaces/modelos/jobs/perfaudit-restore-dispatch-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-fp32-components-B4-output`: {"kind":"output","shape":[4,1024,2048],"parts":16,"tile_columns":64,"partial_dtype":"float32","weight_rotations":28,"elements":114688,"mismatches":118,"finite":true,"exact_bf16":false,"max_absolute_difference":0.5,"canonical_device":{"device_ms_median":0.012161143124103546,"device_ms_min":0.012094857437270028,"device_ms_max":0.012185142508574895,"device_ms_samples":[0.01216685665505273,0.012129142880439758,0.012185142508574895,0.012161143124103546,0.012094857437270028]},"device_ms_median":0.004981714167765209,"device_ms_min":0.0049805715680122375,"device_ms_max":0.005082285829952785,"programs":[{"file":"/workspaces/modelos/jobs/perfaudit-precision-splitk-gpu-20261107-r1/native-cuda/data/linear-check/precision-programs/B4-output-P16-N64-partial.cubin","entry":"partial_f32","bytes":47848,"parameters":[0,8,8,8,16,8,24,4,28,4,32,4,40,8,48,8],"registers":162,"static_shared":0,"dynamic_shared":10240,"num_warps":4,"handle_api":"cuFunc"},{"file":"/workspaces/modelos/jobs/perfaudit-precision-splitk-gpu-20261107-r1/native-cuda/data/linear-check/precision-programs/B4-output-P16-N64-reduce.cubin","entry":"reduce_f32","bytes":15792,"parameters":[0,8,8,8,16,4,24,8,32,8],"registers":40,"static_shared":0,"dynamic_shared":0,"num_warps":4,"handle_api":"cuFunc"}],"device_ms_samples":[0.005082285829952785,0.005011428679738726,0.0049805715680122375,0.0049805715680122375,0.004981714167765209]}; Random BF16 CUDA component;28 distinct layer weights; five graph device samples; intermediate mismatches retained. Source FP32 partials and final BF16 rounding, no native/full-model serving qualification. Raw `/workspaces/modelos/jobs/perfaudit-precision-splitk-gpu-20261107-r1/native-cuda/data/linear-check/precision-candidates.json`.

- `perfaudit-20261107-fp32-components-B4-down`: {"kind":"down","shape":[4,1024,3072],"parts":16,"tile_columns":64,"partial_dtype":"float32","weight_rotations":28,"elements":114688,"mismatches":48263,"finite":true,"exact_bf16":false,"max_absolute_difference":1.0,"canonical_device":{"device_ms_median":0.007081143025841031,"device_ms_min":0.007051428513867515,"device_ms_max":0.007123428796018873,"device_ms_samples":[0.007123428796018873,0.007077714162213462,0.007081143025841031,0.007051428513867515,0.0070982857474258965]},"device_ms_median":0.006347428475107465,"device_ms_min":0.0063188570950712475,"device_ms_max":0.006424000220639365,"programs":[{"file":"/workspaces/modelos/jobs/perfaudit-precision-splitk-gpu-20261107-r1/native-cuda/data/linear-check/precision-programs/B4-down-P16-N64-partial.cubin","entry":"partial_f32","bytes":47848,"parameters":[0,8,8,8,16,8,24,4,28,4,32,4,40,8,48,8],"registers":162,"static_shared":0,"dynamic_shared":10240,"num_warps":4,"handle_api":"cuFunc"},{"file":"/workspaces/modelos/jobs/perfaudit-precision-splitk-gpu-20261107-r1/native-cuda/data/linear-check/precision-programs/B4-down-P16-N64-reduce.cubin","entry":"reduce_f32","bytes":15792,"parameters":[0,8,8,8,16,4,24,8,32,8],"registers":40,"static_shared":0,"dynamic_shared":0,"num_warps":4,"handle_api":"cuFunc"}],"device_ms_samples":[0.006397714040109089,0.006347428475107465,0.006424000220639365,0.0063188570950712475,0.006341714411973953]}; Random BF16 CUDA component;28 distinct layer weights; five graph device samples; intermediate mismatches retained. Source FP32 partials and final BF16 rounding, no native/full-model serving qualification. Raw `/workspaces/modelos/jobs/perfaudit-precision-splitk-gpu-20261107-r1/native-cuda/data/linear-check/precision-candidates.json`.

- `perfaudit-20261107-fp32-components-B16-output`: {"kind":"output","shape":[16,1024,2048],"parts":16,"tile_columns":64,"partial_dtype":"float32","weight_rotations":28,"elements":458752,"mismatches":482,"finite":true,"exact_bf16":false,"max_absolute_difference":0.5,"canonical_device":{"device_ms_median":0.012152000197342463,"device_ms_min":0.01209257117339543,"device_ms_max":0.012188571904386793,"device_ms_samples":[0.012188571904386793,0.01209257117339543,0.012157714792660304,0.012152000197342463,0.012146285602024623]},"device_ms_median":0.005059428513050079,"device_ms_min":0.0050034283527306146,"device_ms_max":0.00513485712664468,"programs":[{"file":"/workspaces/modelos/jobs/perfaudit-precision-splitk-gpu-20261107-r1/native-cuda/data/linear-check/precision-programs/B16-output-P16-N64-partial.cubin","entry":"partial_f32","bytes":47848,"parameters":[0,8,8,8,16,8,24,4,28,4,32,4,40,8,48,8],"registers":162,"static_shared":0,"dynamic_shared":10240,"num_warps":4,"handle_api":"cuFunc"},{"file":"/workspaces/modelos/jobs/perfaudit-precision-splitk-gpu-20261107-r1/native-cuda/data/linear-check/precision-programs/B16-output-P16-N64-reduce.cubin","entry":"reduce_f32","bytes":15792,"parameters":[0,8,8,8,16,4,24,8,32,8],"registers":40,"static_shared":0,"dynamic_shared":0,"num_warps":4,"handle_api":"cuFunc"}],"device_ms_samples":[0.00513485712664468,0.0050034283527306146,0.005075428634881973,0.005059428513050079,0.005058285913297108]}; Random BF16 CUDA component;28 distinct layer weights; five graph device samples; intermediate mismatches retained. Source FP32 partials and final BF16 rounding, no native/full-model serving qualification. Raw `/workspaces/modelos/jobs/perfaudit-precision-splitk-gpu-20261107-r1/native-cuda/data/linear-check/precision-candidates.json`.

- `perfaudit-20261107-fp32-components-B16-down`: {"kind":"down","shape":[16,1024,3072],"parts":16,"tile_columns":64,"partial_dtype":"float32","weight_rotations":28,"elements":458752,"mismatches":760,"finite":true,"exact_bf16":false,"max_absolute_difference":1.0,"canonical_device":{"device_ms_median":0.017441142882619585,"device_ms_min":0.017428571624415263,"device_ms_max":0.017482286053044454,"device_ms_samples":[0.017428571624415263,0.017441142882619585,0.017435428287301744,0.017482286053044454,0.01744799954550607]},"device_ms_median":0.006419428757258824,"device_ms_min":0.006377142987080983,"device_ms_max":0.00647885724902153,"programs":[{"file":"/workspaces/modelos/jobs/perfaudit-precision-splitk-gpu-20261107-r1/native-cuda/data/linear-check/precision-programs/B16-down-P16-N64-partial.cubin","entry":"partial_f32","bytes":47848,"parameters":[0,8,8,8,16,8,24,4,28,4,32,4,40,8,48,8],"registers":162,"static_shared":0,"dynamic_shared":10240,"num_warps":4,"handle_api":"cuFunc"},{"file":"/workspaces/modelos/jobs/perfaudit-precision-splitk-gpu-20261107-r1/native-cuda/data/linear-check/precision-programs/B16-down-P16-N64-reduce.cubin","entry":"reduce_f32","bytes":15792,"parameters":[0,8,8,8,16,4,24,8,32,8],"registers":40,"static_shared":0,"dynamic_shared":0,"num_warps":4,"handle_api":"cuFunc"}],"device_ms_samples":[0.006398857172046389,0.00647885724902153,0.006419428757258824,0.006377142987080983,0.006451428468738284]}; Random BF16 CUDA component;28 distinct layer weights; five graph device samples; intermediate mismatches retained. Source FP32 partials and final BF16 rounding, no native/full-model serving qualification. Raw `/workspaces/modelos/jobs/perfaudit-precision-splitk-gpu-20261107-r1/native-cuda/data/linear-check/precision-candidates.json`.

- `perfaudit-20261107-fp32-trial-128-128-B1`: 185.769715 ms [185.679676,319.685662], five full HTTP/SSE requests; exact streams 5/5; exact; raw `/workspaces/modelos/jobs/perfaudit-fp32-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-fp32-trial-128-128-B4`: 237.816465 ms [237.641480,238.115140], five full HTTP/SSE requests; exact streams 20/20; exact; raw `/workspaces/modelos/jobs/perfaudit-fp32-native-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-fp32-trial-128-128-B16`: 240.098720 ms [240.016466,241.081455], five full HTTP/SSE requests; exact streams 35/80; FP32 dispatch not kept in the code; raw `/workspaces/modelos/jobs/perfaudit-fp32-native-pair-perf-20261107-r1/client-done.json`.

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

- `perfaudit-20261107-pristine-qmd-128-128-B1`: 185.850086 ms [185.282482,323.136836], all 5 streams exact/five full HTTP/SSE requests; before 216.077454 ms, overlapping ranges/no attributed gain; pristine-QMD storage not kept in the code; raw `/workspaces/modelos/jobs/perfaudit-pristine-qmd-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-pristine-qmd-128-128-B4`: 204.149317 ms [203.827673,204.747274], all 20 streams exact/five full HTTP/SSE requests; before 204.659637 ms, overlapping ranges/no attributed gain; pristine-QMD storage not kept in the code; raw `/workspaces/modelos/jobs/perfaudit-pristine-qmd-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-pristine-qmd-128-128-B16`: 233.976533 ms [233.807499,235.203334], all 80 streams exact/five full HTTP/SSE requests; before 234.405767 ms, overlapping ranges/no attributed gain; pristine-QMD storage not kept in the code; raw `/workspaces/modelos/jobs/perfaudit-pristine-qmd-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-pristine-qmd-128-128-B32`: 294.085960 ms [293.799058,295.188783], all 160 streams exact/five full HTTP/SSE requests; before 294.496207 ms, overlapping ranges/no attributed gain; pristine-QMD storage not kept in the code; raw `/workspaces/modelos/jobs/perfaudit-pristine-qmd-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-pristine-qmd-128-128-B64`: 388.503380 ms [386.434099,397.745386], all 320 streams exact/five full HTTP/SSE requests; before 388.284773 ms, overlapping ranges/no attributed gain; pristine-QMD storage not kept in the code; raw `/workspaces/modelos/jobs/perfaudit-pristine-qmd-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-pristine-qmd-64-1-B1`: 2.816966 ms [2.350975,3.831906], all 5 streams exact/five full HTTP/SSE requests; before 2.387949 ms, overlapping ranges/no attributed gain; pristine-QMD storage not kept in the code; raw `/workspaces/modelos/jobs/perfaudit-pristine-qmd-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-pristine-qmd-512-1-B1`: 5.738916 ms [5.692202,6.358527], all 5 streams exact/five full HTTP/SSE requests; before 5.894790 ms, overlapping ranges/no attributed gain; pristine-QMD storage not kept in the code; raw `/workspaces/modelos/jobs/perfaudit-pristine-qmd-pair-perf-20261107-r1/client-done.json`.

- `perfaudit-20261107-pristine-qmd-1024-1-B1`: 9.908518 ms [9.751621,10.368283], all 5 streams exact/five full HTTP/SSE requests; before 9.798499 ms, overlapping ranges/no attributed gain; pristine-QMD storage not kept in the code; raw `/workspaces/modelos/jobs/perfaudit-pristine-qmd-pair-perf-20261107-r1/client-done.json`.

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

- `perfaudit-20261108-cosine-native-128-128-B1`: 179.353496 [179.178992,315.632902] ms, five full HTTP/SSE samples; unfused 216.077454 ms, delta -16.996%, captured gap +5.490%; 5/5 complete and ID/text match; raw `/workspaces/modelos/jobs/perfaudit-cosine-native-pair-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-cosine-native-128-128-B4`: 196.724382 [196.499307,197.288850] ms, five full HTTP/SSE samples; unfused 204.659637 ms, delta -3.877%, captured gap +8.829%; 20/20 complete and ID/text match; raw `/workspaces/modelos/jobs/perfaudit-cosine-native-pair-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-cosine-native-128-128-B16`: 225.845051 [225.572367,226.936660] ms, five full HTTP/SSE samples; unfused 234.405767 ms, delta -3.652%, captured gap +8.916%; 80/80 complete and ID/text match; raw `/workspaces/modelos/jobs/perfaudit-cosine-native-pair-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-cosine-native-128-128-B32`: 285.727398 [285.497484,286.577080] ms, five full HTTP/SSE samples; unfused 294.496207 ms, delta -2.978%, captured gap +8.039%; 160/160 complete and ID/text match; raw `/workspaces/modelos/jobs/perfaudit-cosine-native-pair-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-cosine-native-128-128-B64`: 377.165227 [376.797509,388.276432] ms, five full HTTP/SSE samples; unfused 388.284773 ms, delta -2.864%, captured gap +6.848%; 320/320 complete and ID/text match; raw `/workspaces/modelos/jobs/perfaudit-cosine-native-pair-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-cosine-native-64-1-B1`: 2.407895 [2.330183,2.849327] ms, five full HTTP/SSE samples; unfused 2.387949 ms, delta +0.835%, captured gap +5.613%; 5/5 complete and ID/text match; raw `/workspaces/modelos/jobs/perfaudit-cosine-native-pair-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-cosine-native-512-1-B1`: 5.714652 [5.518455,9.775885] ms, five full HTTP/SSE samples; unfused 5.894790 ms, delta -3.056%, captured gap +13.570%; 5/5 complete and ID/text match; raw `/workspaces/modelos/jobs/perfaudit-cosine-native-pair-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-cosine-native-1024-1-B1`: 9.697820 [9.624997,10.354322] ms, five full HTTP/SSE samples; unfused 9.798499 ms, delta -1.027%, captured gap +6.513%; 5/5 complete and ID/text match; raw `/workspaces/modelos/jobs/perfaudit-cosine-native-pair-perf-20261108-r1/client-done.json`.

- `perfaudit-20261108-prefill-profile-captured-64-1-B1`: engine counters[4, 1, 0, 1646597, 0, 613, 11, 15653, 1643008, 1, 0, 0, 0, 0, 1643008, 0], max owner post13717 ns, ID/text match=True; one untimed profile, no minmax; raw `/workspaces/modelos/jobs/perfaudit-prefill-profile-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-prefill-profile-captured-512-1-B1`: engine counters[4, 1, 0, 4178552, 0, 599, 12, 10626, 4175680, 1, 0, 0, 0, 0, 4175680, 0], max owner post10759 ns, ID/text match=True; one untimed profile, no minmax; raw `/workspaces/modelos/jobs/perfaudit-prefill-profile-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-prefill-profile-captured-1024-1-B1`: engine counters[4, 1, 0, 7635552, 0, 1496, 15, 16740, 7633184, 1, 0, 0, 0, 0, 7633184, 0], max owner post15848 ns, ID/text match=True; one untimed profile, no minmax; raw `/workspaces/modelos/jobs/perfaudit-prefill-profile-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-prefill-profile-captured-128-128-B1`: engine counters[4, 1, 127, 1894310, 167759205, 35932, 356529, 734497, 169303040, 128, 2040, 193032, 127, 0, 1891136, 167411904], max owner post14170 ns, ID/text match=True; one untimed profile, no minmax; raw `/workspaces/modelos/jobs/perfaudit-prefill-profile-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-prefill-profile-captured-128-128-B16`: engine counters[4, 1, 127, 11722703, 192155762, 193869, 345794, 736904, 203494400, 128, 2928120, 193032, 2032, 0, 11720544, 191773856], max owner post25488 ns, ID/text match=True; one untimed profile, no minmax; raw `/workspaces/modelos/jobs/perfaudit-prefill-profile-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-prefill-profile-captured-128-128-B64`: engine counters[4, 1, 127, 41831490, 297180586, 718383, 367973, 877352, 338627200, 128, 12291576, 193032, 8128, 0, 41832832, 296794368], max owner post60060 ns, ID/text match=True; one untimed profile, no minmax; raw `/workspaces/modelos/jobs/perfaudit-prefill-profile-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-prefill-profile-native-64-1-B1`: engine counters[7, 1848480, 1, 2607, 171703, 129205, 3375, 106000, 0, 0, 313, 1210660, 66, 1, 1845664, 0], max owner post813121 ns, ID/text match=True; one untimed profile, no minmax; raw `/workspaces/modelos/jobs/perfaudit-prefill-profile-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-prefill-profile-native-512-1-B1`: engine counters[7, 4749383, 1, 4686, 140961, 106351, 3329, 351210, 0, 0, 257, 1194532, 66, 1, 4746432, 0], max owner post781484 ns, ID/text match=True; one untimed profile, no minmax; raw `/workspaces/modelos/jobs/perfaudit-prefill-profile-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-prefill-profile-native-1024-1-B1`: engine counters[7, 8393050, 1, 3619, 140174, 105772, 3288, 651835, 0, 0, 257, 1208868, 66, 1, 8391200, 0], max owner post775040 ns, ID/text match=True; one untimed profile, no minmax; raw `/workspaces/modelos/jobs/perfaudit-prefill-profile-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-prefill-profile-native-128-128-B1`: engine counters[7, 178146097, 128, 192718, 588899, 322956, 416732, 8488477, 0, 0, 36635, 21061092, 1463, 128, 177778208, 0], max owner post793482 ns, ID/text match=True; one untimed profile, no minmax; raw `/workspaces/modelos/jobs/perfaudit-prefill-profile-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-prefill-profile-native-128-128-B16`: engine counters[7, 221368783, 128, 399794, 563081, 311471, 414741, 11470187, 0, 0, 36579, 24120896, 1224, 128, 220993728, 0], max owner post799926 ns, ID/text match=True; one untimed profile, no minmax; raw `/workspaces/modelos/jobs/perfaudit-prefill-profile-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-prefill-profile-native-128-128-B64`: engine counters[7, 364684635, 128, 1110314, 631958, 343449, 415943, 22000727, 0, 0, 43691, 37669120, 1328, 128, 364312128, 0], max owner post848493 ns, ID/text match=True; one untimed profile, no minmax; raw `/workspaces/modelos/jobs/perfaudit-prefill-profile-perf-20261108-r1/client-done.json`.

- `perfaudit-20261108-quiet-step-128-128-B1`: 185.871113 ms [179.943872,315.200541], five HTTP/SSE samples; before 179.353496ms, overlapping ranges; complete and ID/text match5/5; raw `/workspaces/modelos/jobs/perfaudit-quiet-step-pair-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-quiet-step-128-128-B4`: 196.811715 ms [196.515528,197.422942], five HTTP/SSE samples; before 196.724382ms, overlapping ranges; complete and ID/text match20/20; raw `/workspaces/modelos/jobs/perfaudit-quiet-step-pair-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-quiet-step-128-128-B16`: 226.129500 ms [225.895998,227.056115], five HTTP/SSE samples; before 225.845051ms, overlapping ranges; complete and ID/text match80/80; raw `/workspaces/modelos/jobs/perfaudit-quiet-step-pair-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-quiet-step-128-128-B32`: 286.237275 ms [285.621751,287.701370], five HTTP/SSE samples; before 285.727398ms, overlapping ranges; complete and ID/text match160/160; raw `/workspaces/modelos/jobs/perfaudit-quiet-step-pair-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-quiet-step-128-128-B64`: 378.384835 ms [377.309428,387.512387], five HTTP/SSE samples; before 377.165227ms, overlapping ranges; complete and ID/text match320/320; raw `/workspaces/modelos/jobs/perfaudit-quiet-step-pair-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-quiet-step-64-1-B1`: 2.388017 ms [2.252766,3.539675], five HTTP/SSE samples; before 2.407895ms, overlapping ranges; complete and ID/text match5/5; raw `/workspaces/modelos/jobs/perfaudit-quiet-step-pair-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-quiet-step-512-1-B1`: 5.740412 ms [5.558671,6.145848], five HTTP/SSE samples; before 5.714652ms, overlapping ranges; complete and ID/text match5/5; raw `/workspaces/modelos/jobs/perfaudit-quiet-step-pair-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-quiet-step-1024-1-B1`: 9.944437 ms [9.503344,10.230100], five HTTP/SSE samples; before 9.697820ms, overlapping ranges; complete and ID/text match5/5; raw `/workspaces/modelos/jobs/perfaudit-quiet-step-pair-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-quiet-step-profile-64-1-B1`: owner CORE_POST 852077→845578 ns (-0.763%), one untimed profile, no minmax; not task-clock CPU seconds; raw `/workspaces/modelos/jobs/perfaudit-quiet-step-pair-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-quiet-step-profile-512-1-B1`: owner CORE_POST 906996→889843 ns (-1.891%), one untimed profile, no minmax; not task-clock CPU seconds; raw `/workspaces/modelos/jobs/perfaudit-quiet-step-pair-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-quiet-step-profile-1024-1-B1`: owner CORE_POST 997046→993869 ns (-0.319%), one untimed profile, no minmax; not task-clock CPU seconds; raw `/workspaces/modelos/jobs/perfaudit-quiet-step-pair-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-quiet-step-profile-128-128-B1`: owner CORE_POST 79823499→5666744 ns (-92.901%), one untimed profile, no minmax; not task-clock CPU seconds; raw `/workspaces/modelos/jobs/perfaudit-quiet-step-pair-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-quiet-step-profile-128-128-B16`: owner CORE_POST 83425904→6754442 ns (-91.904%), one untimed profile, no minmax; not task-clock CPU seconds; raw `/workspaces/modelos/jobs/perfaudit-quiet-step-pair-perf-20261108-r1/client-done.json`.
- `perfaudit-20261108-quiet-step-profile-128-128-B64`: owner CORE_POST 88118727→10148052 ns (-88.484%), one untimed profile, no minmax; not task-clock CPU seconds; raw `/workspaces/modelos/jobs/perfaudit-quiet-step-pair-perf-20261108-r1/client-done.json`.

- `perfaudit-20261108-gateup512-canonical_forward-s0`: 49.641141 us [49.610287,49.770287], five CUDA component samples; BF16 changes0/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm-s1`: 114.034287 us [113.966857,114.082285], five CUDA component samples; BF16 changes0/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm-s4`: 137.538288 us [137.508571,137.609141], five CUDA component samples; BF16 changes35436083/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm-s8`: 167.808005 us [167.614852,167.855995], five CUDA component samples; BF16 changes36458467/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm_w32_k128-s1`: 65.037715 us [64.982857,65.056000], five CUDA component samples; BF16 changes0/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm_w32_k128-s4`: 88.878853 us [88.799996,88.954287], five CUDA component samples; BF16 changes35436083/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm_w32_k128-s8`: 116.223999 us [116.073140,116.268575], five CUDA component samples; BF16 changes36458467/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm_w32_k64-s1`: 62.920000 us [62.688002,62.990857], five CUDA component samples; BF16 changes0/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm_w32_k64-s4`: 78.426284 us [78.362286,78.516568], five CUDA component samples; BF16 changes35436083/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm_w32_k64-s8`: 87.585143 us [87.496000,87.737143], five CUDA component samples; BF16 changes36458467/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-prefill_qkv_gemm-s1`: 51.785141 us [51.754287,51.820572], five CUDA component samples; BF16 changes0/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-prefill_qkv_gemm-s4`: 55.013716 us [54.964572,55.059429], five CUDA component samples; BF16 changes35436083/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-prefill_qkv_gemm-s8`: 64.092572 us [64.002284,64.202287], five CUDA component samples; BF16 changes36458467/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-prefill_output_gemm-s1`: 38.526859 us [38.489142,39.024000], five CUDA component samples; BF16 changes0/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-prefill_output_gemm-s4`: 67.625144 us [67.522287,67.736000], five CUDA component samples; BF16 changes35436083/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-prefill_output_gemm-s8`: 86.658282 us [86.604570,86.818286], five CUDA component samples; BF16 changes36458467/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-prefill_gate_up_gemm-s1`: 49.678858 us [49.630859,49.699430], five CUDA component samples; BF16 changes0/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-prefill_gate_up_gemm-s4`: 59.225142 us [59.108572,59.235428], five CUDA component samples; BF16 changes35436083/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-prefill_gate_up_gemm-s8`: 63.584000 us [63.531429,63.693715], five CUDA component samples; BF16 changes36458467/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-prefill_down_gemm-s1`: 40.414857 us [40.375999,40.466287], five CUDA component samples; BF16 changes0/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-prefill_down_gemm-s4`: 70.977143 us [70.886859,71.019428], five CUDA component samples; BF16 changes35436083/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-prefill_down_gemm-s8`: 88.744002 us [88.678854,88.821718], five CUDA component samples; BF16 changes36458467/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm_t64_k32_s6-s1`: 35.554286 us [35.434287,35.657142], five CUDA component samples; BF16 changes0/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm_t64_k32_s6-s4`: 48.947428 us [48.843431,48.977141], five CUDA component samples; BF16 changes35436083/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm_t64_k32_s6-s8`: 59.553142 us [59.540570,59.587428], five CUDA component samples; BF16 changes36458467/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm_t128x64_k64-s1`: 41.434284 us [41.414857,41.474287], five CUDA component samples; BF16 changes0/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm_t128x64_k64-s4`: 57.755428 us [57.721142,57.818285], five CUDA component samples; BF16 changes35436083/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm_t128x64_k64-s8`: 73.880000 us [73.788575,73.933712], five CUDA component samples; BF16 changes36458467/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm_t128x64_k32-s1`: 40.711999 us [40.674286,40.777143], five CUDA component samples; BF16 changes0/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm_t128x64_k32-s4`: 56.876570 us [56.785145,56.966858], five CUDA component samples; BF16 changes35436083/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm_t128x64_k32-s8`: 70.993142 us [70.882286,71.103999], five CUDA component samples; BF16 changes36458467/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm_t64x128_k64-s1`: 41.435429 us [41.403430,41.496000], five CUDA component samples; BF16 changes0/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm_t64x128_k64-s4`: 58.448000 us [58.445713,58.547429], five CUDA component samples; BF16 changes35436083/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm_t64x128_k64-s8`: 76.010287 us [75.933712,76.014859], five CUDA component samples; BF16 changes36458467/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm_t128x256_k32-s1`: 49.596569 us [49.529144,49.682285], five CUDA component samples; BF16 changes0/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm_t128x256_k32-s4`: 59.061715 us [58.955427,59.139431], five CUDA component samples; BF16 changes35436083/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm_t128x256_k32-s8`: 64.019429 us [63.940572,64.126858], five CUDA component samples; BF16 changes36458467/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm_t64x256_k32-s1`: 52.296000 us [52.228570,52.353144], five CUDA component samples; BF16 changes0/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm_t64x256_k32-s4`: 55.210284 us [55.161144,55.272000], five CUDA component samples; BF16 changes35436083/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.
- `perfaudit-20261108-gateup512-gemm_t64x256_k32-s8`: 65.915427 us [65.901714,66.075427], five CUDA component samples; BF16 changes36458467/88080384; raw `/workspaces/modelos/jobs/perfaudit-gateup512-gpu-20261108-r2/native-cuda/data/linear-check/matrix-candidates.json`.

- `perfaudit-20261108-gateup512-native-128-128-B1`: 180.227227 [179.893765,314.564057] ms, five HTTP/SSE samples; before185.871113ms, delta-3.036%, captured gap+6.004%; complete/ID/text match5/5; raw `/workspaces/modelos/jobs/perfaudit-gateup512-pair-perf-20261108-r2/client-done.json`.
- `perfaudit-20261108-gateup512-native-128-128-B4`: 196.339600 [196.203199,196.764605] ms, five HTTP/SSE samples; before196.811715ms, delta-0.240%, captured gap+8.616%; complete/ID/text match20/20; raw `/workspaces/modelos/jobs/perfaudit-gateup512-pair-perf-20261108-r2/client-done.json`.
- `perfaudit-20261108-gateup512-native-128-128-B16`: 226.044359 [225.750347,227.670394] ms, five HTTP/SSE samples; before226.129500ms, delta-0.038%, captured gap+9.012%; complete/ID/text match80/80; raw `/workspaces/modelos/jobs/perfaudit-gateup512-pair-perf-20261108-r2/client-done.json`.
- `perfaudit-20261108-gateup512-native-128-128-B32`: 285.531872 [285.490961,286.648389] ms, five HTTP/SSE samples; before286.237275ms, delta-0.246%, captured gap+7.965%; complete/ID/text match160/160; raw `/workspaces/modelos/jobs/perfaudit-gateup512-pair-perf-20261108-r2/client-done.json`.
- `perfaudit-20261108-gateup512-native-128-128-B64`: 377.898039 [376.866462,389.543217] ms, five HTTP/SSE samples; before378.384835ms, delta-0.129%, captured gap+7.055%; complete/ID/text match320/320; raw `/workspaces/modelos/jobs/perfaudit-gateup512-pair-perf-20261108-r2/client-done.json`.
- `perfaudit-20261108-gateup512-native-64-1-B1`: 2.286879 [2.235262,2.786029] ms, five HTTP/SSE samples; before2.388017ms, delta-4.235%, captured gap+0.305%; complete/ID/text match5/5; raw `/workspaces/modelos/jobs/perfaudit-gateup512-pair-perf-20261108-r2/client-done.json`.
- `perfaudit-20261108-gateup512-native-512-1-B1`: 5.186871 [5.105299,5.747587] ms, five HTTP/SSE samples; before5.740412ms, delta-9.643%, captured gap+3.081%; complete/ID/text match5/5; raw `/workspaces/modelos/jobs/perfaudit-gateup512-pair-perf-20261108-r2/client-done.json`.
- `perfaudit-20261108-gateup512-native-1024-1-B1`: 9.753677 [9.607293,10.202441] ms, five HTTP/SSE samples; before9.944437ms, delta-1.918%, captured gap+7.126%; complete/ID/text match5/5; raw `/workspaces/modelos/jobs/perfaudit-gateup512-pair-perf-20261108-r2/client-done.json`.
- `perfaudit-20261108-gateup512-profile-64-1-B1`: engine device total1841504ns, before1844256ns; one untimed profile, no minmax, compared outputs match=True; raw `/workspaces/modelos/jobs/perfaudit-gateup512-pair-perf-20261108-r2/client-done.json`.
- `perfaudit-20261108-gateup512-profile-512-1-B1`: engine device total4359392ns, before4762464ns; one untimed profile, no minmax, compared outputs match=True; raw `/workspaces/modelos/jobs/perfaudit-gateup512-pair-perf-20261108-r2/client-done.json`.
- `perfaudit-20261108-gateup512-profile-1024-1-B1`: engine device total8440544ns, before8440640ns; one untimed profile, no minmax, compared outputs match=True; raw `/workspaces/modelos/jobs/perfaudit-gateup512-pair-perf-20261108-r2/client-done.json`.
- `perfaudit-20261108-gateup512-profile-128-128-B1`: engine device total177978784ns, before178079872ns; one untimed profile, no minmax, compared outputs match=True; raw `/workspaces/modelos/jobs/perfaudit-gateup512-pair-perf-20261108-r2/client-done.json`.
- `perfaudit-20261108-gateup512-profile-128-128-B16`: engine device total221365184ns, before221464608ns; one untimed profile, no minmax, compared outputs match=True; raw `/workspaces/modelos/jobs/perfaudit-gateup512-pair-perf-20261108-r2/client-done.json`.
- `perfaudit-20261108-gateup512-profile-128-128-B64`: engine device total364498272ns, before364611808ns; one untimed profile, no minmax, compared outputs match=True; raw `/workspaces/modelos/jobs/perfaudit-gateup512-pair-perf-20261108-r2/client-done.json`.

- `perfaudit-20261108-vllm-closed-128-128-B1`: 209.549 [209.228,209.868] ms, five HTTP/SSE samples; 5/5 complete, same-engine exact streams5/5, stock-SGLang token mismatch0.78125; raw `/workspaces/modelos/jobs/perfaudit-vllm-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-vllm-closed-128-128-B4`: 242.157 [241.017,249.163] ms, five HTTP/SSE samples; 20/20 complete, same-engine exact streams17/20, stock-SGLang token mismatch0.45859375; raw `/workspaces/modelos/jobs/perfaudit-vllm-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-vllm-closed-128-128-B16`: 320.437 [319.772,324.570] ms, five HTTP/SSE samples; 80/80 complete, same-engine exact streams45/80, stock-SGLang token mismatch0.40644531250000004; raw `/workspaces/modelos/jobs/perfaudit-vllm-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-vllm-closed-128-128-B32`: 315.924 [312.716,317.711] ms, five HTTP/SSE samples; 160/160 complete, same-engine exact streams134/160, stock-SGLang token mismatch0.376611328125; raw `/workspaces/modelos/jobs/perfaudit-vllm-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-vllm-closed-128-128-B64`: 386.434 [381.639,386.963] ms, five HTTP/SSE samples; 320/320 complete, same-engine exact streams271/320, stock-SGLang token mismatch0.4176025390625; raw `/workspaces/modelos/jobs/perfaudit-vllm-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-vllm-closed-64-1-B1`: 5.394 [4.686,5.725] ms, five HTTP/SSE samples; 5/5 complete, same-engine exact streams5/5, stock-SGLang token mismatch0.0; raw `/workspaces/modelos/jobs/perfaudit-vllm-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-vllm-closed-512-1-B1`: 8.426 [8.092,12.106] ms, five HTTP/SSE samples; 5/5 complete, same-engine exact streams5/5, stock-SGLang token mismatch0.0; raw `/workspaces/modelos/jobs/perfaudit-vllm-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-vllm-closed-1024-1-B1`: 12.655 [12.150,12.997] ms, five HTTP/SSE samples; 5/5 complete, same-engine exact streams5/5, stock-SGLang token mismatch0.0; raw `/workspaces/modelos/jobs/perfaudit-vllm-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-vllm-closed-2048-128-B1`: 238.646 [238.431,240.668] ms, five HTTP/SSE samples; 5/5 complete, same-engine exact streams5/5, stock-SGLang token mismatch0.0; raw `/workspaces/modelos/jobs/perfaudit-vllm-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-vllm-closed-2048-128-B16`: 829.954 [828.369,830.538] ms, five HTTP/SSE samples; 80/80 complete, same-engine exact streams44/80, stock-SGLang token mismatch0.38154296875000004; raw `/workspaces/modelos/jobs/perfaudit-vllm-closed-20261108-r1/client-done.json`.

- `perfaudit-20261108-trtllm-closed-128-128-B1`: 209.035 [206.180,218.515] ms, five complete HTTP/SSE samples; 5/5 complete; same-engine text mismatch 0.000000; stock-SGLang text mismatch 1.000000; token IDs unavailable. Raw `/workspaces/modelos/jobs/perfaudit-trtllm-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-trtllm-closed-128-128-B4`: 271.778 [268.706,279.009] ms, five complete HTTP/SSE samples; 20/20 complete; same-engine text mismatch 0.000000; stock-SGLang text mismatch 1.000000; token IDs unavailable. Raw `/workspaces/modelos/jobs/perfaudit-trtllm-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-trtllm-closed-128-128-B16`: 342.927 [336.690,351.769] ms, five complete HTTP/SSE samples; 80/80 complete; same-engine text mismatch 0.000000; stock-SGLang text mismatch 0.625000; token IDs unavailable. Raw `/workspaces/modelos/jobs/perfaudit-trtllm-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-trtllm-closed-128-128-B32`: 315.844 [312.592,317.424] ms, five complete HTTP/SSE samples; 160/160 complete; same-engine text mismatch 0.000000; stock-SGLang text mismatch 0.625000; token IDs unavailable. Raw `/workspaces/modelos/jobs/perfaudit-trtllm-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-trtllm-closed-128-128-B64`: 407.775 [396.669,410.819] ms, five complete HTTP/SSE samples; 320/320 complete; same-engine text mismatch 0.000000; stock-SGLang text mismatch 0.734375; token IDs unavailable. Raw `/workspaces/modelos/jobs/perfaudit-trtllm-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-trtllm-closed-64-1-B1`: 15.273 [12.720,24.342] ms, five complete HTTP/SSE samples; 5/5 complete; same-engine text mismatch 0.000000; stock-SGLang text mismatch 0.000000; token IDs unavailable. Raw `/workspaces/modelos/jobs/perfaudit-trtllm-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-trtllm-closed-512-1-B1`: 14.900 [14.089,21.629] ms, five complete HTTP/SSE samples; 5/5 complete; same-engine text mismatch 0.000000; stock-SGLang text mismatch 0.000000; token IDs unavailable. Raw `/workspaces/modelos/jobs/perfaudit-trtllm-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-trtllm-closed-1024-1-B1`: 19.789 [14.855,21.311] ms, five complete HTTP/SSE samples; 5/5 complete; same-engine text mismatch 0.000000; stock-SGLang text mismatch 0.000000; token IDs unavailable. Raw `/workspaces/modelos/jobs/perfaudit-trtllm-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-trtllm-closed-2048-128-B1`: 240.941 [238.709,244.923] ms, five complete HTTP/SSE samples; 5/5 complete; same-engine text mismatch 0.000000; stock-SGLang text mismatch 0.000000; token IDs unavailable. Raw `/workspaces/modelos/jobs/perfaudit-trtllm-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-trtllm-closed-2048-128-B16`: 797.893 [793.813,810.967] ms, five complete HTTP/SSE samples; 80/80 complete; same-engine text mismatch 0.000000; stock-SGLang text mismatch 0.562500; token IDs unavailable. Raw `/workspaces/modelos/jobs/perfaudit-trtllm-closed-20261108-r1/client-done.json`.

- `perfaudit-20261108-sglang-best-closed-128-128-B1`: 177.583 [177.345,177.748] ms, five HTTP/SSE samples, preset low; 5/5 complete, same-engine exact streams 5/5, stock-SGLang token mismatch 0.000000; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-low-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-sglang-best-closed-128-128-B4`: 186.507 [186.339,187.306] ms, five HTTP/SSE samples, preset low; 20/20 complete, same-engine exact streams 20/20, stock-SGLang token mismatch 0.552734; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-low-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-sglang-best-closed-128-128-B16`: 211.894 [211.661,213.186] ms, five HTTP/SSE samples, preset low; 80/80 complete, same-engine exact streams 80/80, stock-SGLang token mismatch 0.455078; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-low-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-sglang-best-closed-64-1-B1`: 5.661 [5.469,6.435] ms, five HTTP/SSE samples, preset low; 5/5 complete, same-engine exact streams 5/5, stock-SGLang token mismatch 0.000000; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-low-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-sglang-best-closed-512-1-B1`: 8.009 [7.479,8.337] ms, five HTTP/SSE samples, preset low; 5/5 complete, same-engine exact streams 5/5, stock-SGLang token mismatch 0.000000; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-low-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-sglang-best-closed-1024-1-B1`: 11.963 [11.658,12.046] ms, five HTTP/SSE samples, preset low; 5/5 complete, same-engine exact streams 5/5, stock-SGLang token mismatch 0.000000; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-low-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-sglang-best-closed-2048-128-B1`: 345.606 [344.850,346.102] ms, five HTTP/SSE samples, preset low; 5/5 complete, same-engine exact streams 5/5, stock-SGLang token mismatch 0.000000; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-low-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-sglang-best-closed-2048-128-B16`: 741.426 [740.895,743.948] ms, five HTTP/SSE samples, preset low; 80/80 complete, same-engine exact streams 80/80, stock-SGLang token mismatch 0.332031; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-low-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-sglang-best-closed-128-128-B32`: 273.767 [273.091,274.799] ms, five HTTP/SSE samples, preset high; 160/160 complete, same-engine exact streams 160/160, stock-SGLang token mismatch 0.436279; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-high-closed-20261108-r1/client-done.json`.
- `perfaudit-20261108-sglang-best-closed-128-128-B64`: 367.226 [367.026,367.906] ms, five HTTP/SSE samples, preset high; 320/320 complete, same-engine exact streams 320/320, stock-SGLang token mismatch 0.400635; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-high-closed-20261108-r1/client-done.json`.

- `perfaudit-20261108-stock-open-128-128-32`: 1904/1904 complete across3x20s; trace TTFT-P99 samples [15.599791, 15.888666, 46.520998] ms; TPOT-P99 [2.640483637795276, 2.6034778661417324, 3.857854149606299] ms; v2 CPU s/1000 output tokens [0.3365652901785713, 0.3629690048939636, 0.357809975767367]; dispatch P99.9 [11.303, 10.595, 532.039] us; raw `/workspaces/modelos/jobs/perfaudit-stock-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-stock-open-128-128-64`: 3793/3793 complete across3x20s; trace TTFT-P99 samples [18.818198, 17.250736, 17.07232] ms; TPOT-P99 [3.0030117007874013, 3.103470007874016, 2.9440803937007876] ms; v2 CPU s/1000 output tokens [0.20389304915514603, 0.21026465311004786, 0.2186489490703315]; dispatch P99.9 [11.664, 8.893, 11.284] us; raw `/workspaces/modelos/jobs/perfaudit-stock-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-stock-open-128-128-96`: 5793/5793 complete across3x20s; trace TTFT-P99 samples [428.111296, 408.985999, 778.029411] ms; TPOT-P99 [11.344157645669291, 11.66067868503937, 11.532349716535434] ms; v2 CPU s/1000 output tokens [0.16116048428645013, 0.16311589963598536, 0.16410705028512176]; dispatch P99.9 [38.075, 76.302, 54.606] us; raw `/workspaces/modelos/jobs/perfaudit-stock-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-stock-open-128-128-128`: 7763/7763 complete across3x20s; trace TTFT-P99 samples [6373.512522, 6286.013305, 6171.707564] ms; TPOT-P99 [10.955701267716535, 11.279437031496064, 10.977775622047243] ms; v2 CPU s/1000 output tokens [0.15760476878612723, 0.1580710955710957, 0.15673188126445634]; dispatch P99.9 [183.887, 393.489, 2801.897] us; raw `/workspaces/modelos/jobs/perfaudit-stock-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-stock-open-128-128-160`: 8398/9691 complete across3x20s; trace TTFT-P99 samples [None, None, None] ms; TPOT-P99 [11.16053988976378, 10.90114657480315, 10.767104078740157] ms; v2 CPU s/1000 output tokens [0.1593426800998575, 0.16176404393230104, 0.15760893681221136]; dispatch P99.9 [300.602, 271.832, 274.214] us; raw `/workspaces/modelos/jobs/perfaudit-stock-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-stock-open-128-128-192`: 8541/11627 complete across3x20s; trace TTFT-P99 samples [None, None, None] ms; TPOT-P99 [10.66686544094488, 10.793756818897638, 10.599096078740157] ms; v2 CPU s/1000 output tokens [0.15956155068880268, 0.1590954296322487, 0.1558162734212347]; dispatch P99.9 [285.932, 303.009, 295.735] us; raw `/workspaces/modelos/jobs/perfaudit-stock-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-stock-open-128-128-224`: 8702/13580 complete across3x20s; trace TTFT-P99 samples [None, None, None] ms; TPOT-P99 [10.572875866141732, 10.560145251968505, 10.372968440944883] ms; v2 CPU s/1000 output tokens [0.15835492227979292, 0.15552162465469577, 0.15474708004122317]; dispatch P99.9 [289.932, 294.494, 338.015] us; raw `/workspaces/modelos/jobs/perfaudit-stock-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-stock-open-mixed-32`: 1886/1886 complete across3x20s; trace TTFT-P99 samples [22.388955, 19.58334, 21.003056] ms; TPOT-P99 [2.6377389685039367, 2.631295653543307, 2.5928167952755907] ms; v2 CPU s/1000 output tokens [0.5265971172632421, 0.5599546405458751, 0.5919721047674433]; dispatch P99.9 [8.33, 10.97, 13.838] us; raw `/workspaces/modelos/jobs/perfaudit-stock-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-stock-open-mixed-64`: 3894/3894 complete across3x20s; trace TTFT-P99 samples [22.500838, 23.627036, 23.495678] ms; TPOT-P99 [3.3224313307086613, 3.5061309606299216, 3.303147692913386] ms; v2 CPU s/1000 output tokens [0.2973186486360891, 0.28639263985754454, 0.2867406742155604]; dispatch P99.9 [12.138, 12.012, 10.621] us; raw `/workspaces/modelos/jobs/perfaudit-stock-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-stock-open-mixed-96`: 5866/5866 complete across3x20s; trace TTFT-P99 samples [24.253479, 28.040346, 25.878297] ms; TPOT-P99 [4.775417779527559, 5.0131296456692915, 4.73312762992126] ms; v2 CPU s/1000 output tokens [0.22586578829971238, 0.22700037017749738, 0.22464236271342866]; dispatch P99.9 [12.583, 13.757, 16.88] us; raw `/workspaces/modelos/jobs/perfaudit-stock-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-stock-open-mixed-128`: 7751/7751 complete across3x20s; trace TTFT-P99 samples [2487.573593, 2315.972817, 2808.389569] ms; TPOT-P99 [14.373434952755904, 14.257917251968504, 15.176292118110236] ms; v2 CPU s/1000 output tokens [0.1893652756501355, 0.1877870845717371, 0.1934223226687391]; dispatch P99.9 [96.561, 85.782, 136.706] us; raw `/workspaces/modelos/jobs/perfaudit-stock-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-stock-open-mixed-160`: 9435/9608 complete across3x20s; trace TTFT-P99 samples [None, None, 6847.848995] ms; TPOT-P99 [14.501574133858266, 14.699996, 14.222424992125985] ms; v2 CPU s/1000 output tokens [0.18610421836228236, 0.19099282804029968, 0.1877707494728772]; dispatch P99.9 [254.264, 254.506, 226.238] us; raw `/workspaces/modelos/jobs/perfaudit-stock-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-stock-open-mixed-192`: 9588/11538 complete across3x20s; trace TTFT-P99 samples [None, None, None] ms; TPOT-P99 [13.80265698425197, 14.490269385826773, 14.071583724409448] ms; v2 CPU s/1000 output tokens [0.18295428541901848, 0.19342247642603078, 0.18478033784993808]; dispatch P99.9 [3848.397, 7928.195, 377.536] us; raw `/workspaces/modelos/jobs/perfaudit-stock-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-stock-open-mixed-224`: 9846/13440 complete across3x20s; trace TTFT-P99 samples [None, None, None] ms; TPOT-P99 [13.418145086614174, 14.041323732283464, 13.225557377952756] ms; v2 CPU s/1000 output tokens [0.1824042194711, 0.19845941291140617, 0.18893507380887875]; dispatch P99.9 [342.022, 307.564, 295.225] us; raw `/workspaces/modelos/jobs/perfaudit-stock-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-stock-slo-128-128`: {'interactive_slo_highest_all_three_tested_rps': 64, 'server_slo_highest_all_three_tested_rps': 96}; three-seed intersection, tested grid only; raw `/workspaces/modelos/jobs/perfaudit-stock-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-stock-slo-mixed`: {'interactive_slo_highest_all_three_tested_rps': 96, 'server_slo_highest_all_three_tested_rps': 96}; three-seed intersection, tested grid only; raw `/workspaces/modelos/jobs/perfaudit-stock-open-20261108-r1/client-done.json`.

- `perfaudit-20261108-compare-live-captured-B1`: 170.056318 [169.896050,173.066649] ms, 5/5 complete, 5 exact; raw `/workspaces/modelos/jobs/perf-pair-1794136969604768280-a/client-done.json`.
- `perfaudit-20261108-compare-live-captured-B64`: 357.602562 [354.931216,361.299324] ms, 320/320 complete, 320 exact; raw `/workspaces/modelos/jobs/perf-pair-1794136969604768280-a/client-done.json`.
- `perfaudit-20261108-compare-live-profile-captured-B1`: Step elapsed 169881500 ns, device 169494688 ns; raw `/workspaces/modelos/jobs/perf-pair-1794136969604768280-a/component-captured-B1.json`.
- `perfaudit-20261108-compare-live-profile-captured-B64`: Step elapsed 338922855 ns, device 338529536 ns; raw `/workspaces/modelos/jobs/perf-pair-1794136969604768280-a/component-captured-B64.json`.
- `perfaudit-20261108-compare-live-native-B1`: 179.596553 [179.500994,316.656540] ms, 5/5 complete, 5 exact; raw `/workspaces/modelos/jobs/perf-pair-1794137112251011099-b/client-done.json`.
- `perfaudit-20261108-compare-live-native-B64`: 382.538021 [380.114590,386.281565] ms, 320/320 complete, 320 exact; raw `/workspaces/modelos/jobs/perf-pair-1794137112251011099-b/client-done.json`.
- `perfaudit-20261108-compare-live-profile-native-B1`: Step elapsed 178334563 ns, device 177933600 ns; raw `/workspaces/modelos/jobs/perf-pair-1794137112251011099-b/component-native-B1.json`.
- `perfaudit-20261108-compare-live-profile-native-B64`: Step elapsed 364802002 ns, device 364389024 ns; raw `/workspaces/modelos/jobs/perf-pair-1794137112251011099-b/component-native-B64.json`.

- `perfaudit-20261108-common-captured-B1`: 170.537543 [169.954259,171.975917] ms, 5/5 complete and 5 exact; raw `/workspaces/modelos/jobs/perf-pair-1794139224462586228-a/client-done.json`.
- `perfaudit-20261108-common-captured-B64`: 353.170931 [352.263340,356.288924] ms, 320/320 complete and 320 exact; raw `/workspaces/modelos/jobs/perf-pair-1794139224462586228-a/client-done.json`.
- `perfaudit-20261108-common-captured-profile-B1`: 128 steps (1 prefill/127 decode), 128 valid device intervals/0 invalid, device 169392672 ns, unavailable compose remains null; raw `/workspaces/modelos/jobs/perf-pair-1794139224462586228-a/component-captured-B1.json`.
- `perfaudit-20261108-common-captured-profile-B64`: 128 steps (1 prefill/127 decode), 128 valid device intervals/0 invalid, device 338375872 ns, unavailable compose remains null; raw `/workspaces/modelos/jobs/perf-pair-1794139224462586228-a/component-captured-B64.json`.

- `perfaudit-20261108-common-counter-cpu-unit`:95 Python tests and canonical CPU-only guest pass at4548b5e2; raw `/workspaces/perfaudit/counters/unit-retirement/result.json` and `/workspaces/modelos/jobs/perfaudit-counters-host-cpu-20261108/done.json`; native GPU acceptance still blocked by shared failed stock-health marker.

- `perfaudit-20261108-fixture-helper-unit-initial`:95 Python tests attempted, one live-role plan-geometry error; no later stage ran. Raw `/workspaces/perfaudit/fixture-tools/unit/result.json`; core correction7f16caa6 is on main; retry pending.

- `perfaudit-20261108-fixture-helper-unit-recovery`:95-test attempt has one offload configured-root error and one obsolete admission-refusal expectation; no guest ran. Raw `/workspaces/perfaudit/fixture-tools/recovery/unit/result.json`; existing fixtures updated to current API.

- `perfaudit-20261108-common-native-B1`:128/128 B1 native 179.396844 [179.160297,318.783387]ms, +5.19% versus retained captured;5/5 streams complete+exact; raw `/workspaces/modelos/jobs/perf-pair-1794141817797196653-b/client-done.json`.
- `perfaudit-20261108-common-native-B64`:128/128 B64 native 380.749531 [377.107922,386.293074]ms, +7.81% versus retained captured;320/320 streams complete+exact; raw `/workspaces/modelos/jobs/perf-pair-1794141817797196653-b/client-done.json`.
- `perfaudit-20261108-common-native-profile-B1`:128 Steps/128 valid device intervals,0 invalid; device177667936ns, compose592731ns, submit418587ns, move0bytes; raw `/workspaces/modelos/jobs/perf-pair-1794141817797196653-b/component-native-B1.json`; overlapping elapsed scopes.
- `perfaudit-20261108-common-native-profile-B64`:128 Steps/128 valid device intervals,0 invalid; device363957248ns, compose642955ns, submit414794ns, move0bytes; raw `/workspaces/modelos/jobs/perf-pair-1794141817797196653-b/component-native-B64.json`; overlapping elapsed scopes.
- `perfaudit-20261108-fixture-common-profile-validation`:95 Python tests/build/CPU/GPU pass; unit268c1293, Imagecf961130, suite framework26f69682. Raw `/workspaces/perfaudit/fixture-tools/validation/end.json` and linked suite receipts.

- `perfaudit-20261108-vllm-open-128-128-32`:1904/1904complete; TTFTP99 per-trace median[min,max]12.824605[12.645374,12.929657]ms; TPOTP99 median2.404106ms; CPU0.225666[0.208682,0.230679]s/1000 output tokens; SLO interactive/server3/3;3/3; mismatch61.34%; raw `/workspaces/modelos/jobs/perfaudit-vllm-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-vllm-open-128-128-64`:3793/3793complete; TTFTP99 per-trace median[min,max]14.304691[13.238847,15.156924]ms; TPOTP99 median2.374233ms; CPU0.149350[0.148338,0.150440]s/1000 output tokens; SLO interactive/server3/3;3/3; mismatch62.43%; raw `/workspaces/modelos/jobs/perfaudit-vllm-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-vllm-open-128-128-96`:5793/5793complete; TTFTP99 per-trace median[min,max]17.327065[16.828147,17.737531]ms; TPOTP99 median2.620885ms; CPU0.116725[0.113673,0.117410]s/1000 output tokens; SLO interactive/server3/3;3/3; mismatch62.64%; raw `/workspaces/modelos/jobs/perfaudit-vllm-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-vllm-open-128-128-128`:7763/7763complete; TTFTP99 per-trace median[min,max]19.791860[19.766021,19.993561]ms; TPOTP99 median3.143830ms; CPU0.106485[0.105624,0.107881]s/1000 output tokens; SLO interactive/server3/3;3/3; mismatch63.09%; raw `/workspaces/modelos/jobs/perfaudit-vllm-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-vllm-open-128-128-160`:9691/9691complete; TTFTP99 per-trace median[min,max]25.211360[23.861954,25.905121]ms; TPOTP99 median4.505314ms; CPU0.096960[0.096455,0.100481]s/1000 output tokens; SLO interactive/server3/3;3/3; mismatch62.12%; raw `/workspaces/modelos/jobs/perfaudit-vllm-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-vllm-open-128-128-192`:11627/11627complete; TTFTP99 per-trace median[min,max]290.567978[273.418886,672.860221]ms; TPOTP99 median5.258228ms; CPU0.091822[0.088686,0.092393]s/1000 output tokens; SLO interactive/server2/3;3/3; mismatch62.65%; raw `/workspaces/modelos/jobs/perfaudit-vllm-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-vllm-open-128-128-224`:13580/13580complete; TTFTP99 per-trace median[min,max]3029.209234[2860.431452,3072.759057]ms; TPOTP99 median5.074534ms; CPU0.091201[0.089442,0.092831]s/1000 output tokens; SLO interactive/server0/3;0/3; mismatch62.20%; raw `/workspaces/modelos/jobs/perfaudit-vllm-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-vllm-open-mixed-32`:1886/1886complete; TTFTP99 per-trace median[min,max]18.161620[15.648671,18.841293]ms; TPOTP99 median2.286077ms; CPU0.367959[0.354260,0.370333]s/1000 output tokens; SLO interactive/server3/3;3/3; mismatch39.71%; raw `/workspaces/modelos/jobs/perfaudit-vllm-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-vllm-open-mixed-64`:3894/3894complete; TTFTP99 per-trace median[min,max]21.470538[20.367915,21.864844]ms; TPOTP99 median2.710872ms; CPU0.198691[0.195318,0.207816]s/1000 output tokens; SLO interactive/server3/3;3/3; mismatch39.93%; raw `/workspaces/modelos/jobs/perfaudit-vllm-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-vllm-open-mixed-96`:5866/5866complete; TTFTP99 per-trace median[min,max]22.140753[19.884043,23.577716]ms; TPOTP99 median2.783310ms; CPU0.163317[0.156811,0.167851]s/1000 output tokens; SLO interactive/server3/3;3/3; mismatch39.89%; raw `/workspaces/modelos/jobs/perfaudit-vllm-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-vllm-open-mixed-128`:7751/7751complete; TTFTP99 per-trace median[min,max]24.857906[23.919418,28.655739]ms; TPOTP99 median3.197644ms; CPU0.139804[0.133857,0.142618]s/1000 output tokens; SLO interactive/server3/3;3/3; mismatch41.30%; raw `/workspaces/modelos/jobs/perfaudit-vllm-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-vllm-open-mixed-160`:9608/9608complete; TTFTP99 per-trace median[min,max]30.997591[29.197894,34.497402]ms; TPOTP99 median4.429191ms; CPU0.132337[0.127172,0.132402]s/1000 output tokens; SLO interactive/server3/3;3/3; mismatch39.99%; raw `/workspaces/modelos/jobs/perfaudit-vllm-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-vllm-open-mixed-192`:11538/11538complete; TTFTP99 per-trace median[min,max]50.298586[39.930431,56.333490]ms; TPOTP99 median6.713711ms; CPU0.114111[0.114039,0.116562]s/1000 output tokens; SLO interactive/server3/3;3/3; mismatch40.34%; raw `/workspaces/modelos/jobs/perfaudit-vllm-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-vllm-open-mixed-224`:13440/13440complete; TTFTP99 per-trace median[min,max]1055.957668[1031.196648,1147.168284]ms; TPOTP99 median7.838961ms; CPU0.109731[0.108359,0.110295]s/1000 output tokens; SLO interactive/server0/3;3/3; mismatch40.49%; raw `/workspaces/modelos/jobs/perfaudit-vllm-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-vllm-slo-128-128`:highest all-three tested interactive/server rates160/192req/s; grid32..224, not interpolated saturation; raw `/workspaces/modelos/jobs/perfaudit-vllm-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-vllm-slo-mixed`:highest all-three tested interactive/server rates192/224req/s; grid32..224, not interpolated saturation; raw `/workspaces/modelos/jobs/perfaudit-vllm-open-20261108-r1/client-done.json`.

- `perfaudit-20261108-trtllm-open-128-128-32`:1904/1904complete; TTFTP99 per-trace median34.905052ms, TPOTP99 median3.088396ms; CPU0.461486s/1000 output tokens; SLO interactive/server3/3;3/3; final-text mismatch0.668592; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r1/client-done.json`; FD-limited before-run.
- `perfaudit-20261108-trtllm-open-128-128-64`:3793/3793complete; TTFTP99 per-trace median216.374983ms, TPOTP99 median8.899602ms; CPU0.263427s/1000 output tokens; SLO interactive/server3/3;3/3; final-text mismatch0.657791; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r1/client-done.json`; FD-limited before-run.
- `perfaudit-20261108-trtllm-open-128-128-96`:5793/5793complete; TTFTP99 per-trace median428.337455ms, TPOTP99 median11.522220ms; CPU0.205936s/1000 output tokens; SLO interactive/server3/3;3/3; final-text mismatch0.643190; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r1/client-done.json`; FD-limited before-run.
- `perfaudit-20261108-trtllm-open-128-128-128`:7763/7763complete; TTFTP99 per-trace median640.093877ms, TPOTP99 median10.041171ms; CPU0.187801s/1000 output tokens; SLO interactive/server0/3;3/3; final-text mismatch0.646142; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r1/client-done.json`; FD-limited before-run.
- `perfaudit-20261108-trtllm-open-128-128-160`:9691/9691complete; TTFTP99 per-trace median3333.264146ms, TPOTP99 median9.796622ms; CPU0.184430s/1000 output tokens; SLO interactive/server0/3;0/3; final-text mismatch0.642658; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r1/client-done.json`; FD-limited before-run.
- `perfaudit-20261108-trtllm-open-128-128-192`:2974/11627complete; TTFTP99 per-trace medianunavailable/censoredms, TPOTP99 medianunavailable/censoredms; CPUunavailable/censoreds/1000 output tokens; SLO interactive/server0/3;0/3; final-text mismatch0.653329; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r1/client-done.json`; FD-limited before-run.
- `perfaudit-20261108-trtllm-open-128-128-224`:0/13580complete; TTFTP99 per-trace medianunavailable/censoredms, TPOTP99 medianunavailable/censoredms; CPUunavailable/censoreds/1000 output tokens; SLO interactive/server0/3;0/3; final-text mismatchunavailable/censored; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r1/client-done.json`; FD-limited before-run.
- `perfaudit-20261108-trtllm-open-mixed-32`:1226/1886complete; TTFTP99 per-trace medianunavailable/censoredms, TPOTP99 medianunavailable/censoredms; CPUunavailable/censoreds/1000 output tokens; SLO interactive/server1/3;1/3; final-text mismatch0.416803; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r1/client-done.json`; FD-limited before-run.
- `perfaudit-20261108-trtllm-open-mixed-64`:3894/3894complete; TTFTP99 per-trace median44.302704ms, TPOTP99 median3.883004ms; CPU0.372846s/1000 output tokens; SLO interactive/server3/3;3/3; final-text mismatch0.425526; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r1/client-done.json`; FD-limited before-run.
- `perfaudit-20261108-trtllm-open-mixed-96`:5866/5866complete; TTFTP99 per-trace median338.049493ms, TPOTP99 median9.252545ms; CPU0.287649s/1000 output tokens; SLO interactive/server3/3;3/3; final-text mismatch0.418343; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r1/client-done.json`; FD-limited before-run.
- `perfaudit-20261108-trtllm-open-mixed-128`:7751/7751complete; TTFTP99 per-trace median421.564765ms, TPOTP99 median10.887613ms; CPU0.250677s/1000 output tokens; SLO interactive/server3/3;3/3; final-text mismatch0.416720; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r1/client-done.json`; FD-limited before-run.
- `perfaudit-20261108-trtllm-open-mixed-160`:9608/9608complete; TTFTP99 per-trace median479.655201ms, TPOTP99 median11.265878ms; CPU0.220140s/1000 output tokens; SLO interactive/server2/3;3/3; final-text mismatch0.414030; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r1/client-done.json`; FD-limited before-run.
- `perfaudit-20261108-trtllm-open-mixed-192`:11538/11538complete; TTFTP99 per-trace median1884.910139ms, TPOTP99 median10.905161ms; CPU0.211979s/1000 output tokens; SLO interactive/server0/3;2/3; final-text mismatch0.417143; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r1/client-done.json`; FD-limited before-run.
- `perfaudit-20261108-trtllm-open-mixed-224`:3418/13440complete; TTFTP99 per-trace medianunavailable/censoredms, TPOTP99 medianunavailable/censoredms; CPUunavailable/censoreds/1000 output tokens; SLO interactive/server0/3;0/3; final-text mismatch0.418958; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r1/client-done.json`; FD-limited before-run.
- `perfaudit-20261108-trtllm-slo-128-128`:highest tested all-three interactive/server96/128req/s; inherited-FD-limit confound retained; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-trtllm-slo-mixed`:highest tested all-three interactive/server128/160req/s; inherited-FD-limit confound retained; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r1/client-done.json`.

- `perfaudit-20261108-baseline-nofile-unit`:97 Python tests pass at022bb53e; raw `/workspaces/perfaudit/open-2026-11-08/unit-nofile/result.json`.
- `perfaudit-20261108-trtllm-nofile-startup`:actual guest nofile1024/4096 ->1048576/1048576 soft/hard; no requests measured because MPI stale-session Exists(-14) prevents readiness; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r2/guest/eval-boot.log`.

- `perfaudit-20261108-trtllm-isolated-startup`:0 measured requests; per-start MPI isolation works but its long temporary prefix exceeds Unix socket107-character capacity; nofile remains1048576/1048576. Raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r3/guest/eval-boot.log`.

- `perfaudit-20261108-trtllm-nofile-open-128-128-32`:1904/1904complete; TTFTP99 median[min,max]35.038710[34.361101,38.329070]ms; TPOTP99 median3.090862ms; CPU0.461808[0.432013,0.470917]s/1000output tokens; SLO interactive/server3/3;3/3; text mismatch64.29%; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r4/client-done.json`.
- `perfaudit-20261108-trtllm-nofile-open-128-128-64`:3793/3793complete; TTFTP99 median[min,max]167.160996[163.299608,311.368556]ms; TPOTP99 median9.752913ms; CPU0.268204[0.263657,0.284964]s/1000output tokens; SLO interactive/server3/3;3/3; text mismatch64.65%; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r4/client-done.json`.
- `perfaudit-20261108-trtllm-nofile-open-128-128-96`:5793/5793complete; TTFTP99 median[min,max]400.290774[365.746851,411.723440]ms; TPOTP99 median11.471807ms; CPU0.215240[0.213922,0.223065]s/1000output tokens; SLO interactive/server3/3;3/3; text mismatch64.70%; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r4/client-done.json`.
- `perfaudit-20261108-trtllm-nofile-open-128-128-128`:7763/7763complete; TTFTP99 median[min,max]1122.522156[858.551309,1275.982879]ms; TPOTP99 median10.359973ms; CPU0.193009[0.190062,0.195011]s/1000output tokens; SLO interactive/server0/3;3/3; text mismatch64.05%; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r4/client-done.json`.
- `perfaudit-20261108-trtllm-nofile-open-128-128-160`:9691/9691complete; TTFTP99 median[min,max]6969.530975[1200.372758,7141.937584]ms; TPOTP99 median11.228621ms; CPU0.201102[0.175973,0.207459]s/1000output tokens; SLO interactive/server0/3;1/3; text mismatch63.56%; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r4/client-done.json`.
- `perfaudit-20261108-trtllm-nofile-open-128-128-192`:11627/11627complete; TTFTP99 median[min,max]10040.137894[8781.038971,10895.370098]ms; TPOTP99 median10.557936ms; CPU0.192075[0.188953,0.198986]s/1000output tokens; SLO interactive/server0/3;0/3; text mismatch64.77%; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r4/client-done.json`.
- `perfaudit-20261108-trtllm-nofile-open-128-128-224`:13580/13580complete; TTFTP99 median[min,max]11851.215226[10632.162229,13725.028553]ms; TPOTP99 median10.636466ms; CPU0.173126[0.163323,0.182030]s/1000output tokens; SLO interactive/server0/3;0/3; text mismatch63.98%; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r4/client-done.json`.
- `perfaudit-20261108-trtllm-nofile-open-mixed-32`:1886/1886complete; TTFTP99 median[min,max]43.433180[43.376649,43.476526]ms; TPOTP99 median3.127060ms; CPU0.661427[0.634792,0.670327]s/1000output tokens; SLO interactive/server3/3;3/3; text mismatch41.09%; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r4/client-done.json`.
- `perfaudit-20261108-trtllm-nofile-open-mixed-64`:3894/3894complete; TTFTP99 median[min,max]68.210030[44.585607,95.880451]ms; TPOTP99 median8.941370ms; CPU0.376364[0.372459,0.392026]s/1000output tokens; SLO interactive/server3/3;3/3; text mismatch43.09%; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r4/client-done.json`.
- `perfaudit-20261108-trtllm-nofile-open-mixed-96`:5866/5866complete; TTFTP99 median[min,max]305.361329[195.318985,309.588720]ms; TPOTP99 median9.918313ms; CPU0.287221[0.284510,0.298903]s/1000output tokens; SLO interactive/server3/3;3/3; text mismatch42.14%; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r4/client-done.json`.
- `perfaudit-20261108-trtllm-nofile-open-mixed-128`:7751/7751complete; TTFTP99 median[min,max]420.597495[404.441947,422.146407]ms; TPOTP99 median11.862497ms; CPU0.245215[0.238552,0.247044]s/1000output tokens; SLO interactive/server3/3;3/3; text mismatch42.45%; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r4/client-done.json`.
- `perfaudit-20261108-trtllm-nofile-open-mixed-160`:9608/9608complete; TTFTP99 median[min,max]655.693909[629.061572,666.210038]ms; TPOTP99 median11.324224ms; CPU0.230196[0.225929,0.236189]s/1000output tokens; SLO interactive/server0/3;3/3; text mismatch41.64%; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r4/client-done.json`.
- `perfaudit-20261108-trtllm-nofile-open-mixed-192`:11538/11538complete; TTFTP99 median[min,max]4714.756086[1429.555393,4876.197455]ms; TPOTP99 median12.041914ms; CPU0.233871[0.217455,0.242681]s/1000output tokens; SLO interactive/server0/3;1/3; text mismatch41.56%; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r4/client-done.json`.
- `perfaudit-20261108-trtllm-nofile-open-mixed-224`:13440/13440complete; TTFTP99 median[min,max]7186.973229[6752.786162,7686.728149]ms; TPOTP99 median12.479819ms; CPU0.226720[0.223374,0.229123]s/1000output tokens; SLO interactive/server0/3;0/3; text mismatch41.65%; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r4/client-done.json`.
- `perfaudit-20261108-trtllm-nofile-slo-128-128`:highest all-three tested interactive/server96/128req/s; no interpolation; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r4/client-done.json`.
- `perfaudit-20261108-trtllm-nofile-slo-mixed`:highest all-three tested interactive/server128/160req/s; no interpolation; raw `/workspaces/modelos/jobs/perfaudit-trtllm-open-20261108-r4/client-done.json`.
- `perfaudit-20261108-trtllm-launch-resource-pair`:completion75219/108134 ->108134/108134,timeouts32915 ->0; actual nofile1024/4096 ->1048576/1048576, no FD/MPI Exists errors after; unit97 pass. Same traffic/server argv; shared-host diagnostic, no claimed kernel speedup.

- `perfaudit-20261108-sglang-best-open-128-128-32`:1904/1904complete; TTFTP99 median[min,max]13.239960[12.395551,16.363376]ms; TPOTP99 median2.259367ms; CPU0.353897[0.339588,0.362204]s/1000output tokens; SLO interactive/server3/3;3/3; mismatch64.76%; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-sglang-best-open-128-128-64`:3793/3793complete; TTFTP99 median[min,max]14.397572[14.384258,29.883119]ms; TPOTP99 median2.440150ms; CPU0.196355[0.192312,0.197493]s/1000output tokens; SLO interactive/server3/3;3/3; mismatch65.57%; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-sglang-best-open-128-128-96`:5793/5793complete; TTFTP99 median[min,max]16.777887[15.683518,2956.644401]ms; TPOTP99 median3.738694ms; CPU0.138699[0.137534,0.146206]s/1000output tokens; SLO interactive/server2/3;2/3; mismatch65.41%; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-sglang-best-open-128-128-128`:7763/7763complete; TTFTP99 median[min,max]9811.929749[9736.434104,10163.964689]ms; TPOTP99 median12.569780ms; CPU0.156462[0.148182,0.157425]s/1000output tokens; SLO interactive/server0/3;0/3; mismatch65.18%; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-sglang-best-open-128-128-160`:9691/9691complete; TTFTP99 median[min,max]18594.908299[18096.744688,18850.886207]ms; TPOTP99 median13.824034ms; CPU0.162305[0.151037,0.162400]s/1000output tokens; SLO interactive/server0/3;0/3; mismatch64.67%; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-sglang-best-open-128-128-192`:11627/11627complete; TTFTP99 median[min,max]26179.905947[25569.344983,27793.861062]ms; TPOTP99 median14.198324ms; CPU0.162886[0.158215,0.166422]s/1000output tokens; SLO interactive/server0/3;0/3; mismatch64.76%; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-sglang-best-open-128-128-224`:10983/13580complete; TTFTP99 median[min,max]29536.106348[29512.945413,29565.016760]ms; TPOTP99 median15.643449ms; CPU0.183735[0.182458,0.188565]s/1000output tokens; SLO interactive/server0/3;0/3; mismatch65.36%; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-sglang-best-open-mixed-32`:1886/1886complete; TTFTP99 median[min,max]19.008460[15.934100,24.813608]ms; TPOTP99 median2.358523ms; CPU0.546269[0.514985,0.554698]s/1000output tokens; SLO interactive/server3/3;3/3; mismatch41.99%; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-sglang-best-open-mixed-64`:3894/3894complete; TTFTP99 median[min,max]20.430046[20.087622,20.889682]ms; TPOTP99 median2.726274ms; CPU0.282913[0.280735,0.287296]s/1000output tokens; SLO interactive/server3/3;3/3; mismatch42.42%; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-sglang-best-open-mixed-96`:5866/5866complete; TTFTP99 median[min,max]21.945655[21.927949,23.493871]ms; TPOTP99 median3.851880ms; CPU0.210833[0.201200,0.212256]s/1000output tokens; SLO interactive/server3/3;3/3; mismatch42.81%; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-sglang-best-open-mixed-128`:7751/7751complete; TTFTP99 median[min,max]2141.121182[1319.839639,3243.127422]ms; TPOTP99 median15.174876ms; CPU0.179169[0.173908,0.194835]s/1000output tokens; SLO interactive/server0/3;1/3; mismatch42.30%; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-sglang-best-open-mixed-160`:9608/9608complete; TTFTP99 median[min,max]9709.135023[9356.194367,10265.420203]ms; TPOTP99 median15.552085ms; CPU0.198284[0.198160,0.199431]s/1000output tokens; SLO interactive/server0/3;0/3; mismatch42.24%; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-sglang-best-open-mixed-192`:11538/11538complete; TTFTP99 median[min,max]15762.442263[15108.729045,16108.576263]ms; TPOTP99 median15.869811ms; CPU0.199032[0.194936,0.199522]s/1000output tokens; SLO interactive/server0/3;0/3; mismatch42.72%; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-sglang-best-open-mixed-224`:13440/13440complete; TTFTP99 median[min,max]23156.693560[21621.845279,23358.306120]ms; TPOTP99 median16.818750ms; CPU0.201462[0.199088,0.210136]s/1000output tokens; SLO interactive/server0/3;0/3; mismatch42.54%; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-sglang-best-slo-128-128`:highest all-three tested interactive/server64/64req/s; fixed high preset, no interpolation; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-open-20261108-r1/client-done.json`.
- `perfaudit-20261108-sglang-best-slo-mixed`:highest all-three tested interactive/server96/96req/s; fixed high preset, no interpolation; raw `/workspaces/modelos/jobs/perfaudit-sglang-best-open-20261108-r1/client-done.json`.

- `perfaudit-20261108-symbol-policy-unit-initial`:native FFI suite5pass/1fail at6c374adf, obsolete duplicate rejection expectation; no Python/GPU result. Raw `/workspaces/perfaudit/symbol-admission/unit.log`; existing test updated to actual slice bound and first-match relocation bytes.

- `perfaudit-20261108-symbol-policy-unit-pass`:native Rust suite and97Python tests pass afterd0e95b1c; raw `/workspaces/perfaudit/symbol-admission/unit-retry/result.json`; FFI fresh build/GPU still pending.
- `perfaudit-20261108-modelos-open-reference-bootstrap`:0 measured traces, warmup refuses original stock reference under engine-key mismatch; shared5000long cases retained rather than replacing with older2336-case pool. Raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r1/client.log`.

- `perfaudit-20261108-modelos-captured-open-128-128-32`:1904/1904complete; TTFTP99 per-trace median5.480266ms; completed-request TPOTP99 median1.811629ms; CPU0.255452[0.237863,0.260502]s/1000output tokens; SLO interactive/server3/3;3/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-captured-open-128-128-64`:3793/3793complete; TTFTP99 per-trace median5.913361ms; completed-request TPOTP99 median2.039998ms; CPU0.128713[0.124088,0.130482]s/1000output tokens; SLO interactive/server3/3;3/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-captured-open-128-128-96`:5793/5793complete; TTFTP99 per-trace median6.806328ms; completed-request TPOTP99 median2.606721ms; CPU0.084808[0.084203,0.085113]s/1000output tokens; SLO interactive/server3/3;3/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-captured-open-128-128-128`:7763/7763complete; TTFTP99 per-trace median25.989819ms; completed-request TPOTP99 median3.145771ms; CPU0.063759[0.063674,0.064194]s/1000output tokens; SLO interactive/server3/3;3/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-captured-open-128-128-160`:9473/9691complete; TTFTP99 per-trace mediancensored/unavailablems; completed-request TPOTP99 median3.232608ms; CPU0.053562[0.053148,0.053969]s/1000output tokens; SLO interactive/server0/3;0/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-captured-open-128-128-192`:9490/11627complete; TTFTP99 per-trace mediancensored/unavailablems; completed-request TPOTP99 median3.223799ms; CPU0.053705[0.053433,0.053939]s/1000output tokens; SLO interactive/server0/3;0/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-captured-open-128-128-224`:9660/13580complete; TTFTP99 per-trace mediancensored/unavailablems; completed-request TPOTP99 median3.177690ms; CPU0.052901[0.052526,0.053082]s/1000output tokens; SLO interactive/server0/3;0/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-captured-open-mixed-32`:1886/1886complete; TTFTP99 per-trace median14.058205ms; completed-request TPOTP99 median2.003750ms; CPU0.396895[0.376931,0.398188]s/1000output tokens; SLO interactive/server3/3;3/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-captured-open-mixed-64`:3894/3894complete; TTFTP99 per-trace median16.700143ms; completed-request TPOTP99 median2.182436ms; CPU0.193092[0.193043,0.193318]s/1000output tokens; SLO interactive/server3/3;3/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-captured-open-mixed-96`:5866/5866complete; TTFTP99 per-trace median20.873778ms; completed-request TPOTP99 median2.906038ms; CPU0.130318[0.128761,0.132448]s/1000output tokens; SLO interactive/server3/3;3/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-captured-open-mixed-128`:7751/7751complete; TTFTP99 per-trace median30.103575ms; completed-request TPOTP99 median3.824037ms; CPU0.099880[0.098466,0.100713]s/1000output tokens; SLO interactive/server3/3;3/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-captured-open-mixed-160`:9608/9608complete; TTFTP99 per-trace median266.080568ms; completed-request TPOTP99 median4.782576ms; CPU0.081282[0.081156,0.083151]s/1000output tokens; SLO interactive/server3/3;3/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-captured-open-mixed-192`:10602/11538complete; TTFTP99 per-trace mediancensored/unavailablems; completed-request TPOTP99 median5.665415ms; CPU0.076591[0.075163,0.076611]s/1000output tokens; SLO interactive/server0/3;0/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-captured-open-mixed-224`:10597/13440complete; TTFTP99 per-trace mediancensored/unavailablems; completed-request TPOTP99 median5.426317ms; CPU0.075558[0.075483,0.076825]s/1000output tokens; SLO interactive/server0/3;0/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-native-open-128-128-32`:1904/1904complete; TTFTP99 per-trace median10.364420ms; completed-request TPOTP99 median2.446912ms; CPU0.256841[0.238328,0.261139]s/1000output tokens; SLO interactive/server3/3;3/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-native-open-128-128-64`:3793/3793complete; TTFTP99 per-trace median12.509040ms; completed-request TPOTP99 median2.925076ms; CPU0.129274[0.124628,0.130671]s/1000output tokens; SLO interactive/server3/3;3/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-native-open-128-128-96`:5793/5793complete; TTFTP99 per-trace median71.239826ms; completed-request TPOTP99 median4.524804ms; CPU0.085375[0.084887,0.085763]s/1000output tokens; SLO interactive/server3/3;3/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-native-open-128-128-128`:7247/7763complete; TTFTP99 per-trace mediancensored/unavailablems; completed-request TPOTP99 median4.377986ms; CPU0.070367[0.070049,0.070677]s/1000output tokens; SLO interactive/server0/3;0/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-native-open-128-128-160`:7379/9691complete; TTFTP99 per-trace mediancensored/unavailablems; completed-request TPOTP99 median4.173112ms; CPU0.069268[0.068956,0.069856]s/1000output tokens; SLO interactive/server0/3;0/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-native-open-128-128-192`:7514/11627complete; TTFTP99 per-trace mediancensored/unavailablems; completed-request TPOTP99 median4.129096ms; CPU0.068203[0.067424,0.068626]s/1000output tokens; SLO interactive/server0/3;0/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-native-open-128-128-224`:7606/13580complete; TTFTP99 per-trace mediancensored/unavailablems; completed-request TPOTP99 median4.047506ms; CPU0.067074[0.066452,0.068180]s/1000output tokens; SLO interactive/server0/3;0/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-native-open-mixed-32`:1886/1886complete; TTFTP99 per-trace median74.533081ms; completed-request TPOTP99 median3.357136ms; CPU0.401392[0.379880,0.405803]s/1000output tokens; SLO interactive/server3/3;3/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-native-open-mixed-64`:3894/3894complete; TTFTP99 per-trace median83.877820ms; completed-request TPOTP99 median5.102549ms; CPU0.194617[0.194340,0.194762]s/1000output tokens; SLO interactive/server3/3;3/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-native-open-mixed-96`:5860/5866complete; TTFTP99 per-trace median2268.373337ms; completed-request TPOTP99 median9.555083ms; CPU0.136401[0.132366,0.137444]s/1000output tokens; SLO interactive/server0/3;1/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-native-open-mixed-128`:6136/7751complete; TTFTP99 per-trace mediancensored/unavailablems; completed-request TPOTP99 median9.613550ms; CPU0.130918[0.127555,0.134160]s/1000output tokens; SLO interactive/server0/3;0/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-native-open-mixed-160`:6206/9608complete; TTFTP99 per-trace mediancensored/unavailablems; completed-request TPOTP99 median9.375249ms; CPU0.128493[0.127029,0.133490]s/1000output tokens; SLO interactive/server0/3;0/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-native-open-mixed-192`:6273/11538complete; TTFTP99 per-trace mediancensored/unavailablems; completed-request TPOTP99 median9.166076ms; CPU0.127998[0.127315,0.133369]s/1000output tokens; SLO interactive/server0/3;0/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-native-open-mixed-224`:6303/13440complete; TTFTP99 per-trace mediancensored/unavailablems; completed-request TPOTP99 median9.661666ms; CPU0.127033[0.126331,0.127829]s/1000output tokens; SLO interactive/server0/3;0/3; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-captured-slo-128-128`:highest all-three tested interactive/server128/128req/s; retained pre163 grid, no interpolation; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-captured-slo-mixed`:highest all-three tested interactive/server160/160req/s; retained pre163 grid, no interpolation; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-native-slo-128-128`:highest all-three tested interactive/server96/96req/s; retained pre163 grid, no interpolation; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-modelos-native-slo-mixed`:highest all-three tested interactive/server64/64req/s; retained pre163 grid, no interpolation; raw `/workspaces/modelos/jobs/perfaudit-modelos-open-20261108-r2/client-done.json`.
- `perfaudit-20261108-reference-symbol-full-validation`:97Python tests/build76/CPU/GPU pass; Image83b7aa7a, GPU frameworkcce37dab. Open-loop execution completed84traces but overall perf fails missing completions at overload; raw `/workspaces/perfaudit/reference-admission/end.json`.

- `perfaudit-20261108-vram-ownership-inventory.device_total_bytes`:34359738368; streamed existing-input ownership inventory, not new GPU timing or proof that undeclared memory is free; raw `/workspaces/modelos/jobs/perfaudit-vram-inventory-20261108/result.json`.
- `perfaudit-20261108-vram-ownership-inventory.captured_declared_bytes`:12752781312; streamed existing-input ownership inventory, not new GPU timing or proof that undeclared memory is free; raw `/workspaces/modelos/jobs/perfaudit-vram-inventory-20261108/result.json`.
- `perfaudit-20261108-vram-ownership-inventory.captured_alias_bytes`:12752781312; streamed existing-input ownership inventory, not new GPU timing or proof that undeclared memory is free; raw `/workspaces/modelos/jobs/perfaudit-vram-inventory-20261108/result.json`.
- `perfaudit-20261108-vram-ownership-inventory.captured_alias_count`:233; streamed existing-input ownership inventory, not new GPU timing or proof that undeclared memory is free; raw `/workspaces/modelos/jobs/perfaudit-vram-inventory-20261108/result.json`.
- `perfaudit-20261108-vram-ownership-inventory.native_pool_bytes`:4294967296; streamed existing-input ownership inventory, not new GPU timing or proof that undeclared memory is free; raw `/workspaces/modelos/jobs/perfaudit-vram-inventory-20261108/result.json`.
- `perfaudit-20261108-vram-ownership-inventory.native_pool_start`:12761169920; streamed existing-input ownership inventory, not new GPU timing or proof that undeclared memory is free; raw `/workspaces/modelos/jobs/perfaudit-vram-inventory-20261108/result.json`.
- `perfaudit-20261108-vram-ownership-inventory.native_pool_end`:17056137216; streamed existing-input ownership inventory, not new GPU timing or proof that undeclared memory is free; raw `/workspaces/modelos/jobs/perfaudit-vram-inventory-20261108/result.json`.
- `perfaudit-20261108-vram-ownership-inventory.outside_declared_captured_and_pool_bytes`:17311989760; streamed existing-input ownership inventory, not new GPU timing or proof that undeclared memory is free; raw `/workspaces/modelos/jobs/perfaudit-vram-inventory-20261108/result.json`.
- `perfaudit-20261108-vram-ownership-inventory.bootstrap_explicit_vram_write_bytes`:925096; streamed existing-input ownership inventory, not new GPU timing or proof that undeclared memory is free; raw `/workspaces/modelos/jobs/perfaudit-vram-inventory-20261108/result.json`.
- `perfaudit-20261108-vram-ownership-inventory.bootstrap_explicit_vram_write_highest_end`:33984028688; streamed existing-input ownership inventory, not new GPU timing or proof that undeclared memory is free; raw `/workspaces/modelos/jobs/perfaudit-vram-inventory-20261108/result.json`.

- `perfaudit-20261108-largest-owner-producer-build`:unit97 and actual producer compilation pass atea1fcca8; measured process-tree peak1447239680bytes, transient build removed; raw `/workspaces/perfaudit/flash-vram/producer/build-done.json` and `capacity-build/memory.json`; real GPU reservation pending.

- `perfaudit-20261108-largest-owner-gpu-allocation`: two real idle producer guests return equal 33759952896-byte physical ownership at6291456 (end33766244352), VA34189869056bytes; RMusable34190917632bytes, prior4294967296bytes,7.8603515625x; unitpass. [Raw](/workspaces/modelos/jobs/perfaudit-vram-capacity-producer-20261108-r1/done.json). No serving/Flash speed claim.

- `perfaudit-20261108-largest-owner-native-consumer`: actual33759952896-byte owner inherited by same-kernel RM-free consumer; stage2/WMMA/argmax compare12288/2560/72bytes, DMA20480bytes with0differences, ordered kernel+copy observed; unitpass. [Raw](/workspaces/modelos/jobs/perfaudit-vram-owner-consumer-20261108-r2/done.json). No new-context model text, captured coexistence or Flash performance claim.

- `perfaudit-20261108-faultable-root-producer-attempt`: unit/buildpass; real two-entry external SYS root bound, then RM map-gpu returns0x56because external VA is owner-managed.0faults measured; stockCUDAhealthpass. [Raw](/workspaces/modelos/jobs/perfaudit-faultable-owner-producer-20261108-r1/native-producer/done.json). Incomplete overlay not kept in the code;31.44GiBcapacity producer remains supported.

- `perfaudit-20261108-dual-producer-loader-budget`: build/unitpass; pre-boot QEMU crosses36507222016-byte budget at36540772352-byte treeRSS, guest36514107392/host26664960bytes; unused loader payload2876921392bytes. [Raw](/workspaces/modelos/jobs/perfaudit-granted-dual-producer-20261108-r1/memory.json). Job-only memory stop, no allocation/GPU result.

- `perfaudit-20261108-dual-producer-wrong-entry`: no-payload boot reaches pure-native handoff with33759952896-byte owner at6291456; captured handoff absent,0captured pairs, stockCUDAhealthpass. [Raw](/workspaces/modelos/jobs/perfaudit-granted-dual-producer-20261108-r2/native-producer/done.json). Wrong entry hook corrected; no dual-path capacity claim.

- `perfaudit-20261108-granted-shared-serving`: actual owner21000880128bytes at12765364224, end33766244352, VA34189869056; captured12752781312bytes retained, owner4.8896484375xprior4GiB. OneImage bothpaths; unit/build77/CPU/GPU/perfpass, GPU33288tokens0mismatch. [Raw](/workspaces/modelos/jobs/perfaudit-granted-shared-gpu-20261108/done.json).
- `perfaudit-20261108-granted-captured-128-128-b1`: 169.672106ms [169.481034,171.618730], all five samples retained, 5/5complete/exact streams; [raw](/workspaces/modelos/jobs/perfaudit-granted-shared-perf-20261108/client-done.json). Shared-host HTTP/SSE diagnostic.
- `perfaudit-20261108-granted-captured-128-128-b64`: 352.269181ms [352.125008,356.667808], all five samples retained, 320/320complete/exact streams; [raw](/workspaces/modelos/jobs/perfaudit-granted-shared-perf-20261108/client-done.json). Shared-host HTTP/SSE diagnostic.
- `perfaudit-20261108-granted-native-128-128-b1`: 179.632357ms [179.473507,307.948932], all five samples retained, 5/5complete/exact streams; [raw](/workspaces/modelos/jobs/perfaudit-granted-shared-perf-20261108/client-done.json). Shared-host HTTP/SSE diagnostic.
- `perfaudit-20261108-granted-native-128-128-b64`: 377.994056ms [377.534830,378.133035], all five samples retained, 320/320complete/exact streams; [raw](/workspaces/modelos/jobs/perfaudit-granted-shared-perf-20261108/client-done.json). Shared-host HTTP/SSE diagnostic.

- `perfaudit-20261108-replay-channel-preparation`: actual instance physical4915200,4096bytes,3replay-enabled roots;2producer captures and native12288/2560/72-byte components pass; DMA20480bytes,0differences,vendor10de. Default unit/build/CPU/GPU pass. [Raw](/workspaces/modelos/jobs/perfaudit-replay-flags-consumer-20261108-r1/done.json). Preparation only: no missing-page touch or fault latency.

- `perfaudit-20261108-fault-consumer-source-staging`: unit/build/CPU pass; GPU preparation FileNotFoundErrorbefore guest,0fault samples. [Raw](/workspaces/modelos/jobs/perfaudit-fault-consumer-20261108-r1/done.json). Frozen source stops before backbone.py; current source now contains it; retry same kernel.

- `perfaudit-20261108-first-touch-fault-attempt`: first4096-byte hole at0x4200006000times out(-110),0completed latency samples/0replay receipts, notifier2d; preceding native components/DMA and subsequentCUDAhealth pass. [Raw](/workspaces/modelos/jobs/perfaudit-fault-consumer-20261108-r2/native-context/done.json). Hardware probe paused for Flash architecture; no replay recovery claim.

- `perfaudit-20261109-chunk-mtp-host-staging`: unit105/build80/CPU pass; production MTP staging host check catches up2of12verified rows, leaves10rejected rows unstaged, prompts12rows with137heads and3owned force words. [Raw](/workspaces/perfaudit/architecture-mtp/end.json). No GPU draft/Flash performance claim.

- `perfaudit-20261109-serving-prefill-span-host`: actual owner adapter posts10prompt tokens as8+1conditioning and1final-token rows(3posts), then decode at10; unit105passes. [Raw](/workspaces/perfaudit/unit-prefill-owner-fixed.log). Controlled host fences only, no GPU/Flash performance claim.

- `perfaudit-20261109-prefill-span-link-attempt`: unit105pass, final kernel link missingmos_dispatch_publish_placement; CPU/GPU not started. [Raw](/workspaces/perfaudit/prefill-span-build.log). Current main already retains publisher at both partial links; rebuilding.

- `perfaudit-20261109-prefill-span-partial-link-retry`: unit105pass; partial link treatsmos_strata_dispatch_createas filename(missing-u), CPU/GPU not started. [Raw](/workspaces/perfaudit/prefill-span-current-build.log). Core fixfa379b2c retained; same-build retry follows.

- `perfaudit-20261109-prefill-span-build-cpu`: unit105/build82/CPU pass for serving prompt spans and prefill publications. [Raw](/workspaces/perfaudit/prefill-span-linked-end.json). Image max_t8; no512-row/MTP GPU or performance result.

- `perfaudit-20261109-mtp-source-page-recovery`: retained raw index recovers22checkpoints/12MTPboundaries/6windowboundaries,0missing pages; peakRSS299159552B within4294967296B admission. [Raw](/workspaces/perfaudit/mtp-capture-state/index-r2-end.json). Publication recovery running; no GPU arithmetic/512rows/throughput result.

- `perfaudit-20261109-program-recovery-cpu-page-attempt`: unit107pass; publication recovery stops on ordinary CPU page without GPU backing. [Raw](/workspaces/perfaudit/mtp-capture-program/end.json). Journal selection corrected; no GPU run.

- `perfaudit-20261109-source-window-draft-frames`: unit107pass;9source transactions/23publications/2793088frame bytes. Window8/1/6QMDs2093/1948/2077; MTPprompt8/1/6QMDs37/23/33; MTPdraft1/4/6QMDs280/288/292. [Raw](/workspaces/perfaudit/mtp-capture-frames/input/image.json). Input recovery only, no GPU replay/speed result.

- `perfaudit-20261109-mtp-program-inputs-host`: unit107, actual port/residual binding and canonical consumer pass;26banks/105entries/54525952B,0observed byte differences. [Raw](/workspaces/perfaudit/mtp-program-inputs/end.json). No GPU/512row claim; capacity128 work now takes priority.

- `perfaudit-20261109-capacity128-host-stack-attempt`: first unit stops on debug fixture Instance stack copies at128requests. [Raw](/workspaces/perfaudit/unit-capacity128.log). Fixtures now use the runtime in-place constructor on owned backing; build/GPU not started.

- `perfaudit-20261109-capacity128-first-gpu-map-attempt`: unit108/build83/CPU pass; owner activation maps1380352B at0x120000000 and returns-22 before inference. StockCUDAhealth passes/vendor10de. [Raw](/workspaces/modelos/jobs/perfaudit-capacity128-gpu-20261109-r5/modelos/eval-boot.log). Perf not started.

- capacity128 r9: 111 Python host tests, one lifecycle HTTP-error reporting error; no GPU/perf run. Raw `/workspaces/perfaudit/unit-capacity128-r9/result.json`; fix preserves HTTP status and controller body via writable error.msg.

- capacity128 r11: unit/build85/CPU pass; inherited VA collision resolved; forced captured B64 fails post -95 after B1, before new perf. Raw `/workspaces/modelos/jobs/perfaudit-capacity128-gpu-20261109-r11/done.json`. Scheduler handles now lease independent actual captured table rows; validation pending.

- capacity128 r12: unit/build86/CPU/full GPU pass, including captured B64 after logical-row remapping. First B128 perf request fails text preparation -7 before samples (`perfaudit-capacity128-perf-20261109-r1`). Remove64-row text staging and native extend refusal; text capacity follows configured decoder storage.

- capacity128 r13: unit/build87 pass; actual AOT128-row test returns-7 because encoder has one unused request slot, distinct from the128-slot decoder. Raw `/workspaces/perfaudit/capacity128-r13-text-aot.log`; prepare now uses wire extent, while decoder adoption owns actual slot admission. No guest/perf started.

- native128/128 B128 repeat0: 1220.546524ms text HTTP/SSE,128complete streams×128tokens, stream mismatch67.187500%, token mismatch43.707275%; build88, shared host, raw `/workspaces/modelos/jobs/perfaudit-capacity128-perf-20261109-r2/client-done.json`.

- native128/128 B128 repeat1: 652.083337ms text HTTP/SSE,128complete streams×128tokens, stream mismatch67.187500%, token mismatch43.707275%; build88, shared host, raw `/workspaces/modelos/jobs/perfaudit-capacity128-perf-20261109-r2/client-done.json`.

- native128/128 B128 repeat2: 653.147995ms text HTTP/SSE,128complete streams×128tokens, stream mismatch67.187500%, token mismatch43.707275%; build88, shared host, raw `/workspaces/modelos/jobs/perfaudit-capacity128-perf-20261109-r2/client-done.json`.

- native128/128 B128 repeat3: 652.356720ms text HTTP/SSE,128complete streams×128tokens, stream mismatch67.187500%, token mismatch43.707275%; build88, shared host, raw `/workspaces/modelos/jobs/perfaudit-capacity128-perf-20261109-r2/client-done.json`.

- native128/128 B128 repeat4: 653.128142ms text HTTP/SSE,128complete streams×128tokens, stream mismatch67.187500%, token mismatch43.707275%; build88, shared host, raw `/workspaces/modelos/jobs/perfaudit-capacity128-perf-20261109-r2/client-done.json`.

- capacity128 r14: unit/build88/AOT128text+ID decoder/CPU/GPU pass. Open160warmup777offered638complete139curl7failures; first30s measured trace refuses finite2336prompt pool before traffic. Preserve raw warmup and failed receipt; new client cycles the same shuffled pool and reports distinct/reused prompts, arrival RNG unchanged. Closed five samples are complete and will not rerun.

- Finite-pool client post-push unit passes115Python host tests (plus Rust/compiled transport). Three source prompts drive69independent arrivals with ordinal/reuse accounting; raw `/workspaces/perfaudit/unit-capacity128-open-r1/result.json`. Native mixed32profiling records common counters over each whole arrival/drain window; aggregate durations do not form an additive request P99 split.

- native mixed32 before span fix repeat0: 327/327complete; TTFT P9977.532831ms, TPOT P994.461438ms, interactive goodput32.7req/s, stream mismatch42.813456%;10s instrumented HTTP/SSE, raw `/workspaces/modelos/jobs/perfaudit-native-mixed32-profile-20261109-r1/client-done.json`.

- native mixed32 before span fix repeat1: 306/306complete; TTFT P9980.763351ms, TPOT P993.504538ms, interactive goodput30.6req/s, stream mismatch41.176471%;10s instrumented HTTP/SSE, raw `/workspaces/modelos/jobs/perfaudit-native-mixed32-profile-20261109-r1/client-done.json`.

- native mixed32 before span fix repeat2: 336/336complete; TTFT P9969.274410ms, TPOT P993.467367ms, interactive goodput33.6req/s, stream mismatch47.619048%;10s instrumented HTTP/SSE, raw `/workspaces/modelos/jobs/perfaudit-native-mixed32-profile-20261109-r1/client-done.json`.

- native mixed32 before span fix repeat3: 322/322complete; TTFT P9973.178428ms, TPOT P993.437507ms, interactive goodput32.2req/s, stream mismatch43.788820%;10s instrumented HTTP/SSE, raw `/workspaces/modelos/jobs/perfaudit-native-mixed32-profile-20261109-r1/client-done.json`.

- native mixed32 before span fix repeat4: 337/337complete; TTFT P9971.365038ms, TPOT P993.274550ms, interactive goodput33.7req/s, stream mismatch43.026706%;10s instrumented HTTP/SSE, raw `/workspaces/modelos/jobs/perfaudit-native-mixed32-profile-20261109-r1/client-done.json`.

- Capacity-open continuation used build88s frozen pre-fix loadgen and again stopped before the30s measured trace; raw `perfaudit-capacity128-open-20261109-r1` preserved. Rebuild the canonical image/client before the next measurement. Concurrent unit reports two stale Flash-post fixture ABI errors, already corrected by core on main. No test blocks measurement.

- mixed32 after span repeat0: TTFT P9922.729082ms (before77.532831); TPOT P992.583721ms (before4.461438);327/327complete, mismatch41.284404%;10s instrumented HTTP/SSE, raw `/workspaces/modelos/jobs/perfaudit-native-mixed32-after-span-20261109-r1/client-done.json`.

- mixed32 after span repeat1: TTFT P9930.527668ms (before80.763351); TPOT P992.907251ms (before3.504538);306/306complete, mismatch40.196078%;10s instrumented HTTP/SSE, raw `/workspaces/modelos/jobs/perfaudit-native-mixed32-after-span-20261109-r1/client-done.json`.

- mixed32 after span repeat2: TTFT P9926.997295ms (before69.274410); TPOT P992.831492ms (before3.467367);336/336complete, mismatch46.428571%;10s instrumented HTTP/SSE, raw `/workspaces/modelos/jobs/perfaudit-native-mixed32-after-span-20261109-r1/client-done.json`.

- mixed32 after span repeat3: TTFT P9927.746838ms (before73.178428); TPOT P992.847913ms (before3.437507);322/322complete, mismatch45.652174%;10s instrumented HTTP/SSE, raw `/workspaces/modelos/jobs/perfaudit-native-mixed32-after-span-20261109-r1/client-done.json`.

- mixed32 after span repeat4: TTFT P9927.513745ms (before71.365038); TPOT P992.641476ms (before3.274550);337/337complete, mismatch45.103858%;10s instrumented HTTP/SSE, raw `/workspaces/modelos/jobs/perfaudit-native-mixed32-after-span-20261109-r1/client-done.json`.

- capacity128 native128/128 open160req/s seed20261105: 3719/4859complete,1140failed, interactive goodput123.966667req/s, TPOT P998.090331ms, stream mismatch64.694810%;30s,2336prompt cyclic pool, no99%SLO; raw `/workspaces/modelos/jobs/perfaudit-capacity128-open-20261109-r2/client-done.json`.

- capacity128 native128/128 open160req/s seed20261106: 3701/4744complete,1043failed, interactive goodput123.366667req/s, TPOT P998.135217ms, stream mismatch64.496082%;30s,2336prompt cyclic pool, no99%SLO; raw `/workspaces/modelos/jobs/perfaudit-capacity128-open-20261109-r2/client-done.json`.

- capacity128 native128/128 open160req/s seed20261107: 3712/4833complete,1121failed, interactive goodput123.733333req/s, TPOT P998.190153ms, stream mismatch65.678879%;30s,2336prompt cyclic pool, no99%SLO; raw `/workspaces/modelos/jobs/perfaudit-capacity128-open-20261109-r2/client-done.json`.

- capacity128 native128/128 open160req/s seed20261108: 3706/4780complete,1074failed, interactive goodput123.533333req/s, TPOT P998.139457ms, stream mismatch66.109012%;30s,2336prompt cyclic pool, no99%SLO; raw `/workspaces/modelos/jobs/perfaudit-capacity128-open-20261109-r2/client-done.json`.

- capacity128 native128/128 open160req/s seed20261109: 3698/4788complete,1090failed, interactive goodput123.266667req/s, TPOT P998.141006ms, stream mismatch65.440779%;30s,2336prompt cyclic pool, no99%SLO; raw `/workspaces/modelos/jobs/perfaudit-capacity128-open-20261109-r2/client-done.json`.

- capacity128 native128/128 open192req/s seed20261105: 3791/5870complete,2079failed, interactive goodput126.366667req/s, TPOT P998.102835ms, stream mismatch65.444474%;30s,2336prompt cyclic pool, no99%SLO; raw `/workspaces/modelos/jobs/perfaudit-capacity128-open-20261109-r2/client-done.json`.

- capacity128 native128/128 open192req/s seed20261106: 3806/5692complete,1886failed, interactive goodput126.866667req/s, TPOT P998.056090ms, stream mismatch64.424593%;30s,2336prompt cyclic pool, no99%SLO; raw `/workspaces/modelos/jobs/perfaudit-capacity128-open-20261109-r2/client-done.json`.

- capacity128 native128/128 open192req/s seed20261107: 3790/5792complete,2002failed, interactive goodput126.333333req/s, TPOT P998.031678ms, stream mismatch64.986807%;30s,2336prompt cyclic pool, no99%SLO; raw `/workspaces/modelos/jobs/perfaudit-capacity128-open-20261109-r2/client-done.json`.

- capacity128 native128/128 open192req/s seed20261108: 3727/5718complete,1991failed, interactive goodput124.233333req/s, TPOT P998.160413ms, stream mismatch65.441374%;30s,2336prompt cyclic pool, no99%SLO; raw `/workspaces/modelos/jobs/perfaudit-capacity128-open-20261109-r2/client-done.json`.

- capacity128 native128/128 open192req/s seed20261109: 3774/5715complete,1941failed, interactive goodput125.800000req/s, TPOT P998.119404ms, stream mismatch64.917859%;30s,2336prompt cyclic pool, no99%SLO; raw `/workspaces/modelos/jobs/perfaudit-capacity128-open-20261109-r2/client-done.json`.

- capacity128 native128/128 open224req/s seed20261105: 3896/6850complete,2954failed, interactive goodput129.866667req/s, TPOT P997.927591ms, stream mismatch65.015400%;30s,2336prompt cyclic pool, no99%SLO; raw `/workspaces/modelos/jobs/perfaudit-capacity128-open-20261109-r2/client-done.json`.

- capacity128 native128/128 open224req/s seed20261106: 3931/6692complete,2761failed, interactive goodput131.033333req/s, TPOT P997.922798ms, stream mismatch65.962859%;30s,2336prompt cyclic pool, no99%SLO; raw `/workspaces/modelos/jobs/perfaudit-capacity128-open-20261109-r2/client-done.json`.

- capacity128 native128/128 open224req/s seed20261107: 3933/6700complete,2767failed, interactive goodput131.100000req/s, TPOT P997.927498ms, stream mismatch65.064836%;30s,2336prompt cyclic pool, no99%SLO; raw `/workspaces/modelos/jobs/perfaudit-capacity128-open-20261109-r2/client-done.json`.

- capacity128 native128/128 open224req/s seed20261108: 3846/6656complete,2810failed, interactive goodput128.200000req/s, TPOT P998.036791ms, stream mismatch64.352574%;30s,2336prompt cyclic pool, no99%SLO; raw `/workspaces/modelos/jobs/perfaudit-capacity128-open-20261109-r2/client-done.json`.

- capacity128 native128/128 open224req/s seed20261109: 3895/6657complete,2762failed, interactive goodput129.833333req/s, TPOT P997.888251ms, stream mismatch66.469833%;30s,2336prompt cyclic pool, no99%SLO; raw `/workspaces/modelos/jobs/perfaudit-capacity128-open-20261109-r2/client-done.json`.

- All15capacity-open traces complete execution;56925streams complete and29421fail connect(curl7,HTTP0). Adapter failure reflects incomplete requests, not absent raw samples. Unit/CPU/GPU after span pass. TCP has128slots shared by admitted Requests, listener and teardown: expand resident transport storage to256so request capacity does not consume the entire listener/backlog pool; one160req/s five-sample before/after pair pending.

- TCP256candidate160req/s repeat0: goodput124.433333req/s (TCP128before123.966667);3738/4859complete,1121failed, TPOT P998.054788ms, mismatch65.088283%;30s, raw `/workspaces/modelos/jobs/perfaudit-transport-open160-20261109-r1/client-done.json`. Candidate rejected; restoreTCP128.

- TCP256candidate160req/s repeat1: goodput123.766667req/s (TCP128before123.366667);3718/4744complete,1026failed, TPOT P998.123771ms, mismatch64.174287%;30s, raw `/workspaces/modelos/jobs/perfaudit-transport-open160-20261109-r1/client-done.json`. Candidate rejected; restoreTCP128.

- TCP256candidate160req/s repeat2: goodput123.366667req/s (TCP128before123.733333);3703/4833complete,1130failed, TPOT P998.152744ms, mismatch66.324602%;30s, raw `/workspaces/modelos/jobs/perfaudit-transport-open160-20261109-r1/client-done.json`. Candidate rejected; restoreTCP128.

- TCP256candidate160req/s repeat3: goodput123.133333req/s (TCP128before123.533333);3694/4780complete,1086failed, TPOT P998.152129ms, mismatch65.240931%;30s, raw `/workspaces/modelos/jobs/perfaudit-transport-open160-20261109-r1/client-done.json`. Candidate rejected; restoreTCP128.

- TCP256candidate160req/s repeat4: goodput123.500000req/s (TCP128before123.266667);3728/4788complete,1060failed, TPOT P998.109986ms, mismatch64.726395%;30s, raw `/workspaces/modelos/jobs/perfaudit-transport-open160-20261109-r1/client-done.json`. Candidate rejected; restoreTCP128.

- Request-owned metadata: build91 and two focused owner/registry tests pass (native/shared provider variants);128short Requests use196096metadata bytes. Raw `/workspaces/perfaudit/request-metadata-r1-end.json`. Next logical-context change declares8192in Image descriptors while native physical pool147457cells/shared73729cells remain fixed resources; no end-to-end8192claim yet.

- Logical8192/context-vs-physical-pool host validation: three focused methods pass, including2048and8064+128Request admission and fenced release in native/shared builds. Raw `/workspaces/perfaudit/unit-logical-kv-r1.log`; GPUlongcontextpending. Correct standalone KV extent accounting to read declared head_dim128, not hidden1024/heads16=64.

- Logical context build92 and four focused host tests pass; raw /workspaces/perfaudit/logical-kv-r2-end.json. Block-pool step keeps147457native/73729shared physical cells, allocates16-token blocks and charges tail slack; GPU long-context/prefix execution remains pending.

- Block KV build93 + focused native/shared owner test PASS; raw /workspaces/perfaudit/block-kv-r1-end.json. Next new case:5s-idle to first token,128/128B1, five samples per path; cache reset before idle and no measurement-control requests during the quiet interval.

- Idle5s native repeat0: TTFT542.707504ms, complete718.153427ms, observed idle5.000252407s;1stream/128output tokens complete, mismatch0.000000%; retained engine/shared host/initial preparation retained. Raw /workspaces/modelos/jobs/perfaudit-idle5-block-kv-20261109-r1/client-done.json.

- Idle5s native repeat1: TTFT19.575508ms, complete304.933855ms, observed idle5.000211582s;1stream/128output tokens complete, mismatch0.000000%; retained engine/shared host/initial preparation retained. Raw /workspaces/modelos/jobs/perfaudit-idle5-block-kv-20261109-r1/client-done.json.

- Idle5s native repeat2: TTFT6.321248ms, complete250.365078ms, observed idle5.000160324s;1stream/128output tokens complete, mismatch0.000000%; retained engine/shared host/initial preparation retained. Raw /workspaces/modelos/jobs/perfaudit-idle5-block-kv-20261109-r1/client-done.json.

- Idle5s native repeat3: TTFT6.982132ms, complete233.460252ms, observed idle5.000230574s;1stream/128output tokens complete, mismatch0.000000%; retained engine/shared host/initial preparation retained. Raw /workspaces/modelos/jobs/perfaudit-idle5-block-kv-20261109-r1/client-done.json.

- Idle5s native repeat4: TTFT22.390006ms, complete298.920089ms, observed idle5.000239526s;1stream/128output tokens complete, mismatch0.000000%; retained engine/shared host/initial preparation retained. Raw /workspaces/modelos/jobs/perfaudit-idle5-block-kv-20261109-r1/client-done.json.

- Idle5s captured repeat0: TTFT25.077872ms, complete383.075099ms, observed idle5.000259172s;1stream/128output tokens complete, mismatch0.000000%; retained engine/shared host/initial preparation retained. Raw /workspaces/modelos/jobs/perfaudit-idle5-block-kv-20261109-r1/client-done.json.

- Idle5s captured repeat1: TTFT22.731891ms, complete383.646249ms, observed idle5.000114066s;1stream/128output tokens complete, mismatch0.000000%; retained engine/shared host/initial preparation retained. Raw /workspaces/modelos/jobs/perfaudit-idle5-block-kv-20261109-r1/client-done.json.

- Idle5s captured repeat2: TTFT22.900296ms, complete391.131635ms, observed idle5.000198184s;1stream/128output tokens complete, mismatch0.000000%; retained engine/shared host/initial preparation retained. Raw /workspaces/modelos/jobs/perfaudit-idle5-block-kv-20261109-r1/client-done.json.

- Idle5s captured repeat3: TTFT22.269881ms, complete396.248164ms, observed idle5.000289986s;1stream/128output tokens complete, mismatch0.000000%; retained engine/shared host/initial preparation retained. Raw /workspaces/modelos/jobs/perfaudit-idle5-block-kv-20261109-r1/client-done.json.

- Idle5s captured repeat4: TTFT21.005905ms, complete392.282766ms, observed idle5.000066933s;1stream/128output tokens complete, mismatch0.000000%; retained engine/shared host/initial preparation retained. Raw /workspaces/modelos/jobs/perfaudit-idle5-block-kv-20261109-r1/client-done.json.

- Native causal-index metadata requested extent537985024→9502720bytes (504MiB reduction), sizing128Request histories instead of8192prefill-row histories. No measured latency/peak-memory gain claimed; production metadata binding is now covered by the host fixture.

- Request-index metadata build94 and focused native/shared owner contract PASS; requested9502720bytes, previous537985024bytes. Raw /workspaces/perfaudit/request-index-r1-end.json. Remaining native-owner logits/training/output vocabulary extents use Image descriptor; specialized kernels unchanged.

- Index-layout GPU job: build0/host0/perf1, failed HTTP readiness at ROLE_RUNTIME_ERROR after STRATA_NVME ready, zero requests measured; raw /workspaces/modelos/jobs/perfaudit-request-index-idle5-20261109-r1. Stop idle/open-loop/trace/prefix campaigns per quote183. Prefix block-reference backend implementation awaiting focused verification and coordinator engine activation.

- Prefix block backend: canonical build97 PASS;2focused methods PASS in native/shared host variants.1024tokens alias with128private suffix,0DMAposts for aligned restore; partial-tail layer-byte copies, old-reader refs and retained-cache Release also pass. Raw /workspaces/perfaudit/prefix-block-r3-end.json. Backend proof only; engine.c long registration/prefix callback still unconnected, so no long GPU/HTTP prefix result.

- Long/prefix integration first GPU attempt: build0/host0/GPU1, HTTP readiness failure,0of20functional Requests executed; raw /workspaces/perfaudit/long-prefix-feature-r1-end.json and job guest/eval-boot.log. Retry same functional path after native Image Move fix; output budget now constrained by remaining8192context instead of128software cap, required for177of256frozen azure-conv Requests(max594outputs).

- Second long/prefix functional attempt: build0/host0/GPU1,0of21Requests executed before readiness failure; raw /workspaces/perfaudit/long-prefix-feature-r2-end.json. Retry with subsequent shared-port join fix0b97272d. Replay adapter no longer requires absent reference vectors or a full-trace warmup; unavailable comparisons report null, cadence/dispatch remain observations.

- Long/prefix GPU functional r3: build0, focused host0(two methods), GPU0;21/21Requests,3154output tokens complete. Prefix3hits,18publishes,3072input tokens skipped. Independent comparison unavailable21/21, mismatch null. One functional guest, not a campaign; native long/restored-prefix route, no atomicB16 or speedup claim. Raw /workspaces/modelos/jobs/perfaudit-long-prefix-feature-20261109-r3.

- Long/prefix functional long-feature-single: 2048/128, TTFT452.162508ms, TPOT2.606835283464567ms, 128outputs complete; shared-host single observation, reference unavailable. Raw /workspaces/modelos/jobs/perfaudit-long-prefix-feature-20261109-r3/observed.jsonl.

- Long/prefix functional long-feature-concurrent-0: 2048/128, TTFT90.349963ms, TPOT5.866834842519685ms, 128outputs complete; shared-host single observation, reference unavailable. Raw /workspaces/modelos/jobs/perfaudit-long-prefix-feature-20261109-r3/observed.jsonl.

- Long/prefix functional long-feature-concurrent-1: 2048/128, TTFT22.315356ms, TPOT6.3661512677165355ms, 128outputs complete; shared-host single observation, reference unavailable. Raw /workspaces/modelos/jobs/perfaudit-long-prefix-feature-20261109-r3/observed.jsonl.

- Long/prefix functional long-feature-concurrent-2: 2048/128, TTFT90.353817ms, TPOT5.866888173228346ms, 128outputs complete; shared-host single observation, reference unavailable. Raw /workspaces/modelos/jobs/perfaudit-long-prefix-feature-20261109-r3/observed.jsonl.

- Long/prefix functional long-feature-concurrent-3: 2048/128, TTFT90.342975ms, TPOT5.866893755905512ms, 128outputs complete; shared-host single observation, reference unavailable. Raw /workspaces/modelos/jobs/perfaudit-long-prefix-feature-20261109-r3/observed.jsonl.

- Long/prefix functional long-feature-concurrent-4: 2048/128, TTFT90.355765ms, TPOT5.866982968503938ms, 128outputs complete; shared-host single observation, reference unavailable. Raw /workspaces/modelos/jobs/perfaudit-long-prefix-feature-20261109-r3/observed.jsonl.

- Long/prefix functional long-feature-concurrent-5: 2048/128, TTFT158.765997ms, TPOT5.360866905511811ms, 128outputs complete; shared-host single observation, reference unavailable. Raw /workspaces/modelos/jobs/perfaudit-long-prefix-feature-20261109-r3/observed.jsonl.

- Long/prefix functional long-feature-concurrent-6: 2048/128, TTFT158.767536ms, TPOT5.360882307086614ms, 128outputs complete; shared-host single observation, reference unavailable. Raw /workspaces/modelos/jobs/perfaudit-long-prefix-feature-20261109-r3/observed.jsonl.

- Long/prefix functional long-feature-concurrent-7: 2048/128, TTFT158.773321ms, TPOT5.360901716535433ms, 128outputs complete; shared-host single observation, reference unavailable. Raw /workspaces/modelos/jobs/perfaudit-long-prefix-feature-20261109-r3/observed.jsonl.

- Long/prefix functional long-feature-concurrent-8: 2048/128, TTFT158.769444ms, TPOT5.360964062992126ms, 128outputs complete; shared-host single observation, reference unavailable. Raw /workspaces/modelos/jobs/perfaudit-long-prefix-feature-20261109-r3/observed.jsonl.

- Long/prefix functional long-feature-concurrent-9: 2048/128, TTFT222.727556ms, TPOT4.886225606299213ms, 128outputs complete; shared-host single observation, reference unavailable. Raw /workspaces/modelos/jobs/perfaudit-long-prefix-feature-20261109-r3/observed.jsonl.

- Long/prefix functional long-feature-concurrent-10: 2048/128, TTFT222.725329ms, TPOT4.886226409448819ms, 128outputs complete; shared-host single observation, reference unavailable. Raw /workspaces/modelos/jobs/perfaudit-long-prefix-feature-20261109-r3/observed.jsonl.

- Long/prefix functional long-feature-concurrent-11: 2048/128, TTFT222.729565ms, TPOT4.886301803149607ms, 128outputs complete; shared-host single observation, reference unavailable. Raw /workspaces/modelos/jobs/perfaudit-long-prefix-feature-20261109-r3/observed.jsonl.

- Long/prefix functional long-feature-concurrent-12: 2048/128, TTFT222.732532ms, TPOT4.886264196850394ms, 128outputs complete; shared-host single observation, reference unavailable. Raw /workspaces/modelos/jobs/perfaudit-long-prefix-feature-20261109-r3/observed.jsonl.

- Long/prefix functional long-feature-concurrent-13: 2048/128, TTFT346.575884ms, TPOT3.928810133858268ms, 128outputs complete; shared-host single observation, reference unavailable. Raw /workspaces/modelos/jobs/perfaudit-long-prefix-feature-20261109-r3/observed.jsonl.

- Long/prefix functional long-feature-concurrent-14: 2048/128, TTFT346.575462ms, TPOT3.92879174015748ms, 128outputs complete; shared-host single observation, reference unavailable. Raw /workspaces/modelos/jobs/perfaudit-long-prefix-feature-20261109-r3/observed.jsonl.

- Long/prefix functional long-feature-concurrent-15: 2048/128, TTFT346.579042ms, TPOT3.928873755905512ms, 128outputs complete; shared-host single observation, reference unavailable. Raw /workspaces/modelos/jobs/perfaudit-long-prefix-feature-20261109-r3/observed.jsonl.

- Long/prefix functional context8192-feature: 8064/128, TTFT326.386404ms, TPOT6.105327897637795ms, 128outputs complete; shared-host single observation, reference unavailable. Raw /workspaces/modelos/jobs/perfaudit-long-prefix-feature-20261109-r3/observed.jsonl.

- Long/prefix functional output594-feature: 2048/594, TTFT15.157445ms, TPOT2.795022119730185ms, 594outputs complete; shared-host single observation, reference unavailable. Raw /workspaces/modelos/jobs/perfaudit-long-prefix-feature-20261109-r3/observed.jsonl.

- Long/prefix functional prefix1024-suffix-0: 1033/128, TTFT7.340665ms, TPOT2.3060149921259843ms, 128outputs complete; shared-host single observation, reference unavailable. Raw /workspaces/modelos/jobs/perfaudit-long-prefix-feature-20261109-r3/observed.jsonl.

- Long/prefix functional prefix1024-suffix-1: 1031/128, TTFT7.674466ms, TPOT2.3097608897637794ms, 128outputs complete; shared-host single observation, reference unavailable. Raw /workspaces/modelos/jobs/perfaudit-long-prefix-feature-20261109-r3/observed.jsonl.

- Azure-conv requested replay r1:0of256trace Requests executed, GPU exit1. Missing replay routing sent it to full GPU suite, whose capability worker failed KeyError(open_config); incidental suite traffic is not trace data. Raw /workspaces/modelos/jobs/perfaudit-azure-conv-20261109-r1. Fix job.py GPU entry routing for replay/replays beside scene, retry unchanged trace once.

- Azure-conv replay r2:0of256traceRequests executed, GPU exit1, two focused routing/replay methods PASS. JSON parsing failed because splitlines treated valid prompt U+2028/U+0085 as record boundaries. Raw /workspaces/modelos/jobs/perfaudit-azure-conv-20261109-r2/client-done.json. Reader now iterates physical JSONL lines; frozen inputs unchanged.

- Full azure-conv replay:256/256Requests and62714outputs complete,0failed/short, one63.750000001s frozen arrival window;256independent comparisons unavailable, mismatch null. Raw /workspaces/modelos/jobs/perfaudit-azure-conv-20261109-r3/client-done.json and replay-0-0.jsonl. Conservative fixed-rate use case, not capacity or baseline comparison.

- Azure-conv ttft_p50_ms=11.432028: one complete256Request frozen trace, shared-host diagnostic; raw /workspaces/modelos/jobs/perfaudit-azure-conv-20261109-r3/replay-0-0.json.

- Azure-conv ttft_p99_ms=96.039053: one complete256Request frozen trace, shared-host diagnostic; raw /workspaces/modelos/jobs/perfaudit-azure-conv-20261109-r3/replay-0-0.json.

- Azure-conv tpot_p50_ms=2.858167468235294: one complete256Request frozen trace, shared-host diagnostic; raw /workspaces/modelos/jobs/perfaudit-azure-conv-20261109-r3/replay-0-0.json.

- Azure-conv tpot_p99_ms=5.981127564102564: one complete256Request frozen trace, shared-host diagnostic; raw /workspaces/modelos/jobs/perfaudit-azure-conv-20261109-r3/replay-0-0.json.

- Azure-conv complete_latency_p50_ms=564.896368: one complete256Request frozen trace, shared-host diagnostic; raw /workspaces/modelos/jobs/perfaudit-azure-conv-20261109-r3/replay-0-0.json.

- Azure-conv complete_latency_p99_ms=1646.98948: one complete256Request frozen trace, shared-host diagnostic; raw /workspaces/modelos/jobs/perfaudit-azure-conv-20261109-r3/replay-0-0.json.

- Azure-conv guest_host_cpu_seconds=48.13: one complete256Request frozen trace, shared-host diagnostic; raw /workspaces/modelos/jobs/perfaudit-azure-conv-20261109-r3/replay-0-0.json.

- Azure-conv guest_host_cpu_seconds_per_1000_output_tokens=0.7674522435181937: one complete256Request frozen trace, shared-host diagnostic; raw /workspaces/modelos/jobs/perfaudit-azure-conv-20261109-r3/replay-0-0.json.

- Partial-large-batch pair r1: before1/build0/after1/host0;127row full forward composition passes, but both GPU clients reject missing replay token-length metadata before dispatch.0of635Requests executed each side, no performance pair. Raw /workspaces/perfaudit/partial-large-batch-pair-r1-end.json. Corrected identical input retry reuses retained before kernel/raw Image and current kernel.

- Partial native large-batch tiled pair:635/635Requests,81280outputs each side. Median wave completion914.233684→746.02342ms (-18.399044680134548%), before range912.013841–1122.600215, after743.956923–1003.858905ms; ranges overlap, initial preparation retained. Decode device3862946240→3035337632ns for795decodeSteps each; includes fences/copies, not pure kernel time. Stream mismatch66.2992125984252%→63.62204724409449% report-only. Raw /workspaces/perfaudit/partial-large-batch-pair-r2-summary.json and both r2jobs.

- Partial native127 before wave0: completion1122.600215ms, TTFTP50224.551559ms, TPOTP506.726000409448819ms;127streams complete,128outputs each, autoGPUroute/shared-host/initial preparation retained. Raw /workspaces/modelos/jobs/perfaudit-partial-large-batch-before-20261109-r2/requests-observed.jsonl.

- Partial native127 before wave1: completion914.233684ms, TTFTP50112.319352ms, TPOTP505.968495409448819ms;127streams complete,128outputs each, autoGPUroute/shared-host/initial preparation retained. Raw /workspaces/modelos/jobs/perfaudit-partial-large-batch-before-20261109-r2/requests-observed.jsonl.

- Partial native127 before wave2: completion912.013841ms, TTFTP50111.863109ms, TPOTP505.9569222598425196ms;127streams complete,128outputs each, autoGPUroute/shared-host/initial preparation retained. Raw /workspaces/modelos/jobs/perfaudit-partial-large-batch-before-20261109-r2/requests-observed.jsonl.

- Partial native127 before wave3: completion912.592556ms, TTFTP50111.940082ms, TPOTP505.960940023622047ms;127streams complete,128outputs each, autoGPUroute/shared-host/initial preparation retained. Raw /workspaces/modelos/jobs/perfaudit-partial-large-batch-before-20261109-r2/requests-observed.jsonl.

- Partial native127 before wave4: completion914.913897ms, TTFTP50112.320751ms, TPOTP505.974338472440945ms;127streams complete,128outputs each, autoGPUroute/shared-host/initial preparation retained. Raw /workspaces/modelos/jobs/perfaudit-partial-large-batch-before-20261109-r2/requests-observed.jsonl.

- Partial native127 after wave0: completion1003.858905ms, TTFTP50279.025917ms, TPOTP505.358146811023622ms;127streams complete,128outputs each, autoGPUroute/shared-host/initial preparation retained. Raw /workspaces/modelos/jobs/perfaudit-partial-large-batch-after-20261109-r2/requests-observed.jsonl.

- Partial native127 after wave1: completion746.132036ms, TTFTP50112.510112ms, TPOTP504.644367755905511ms;127streams complete,128outputs each, autoGPUroute/shared-host/initial preparation retained. Raw /workspaces/modelos/jobs/perfaudit-partial-large-batch-after-20261109-r2/requests-observed.jsonl.

- Partial native127 after wave2: completion745.288332ms, TTFTP50112.298036ms, TPOTP504.641433228346457ms;127streams complete,128outputs each, autoGPUroute/shared-host/initial preparation retained. Raw /workspaces/modelos/jobs/perfaudit-partial-large-batch-after-20261109-r2/requests-observed.jsonl.

- Partial native127 after wave3: completion743.956923ms, TTFTP50112.101237ms, TPOTP504.63138046456693ms;127streams complete,128outputs each, autoGPUroute/shared-host/initial preparation retained. Raw /workspaces/modelos/jobs/perfaudit-partial-large-batch-after-20261109-r2/requests-observed.jsonl.

- Partial native127 after wave4: completion746.02342ms, TTFTP50112.463417ms, TPOTP504.643158921259843ms;127streams complete,128outputs each, autoGPUroute/shared-host/initial preparation retained. Raw /workspaces/modelos/jobs/perfaudit-partial-large-batch-after-20261109-r2/requests-observed.jsonl.

- Smaller draining-batch recipe candidate rejected:635/635Requests and81280outputs each side, wave median746.02342→742.543955ms(-0.4664015775804997%), overlapping full ranges. Existing baseline samples retained; remove17..32/33..64extensions. Build/onefocusedfullforward/GPU PASS. Raw /workspaces/perfaudit/partial-drain-r1-summary.json.

- Draining-batch candidate before wave0: completion1003.858905ms, TTFTP50279.025917ms, TPOTP505.358146811023622ms,127streams complete; shared-host/initial preparation retained. Raw /workspaces/perfaudit/partial-drain-r1-summary.json.

- Draining-batch candidate before wave1: completion746.132036ms, TTFTP50112.510112ms, TPOTP504.644367755905511ms,127streams complete; shared-host/initial preparation retained. Raw /workspaces/perfaudit/partial-drain-r1-summary.json.

- Draining-batch candidate before wave2: completion745.288332ms, TTFTP50112.298036ms, TPOTP504.641433228346457ms,127streams complete; shared-host/initial preparation retained. Raw /workspaces/perfaudit/partial-drain-r1-summary.json.

- Draining-batch candidate before wave3: completion743.956923ms, TTFTP50112.101237ms, TPOTP504.63138046456693ms,127streams complete; shared-host/initial preparation retained. Raw /workspaces/perfaudit/partial-drain-r1-summary.json.

- Draining-batch candidate before wave4: completion746.02342ms, TTFTP50112.463417ms, TPOTP504.643158921259843ms,127streams complete; shared-host/initial preparation retained. Raw /workspaces/perfaudit/partial-drain-r1-summary.json.

- Draining-batch candidate after wave0: completion995.247785ms, TTFTP50277.684684ms, TPOTP505.352879322834645ms,127streams complete; shared-host/initial preparation retained. Raw /workspaces/perfaudit/partial-drain-r1-summary.json.

- Draining-batch candidate after wave1: completion742.509912ms, TTFTP50112.258024ms, TPOTP504.667181031496063ms,127streams complete; shared-host/initial preparation retained. Raw /workspaces/perfaudit/partial-drain-r1-summary.json.

- Draining-batch candidate after wave2: completion742.429055ms, TTFTP50112.204024ms, TPOTP504.666575ms,127streams complete; shared-host/initial preparation retained. Raw /workspaces/perfaudit/partial-drain-r1-summary.json.

- Draining-batch candidate after wave3: completion742.543955ms, TTFTP50112.065368ms, TPOTP504.669884755905512ms,127streams complete; shared-host/initial preparation retained. Raw /workspaces/perfaudit/partial-drain-r1-summary.json.

- Draining-batch candidate after wave4: completion742.557714ms, TTFTP50112.316121ms, TPOTP504.66812725984252ms,127streams complete; shared-host/initial preparation retained. Raw /workspaces/perfaudit/partial-drain-r1-summary.json.

- Large vocabulary tensor pair:635/635Requests,81280outputs each side. Medianwave746.02342→708.392549ms(-5.0441943230146835%), initial preparation retained/full ranges overlap. TTFTP99 478.628908→335.413953ms, decode elapsed3035337632→2747722016ns/795Steps each. Mismatch63.62204724409449%→64.25196850393701% report-only. Build/focusedforward/GPU PASS; raw /workspaces/perfaudit/partial-head-r1-summary.json.

- Vocabulary tensor before wave0: completion1003.858905ms, TTFTP50279.025917ms, TPOTP505.358146811023622ms,127streams complete; shared-host/autoGPUroute/initial preparation retained. Raw /workspaces/perfaudit/partial-head-r1-summary.json.

- Vocabulary tensor before wave1: completion746.132036ms, TTFTP50112.510112ms, TPOTP504.644367755905511ms,127streams complete; shared-host/autoGPUroute/initial preparation retained. Raw /workspaces/perfaudit/partial-head-r1-summary.json.

- Vocabulary tensor before wave2: completion745.288332ms, TTFTP50112.298036ms, TPOTP504.641433228346457ms,127streams complete; shared-host/autoGPUroute/initial preparation retained. Raw /workspaces/perfaudit/partial-head-r1-summary.json.

- Vocabulary tensor before wave3: completion743.956923ms, TTFTP50112.101237ms, TPOTP504.63138046456693ms,127streams complete; shared-host/autoGPUroute/initial preparation retained. Raw /workspaces/perfaudit/partial-head-r1-summary.json.

- Vocabulary tensor before wave4: completion746.02342ms, TTFTP50112.463417ms, TPOTP504.643158921259843ms,127streams complete; shared-host/autoGPUroute/initial preparation retained. Raw /workspaces/perfaudit/partial-head-r1-summary.json.

- Vocabulary tensor after wave0: completion804.40793ms, TTFTP50137.05529ms, TPOTP504.91105320472441ms,127streams complete; shared-host/autoGPUroute/initial preparation retained. Raw /workspaces/perfaudit/partial-head-r1-summary.json.

- Vocabulary tensor after wave1: completion708.193046ms, TTFTP50112.008146ms, TPOTP504.350003062992125ms,127streams complete; shared-host/autoGPUroute/initial preparation retained. Raw /workspaces/perfaudit/partial-head-r1-summary.json.

- Vocabulary tensor after wave2: completion710.177122ms, TTFTP50112.412613ms, TPOTP504.360957818897638ms,127streams complete; shared-host/autoGPUroute/initial preparation retained. Raw /workspaces/perfaudit/partial-head-r1-summary.json.

- Vocabulary tensor after wave3: completion708.28735ms, TTFTP50112.202403ms, TPOTP504.351306881889764ms,127streams complete; shared-host/autoGPUroute/initial preparation retained. Raw /workspaces/perfaudit/partial-head-r1-summary.json.

- Vocabulary tensor after wave4: completion708.392549ms, TTFTP50112.141112ms, TPOTP504.351459149606299ms,127streams complete; shared-host/autoGPUroute/initial preparation retained. Raw /workspaces/perfaudit/partial-head-r1-summary.json.

- Prefill-batch candidate r1: build1/GPU-1,0Requests; link failed on mos_offload_rows_post/poll from coordinator Flash40367cdf, missing existing partial-link export roots. Raw /workspaces/perfaudit/prefill-batch-build-r1.log. Add two ABI roots, retry identical case; no performance result.

- Prefill-batch cap removal alone:635/635Requests,81280outputs each side; median708.392549→733.003278ms(3.4741654234988317%), TTFTP99 335.413953→446.854341ms. Prefill165→20Steps but device666708576→1294520128ns; actual non-exact large rows fall to genericWMMA. No benefit claim; fix masked large-shape library dispatch next. Raw /workspaces/perfaudit/prefill-batch-r2-summary.json.

- Prefill batch alone before wave0: completion804.40793ms, TTFTP50137.05529ms, TPOTP504.91105320472441ms;127streams complete, autoGPU/shared-host/initial preparation retained. Raw /workspaces/perfaudit/prefill-batch-r2-summary.json.

- Prefill batch alone before wave1: completion708.193046ms, TTFTP50112.008146ms, TPOTP504.350003062992125ms;127streams complete, autoGPU/shared-host/initial preparation retained. Raw /workspaces/perfaudit/prefill-batch-r2-summary.json.

- Prefill batch alone before wave2: completion710.177122ms, TTFTP50112.412613ms, TPOTP504.360957818897638ms;127streams complete, autoGPU/shared-host/initial preparation retained. Raw /workspaces/perfaudit/prefill-batch-r2-summary.json.

- Prefill batch alone before wave3: completion708.28735ms, TTFTP50112.202403ms, TPOTP504.351306881889764ms;127streams complete, autoGPU/shared-host/initial preparation retained. Raw /workspaces/perfaudit/prefill-batch-r2-summary.json.

- Prefill batch alone before wave4: completion708.392549ms, TTFTP50112.141112ms, TPOTP504.351459149606299ms;127streams complete, autoGPU/shared-host/initial preparation retained. Raw /workspaces/perfaudit/prefill-batch-r2-summary.json.

- Prefill batch alone after wave0: completion915.601233ms, TTFTP50446.789608ms, TPOTP503.68218842519685ms;127streams complete, autoGPU/shared-host/initial preparation retained. Raw /workspaces/perfaudit/prefill-batch-r2-summary.json.

- Prefill batch alone after wave1: completion733.003278ms, TTFTP50265.809086ms, TPOTP503.672816842519685ms;127streams complete, autoGPU/shared-host/initial preparation retained. Raw /workspaces/perfaudit/prefill-batch-r2-summary.json.

- Prefill batch alone after wave2: completion731.411064ms, TTFTP50265.08948ms, TPOTP503.665591811023622ms;127streams complete, autoGPU/shared-host/initial preparation retained. Raw /workspaces/perfaudit/prefill-batch-r2-summary.json.

- Prefill batch alone after wave3: completion736.795025ms, TTFTP50269.594549ms, TPOTP503.673324527559055ms;127streams complete, autoGPU/shared-host/initial preparation retained. Raw /workspaces/perfaudit/prefill-batch-r2-summary.json.

- Prefill batch alone after wave4: completion728.686151ms, TTFTP50260.622095ms, TPOTP503.678712566929134ms;127streams complete, autoGPU/shared-host/initial preparation retained. Raw /workspaces/perfaudit/prefill-batch-r2-summary.json.

- Masked-prefill combined: build/host/GPU PASS;635/635Requests and81280outputs. Median head708.392549→600.61259ms (-15.214722282461512%); policy-alone733.003278→600.61259ms (-18.06140463126279%). Full ranges overlap, initial preparation retained. TTFTP99 478.591153ms does not improve head335.413953ms. Prefill device1294520128→580940800ns; mismatch64.40944881889764%report-only. Raw /workspaces/perfaudit/prefill-tiles-r1-summary.json.

- Masked-prefill head wave0: completion804.40793ms, TTFTP50137.05529ms, TPOTP504.91105320472441ms;127streams complete, autoGPU/shared-host/initial preparation retained. Raw /workspaces/perfaudit/prefill-tiles-r1-summary.json.

- Masked-prefill head wave1: completion708.193046ms, TTFTP50112.008146ms, TPOTP504.350003062992125ms;127streams complete, autoGPU/shared-host/initial preparation retained. Raw /workspaces/perfaudit/prefill-tiles-r1-summary.json.

- Masked-prefill head wave2: completion710.177122ms, TTFTP50112.412613ms, TPOTP504.360957818897638ms;127streams complete, autoGPU/shared-host/initial preparation retained. Raw /workspaces/perfaudit/prefill-tiles-r1-summary.json.

- Masked-prefill head wave3: completion708.28735ms, TTFTP50112.202403ms, TPOTP504.351306881889764ms;127streams complete, autoGPU/shared-host/initial preparation retained. Raw /workspaces/perfaudit/prefill-tiles-r1-summary.json.

- Masked-prefill head wave4: completion708.392549ms, TTFTP50112.141112ms, TPOTP504.351459149606299ms;127streams complete, autoGPU/shared-host/initial preparation retained. Raw /workspaces/perfaudit/prefill-tiles-r1-summary.json.

- Masked-prefill policy wave0: completion915.601233ms, TTFTP50446.789608ms, TPOTP503.68218842519685ms;127streams complete, autoGPU/shared-host/initial preparation retained. Raw /workspaces/perfaudit/prefill-tiles-r1-summary.json.

- Masked-prefill policy wave1: completion733.003278ms, TTFTP50265.809086ms, TPOTP503.672816842519685ms;127streams complete, autoGPU/shared-host/initial preparation retained. Raw /workspaces/perfaudit/prefill-tiles-r1-summary.json.

- Masked-prefill policy wave2: completion731.411064ms, TTFTP50265.08948ms, TPOTP503.665591811023622ms;127streams complete, autoGPU/shared-host/initial preparation retained. Raw /workspaces/perfaudit/prefill-tiles-r1-summary.json.

- Masked-prefill policy wave3: completion736.795025ms, TTFTP50269.594549ms, TPOTP503.673324527559055ms;127streams complete, autoGPU/shared-host/initial preparation retained. Raw /workspaces/perfaudit/prefill-tiles-r1-summary.json.

- Masked-prefill policy wave4: completion728.686151ms, TTFTP50260.622095ms, TPOTP503.678712566929134ms;127streams complete, autoGPU/shared-host/initial preparation retained. Raw /workspaces/perfaudit/prefill-tiles-r1-summary.json.

- Masked-prefill after wave0: completion946.956434ms, TTFTP50478.494101ms, TPOTP503.6797324566929137ms;127streams complete, autoGPU/shared-host/initial preparation retained. Raw /workspaces/perfaudit/prefill-tiles-r1-summary.json.

- Masked-prefill after wave1: completion573.975281ms, TTFTP50107.032745ms, TPOTP503.6700862913385826ms;127streams complete, autoGPU/shared-host/initial preparation retained. Raw /workspaces/perfaudit/prefill-tiles-r1-summary.json.

- Masked-prefill after wave2: completion600.61259ms, TTFTP50133.917921ms, TPOTP503.668619362204724ms;127streams complete, autoGPU/shared-host/initial preparation retained. Raw /workspaces/perfaudit/prefill-tiles-r1-summary.json.

- Masked-prefill after wave3: completion599.790487ms, TTFTP50133.569182ms, TPOTP503.6655851732283464ms;127streams complete, autoGPU/shared-host/initial preparation retained. Raw /workspaces/perfaudit/prefill-tiles-r1-summary.json.

- Masked-prefill after wave4: completion601.256759ms, TTFTP50133.867458ms, TPOTP503.6747165826771653ms;127streams complete, autoGPU/shared-host/initial preparation retained. Raw /workspaces/perfaudit/prefill-tiles-r1-summary.json.

- Unified profile validation r1: build1/host1/GPU-1,0Requests. Geometry transition missing generatedMOS_NATIVE_ROWS and prefix mock layer-pointer/bounds failures; subsequent uefi fixes require current-main retry. No timing-cleanup performance claim. Raw /workspaces/perfaudit/unified-profile-r1-end.json. Next Image geometry cost rule removes five exact(n,k)keys and historical row recipe cases.

- Generic-cost r1: build1/Rust101/owner0/GPU-1,0Requests. Matmul2/2 and model11/15; obsolete fixed-policy expectations plus C/Rust Image ABI mismatch. No timing result. Raw /workspaces/perfaudit/generic-cost-r1-end.json.

- Generic-cost r2: build0/Rust101/owner0/GPU1,0Requests. Rust relocation fixture borrowed-layer mutation; GPU setup rejects configured local-NVMe boot snapshot via old absolute-prefix check. No timings. Raw /workspaces/perfaudit/generic-cost-r2-end.json.

- Generic shape-cost r3 wave0: completion614.483655ms, TTFTP50125.010488ms, TPOTP503.8457423464566927ms,127complete128/128Requests; whole-build/localNVMe/initial retained. Raw /workspaces/perfaudit/generic-cost-r3-summary.json.

- Generic shape-cost r3 wave1: completion597.242592ms, TTFTP50108.238678ms, TPOTP503.843814196850394ms,127complete128/128Requests; whole-build/localNVMe/initial retained. Raw /workspaces/perfaudit/generic-cost-r3-summary.json.

- Generic shape-cost r3 wave2: completion624.303926ms, TTFTP50136.183214ms, TPOTP503.8381456377952756ms,127complete128/128Requests; whole-build/localNVMe/initial retained. Raw /workspaces/perfaudit/generic-cost-r3-summary.json.

- Generic shape-cost r3 wave3: completion598.826509ms, TTFTP50108.768708ms, TPOTP503.851788188976378ms,127complete128/128Requests; whole-build/localNVMe/initial retained. Raw /workspaces/perfaudit/generic-cost-r3-summary.json.

- Generic shape-cost r3 wave4: completion622.862069ms, TTFTP50134.578421ms, TPOTP503.8386514015748032ms,127complete128/128Requests; whole-build/localNVMe/initial retained. Raw /workspaces/perfaudit/generic-cost-r3-summary.json.

- Generic shape-cost r3 aggregate: completion median600.61259->614.483655ms (2.3094862197277743%), ranges573.975281..946.956434->597.242592..624.303926 overlap. TTFTP99478.591153->136.266044ms; TPOTP503.6739235118110236->3.8453634251968505ms; mismatch0.6330708661417322 report-only. Same635/81280complete, no isolated attribution. Raw /workspaces/perfaudit/generic-cost-r3-summary.json.

- Output-split r1: build0/host0/GPU1,0Requests. GPU setup rejected19%rootfree under20%rule; coordinator3464b9c7 now sets15%free/85%used. No timings; retain all receipts, retry same Image/input. Raw /workspaces/perfaudit/output-split-r1-end.json.

- Output split candidate wave0: completion597.144033ms, TTFTP50123.917895ms, TPOTP503.716640275590551ms;127complete128/128Requests, initial retained, shared-host/localNVMe. Raw /workspaces/perfaudit/output-split-r2-summary.json.

- Output split candidate wave1: completion580.649154ms, TTFTP50108.170927ms, TPOTP503.7138456141732283ms;127complete128/128Requests, initial retained, shared-host/localNVMe. Raw /workspaces/perfaudit/output-split-r2-summary.json.

- Output split candidate wave2: completion666.865787ms, TTFTP50136.114134ms, TPOTP504.172780196850393ms;127complete128/128Requests, initial retained, shared-host/localNVMe. Raw /workspaces/perfaudit/output-split-r2-summary.json.

- Output split candidate wave3: completion665.165214ms, TTFTP50135.100138ms, TPOTP504.168006944881889ms;127complete128/128Requests, initial retained, shared-host/localNVMe. Raw /workspaces/perfaudit/output-split-r2-summary.json.

- Output split candidate wave4: completion663.643597ms, TTFTP50135.278445ms, TPOTP504.1548063464566924ms;127complete128/128Requests, initial retained, shared-host/localNVMe. Raw /workspaces/perfaudit/output-split-r2-summary.json.

- Output split candidate aggregate: median614.483655->663.643597ms (8.000203357728042%), TPOTP503.8453634251968505->4.166919724409449ms, TTFTP99136.266044->136.241242ms; full ranges overlap,635/81280complete. Mismatch0.6425196850393701report-only. Candidate dropped. Raw /workspaces/perfaudit/output-split-r2-summary.json.

- Native192SLO R1: wrong GPU capability suite, owner.py subprocess1, no SLO requests/result. Corrected dispatch plus C/Rust/Python ABI/fullforward/routing focused host checks all0; single192sample retryR2 pending. Raw /workspaces/modelos/jobs/perfaudit-native-slo192-20261109-r1 and /workspaces/perfaudit/native-slo192-host-r2-end.json.

- Native192SLO R2: build1/GPU-1/host0,0SLORequests. Cache discovery parsed TOML model catalog as JSON before admission. Focused ABI/fullforward/routing pass; fix catalog stat tracking, same single sample remains pending. Raw /workspaces/perfaudit/native-slo192-r2-end.json.

- Native192once offered_requests: 5870; one30s sample/native128/128, failed streams excluded from goodput, conditional TTFT explicitly complete-only. Raw /workspaces/perfaudit/native-slo192-r3-summary.json.

- Native192once complete_requests: 5067; one30s sample/native128/128, failed streams excluded from goodput, conditional TTFT explicitly complete-only. Raw /workspaces/perfaudit/native-slo192-r3-summary.json.

- Native192once connection_failures_curl7: 803; one30s sample/native128/128, failed streams excluded from goodput, conditional TTFT explicitly complete-only. Raw /workspaces/perfaudit/native-slo192-r3-summary.json.

- Native192once completed_output_tokens: 648576; one30s sample/native128/128, failed streams excluded from goodput, conditional TTFT explicitly complete-only. Raw /workspaces/perfaudit/native-slo192-r3-summary.json.

- Native192once completed_goodput_rps: 168.9; one30s sample/native128/128, failed streams excluded from goodput, conditional TTFT explicitly complete-only. Raw /workspaces/perfaudit/native-slo192-r3-summary.json.

- Native192once completion_fraction: 0.8632027257240205; one30s sample/native128/128, failed streams excluded from goodput, conditional TTFT explicitly complete-only. Raw /workspaces/perfaudit/native-slo192-r3-summary.json.

- Native192once ttft_p50_ms: 7.97464; one30s sample/native128/128, failed streams excluded from goodput, conditional TTFT explicitly complete-only. Raw /workspaces/perfaudit/native-slo192-r3-summary.json.

- Native192once tpot_p50_ms: 5.593242377952755; one30s sample/native128/128, failed streams excluded from goodput, conditional TTFT explicitly complete-only. Raw /workspaces/perfaudit/native-slo192-r3-summary.json.

- Native192once tpot_p99_ms: 5.789526; one30s sample/native128/128, failed streams excluded from goodput, conditional TTFT explicitly complete-only. Raw /workspaces/perfaudit/native-slo192-r3-summary.json.

- Native192once completed_only_ttft_p99_ms: 20.060338; one30s sample/native128/128, failed streams excluded from goodput, conditional TTFT explicitly complete-only. Raw /workspaces/perfaudit/native-slo192-r3-summary.json.

- Native192once stream_mismatch_report_only: 0.6506808762581409; one30s sample/native128/128, failed streams excluded from goodput, conditional TTFT explicitly complete-only. Raw /workspaces/perfaudit/native-slo192-r3-summary.json.

- Native192once guest_host_cpu_seconds_per_1000_output_tokens: 0.049770574304322086; one30s sample/native128/128, failed streams excluded from goodput, conditional TTFT explicitly complete-only. Raw /workspaces/perfaudit/native-slo192-r3-summary.json.

- native-compose-after requests: 5870; one192req/s30ssample, mismatch report-only, all arrivals retained; raw /workspaces/perfaudit/compose-step-native192-r1-summary.json.

- native-compose-after complete: 5064; one192req/s30ssample, mismatch report-only, all arrivals retained; raw /workspaces/perfaudit/compose-step-native192-r1-summary.json.

- native-compose-after failed_or_short: 806; one192req/s30ssample, mismatch report-only, all arrivals retained; raw /workspaces/perfaudit/compose-step-native192-r1-summary.json.

- native-compose-after complete_output_tokens: 648192; one192req/s30ssample, mismatch report-only, all arrivals retained; raw /workspaces/perfaudit/compose-step-native192-r1-summary.json.

- native-compose-after ttft_p50_ms: 7.850287; one192req/s30ssample, mismatch report-only, all arrivals retained; raw /workspaces/perfaudit/compose-step-native192-r1-summary.json.

- native-compose-after ttft_p99_ms: None; one192req/s30ssample, mismatch report-only, all arrivals retained; raw /workspaces/perfaudit/compose-step-native192-r1-summary.json.

- native-compose-after tpot_p50_ms: 5.578037236220472; one192req/s30ssample, mismatch report-only, all arrivals retained; raw /workspaces/perfaudit/compose-step-native192-r1-summary.json.

- native-compose-after tpot_p99_ms: 5.846418031496063; one192req/s30ssample, mismatch report-only, all arrivals retained; raw /workspaces/perfaudit/compose-step-native192-r1-summary.json.

- native-compose-after mismatch_rate_complete: 0.6492890995260664; one192req/s30ssample, mismatch report-only, all arrivals retained; raw /workspaces/perfaudit/compose-step-native192-r1-summary.json.

- native-compose-after guest_host_cpu_seconds_per_1000_output_tokens: 0.0498154867693523; one192req/s30ssample, mismatch report-only, all arrivals retained; raw /workspaces/perfaudit/compose-step-native192-r1-summary.json.

- native-compose-after completed goodput: 168.8req/s; completion/SLO fraction0.8626916524701874; single sample, not maximum capacity.

- sglang-graph128 requests: 5911; one192req/s30ssample, mismatch report-only, all arrivals retained; raw /workspaces/perfaudit/sglang-graph128-r1-summary.json.

- sglang-graph128 complete: 5911; one192req/s30ssample, mismatch report-only, all arrivals retained; raw /workspaces/perfaudit/sglang-graph128-r1-summary.json.

- sglang-graph128 failed_or_short: 0; one192req/s30ssample, mismatch report-only, all arrivals retained; raw /workspaces/perfaudit/sglang-graph128-r1-summary.json.

- sglang-graph128 complete_output_tokens: 756608; one192req/s30ssample, mismatch report-only, all arrivals retained; raw /workspaces/perfaudit/sglang-graph128-r1-summary.json.

- sglang-graph128 ttft_p50_ms: 39.108414; one192req/s30ssample, mismatch report-only, all arrivals retained; raw /workspaces/perfaudit/sglang-graph128-r1-summary.json.

- sglang-graph128 ttft_p99_ms: 183.46063; one192req/s30ssample, mismatch report-only, all arrivals retained; raw /workspaces/perfaudit/sglang-graph128-r1-summary.json.

- sglang-graph128 tpot_p50_ms: 4.941349708661417; one192req/s30ssample, mismatch report-only, all arrivals retained; raw /workspaces/perfaudit/sglang-graph128-r1-summary.json.

- sglang-graph128 tpot_p99_ms: 5.710955677165354; one192req/s30ssample, mismatch report-only, all arrivals retained; raw /workspaces/perfaudit/sglang-graph128-r1-summary.json.

- sglang-graph128 mismatch_rate_complete: 0.6533581458298088; one192req/s30ssample, mismatch report-only, all arrivals retained; raw /workspaces/perfaudit/sglang-graph128-r1-summary.json.

- sglang-graph128 guest_host_cpu_seconds_per_1000_output_tokens: 0.11045349771612248; one192req/s30ssample, mismatch report-only, all arrivals retained; raw /workspaces/perfaudit/sglang-graph128-r1-summary.json.

- sglang-graph128 completed goodput: 197.03333333333333req/s; completion/SLO fraction1.0; single sample, not maximum capacity.

- Semantic compose debug probe before0: 625009ns/Step;127rows,100builds/sample, no owner/QMD/GPU; raw /workspaces/perfaudit/compose-step-before-r1-samples.json.

- Semantic compose debug probe before1: 532566ns/Step;127rows,100builds/sample, no owner/QMD/GPU; raw /workspaces/perfaudit/compose-step-before-r1-samples.json.

- Semantic compose debug probe before2: 533125ns/Step;127rows,100builds/sample, no owner/QMD/GPU; raw /workspaces/perfaudit/compose-step-before-r1-samples.json.

- Semantic compose debug probe before3: 532364ns/Step;127rows,100builds/sample, no owner/QMD/GPU; raw /workspaces/perfaudit/compose-step-before-r1-samples.json.

- Semantic compose debug probe before4: 530831ns/Step;127rows,100builds/sample, no owner/QMD/GPU; raw /workspaces/perfaudit/compose-step-before-r1-samples.json.

- Semantic compose debug probe after0: 370369ns/Step;127rows,100builds/sample, no owner/QMD/GPU; raw /workspaces/perfaudit/compose-step-after-r1-samples.json.

- Semantic compose debug probe after1: 296364ns/Step;127rows,100builds/sample, no owner/QMD/GPU; raw /workspaces/perfaudit/compose-step-after-r1-samples.json.

- Semantic compose debug probe after2: 295970ns/Step;127rows,100builds/sample, no owner/QMD/GPU; raw /workspaces/perfaudit/compose-step-after-r1-samples.json.

- Semantic compose debug probe after3: 379984ns/Step;127rows,100builds/sample, no owner/QMD/GPU; raw /workspaces/perfaudit/compose-step-after-r1-samples.json.

- Semantic compose debug probe after4: 297270ns/Step;127rows,100builds/sample, no owner/QMD/GPU; raw /workspaces/perfaudit/compose-step-after-r1-samples.json.

- 2026-11-09 local-arena-chain-native192 complete: 5064 -> 5116; one30s native192 before/after, full raw `/workspaces/modelos/jobs/perfaudit-local-chain-native192-20261109-r1`.
- 2026-11-09 local-arena-chain-native192 failed_or_short: 806 -> 754; one30s native192 before/after, full raw `/workspaces/modelos/jobs/perfaudit-local-chain-native192-20261109-r1`.
- 2026-11-09 local-arena-chain-native192 complete_output_tokens: 648192 -> 654848; one30s native192 before/after, full raw `/workspaces/modelos/jobs/perfaudit-local-chain-native192-20261109-r1`.
- 2026-11-09 local-arena-chain-native192 ttft_p50_ms: 7.850287 -> 7.740658; one30s native192 before/after, full raw `/workspaces/modelos/jobs/perfaudit-local-chain-native192-20261109-r1`.
- 2026-11-09 local-arena-chain-native192 ttft_p99_ms: None -> None; one30s native192 before/after, full raw `/workspaces/modelos/jobs/perfaudit-local-chain-native192-20261109-r1`.
- 2026-11-09 local-arena-chain-native192 tpot_p50_ms: 5.578037236220472 -> 5.523396346456693; one30s native192 before/after, full raw `/workspaces/modelos/jobs/perfaudit-local-chain-native192-20261109-r1`.
- 2026-11-09 local-arena-chain-native192 tpot_p99_ms: 5.846418031496063 -> 5.774494251968504; one30s native192 before/after, full raw `/workspaces/modelos/jobs/perfaudit-local-chain-native192-20261109-r1`.
- 2026-11-09 local-arena-chain-native192 guest_host_cpu_seconds_per_1000_output_tokens: 0.0498154867693523 -> 0.049385506254886635; one30s native192 before/after, full raw `/workspaces/modelos/jobs/perfaudit-local-chain-native192-20261109-r1`.
- 2026-11-09 local-arena-chain-native192 mismatch_rate_complete: 0.6492890995260664 -> 0.6528537920250196; one30s native192 before/after, full raw `/workspaces/modelos/jobs/perfaudit-local-chain-native192-20261109-r1`.
- 2026-11-09 local-arena-chain-native192 acquires: 269023 -> 88924; overlapping elapsed counters, device includes copies/fences.
- 2026-11-09 local-arena-chain-native192 steps: 8855 -> 8941; overlapping elapsed counters, device includes copies/fences.
- 2026-11-09 local-arena-chain-native192 device_ns: 28921838752 -> 28724786048; overlapping elapsed counters, device includes copies/fences.
- 2026-11-09 local-arena-chain-native192 prefill_device_ns: 8561024864 -> 8168685600; overlapping elapsed counters, device includes copies/fences.
- 2026-11-09 local-arena-chain-native192 decode_device_ns: 20360813888 -> 20556100448; overlapping elapsed counters, device includes copies/fences.
- 2026-11-09 local-arena-chain-native192 compose_ns: 1241132940 -> 1454964198; overlapping elapsed counters, device includes copies/fences.
- 2026-11-09 local-arena-chain-native192 emit_ns: 983279144 -> 889012362; overlapping elapsed counters, device includes copies/fences.
- 2026-11-09 local-arena-chain-native192 goodput:168.8 ->170.53333333333333req/s; 87.1550255537% completion/SLO fraction, not192capacity.
- 2026-11-09 SGLang guest busy_poll50us+idle=poll64/1B1 sample0: 5.7964869774878025ms,1/1complete,mismatch0; raw `/workspaces/modelos/jobs/perfaudit-sglang-poll-20261109-r1/done.json`.
- 2026-11-09 SGLang guest busy_poll50us+idle=poll64/1B1 sample1: 6.3126590102910995ms,1/1complete,mismatch0; raw `/workspaces/modelos/jobs/perfaudit-sglang-poll-20261109-r1/done.json`.
- 2026-11-09 SGLang guest busy_poll50us+idle=poll64/1B1 sample2: 6.277546985074878ms,1/1complete,mismatch0; raw `/workspaces/modelos/jobs/perfaudit-sglang-poll-20261109-r1/done.json`.
- 2026-11-09 SGLang guest busy_poll50us+idle=poll64/1B1 sample3: 6.37091399403289ms,1/1complete,mismatch0; raw `/workspaces/modelos/jobs/perfaudit-sglang-poll-20261109-r1/done.json`.
- 2026-11-09 SGLang guest busy_poll50us+idle=poll64/1B1 sample4: 6.213330023456365ms,1/1complete,mismatch0; raw `/workspaces/modelos/jobs/perfaudit-sglang-poll-20261109-r1/done.json`.
- 2026-11-09 SGLang polling64/1B1 median:6.277546985074878ms [5.7964869774878025,6.37091399403289], historical5.660750030ms; no observed benefit.

- 2026-11-09 adjacent DMA r1: build_exit1, GPU not launched (-1),0 measured Requests; stale code-only disk inputs, full rebuild retry; raw `/workspaces/perfaudit/dma-chain-r1-end.json`.

- 2026-11-09 adjacent DMA focused emitter/cache retry: exit0, ASAN/UBSAN in2KV modes; no GPU/performance result; `/workspaces/perfaudit/dma-emitter-focused-r2-end.json`.

- 2026-11-09 adjacent DMA native192 complete: 5116 -> 5127; single30s pair, raw `/workspaces/modelos/jobs/perfaudit-dma-chain-native192-20261109-r2`.
- 2026-11-09 adjacent DMA native192 failed_or_short: 754 -> 743; single30s pair, raw `/workspaces/modelos/jobs/perfaudit-dma-chain-native192-20261109-r2`.
- 2026-11-09 adjacent DMA native192 complete_output_tokens: 654848 -> 656256; single30s pair, raw `/workspaces/modelos/jobs/perfaudit-dma-chain-native192-20261109-r2`.
- 2026-11-09 adjacent DMA native192 ttft_p50_ms: 7.740658 -> 7.650008; single30s pair, raw `/workspaces/modelos/jobs/perfaudit-dma-chain-native192-20261109-r2`.
- 2026-11-09 adjacent DMA native192 ttft_p99_ms: None -> None; single30s pair, raw `/workspaces/modelos/jobs/perfaudit-dma-chain-native192-20261109-r2`.
- 2026-11-09 adjacent DMA native192 tpot_p50_ms: 5.523396346456693 -> 5.501995519685039; single30s pair, raw `/workspaces/modelos/jobs/perfaudit-dma-chain-native192-20261109-r2`.
- 2026-11-09 adjacent DMA native192 tpot_p99_ms: 5.774494251968504 -> 5.737082472440945; single30s pair, raw `/workspaces/modelos/jobs/perfaudit-dma-chain-native192-20261109-r2`.
- 2026-11-09 adjacent DMA native192 guest_host_cpu_seconds_per_1000_output_tokens: 0.049385506254886635 -> 0.04927954944411937; single30s pair, raw `/workspaces/modelos/jobs/perfaudit-dma-chain-native192-20261109-r2`.
- 2026-11-09 adjacent DMA native192 mismatch_rate_complete: 0.6528537920250196 -> 0.6500877706260971; single30s pair, raw `/workspaces/modelos/jobs/perfaudit-dma-chain-native192-20261109-r2`.
- 2026-11-09 adjacent DMA native192 acquires: 88924 -> 36860; overlapping elapsed, no additive partition.
- 2026-11-09 adjacent DMA native192 steps: 8941 -> 8959; overlapping elapsed, no additive partition.
- 2026-11-09 adjacent DMA native192 device_ns: 28724786048 -> 28726117568; overlapping elapsed, no additive partition.
- 2026-11-09 adjacent DMA native192 prefill_device_ns: 8168685600 -> 8170616160; overlapping elapsed, no additive partition.
- 2026-11-09 adjacent DMA native192 decode_device_ns: 20556100448 -> 20555501408; overlapping elapsed, no additive partition.
- 2026-11-09 adjacent DMA native192 compose_ns: 1454964198 -> 1457950551; overlapping elapsed, no additive partition.
- 2026-11-09 adjacent DMA native192 emit_ns: 889012362 -> 891026661; overlapping elapsed, no additive partition.
- 2026-11-09 adjacent DMA native192 effective goodput170.5333333333->170.9req/s (+0.215%);87.34241908%complete/SLO fraction, not192capacity; candidate dropped.

- 2026-11-09 short-component r1: build0,GPU1,0of5requested component samples; wrong capability dispatch then missingopen_config. All unintended capability data retained under `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r1`; no short-latency result.

- 2026-11-09 native64/1B1 profiled sample0 client_latency_ms: 2.524016017559916; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample1 client_latency_ms: 2.5211169850081205; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample2 client_latency_ms: 2.5475610163994133; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample3 client_latency_ms: 2.5086560053750873; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample4 client_latency_ms: 2.873104007449001; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample0 client_client_ttft_s_ms: 2.478857000824064; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample1 client_client_ttft_s_ms: 2.485934004653245; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample2 client_client_ttft_s_ms: 2.5080740451812744; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample3 client_client_ttft_s_ms: 2.471425978001207; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample4 client_client_ttft_s_ms: 2.8305239975452423; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample0 client_client_stream_tail_s_ms: 0.045159016735851765; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample1 client_client_stream_tail_s_ms: 0.035182980354875326; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample2 client_client_stream_tail_s_ms: 0.03948697121813893; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample3 client_client_stream_tail_s_ms: 0.03723002737388015; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample4 client_client_stream_tail_s_ms: 0.042580009903758764; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample0 engine_device_ns_ms: 1.861152; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample1 engine_device_ns_ms: 1.86096; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample2 engine_device_ns_ms: 1.85472; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample3 engine_device_ns_ms: 1.852032; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample4 engine_device_ns_ms: 1.85248; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample0 engine_compose_ns_ms: 0.193697; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample1 engine_compose_ns_ms: 0.191043; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample2 engine_compose_ns_ms: 0.196512; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample3 engine_compose_ns_ms: 0.19048; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample4 engine_compose_ns_ms: 0.19469; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample0 engine_emit_ns_ms: 0.12037; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample1 engine_emit_ns_ms: 0.117949; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample2 engine_emit_ns_ms: 0.11728; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample3 engine_emit_ns_ms: 0.117818; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample4 engine_emit_ns_ms: 0.119337; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample0 engine_submit_ns_ms: 0.003765; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample1 engine_submit_ns_ms: 0.003411; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample2 engine_submit_ns_ms: 0.003439; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample3 engine_submit_ns_ms: 0.003378; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample4 engine_submit_ns_ms: 0.003406; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample0 engine_metadata_ns_ms: 0.003788; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample1 engine_metadata_ns_ms: 0.001659; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample2 engine_metadata_ns_ms: 0.001949; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample3 engine_metadata_ns_ms: 0.001681; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample4 engine_metadata_ns_ms: 0.003172; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample0 engine_poll_ns_ms: 0.110466; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample1 engine_poll_ns_ms: 0.114644; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample2 engine_poll_ns_ms: 0.10817; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample3 engine_poll_ns_ms: 0.106062; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample4 engine_poll_ns_ms: 0.105497; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample0 owner_ns_core_post_ms: 0.854286; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample1 owner_ns_core_post_ms: 0.851075; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample2 owner_ns_core_post_ms: 0.866049; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample3 owner_ns_core_post_ms: 0.849424; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample4 owner_ns_core_post_ms: 0.867713; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample0 owner_ns_core_poll_ms: 0.223957; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample1 owner_ns_core_poll_ms: 0.228018; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample2 owner_ns_core_poll_ms: 0.22463; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample3 owner_ns_core_poll_ms: 0.218935; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample4 owner_ns_core_poll_ms: 0.219705; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample0 owner_ns_network_poll_ms: 0.254324; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample1 owner_ns_network_poll_ms: 0.262776; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample2 owner_ns_network_poll_ms: 0.272497; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample3 owner_ns_network_poll_ms: 0.253503; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample4 owner_ns_network_poll_ms: 0.279131; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample0 owner_ns_receive_ms: 0.44156; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample1 owner_ns_receive_ms: 0.44735; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample2 owner_ns_receive_ms: 0.454149; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample3 owner_ns_receive_ms: 0.43972; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample4 owner_ns_receive_ms: 0.458445; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample0 owner_ns_send_ms: 0.150656; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample1 owner_ns_send_ms: 0.154931; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample2 owner_ns_send_ms: 0.155339; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample3 owner_ns_send_ms: 0.154182; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample4 owner_ns_send_ms: 0.154717; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample0 text_handoff_dispatch_ns_ms: 0.016332; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample1 text_handoff_dispatch_ns_ms: 0.013781; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample2 text_handoff_dispatch_ns_ms: 0.012214; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample3 text_handoff_dispatch_ns_ms: 0.011308; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample4 text_handoff_dispatch_ns_ms: 0.013442; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample0 text_handoff_service_ns_ms: 0.073066; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample1 text_handoff_service_ns_ms: 0.106088; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample2 text_handoff_service_ns_ms: 0.11696; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample3 text_handoff_service_ns_ms: 0.088698; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample4 text_handoff_service_ns_ms: 0.114645; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample0 text_handoff_return_ns_ms: 0.001372; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample1 text_handoff_return_ns_ms: 0.000455; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample2 text_handoff_return_ns_ms: 0.001348; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample3 text_handoff_return_ns_ms: 0.00059; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample4 text_handoff_return_ns_ms: 0.000886; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample0 text_handoff_role_change_ns_ms: 0.016241; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample1 text_handoff_role_change_ns_ms: 0.013735; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample2 text_handoff_role_change_ns_ms: 0.012085; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample3 text_handoff_role_change_ns_ms: 0.011062; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample4 text_handoff_role_change_ns_ms: 0.0133; full raw `/workspaces/modelos/jobs/perfaudit-short-components-20261109-r2/client-done.json`, elapsed intervals overlap.
- 2026-11-09 native64/1B1 profiled sample0 kernels: 285; one prefillStep,1/1complete,mismatch0.
- 2026-11-09 native64/1B1 profiled sample0 dma_bytes: 1810724; one prefillStep,1/1complete,mismatch0.
- 2026-11-09 native64/1B1 profiled sample0 acquires: 11; one prefillStep,1/1complete,mismatch0.
- 2026-11-09 native64/1B1 profiled sample0 move_ns: 0; one prefillStep,1/1complete,mismatch0.
- 2026-11-09 native64/1B1 profiled sample0 move_bytes: 0; one prefillStep,1/1complete,mismatch0.
- 2026-11-09 native64/1B1 profiled sample1 kernels: 285; one prefillStep,1/1complete,mismatch0.
- 2026-11-09 native64/1B1 profiled sample1 dma_bytes: 1810724; one prefillStep,1/1complete,mismatch0.
- 2026-11-09 native64/1B1 profiled sample1 acquires: 11; one prefillStep,1/1complete,mismatch0.
- 2026-11-09 native64/1B1 profiled sample1 move_ns: 0; one prefillStep,1/1complete,mismatch0.
- 2026-11-09 native64/1B1 profiled sample1 move_bytes: 0; one prefillStep,1/1complete,mismatch0.
- 2026-11-09 native64/1B1 profiled sample2 kernels: 285; one prefillStep,1/1complete,mismatch0.
- 2026-11-09 native64/1B1 profiled sample2 dma_bytes: 1810724; one prefillStep,1/1complete,mismatch0.
- 2026-11-09 native64/1B1 profiled sample2 acquires: 11; one prefillStep,1/1complete,mismatch0.
- 2026-11-09 native64/1B1 profiled sample2 move_ns: 0; one prefillStep,1/1complete,mismatch0.
- 2026-11-09 native64/1B1 profiled sample2 move_bytes: 0; one prefillStep,1/1complete,mismatch0.
- 2026-11-09 native64/1B1 profiled sample3 kernels: 285; one prefillStep,1/1complete,mismatch0.
- 2026-11-09 native64/1B1 profiled sample3 dma_bytes: 1810724; one prefillStep,1/1complete,mismatch0.
- 2026-11-09 native64/1B1 profiled sample3 acquires: 11; one prefillStep,1/1complete,mismatch0.
- 2026-11-09 native64/1B1 profiled sample3 move_ns: 0; one prefillStep,1/1complete,mismatch0.
- 2026-11-09 native64/1B1 profiled sample3 move_bytes: 0; one prefillStep,1/1complete,mismatch0.
- 2026-11-09 native64/1B1 profiled sample4 kernels: 285; one prefillStep,1/1complete,mismatch0.
- 2026-11-09 native64/1B1 profiled sample4 dma_bytes: 1810724; one prefillStep,1/1complete,mismatch0.
- 2026-11-09 native64/1B1 profiled sample4 acquires: 11; one prefillStep,1/1complete,mismatch0.
- 2026-11-09 native64/1B1 profiled sample4 move_ns: 0; one prefillStep,1/1complete,mismatch0.
- 2026-11-09 native64/1B1 profiled sample4 move_bytes: 0; one prefillStep,1/1complete,mismatch0.
- 2026-11-09 native Step logging evidence:9290lines/1003999characters in retained local-chain native192 guest log; same-shape short profile6lines/636characters. No logging cost assigned until pair.

- 2026-11-09 native64/1B1 no-Step-log sample0 client_latency_ms: 2.7704869862645864; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample1 client_latency_ms: 2.5007989606820047; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample2 client_latency_ms: 2.4820840335451066; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample3 client_latency_ms: 2.520254987757653; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample4 client_latency_ms: 2.5785129982978106; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample0 client_client_ttft_s_ms: 2.7011589845642447; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample1 client_client_ttft_s_ms: 2.464307995978743; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample2 client_client_ttft_s_ms: 2.4455010425299406; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample3 client_client_ttft_s_ms: 2.4710989673621953; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample4 client_client_ttft_s_ms: 2.5024290080182254; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample0 client_client_stream_tail_s_ms: 0.0693280017003417; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample1 client_client_stream_tail_s_ms: 0.03649096470326185; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample2 client_client_stream_tail_s_ms: 0.036582991015166044; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample3 client_client_stream_tail_s_ms: 0.049156020395457745; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample4 client_client_stream_tail_s_ms: 0.07608399027958512; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample0 engine_device_ns_ms: 1.866336; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample1 engine_device_ns_ms: 1.86112; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample2 engine_device_ns_ms: 1.861504; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample3 engine_device_ns_ms: 1.866048; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample4 engine_device_ns_ms: 1.861568; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample0 engine_compose_ns_ms: 0.191191; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample1 engine_compose_ns_ms: 0.192457; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample2 engine_compose_ns_ms: 0.191835; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample3 engine_compose_ns_ms: 0.195332; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample4 engine_compose_ns_ms: 0.190265; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample0 engine_emit_ns_ms: 0.117691; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample1 engine_emit_ns_ms: 0.117332; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample2 engine_emit_ns_ms: 0.118421; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample3 engine_emit_ns_ms: 0.119359; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample4 engine_emit_ns_ms: 0.117064; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample0 engine_submit_ns_ms: 0.003755; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample1 engine_submit_ns_ms: 0.003452; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample2 engine_submit_ns_ms: 0.003366; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample3 engine_submit_ns_ms: 0.003411; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample4 engine_submit_ns_ms: 0.003343; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample0 engine_metadata_ns_ms: 0.003771; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample1 engine_metadata_ns_ms: 0.003268; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample2 engine_metadata_ns_ms: 0.002997; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample3 engine_metadata_ns_ms: 0.001731; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample4 engine_metadata_ns_ms: 0.003062; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample0 engine_poll_ns_ms: 0.175998; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample1 engine_poll_ns_ms: 0.172592; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample2 engine_poll_ns_ms: 0.175565; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample3 engine_poll_ns_ms: 0.177635; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample4 engine_poll_ns_ms: 0.176346; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample0 owner_ns_core_post_ms: 0.243871; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample1 owner_ns_core_post_ms: 0.243474; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample2 owner_ns_core_post_ms: 0.238339; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample3 owner_ns_core_post_ms: 0.240814; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample4 owner_ns_core_post_ms: 0.240226; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample0 owner_ns_core_poll_ms: 0.345001; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample1 owner_ns_core_poll_ms: 0.338814; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample2 owner_ns_core_poll_ms: 0.34172; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample3 owner_ns_core_poll_ms: 0.343222; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample4 owner_ns_core_poll_ms: 0.341142; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample0 owner_ns_active_loop_ms: 2.40004; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample1 owner_ns_active_loop_ms: 2.204484; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample2 owner_ns_active_loop_ms: 2.181115; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample3 owner_ns_active_loop_ms: 2.189414; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample4 owner_ns_active_loop_ms: 2.21694; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample0 owner_ns_network_poll_ms: 0.356382; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample1 owner_ns_network_poll_ms: 0.350327; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample2 owner_ns_network_poll_ms: 0.345449; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample3 owner_ns_network_poll_ms: 0.344605; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample4 owner_ns_network_poll_ms: 0.351209; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample0 owner_ns_receive_ms: 0.791322; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample1 owner_ns_receive_ms: 0.624183; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample2 owner_ns_receive_ms: 0.613645; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample3 owner_ns_receive_ms: 0.616783; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample4 owner_ns_receive_ms: 0.624862; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample0 owner_ns_send_ms: 0.221443; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample1 owner_ns_send_ms: 0.214352; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample2 owner_ns_send_ms: 0.21335; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample3 owner_ns_send_ms: 0.21572; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample4 owner_ns_send_ms: 0.217676; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample0 text_handoff_service_ns_ms: 0.122414; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample1 text_handoff_service_ns_ms: 0.062041; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample2 text_handoff_service_ns_ms: 0.05699; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample3 text_handoff_service_ns_ms: 0.056466; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample4 text_handoff_service_ns_ms: 0.096496; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample0 text_handoff_dispatch_ns_ms: 0.160595; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample1 text_handoff_dispatch_ns_ms: 0.014163; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample2 text_handoff_dispatch_ns_ms: 0.013045; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample3 text_handoff_dispatch_ns_ms: 0.012214; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample4 text_handoff_dispatch_ns_ms: 0.011448; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample0 text_handoff_return_ns_ms: 0.001225; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample1 text_handoff_return_ns_ms: 0.000843; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample2 text_handoff_return_ns_ms: 0.000705; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample3 text_handoff_return_ns_ms: 0.001222; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample4 text_handoff_return_ns_ms: 0.000433; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample0 text_handoff_role_change_ns_ms: 0.160212; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample1 text_handoff_role_change_ns_ms: 0.014136; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample2 text_handoff_role_change_ns_ms: 0.012932; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample3 text_handoff_role_change_ns_ms: 0.012159; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 native64/1B1 no-Step-log sample4 text_handoff_role_change_ns_ms: 0.01132; raw `/workspaces/modelos/jobs/perfaudit-short-no-step-log-20261109-r1/client-done.json`; overlapping elapsed fields.
- 2026-11-09 Step-log pair core_post median0.854286->0.240814ms, nonoverlap ranges[0.849424,0.867713]->[0.238339,0.243871]; client2.524016->2.520255ms, GPU1.854720->1.861568ms, no latency gain.

- 2026-11-09 native192 no-Step-log complete: 5116 -> 5093; raw `/workspaces/modelos/jobs/perfaudit-native192-no-step-log-20261109-r1`,single30s pair.
- 2026-11-09 native192 no-Step-log failed_or_short: 754 -> 777; raw `/workspaces/modelos/jobs/perfaudit-native192-no-step-log-20261109-r1`,single30s pair.
- 2026-11-09 native192 no-Step-log complete_output_tokens: 654848 -> 651904; raw `/workspaces/modelos/jobs/perfaudit-native192-no-step-log-20261109-r1`,single30s pair.
- 2026-11-09 native192 no-Step-log ttft_p50_ms: 7.740658 -> 7.24147; raw `/workspaces/modelos/jobs/perfaudit-native192-no-step-log-20261109-r1`,single30s pair.
- 2026-11-09 native192 no-Step-log ttft_p99_ms: None -> None; raw `/workspaces/modelos/jobs/perfaudit-native192-no-step-log-20261109-r1`,single30s pair.
- 2026-11-09 native192 no-Step-log tpot_p50_ms: 5.523396346456693 -> 5.572202039370079; raw `/workspaces/modelos/jobs/perfaudit-native192-no-step-log-20261109-r1`,single30s pair.
- 2026-11-09 native192 no-Step-log tpot_p99_ms: 5.774494251968504 -> 5.779207086614173; raw `/workspaces/modelos/jobs/perfaudit-native192-no-step-log-20261109-r1`,single30s pair.
- 2026-11-09 native192 no-Step-log guest_host_cpu_seconds: 32.34 -> 32.25; raw `/workspaces/modelos/jobs/perfaudit-native192-no-step-log-20261109-r1`,single30s pair.
- 2026-11-09 native192 no-Step-log guest_host_cpu_seconds_per_1000_output_tokens: 0.049385506254886635 -> 0.0494704741802474; raw `/workspaces/modelos/jobs/perfaudit-native192-no-step-log-20261109-r1`,single30s pair.
- 2026-11-09 native192 no-Step-log mismatch_rate_complete: 0.6528537920250196 -> 0.6493225996465737; raw `/workspaces/modelos/jobs/perfaudit-native192-no-step-log-20261109-r1`,single30s pair.
- 2026-11-09 native192 no-Step-log engine.steps: 8941 -> 8861; overlapping elapsed fields.
- 2026-11-09 native192 no-Step-log engine.device_ns: 28724786048 -> 28544261664; overlapping elapsed fields.
- 2026-11-09 native192 no-Step-log engine.compose_ns: 1454964198 -> 1619301456; overlapping elapsed fields.
- 2026-11-09 native192 no-Step-log engine.emit_ns: 889012362 -> 997372573; overlapping elapsed fields.
- 2026-11-09 native192 no-Step-log engine.prefill_device_ns: 8168685600 -> 8123697728; overlapping elapsed fields.
- 2026-11-09 native192 no-Step-log engine.decode_device_ns: 20556100448 -> 20420563936; overlapping elapsed fields.
- 2026-11-09 native192 no-Step-log owner_ns.core_post: 6685324290 -> 1884189687; overlapping elapsed fields.
- 2026-11-09 native192 no-Step-log owner_ns.network_poll: 9480511623 -> 13540445302; overlapping elapsed fields.
- 2026-11-09 native192 no-Step-log owner_ns.active_loop: 30064020951 -> 30071456042; overlapping elapsed fields.
- 2026-11-09 native192 no-Step-log goodput170.533333->169.766667req/s;5093/5870complete (86.7632%),777curl7/HTTP0, failed99%SLO, no throughput gain.

- 2026-11-09 coexist r1 coexist-qwen-0: complete=True,HTTP200,tokens=1,TTFTP=39.160507ms; raw `/workspaces/modelos/jobs/perfaudit-coexist-20261109-r1/requests-observed.jsonl`, initial sample retained.
- 2026-11-09 coexist r1 coexist-flash-0: complete=True,HTTP200,tokens=1,TTFTP=10338.178144ms; raw `/workspaces/modelos/jobs/perfaudit-coexist-20261109-r1/requests-observed.jsonl`, initial sample retained.
- 2026-11-09 coexist r1 coexist-qwen-1: complete=True,HTTP200,tokens=1,TTFTP=440.246833ms; raw `/workspaces/modelos/jobs/perfaudit-coexist-20261109-r1/requests-observed.jsonl`, initial sample retained.
- 2026-11-09 coexist r1 coexist-flash-1: complete=False,HTTP400,tokens=0,TTFTP=Nonems; raw `/workspaces/modelos/jobs/perfaudit-coexist-20261109-r1/requests-observed.jsonl`, initial sample retained.
- 2026-11-09 coexist r1 coexist-qwen-2: complete=True,HTTP200,tokens=1,TTFTP=127.735779ms; raw `/workspaces/modelos/jobs/perfaudit-coexist-20261109-r1/requests-observed.jsonl`, initial sample retained.
- 2026-11-09 coexist r1 coexist-flash-2: complete=False,HTTP400,tokens=0,TTFTP=Nonems; raw `/workspaces/modelos/jobs/perfaudit-coexist-20261109-r1/requests-observed.jsonl`, initial sample retained.
- 2026-11-09 coexist r1 coexist-qwen-3: complete=True,HTTP200,tokens=1,TTFTP=262.106417ms; raw `/workspaces/modelos/jobs/perfaudit-coexist-20261109-r1/requests-observed.jsonl`, initial sample retained.
- 2026-11-09 coexist r1 coexist-flash-3: complete=True,HTTP200,tokens=1,TTFTP=1658.047794ms; raw `/workspaces/modelos/jobs/perfaudit-coexist-20261109-r1/requests-observed.jsonl`, initial sample retained.
- 2026-11-09 coexist r1 coexist-qwen-4: complete=True,HTTP200,tokens=1,TTFTP=2.295266ms; raw `/workspaces/modelos/jobs/perfaudit-coexist-20261109-r1/requests-observed.jsonl`, initial sample retained.
- 2026-11-09 coexist r1 coexist-flash-4: complete=True,HTTP200,tokens=1,TTFTP=1361.064987ms; raw `/workspaces/modelos/jobs/perfaudit-coexist-20261109-r1/requests-observed.jsonl`, initial sample retained.
- 2026-11-09 coexist r1:8/10complete,Qwen5/5,Flash3/5; twoFlash HTTP400 due temporary decoder credit exhaustion, both models simultaneouslyready; no policy/hit-rate claim.

- 2026-11-09 coexist credit-fix coexist-qwen-0: TTFTP=38.811811ms,HTTP200,tokens=1,complete=True; raw `/workspaces/modelos/jobs/perfaudit-coexist-20261109-r2/requests-observed.jsonl`, initial/queue samples retained.
- 2026-11-09 coexist credit-fix coexist-flash-0: TTFTP=11726.270134ms,HTTP200,tokens=1,complete=True; raw `/workspaces/modelos/jobs/perfaudit-coexist-20261109-r2/requests-observed.jsonl`, initial/queue samples retained.
- 2026-11-09 coexist credit-fix coexist-qwen-1: TTFTP=643.061878ms,HTTP200,tokens=1,complete=True; raw `/workspaces/modelos/jobs/perfaudit-coexist-20261109-r2/requests-observed.jsonl`, initial/queue samples retained.
- 2026-11-09 coexist credit-fix coexist-flash-1: TTFTP=9412.801876ms,HTTP200,tokens=1,complete=True; raw `/workspaces/modelos/jobs/perfaudit-coexist-20261109-r2/requests-observed.jsonl`, initial/queue samples retained.
- 2026-11-09 coexist credit-fix coexist-qwen-2: TTFTP=372.131944ms,HTTP200,tokens=1,complete=True; raw `/workspaces/modelos/jobs/perfaudit-coexist-20261109-r2/requests-observed.jsonl`, initial/queue samples retained.
- 2026-11-09 coexist credit-fix coexist-flash-2: TTFTP=8127.434246ms,HTTP200,tokens=1,complete=True; raw `/workspaces/modelos/jobs/perfaudit-coexist-20261109-r2/requests-observed.jsonl`, initial/queue samples retained.
- 2026-11-09 coexist credit-fix coexist-qwen-3: TTFTP=11.600326ms,HTTP200,tokens=1,complete=True; raw `/workspaces/modelos/jobs/perfaudit-coexist-20261109-r2/requests-observed.jsonl`, initial/queue samples retained.
- 2026-11-09 coexist credit-fix coexist-flash-3: TTFTP=2854.427663ms,HTTP200,tokens=1,complete=True; raw `/workspaces/modelos/jobs/perfaudit-coexist-20261109-r2/requests-observed.jsonl`, initial/queue samples retained.
- 2026-11-09 coexist credit-fix coexist-qwen-4: TTFTP=10.754625ms,HTTP200,tokens=1,complete=True; raw `/workspaces/modelos/jobs/perfaudit-coexist-20261109-r2/requests-observed.jsonl`, initial/queue samples retained.
- 2026-11-09 coexist credit-fix coexist-flash-4: TTFTP=1317.198266ms,HTTP200,tokens=1,complete=True; raw `/workspaces/modelos/jobs/perfaudit-coexist-20261109-r2/requests-observed.jsonl`, initial/queue samples retained.
- 2026-11-09 coexist final-row0:routed=480,cpu_rows=205,resident_share=0.5729166666666666; last-row windows only, prompt-chunk routes excluded, no policy comparison.
- 2026-11-09 coexist final-row1:routed=480,cpu_rows=188,resident_share=0.6083333333333333; last-row windows only, prompt-chunk routes excluded, no policy comparison.
- 2026-11-09 coexist final-row2:routed=480,cpu_rows=162,resident_share=0.6625; last-row windows only, prompt-chunk routes excluded, no policy comparison.
- 2026-11-09 coexist final-row3:routed=480,cpu_rows=147,resident_share=0.69375; last-row windows only, prompt-chunk routes excluded, no policy comparison.
- 2026-11-09 coexist final-row4:routed=480,cpu_rows=119,resident_share=0.7520833333333333; last-row windows only, prompt-chunk routes excluded, no policy comparison.
- 2026-11-09 coexist credit-fix:8/10->10/10complete, Qwen5/5exact, Flash5refs unavailable (overall mismatchnull); build/text-lifetime/GPU all0.

- 2026-11-10 scoped Instance profiles: build0/GPU0,10/10complete,Qwen5exact,Flash5references unavailable,mismatchnull; raw `/workspaces/modelos/jobs/perfaudit-scoped-profile-20261109-r1`, feature-only, no policy/performance gain claim.
- 2026-11-10 scoped-profile coexist-qwen-0: TTFTP=38.923816ms,HTTP200,tokens=1,complete=True; initial/queued samples retained.
- 2026-11-10 scoped-profile coexist-flash-0: TTFTP=10032.901196ms,HTTP200,tokens=1,complete=True; initial/queued samples retained.
- 2026-11-10 scoped-profile coexist-qwen-1: TTFTP=706.104138ms,HTTP200,tokens=1,complete=True; initial/queued samples retained.
- 2026-11-10 scoped-profile coexist-flash-1: TTFTP=7711.769959ms,HTTP200,tokens=1,complete=True; initial/queued samples retained.
- 2026-11-10 scoped-profile coexist-qwen-2: TTFTP=250.179566ms,HTTP200,tokens=1,complete=True; initial/queued samples retained.
- 2026-11-10 scoped-profile coexist-flash-2: TTFTP=5148.083466ms,HTTP200,tokens=1,complete=True; initial/queued samples retained.
- 2026-11-10 scoped-profile coexist-qwen-3: TTFTP=32.89958ms,HTTP200,tokens=1,complete=True; initial/queued samples retained.
- 2026-11-10 scoped-profile coexist-flash-3: TTFTP=2502.139975ms,HTTP200,tokens=1,complete=True; initial/queued samples retained.
- 2026-11-10 scoped-profile coexist-qwen-4: TTFTP=45.465568ms,HTTP200,tokens=1,complete=True; initial/queued samples retained.
- 2026-11-10 scoped-profile coexist-flash-4: TTFTP=1119.454624ms,HTTP200,tokens=1,complete=True; initial/queued samples retained.
- 2026-11-10 Instance2 steps=85; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance2 step_elapsed_ns=14886710640; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance2 metadata_ns=3309541; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance2 compose_ns=28864894; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance2 poll_ns=1238739013; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance2 move_bytes=6084300800; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance2 prefill_steps=85; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance2 decode_steps=0; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance2 router_wait_ns=3910083063; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance2 expert_input_ns=7611872297; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance2 expert_cpu_ns=1613946837; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance2 ple_ns=86419884; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance2 commit_ns=116938590; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance2 policy_ns=274301373; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance2 prefill_step_ns=14886710640; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance2 decode_step_ns=0; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 steps=5; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 step_elapsed_ns=42635621; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 submit_ns=167364; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 device_intervals=5; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 device_ns=42613664; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 invalid_device_intervals=0; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 prefill_device_ns=42613664; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 decode_device_ns=0; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 input_copy_ns=4948; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 output_copy_ns=59; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 index_copy_bytes=0; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 reused_input_bytes=0; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 copy_ranges=0; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 prefill_steps=5; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 decode_steps=0; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 parks=0; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 wakes=0; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 park_ns=0; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 wake_ns=0; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 park_bytes=0; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 wake_bytes=0; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 park_submit_ns=0; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 park_copy_ns=0; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 park_map_ns=0; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 park_fence_ns=0; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 park_ready_ns=0; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 wake_submit_ns=0; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 wake_copy_ns=0; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 wake_map_ns=0; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 wake_fence_ns=0; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.
- 2026-11-10 Instance1 wake_ready_ns=0; existing scoped engine elapsed counters overlap; owner/text global; no additive CPU or policy comparison.

- 2026-11-10 catalog-name discovery: affected canonical Image build exit0, kernel119; no8B inference claim; `/workspaces/perfaudit/catalog-name-build-r1-end.json`.
- 2026-11-10 ELF-layout before sample0: 693663733ns across35actualPrograms/113815552loadedBytes; release host load_with only, no fileIO/parse/allocation or guest timing; `/workspaces/perfaudit/loader-layout-before-r1-samples.json`.
- 2026-11-10 ELF-layout before sample1: 675736968ns across35actualPrograms/113815552loadedBytes; release host load_with only, no fileIO/parse/allocation or guest timing; `/workspaces/perfaudit/loader-layout-before-r1-samples.json`.
- 2026-11-10 ELF-layout before sample2: 674383550ns across35actualPrograms/113815552loadedBytes; release host load_with only, no fileIO/parse/allocation or guest timing; `/workspaces/perfaudit/loader-layout-before-r1-samples.json`.
- 2026-11-10 ELF-layout before sample3: 670396406ns across35actualPrograms/113815552loadedBytes; release host load_with only, no fileIO/parse/allocation or guest timing; `/workspaces/perfaudit/loader-layout-before-r1-samples.json`.
- 2026-11-10 ELF-layout before sample4: 668566763ns across35actualPrograms/113815552loadedBytes; release host load_with only, no fileIO/parse/allocation or guest timing; `/workspaces/perfaudit/loader-layout-before-r1-samples.json`.
- 2026-11-10 ELF-layout after sample0: 24949339ns across35actualPrograms/113815552loadedBytes; release host load_with only, first sample bytes equal to before; `/workspaces/perfaudit/loader-layout-after-r1-samples.json`.
- 2026-11-10 ELF-layout after sample1: 16737784ns across35actualPrograms/113815552loadedBytes; release host load_with only, first sample bytes equal to before; `/workspaces/perfaudit/loader-layout-after-r1-samples.json`.
- 2026-11-10 ELF-layout after sample2: 14349739ns across35actualPrograms/113815552loadedBytes; release host load_with only, first sample bytes equal to before; `/workspaces/perfaudit/loader-layout-after-r1-samples.json`.
- 2026-11-10 ELF-layout after sample3: 14003670ns across35actualPrograms/113815552loadedBytes; release host load_with only, first sample bytes equal to before; `/workspaces/perfaudit/loader-layout-after-r1-samples.json`.
- 2026-11-10 ELF-layout after sample4: 13997558ns across35actualPrograms/113815552loadedBytes; release host load_with only, first sample bytes equal to before; `/workspaces/perfaudit/loader-layout-after-r1-samples.json`.
- 2026-11-10 ELF-layout pair: median674383550->14349739ns, change-97.87216947981605percent, ranges[668566763, 693663733]->[13997558, 24949339]; no guest timing/throughput claim; all10samples retained.
- 2026-11-10 ELF-layout validation:5ELF+6FFItests pass, existing test loads15capturedmodules;35actualProgram outputs113815552bytes exactly equal before/after by direct comparison, no digest.

- 2026-11-10 ELF cursor integration: canonical Image kernel120 build exit0; `/workspaces/perfaudit/loader-layout-build-r1-end.json`; host-only pair stays separate from cold-start timing.

- 2026-11-10 prompt-inclusive route exposure: focused-counter/build/GPU all0,10/10complete,Qwen5exact,Flash5references unavailable,mismatchnull; raw `/workspaces/modelos/jobs/perfaudit-route-profile-20261110-r1`; no policy/performance gain claim.
- 2026-11-10 route-profile coexist-qwen-0: TTFTP=39.080886ms,HTTP200,tokens=1,complete=True; all initial/queued samples retained.
- 2026-11-10 route-profile coexist-flash-0: TTFTP=4580.675075ms,HTTP200,tokens=1,complete=True; all initial/queued samples retained.
- 2026-11-10 route-profile coexist-qwen-1: TTFTP=201.071587ms,HTTP200,tokens=1,complete=True; all initial/queued samples retained.
- 2026-11-10 route-profile coexist-flash-1: TTFTP=2240.590293ms,HTTP200,tokens=1,complete=True; all initial/queued samples retained.
- 2026-11-10 route-profile coexist-qwen-2: TTFTP=113.863239ms,HTTP200,tokens=1,complete=True; all initial/queued samples retained.
- 2026-11-10 route-profile coexist-flash-2: TTFTP=1351.037431ms,HTTP200,tokens=1,complete=True; all initial/queued samples retained.
- 2026-11-10 route-profile coexist-qwen-3: TTFTP=2.449555ms,HTTP200,tokens=1,complete=True; all initial/queued samples retained.
- 2026-11-10 route-profile coexist-flash-3: TTFTP=1253.081774ms,HTTP200,tokens=1,complete=True; all initial/queued samples retained.
- 2026-11-10 route-profile coexist-qwen-4: TTFTP=2.413615ms,HTTP200,tokens=1,complete=True; all initial/queued samples retained.
- 2026-11-10 route-profile coexist-flash-4: TTFTP=1124.86432ms,HTTP200,tokens=1,complete=True; all initial/queued samples retained.
- 2026-11-10 Instance2 route delta routed_rows=309600; actual target Expert Program rows including prompt chunks; no unique-Expert/disk/footprint claim.
- 2026-11-10 Instance2 route delta cpu_rows=92168; actual target Expert Program rows including prompt chunks; no unique-Expert/disk/footprint claim.
- 2026-11-10 Instance2 route delta resident_gpu_rows=217432; actual target Expert Program rows including prompt chunks; no unique-Expert/disk/footprint claim.
- 2026-11-10 Instance2 route delta resident_gpu_fraction=0.7022997416020672; actual target Expert Program rows including prompt chunks; no unique-Expert/disk/footprint claim.
- 2026-11-10 Instance2 route delta cpu_fraction=0.2977002583979328; actual target Expert Program rows including prompt chunks; no unique-Expert/disk/footprint claim.
- 2026-11-10 Instance2 steps=85; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance2 step_elapsed_ns=9245326670; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance2 metadata_ns=3249940; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance2 compose_ns=25021268; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance2 poll_ns=931072177; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance2 move_bytes=6084300800; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance2 prefill_steps=85; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance2 decode_steps=0; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance2 router_wait_ns=3859437686; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance2 expert_input_ns=2276617461; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance2 expert_cpu_ns=1690991417; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance2 ple_ns=67398644; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance2 commit_ns=118271781; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance2 policy_ns=271175062; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance2 prefill_step_ns=9245326670; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance2 decode_step_ns=0; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance2 routed_expert_rows_total=309600; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance2 cpu_expert_rows_total=92168; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 route delta routed_rows=None; actual target Expert Program rows including prompt chunks; no unique-Expert/disk/footprint claim.
- 2026-11-10 Instance1 route delta cpu_rows=None; actual target Expert Program rows including prompt chunks; no unique-Expert/disk/footprint claim.
- 2026-11-10 Instance1 route delta resident_gpu_rows=None; actual target Expert Program rows including prompt chunks; no unique-Expert/disk/footprint claim.
- 2026-11-10 Instance1 route delta resident_gpu_fraction=None; actual target Expert Program rows including prompt chunks; no unique-Expert/disk/footprint claim.
- 2026-11-10 Instance1 route delta cpu_fraction=None; actual target Expert Program rows including prompt chunks; no unique-Expert/disk/footprint claim.
- 2026-11-10 Instance1 steps=5; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 step_elapsed_ns=42681840; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 submit_ns=135627; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 device_intervals=5; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 device_ns=42660224; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 invalid_device_intervals=0; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 prefill_device_ns=42660224; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 decode_device_ns=0; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 input_copy_ns=3951; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 output_copy_ns=58; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 index_copy_bytes=0; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 reused_input_bytes=0; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 copy_ranges=0; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 prefill_steps=5; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 decode_steps=0; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 parks=0; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 wakes=0; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 park_ns=0; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 wake_ns=0; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 park_bytes=0; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 wake_bytes=0; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 park_submit_ns=0; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 park_copy_ns=0; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 park_map_ns=0; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 park_fence_ns=0; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 park_ready_ns=0; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 wake_submit_ns=0; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 wake_copy_ns=0; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 wake_map_ns=0; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 wake_fence_ns=0; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.
- 2026-11-10 Instance1 wake_ready_ns=0; scoped existing wire11; route totals lifetime, elapsed timers overlap and are not additive CPU seconds.

- 2026-11-10 native192 TCP before:5870offered,5093complete,777curl7/HTTP0; connection-table128 matches saturation, no application HTTP rejection; old full raw retained.
- 2026-11-10 native192 TCP before: 9failures with126successful requests in flight by client due/done intervals; parsing/dispatch overlap at boundaries, not an exact server socket census.
- 2026-11-10 native192 TCP before: 123failures with127successful requests in flight by client due/done intervals; parsing/dispatch overlap at boundaries, not an exact server socket census.
- 2026-11-10 native192 TCP before: 641failures with128successful requests in flight by client due/done intervals; parsing/dispatch overlap at boundaries, not an exact server socket census.
- 2026-11-10 native192 TCP before: 4failures with129successful requests in flight by client due/done intervals; parsing/dispatch overlap at boundaries, not an exact server socket census.
- 2026-11-10 TCP actual adapter full-capacity test exit0:128owned connections, extraSYN waits, active payload continues, freed slot admits retransmission; `/workspaces/perfaudit/tcp-capacity-host-r1-end.json`; no GPU throughput claim.

- 2026-11-10 native192 SYNafter-r1:build0/TCPtest0/GPU1,0measuredRequests; preHTTP nativeGPUbootstrap case1 timeout-110,vendor10de; not a throughput/connection regression datapoint; raw `/workspaces/modelos/jobs/perfaudit-native192-syn-backpressure-20261110-r1`.

- 2026-11-10 native192 SYNafter-r2:GPU1,0measuredRequests,sameoldImage stage2bootstrap-110,vendor10de; not a connection/throughput datapoint; raw `/workspaces/modelos/jobs/perfaudit-native192-syn-backpressure-20261110-r2`.
- 2026-11-10 placement policy adapter:ASAN/UBSAN compile0/run0,canonical kernel123 build0; GPU policy comparison notyetmeasured; `/workspaces/perfaudit/policy-adapter-ready-r1-end.json`.
- 2026-11-10 native192 SYN-only after-r3 requests=5870; one30s actual sample, no SLO/throughput gain, all5870rows kept; raw `/workspaces/modelos/jobs/perfaudit-native192-syn-backpressure-20261110-r3`.
- 2026-11-10 native192 SYN-only after-r3 complete=5055; one30s actual sample, no SLO/throughput gain, all5870rows kept; raw `/workspaces/modelos/jobs/perfaudit-native192-syn-backpressure-20261110-r3`.
- 2026-11-10 native192 SYN-only after-r3 failed_or_short=815; one30s actual sample, no SLO/throughput gain, all5870rows kept; raw `/workspaces/modelos/jobs/perfaudit-native192-syn-backpressure-20261110-r3`.
- 2026-11-10 native192 SYN-only after-r3 complete_output_tokens=647040; one30s actual sample, no SLO/throughput gain, all5870rows kept; raw `/workspaces/modelos/jobs/perfaudit-native192-syn-backpressure-20261110-r3`.
- 2026-11-10 native192 SYN-only after-r3 ttft_p50_ms=7.653813; one30s actual sample, no SLO/throughput gain, all5870rows kept; raw `/workspaces/modelos/jobs/perfaudit-native192-syn-backpressure-20261110-r3`.
- 2026-11-10 native192 SYN-only after-r3 ttft_p99_ms=None; one30s actual sample, no SLO/throughput gain, all5870rows kept; raw `/workspaces/modelos/jobs/perfaudit-native192-syn-backpressure-20261110-r3`.
- 2026-11-10 native192 SYN-only after-r3 tpot_p50_ms=5.615365866141732; one30s actual sample, no SLO/throughput gain, all5870rows kept; raw `/workspaces/modelos/jobs/perfaudit-native192-syn-backpressure-20261110-r3`.
- 2026-11-10 native192 SYN-only after-r3 tpot_p99_ms=5.831051566929133; one30s actual sample, no SLO/throughput gain, all5870rows kept; raw `/workspaces/modelos/jobs/perfaudit-native192-syn-backpressure-20261110-r3`.
- 2026-11-10 native192 SYN-only after-r3 mismatch_rate_complete=0.6514342235410485; one30s actual sample, no SLO/throughput gain, all5870rows kept; raw `/workspaces/modelos/jobs/perfaudit-native192-syn-backpressure-20261110-r3`.
- 2026-11-10 native192 SYN-only after-r3 guest_host_cpu_seconds=32.6; one30s actual sample, no SLO/throughput gain, all5870rows kept; raw `/workspaces/modelos/jobs/perfaudit-native192-syn-backpressure-20261110-r3`.
- 2026-11-10 native192 SYN-only after-r3 guest_host_cpu_seconds_per_1000_output_tokens=0.05038328387734916; one30s actual sample, no SLO/throughput gain, all5870rows kept; raw `/workspaces/modelos/jobs/perfaudit-native192-syn-backpressure-20261110-r3`.
- 2026-11-10 native192 SYN-only codes:5055HTTP200/curl0,815HTTP0/curl28,0curl7;30s connect timeouts replace refusal, not successful service; goodput168.5rps.
- 2026-11-10 policy-frequency-r1: no policy result/measurement before OSError99(EADDRNOTAVAIL); LRU/static notrun; raw `/workspaces/modelos/jobs/perfaudit-policy-frequency-20261110-r1`.
