# Results and provenance

**No final plan-v2 table has been measured.** Existing performance numbers are
**measured under the old setup**. Four-vCPU/user-network/noisy-host observations,
ID-only controls, component checks and full text HTTP requests have different
boundaries. Do not combine their rates or claim an OS gain from them.

| Index | Contents / authority |
|---|---|
| [historical.jsonl](historical.jsonl) | 10,624 numeric report rows at `ef8171b`: every numeric Markdown table/prose row in 378 project reports/guides; exact source line and all numeric tokens |
| [artifacts.jsonl](artifacts.jsonl) | 2,403 retained JSON artifacts: canonical/original path, SHA256, every numeric leaf covered, and direct metadata pointers where present |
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
{"id":"UTC-lane-shape-repeat","table":"q1-serving","boundary":"exact measured endpoints","date":"UTC timestamp","commit":"40-hex source revision","command":["exact","argv"],"configuration":{"plan_version":2,"model":"...","guest":"...","launcher_manifest":"...","quiet_host_receipt":"..."},"raw_data":[{"location":"durable path or URL","sha256":"..."}],"status":"current","setup":"plan-v2","values":{"metric":0}}
```

The snippet is a field example, not a measurement. Include client dispatch
error, actual vCPU/I/O placement, environment/model/image hashes, repeats,
token failures and literal qualification status where required. All final rows
need the shared launcher and quiet-host receipts. Use `superseded` with
`superseded_by` pointing to the replacement **result id**, or `void` with
`void_reason`; preserve the original number. Do not rewrite another lane's row
to disguise a failed stream, changed setup or missing raw artifact. Large data
stays outside Git, with durable locations and hashes in the row.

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
source and retain input/source hashes. Pre-M5 runs stay **diagnostic** and do not
populate final plan tables. A failed gate remains a failed observation even if
a subsequent stock CUDA health guest passes. Hosted unit/lint and required local CPU acceptance are separate receipts.

CPU-accounting correction (rev-eng #9): version 2 counts each process Tgid once.
Earlier explicit-PID costs that summed QEMU plus its CLONE_THREAD vhost TIDs are
**void for CPU cost**. Preserve their raw records; exact-token/text gates and
latencies are separate observations. Cgroup `usage_usec` accounting is unaffected.
Any new CPU-cost pair must use version 2 on both systems; no GPU speedup is inferred
from the host-only regression fixture.
