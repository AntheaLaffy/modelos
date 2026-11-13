# Matched Strata activity and GPU grouping metadata

Job `/workspaces/modelos/jobs/bench-strata-matched-clock-r1` completed at
09:30UTC, 2026-11-13. Its ordinary existing distinct-prompt C1 scene ran with
the clock-enabled observer. The scene owner had already updated the hook
before submission: the driver's recorded old/new hook paths are both r2.
There was no actual input override. Workload and benchmark sources were
unchanged by DMA. Warmup and the existing independent reference comparisons
produce11 completed observer records: one16-token warmup and10requests with
128outputs, including the five measured cells.

Guest engine PID **350** comes from the actual GPU activity and clock records.
The server/bench processes341/342 have no GPU kernel activity. The raw
`guest.sh` execs Python `bench.py`, which execs the production server and
spawns the engine named in `server-config.json`; it does not directly exec
the engine at the adapter boundary. Extraction runs on retained JSONL on the
host and needs no live `/proc` or post-exit PID lookup.

The clock file has813,013 successful observations and zero clock issues.
The activity file has1,043,042 GPU kernel records,59,894 GPU copies,
2,093graph launches and one malformed/truncated line. No dropped activity
records are reported by completed buffers. **That does not establish a
complete trace:** the file ends during the fifth pair's decode, before the
last measured request starts, while clock observations continue. Its zero
GPU records mean missing capture, not zero GPU work. All raw data remains.

The first four measured cells, identified by their observer begin timestamps
inside `http-matrix.json`, have the following definite inner windows:

| Cell | Actual input / batched chunk | GPU kernels | Kernel union ms | Copy union ms | Complete copy bytes |
|---|---|---:|---:|---:|---:|
| 0 | 158 /157 | 8419 | 116.907 | 154.747 | 7,559,328,456 |
| 1 | 158 /157 | 8343 | 117.627 | 144.626 | 7,032,510,152 |
| 2 | 154 /153 | 8028 | 113.391 | 121.546 | 5,918,679,656 |
| 3 | 142 /141 | 8129 | 113.265 | 106.216 | 5,152,957,768 |

Each interval is guest engine.generate begin to first native token, including
final decode and any engine work within that window, not pure prefill. Begin
brackets are roughly11–15ms wide; first-token brackets roughly0.2–0.55ms.
Both definite and possible windows are retained in the derived JSON. Copies
include all kinds and work at that boundary, not just streamed Expert blobs.
Reported overlap is zero in this heavily instrumented run. HTTP first-token
times expand to4–5seconds, with most wall time outside GPU activity; the
collector serializes/enlarges host issue gaps. **Do not infer production
copy/compute overlap, CPU-share decisions or the186.47ms floor from it.**

For cell0, exact GPU Q6/H16/plain dequant executes128times/23.736ms and
group gather674times/14.909ms. ModelOS's completion deltas are not directly
comparable isolated durations; they include waits and use different CPU-share
choices and group counts. Nevertheless, exact operations and source paths
now support a concrete architecture correction:

- Strata `src/prefill/prefill.cpp:4030` copies slot/src grouping indices to
  `slot_dev`/`src_dev`; `:4199` copies bounds into `bounds_dev`. GPU quantize,
  MMQ and combine consume those device tables.
- ModelOS previously passed mapped system-RAM `host.va + slot`, `bounds`
  and `identity` directly to these repeated GPU readers. CPU grouping was
  correct, but its metadata placement differed from Strata.

`aeec28b7` adds a small private VRAM mirror through the bounds table. Each
run publishes QMDs **and** the grouped metadata in an ordered two-copy batch,
then releases existing LIST1. Compute's existing LIST acquire fences both
before any consumer. The compute-attached fallback uses the same publication.
CPU routing/readback and grouping keep their original RAM view. All ring
D/C, CPU X/Y and dual-ticket lifetimes remain, with the new object retired
after those fences. `ROLE_FLASH_PREFILL_TABLES` reports metadata traffic
separately from Expert bytes. No GPU code, kernel, arithmetic or shape changes.

Actual host command regressions cover two-copy publication on both transports,
LIST retirement, CE/CPU dependencies and diagnostic/production variants.
Handoff and timestamp-accounting regressions also pass. A single affected
profile0 standard scene follows; no gain is claimed before that result.
The final full c1/c4 confirmation remains after the implementation batch.

The first table-mirror measurement driver (`group-tables-r1`) exited before
starting its build: its environment setup accidentally assigned
`build_env=build_env`. No build subprocess, GPU job or Request was submitted;
this supplies no performance or GPU failure evidence. The corrected r2 driver
has been exercised with CPU subprocess fixtures through success and failed
build paths, including stripping the diagnostic compile flag and checking
build -> official dry-run -> scene order. The new run keeps separate raw names.

`0560975c` reduces all inner/outer request windows in one streaming activity
parse, preserving graph work, clipped-byte semantics and per-PID exclusion;
its existing and multi-window CPU checks pass. Derived full evidence is
`/workspaces/.agent-state/lanes/ws/dma/strata-matched-clock-r1-analysis.json`.
