# Activation checks 46 and 47: completion and teardown

The additional time cannot be attributed to a particular commit from the
existing records: **未核实**. No additional runtime change is justified by
these records. The earlier client/guest startup overlap changes, `09264951c`
and `bce99a9fa`, do not establish the cause of check 47 or a device improvement.

This review reads only the two existing jobs:

- Check 46, `1e1b78cee`: `bench-activation-modelos-qwen-1796227860650855459`.
- Check 47, `4539759db`: `bench-activation-modelos-qwen-1796231472600066696`.

The original jobs, outputs and logs remain under `/workspaces/modelos/jobs/`.
The extracted timestamps, five individual samples and reviewed commit list
are in [the accompanying record](../../results/activation-check47-postclosed-20261202.json).
No scenario was rerun and no deadline or benchmark setting changed.

## After the closed batch

Both `closed.json` records report the completed request. All five subsequent
activation samples report `exact_streams=1`. The following intervals use host
receipt timestamps.

| Interval, seconds | Check 46 | Check 47 | Difference |
|---|---:|---:|---:|
| closed record to activation-cost record | 3.947187 | 4.534310 | +0.587123 |
| Sum of five unload-to-inactive observations | 0.023345 | 0.023233 | -0.000112 |
| Sum of five load-to-ready observations | 2.601874 | 3.127437 | +0.525563 |
| activation-cost record to profile record | 0.002379 | 0.002159 | -0.000220 |
| profile record to perf-done record | 3.152520 | 1.891591 | See below |

The last row compares different endpoints: check 46 completed cleanup;
check 47 received SIGTERM during cleanup. It does not show a completed
cleanup duration for check 47. Its `guest/launcher.json` has no `end_ns`.
The 0.587123-second increase before the final profile consists of
0.525563 seconds in the five load-to-ready observations, -0.000112 seconds
in unload-to-inactive, and 0.061672 seconds outside those intervals.
The records do not split the latter into client startup, traffic, saving and
owner bookkeeping.

`process-rss.jsonl` adds a narrower observation: the first sample after the
last positive QEMU RSS reports zero QEMU RSS, 0.042631 seconds after the final
first-token observation in check 46 and 0.115040 seconds after it in check 47.
These are same-clock observations. Zero RSS does not identify process exit,
reaping, QMP completion, or the cleanup stack; no such attribution is made.

`ROLE_AP parked` belongs to CPU startup, before serving readiness. The
configured `activation_storage=disk` selects unload/load, so these five
samples do not measure retained model park/wake.

## Commit review

The complete interval `1e1b78cee..4539759db` contains ten commits:

| Commit | Runtime relevance and attribution boundary |
|---|---|
| `17f00c860` | Empty GPU notification rings skip a BAR PUT read. No per-call timings identify its contribution during reload. |
| `348cd2455` | Sole channel views retain the producer cursor. Reload uses channel posting, but these records contain no per-post timing attribution. |
| `59fe453be` | Growth statistics run only with pending state demand. No recorded per-call duration identifies a regression. |
| `10a8431c0` | Range statistics use one ordered scan. No recorded per-call duration identifies a regression. |
| `2f6596259` | Changes event-prefix sorting and removes Instance buffer clearing. Completed requests establish the recorded output; they do not attribute latency to these functions. |
| `4539759db` | Removes a test-only mapping accessor and updates tests/documentation; no runtime cleanup change. |
| `7a4635fc5`, `9593489e4`, `f4dff515b`, `5a36416a8` | Measurement records or description changes. |

`eval/perf.py`, `eval/perf_client.py`, `eval/guest.py` and `eval/process.py`
are unchanged across this interval. Both jobs' recorded framework patches
only modify `results/index.jsonl`. The cleanup path joins its observers,
restores affinities, requests QEMU quit, waits for QEMU, and removes the TAP;
the records do not locate the interrupted call within that sequence.

For context, time before the closed record increased by 22.482981 seconds:
scene creation to worker start +4.466359, worker start to model ready
+3.665524, profile start to client ready +13.443312, client done to closed
record +0.871937, and the other three boundaries combined +0.035850.
The largest observed increase remains before requests, but the underlying
cause of that increase is also **未核实**. No function-level measurements in
these two jobs can tie it to one of the reviewed commits.

## Validation

This change adds only the report and extracted record. Rust and Python
production code are unchanged. On base `97466e029`, both `os` and `models`
compile their library and integration tests with and without `kernel`;
the actual `x86_64-unknown-none` release role build passes. The 31 focused
worker and scene tests pass; their source and runtime code are unchanged
by the final synchronization, with no new test failures.
Build and test logs are retained in the Workspace at
`/workspaces/.agent-state/coordinator/pod-agents/fix-activation/verification-postclosed-1856/`.
