# 27B first-token timing, 2026-12-02

Status: the timing intervals are located; a redundant operation that can be
deleted while preserving checkpoint and MTP behavior is **未定位**. No runtime
change or device run is claimed by this report. Benchmark settings and the
README numbers are unchanged.

## Receipts and versions

All times below come from existing jobs; no scene was rerun.

| Receipt | Runtime commit from `inputs.json` | Job suffix | Client TTFT median, ms |
|---|---|---|---:|
| README first token | `5a943415e` | `1795310631820095057` | 56.122 |
| Check 46 | `1e1b78cee` | `1796227780592072200` | 63.932 |
| Check 47 | `4539759db` | `1796231387543180017` | 64.216 |
| Check 48 | `1c955df98` | `1796238615529795664` | 68.528 |

Each job is `/workspaces/modelos/jobs/bench-qwen38-27b-nvfp4-modelos-<suffix>`.
The source records are `client-done.json`, `inputs.json`, and
`guest/eval-boot.log`. The README receipt's host client commit is `9711ddba`;
its build and runtime commit is `5a943415e`. These are different boundaries.
The actual tokenized prompt in these B1 cases has 125 tokens. Its prefill
Steps consume 64 and 61 tokens; the scene names the input length as 128.

## Recent server intervals

Pair the first five `ROLE_REQUEST_ADMITTED` records with the first two
`ROLE_STEP_POSTED` and `ROLE_ROUND_PROFILE` records after each admission.
These are the five B1/in128/out128 repetitions, before the long-input and
B16 groups. `kernel_ns` is device time. `submitted_ns` and `polled_ns` are
owner timestamps; the difference includes service between GPU operations.
In particular, the zero-output first Step keeps its Flight through prefix
publication, so its profile is later than the compute fence.

The table gives medians of repetitions 1–4 separately from repetition 0,
which records the first Program preparations. The receipt median above
continues to include all five repetitions. Interval medians need not sum
to the median of their sums.

| Interval, ms | Check 46 | Check 47 | Check 48 |
|---|---:|---:|---:|
| `admitted_ns - received_ns` | 0.365 | 0.368 | 0.445 |
| First `submitted_ns - admitted_ns` | 0.805 | 0.862 | 0.867 |
| First GPU `kernel_ns` | 22.657 | 22.652 | 22.664 |
| First `polled_ns - submitted_ns` | 35.177 | 35.306 | 36.742 |
| Second `submitted_ns - first polled_ns` | 0.330 | 0.472 | 0.476 |
| Second GPU `kernel_ns` | 25.388 | 25.357 | 25.392 |
| Second `polled_ns - submitted_ns` | 25.574 | 25.606 | 25.766 |
| `second polled_ns - received_ns` | 62.360 | 62.605 | 64.322 |
| Client TTFT, same repetitions | 63.756 | 63.954 | 66.619 |
| Client TTFT minus that server interval | 1.358 | 1.219 | 2.297 |

The last row is a residual covering both ends of the server interval. It is
not a measurement of first-token return alone: `received_ns` is taken at
`admit_body`, and the available `ROLE_REPLY_FLUSHED` record is for terminal
reply retirement. These logs have no timestamp for the first SSE token's
NIC flush. Thus the requested separate first-token return duration is
**未定位** in these receipts.

Repetition 0's first/second admission-or-profile-to-submission intervals are
21.939/30.769 ms (46), 23.437/32.470 ms (47), and 22.516/30.949 ms (48).
Its client TTFTs are 117.431, 121.220, and 119.204 ms, respectively.
They are retained separately instead of being substituted for the warmed
request intervals.

Check 48's five client TTFTs are 119.204, 64.711, 76.962, 68.528, and
64.150 ms. For repetitions 1–4 the corresponding server intervals are
63.219, 69.167, 65.426, and 63.046 ms. The larger third/fourth client
observations therefore include time outside the measured server interval.

## Comparison with the README receipt

The historical log records `ROLE_NATIVE_ROUND prepared/fenced` rather than
the recent admission/post/profile records. Its warmed first/second prefill
GPU medians are 21.854/22.530 ms, compared with approximately
22.65/25.38 ms recently: about 0.80/2.85 ms more device work per request.
The historical receipt has no matching admission, submission, complete
poll, or first-token flush timestamps. A complete historical server
partition cannot be reconstructed from these fields.

For each of the same five requests, subtract the two prefill GPU durations
from its client TTFT. The medians of the device sum and this residual are:

| Receipt | Two prefill GPU intervals, ms | Client TTFT minus those intervals, ms |
|---|---:|---:|
| README | 44.381 | 11.744 |
| Check 46 | 48.044 | 15.882 |
| Check 47 | 48.012 | 16.220 |
| Check 48 | 48.063 | 20.465 |

Thus the first-chunk 12.5–14.1 ms service gap is not itself the regression
against 56 ms: that receipt already contains non-GPU time. The observed
device sum increases by about 3.6–3.7 ms, while the residual median
increases by about 4.1–8.7 ms. The residual includes preparation, checkpoint
service, polling and client/transport time; it cannot assign their
historical contributions separately.

There are two concrete source differences relevant to those intervals:

1. At `5a943415e`, `os/memory/tier/prefix.rs::advance` can commit a SAVE
   into a VRAM shadow, after which `drain` moves it to RAM on a copy
   channel beside later compute. `624a0e6e9` removed the shadow ring,
   separate command arena and background queue. In the current single
   path, `Store::advance` posts the RAM copy on the native Device, and
   `poll_save` retains the ticket through temporary mapping retirement.
   `Instance::poll_step` cannot launch the next state-writing prefill until
   `poll_prefix_publications` has released that Flight. Recent logs place
   `ROLE_PREFIX saved consumed=64 bytes=0x94f2000` before the first
   zero-output profile: 156,180,480 payload bytes are saved in that gap.
   The roughly 12.5–14.1 ms between device time and first post-to-profile
   time includes this path, but is not a device-only COPY measurement.
2. The historical `models/src/qwen3_5/compile.rs::compile_mode` emits the
   target prompt recipe. Current
   `models/src/qwen3/execution/mtp.rs::prepare_hybrid_program` records the
   target and planned prime/second draft passes in one retained Program.
   Its completion answers after those passes. Their separate GPU times
   are not recorded in `ROLE_ROUND_PROFILE`, so the additional device
   time cannot be assigned to an individual kernel from these receipts.

## Remaining work

No verified redundant COPY or draft pass was found to delete. Removing the
64-token SAVE would remove the intermediate reusable checkpoint; removing
the shifted prompt draft pass would omit MTP KV/history consumed by later
decode. Restoring the deleted shadow subsystem would add its separate
arena, queue and execution path. None is included as a performance fix.

The remaining code work is to reduce the blocking save path at
`os/memory/tier/prefix.rs::advance` and
`os/engine/objects.rs::poll_prefix_publications`, or shorten the answer's
dependency on draft work in
`models/src/qwen3/execution/mtp.rs::prepare_hybrid_program`, with the same
checkpoint and MTP state semantics. The current receipts alone do not
resolve which smaller implementation preserves those semantics and
recovers the full 56.122→63.932/64.216/68.528 ms difference. No favorable
receipt is scheduled for reproduction, and no data is relabeled.
