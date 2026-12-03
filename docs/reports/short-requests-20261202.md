# Short-request receipts and startup accounting, 2026-12-02

All times are milliseconds. Each CSV row is one recorded request; original job directories and results are unchanged. Empty timing cells mean the receipt has no such field. `ordinal` is the original closed-loop array index. Profiles are paired only when their count equals the closed-loop count. The commit column uses configuration.build.source_identity.commit (or build.repo) where present; framework_commit retains the job commit. In the 2026-11-28 21:36 job these are 3a61509bf and 69402d300 respectively. The CSV includes every 64/1, 512/1 and 1024/1 B1 request, including the first request. This table lists the four later 64/1 requests separately from that first request; no observation is removed from the CSV.

`5554cafc0` is the README approval commit. The 2.279918 ms record in results/tables/q1-serving.json (`perfaudit-20261106-closed-main-64-1-1`) names measured source `a885b90824bf721ca6366e281ada0320d4fe2344`, date 2026-11-06T12:43:11.902149+00:00; its five requests are 2.702463, 2.181716, 2.077914, 2.279918 and 2.315186 ms. It has no per-request client_ttft_s field. The approval commit and measured commit remain distinct Git identities. The original job names framework commit bd30dc5ec7a09bacb58fa0b134f1a302236714f9 and configuration.build.source_identity.commit names measured source a885b90824bf721ca6366e281ada0320d4fe2344; the CSV records both, choosing the build source for commit.

| Date UTC | Commit | 64/1 later request latency ms | 64/1 later TTFT ms | First 64/1 request latency / TTFT ms | Job |
|---|---|---|---|---|---|
| 2026-11-06T12:43 | a885b9082 | 2.702, 2.182, 2.078, 2.280, 2.315 | —, —, —, —, — | 2.702 / — | perfaudit-2026-11-06-matrix-final-r1 |
| 2026-11-28T21:36 | 3a61509bf | 10.147, 58950.588, 4242.764, 4078.324 | 10.104, 58950.510, 4242.688, 4078.240 | 3052.774 / 3052.602 | bench-short-requests-modelos-1795901776378146839 |
| 2026-11-28T21:56 | b9f06c4a7 | 10.405, 10.118, 10.138, 10.078 | 10.360, 10.070, 10.103, 10.041 | 3227.186 / 3226.938 | bench-short-requests-modelos-1795902954685030029 |
| 2026-11-29T09:12 | 5e09f408f | 10.591, 10.183, 10.089, 10.058 | 10.550, 10.114, 10.047, 10.003 | 3084.878 / 3084.630 | bench-short-requests-modelos-1795943505644033076 |
| 2026-11-29T10:00 | 6e3d3ec7c | 8.138, 8.006, 8.286, 8.425 | 8.101, 7.974, 8.257, 8.378 | 3418.670 / 3418.421 | bench-short-requests-modelos-1795946411390763776 |
| 2026-11-29T10:27 | 2bf02f6ff | 7.549, 5.573, 7.515, 7.460 | 7.506, 5.541, 7.476, 7.424 | 3170.468 / 3170.401 | bench-short-requests-modelos-1795948038568008423 |
| 2026-11-29T11:11 | 0d8bdc695 | 6.221, 7.289, 7.307, 7.337 | 6.179, 7.260, 7.244, 7.270 | 3113.402 / 3113.330 | bench-short-requests-modelos-1795950636258186995 |
| 2026-11-29T11:56 | ff25ecc78 | 9.085, 8.632, 8.626, 8.618 | 9.038, 8.581, 8.569, 8.585 | 3117.956 / 3117.711 | bench-short-requests-modelos-1795953367302800013 |
| 2026-11-29T12:07 | 5eb6a8bd7 | 8.708, 8.783, 8.969, 8.918 | 8.665, 8.741, 8.926, 8.873 | 3086.947 / 3086.705 | bench-short-requests-modelos-1795954009188834163 |
| 2026-11-29T12:52 | 6500349df | 7.082, 7.751, 7.779, 7.761 | 7.046, 7.716, 7.743, 7.701 | 2923.726 / 2923.658 | bench-short-requests-modelos-1795956704366288234 |
| 2026-11-29T13:04 | adb80e131 | 8.510, 6.940, 8.663, 8.574 | 8.437, 6.840, 8.593, 8.475 | 2273.750 / 2273.645 | bench-short-requests-modelos-1795957454582416025 |
| 2026-11-29T13:17 | f39bf15ec | 6.782, 6.614, 6.719, 6.516 | 6.727, 6.564, 6.647, 6.475 | 3403.727 / 3403.524 | bench-short-requests-modelos-1795958234963810487 |
| 2026-11-29T13:59 | 9b5cae9f5 | 6.652, 6.520, 6.518, 6.707 | 6.611, 6.487, 6.487, 6.679 | 3074.765 / 3074.690 | bench-short-requests-modelos-1795960736750242072 |
| 2026-11-29T14:44 | e4048e537 | 5.899, 6.400, 6.277, 6.265 | 5.862, 6.370, 6.243, 6.236 | 3377.210 / 3377.115 | bench-short-requests-modelos-1795963456860677572 |
| 2026-11-29T15:12 | 15098d8f4 | 4.099, 3.737, 3.825, 3.798 | 4.059, 3.708, 3.779, 3.764 | 3419.456 / 3419.385 | bench-short-requests-modelos-1795965106505733299 |
| 2026-11-30T01:04 | 2f90ae532 | 4.132, 3.868, 3.887, 3.900 | 4.097, 3.832, 3.857, 3.872 | 3266.072 / 3265.993 | bench-short-requests-modelos-1796000627268217271 |
| 2026-11-30T21:04 | 1b7a09a75 | 15.281, 15.107, 15.219, 15.440 | 15.221, 15.063, 15.151, 15.390 | 2993.711 / 2993.574 | bench-short-requests-modelos-1796072641047897692 |
| 2026-11-30T22:31 | f8360987c | 15.314, 15.297, 15.332, 15.325 | 15.241, 15.235, 15.264, 15.249 | 3113.777 / 3113.526 | bench-short-requests-modelos-1796077886823307100 |
| 2026-12-01T00:36 | 63aa0fe93 | 15.491, 15.381, 15.155, 15.155 | 15.433, 15.352, 15.102, 15.119 | 3033.603 / 3033.534 | bench-short-requests-modelos-1796085392917847677 |
| 2026-12-01T03:07 | 836b32973 | 13.879, 14.902, 14.956, 14.760 | 13.820, 14.842, 14.880, 14.717 | 2363.246 / 2363.177 | bench-short-requests-modelos-1796094413190098759 |
| 2026-12-01T04:33 | 72700a6e9 | 13.948, 13.688, 13.603, 13.510 | 13.888, 13.650, 13.548, 13.468 | 2927.431 / 2927.327 | bench-short-requests-modelos-1796099607689344406 |
| 2026-12-01T08:02 | 6955f6ea9 | 3.506, 3.507, 3.523, 3.632 | 3.471, 3.474, 3.494, 3.560 | 2921.693 / 2921.623 | bench-short-requests-modelos-1796112111971943392 |
| 2026-12-01T09:18 | 4f3fd4582 | 3.754, 3.646, 3.589, 3.704 | 3.697, 3.588, 3.561, 3.651 | 2817.692 / 2817.626 | bench-short-requests-modelos-1796116702461277557 |
| 2026-12-01T10:06 | 64492a93e | 3.736, 3.642, 3.694, 3.642 | 3.701, 3.597, 3.654, 3.602 | 2870.496 / 2870.417 | bench-short-requests-modelos-1796119545657565534 |
| 2026-12-01T12:25 | 574636034 | 3.786, 3.569, 3.458, 3.592 | 3.752, 3.537, 3.424, 3.565 | 2868.602 / 2868.514 | bench-short-requests-modelos-1796127914693665343 |
| 2026-12-01T13:06 | 25ca75347 | 3.684, 3.677, 4.907, 3.699 | 3.636, 3.625, 4.831, 3.651 | 7.887 / 7.792 | bench-short-requests-modelos-1796130348139823432 |
| 2026-12-01T16:42 | dabbd0c70 | 3.879, 4.110, 4.103, 3.445 | 3.824, 4.066, 4.063, 3.409 | 9.155 / 9.071 | bench-short-requests-modelos-1796143341716234324 |
| 2026-12-01T17:13 | 334f8edf2 | 3.742, 3.761, 3.851, 3.834 | 3.697, 3.705, 3.800, 3.773 | 7.830 / 7.770 | bench-short-requests-modelos-1796145201550532746 |
| 2026-12-01T18:53 | a6783ac07 | 3.478, 3.487, 3.530, 3.506 | 3.443, 3.453, 3.498, 3.471 | 7.597 / 7.553 | bench-short-requests-modelos-1796151213788645633 |
| 2026-12-01T19:03 | 1edb69811 | 3.648, 3.639, 3.306, 3.641 | 3.572, 3.593, 3.225, 3.581 | 7.872 / 7.820 | bench-short-requests-modelos-1796151815718626971 |
| 2026-12-01T20:04 | ecea16b41 | 3.586, 3.539, 3.591, 3.520 | 3.548, 3.477, 3.545, 3.492 | 7.473 / 7.427 | bench-short-requests-modelos-1796155422892050798 |
| 2026-12-01T21:03 | db911a90f | 3.447, 3.507, 3.555, 3.524 | 3.411, 3.443, 3.502, 3.480 | 7.715 / 7.669 | bench-short-requests-modelos-1796159015678697042 |
| 2026-12-01T23:13 | c295ca6b7 | 3.748, 3.530, 3.451, 3.376 | 3.693, 3.460, 3.416, 3.339 | 7.180 / 7.132 | bench-short-requests-modelos-1796166788616480606 |
| 2026-12-02T00:09 | a6af646b6 | 3.566, 3.489, 3.545, 3.535 | 3.533, 3.435, 3.480, 3.505 | 7.466 / 7.415 | bench-short-requests-modelos-1796170125882766694 |
| 2026-12-02T01:09 | 71889f4db | 3.657, 3.565, 3.477, 3.522 | 3.622, 3.510, 3.410, 3.487 | 7.668 / 7.619 | bench-short-requests-modelos-1796173723078629186 |
| 2026-12-02T05:08 | 2da7591dc | 3.472, 3.512, 3.205, 3.551 | 3.439, 3.456, 3.124, 3.501 | 7.868 / 7.814 | bench-short-requests-modelos-1796188110700037383 |
| 2026-12-02T07:17 | 632e454fb | 3.626, 3.368, 3.443, 3.496 | 3.583, 3.325, 3.395, 3.468 | 7.579 / 7.534 | bench-short-requests-modelos-1796195813653889774 |
| 2026-12-02T08:08 | fdfc1d611 | 3.549, 3.472, 3.156, 3.580 | 3.516, 3.425, 3.128, 3.532 | 7.646 / 7.594 | bench-short-requests-modelos-1796198901060735301 |

| 2026-12-02T10:45 | cc13b9bf6 | 3.713, 3.782, 3.477, 3.514 | 3.662, 3.730, 3.449, 3.485 | 7.799 / 7.754 | bench-short-requests-modelos-1796208331964168729 |
| 2026-12-02T12:02 | fb4f8a6f2 | 3.697, 3.749, 3.548, 3.664 | 3.618, 3.678, 3.491, 3.597 | 8.290 / 8.214 | bench-short-requests-modelos-1796212926256188950 |

## Failed scenes

The companion receipts-without-loops.csv records each job that has no closed-loop array, with its original commit, date and error. These job directories and logs remain available.

Generated from 51 job directories: 585 individual short-request observations; 11 receipts without closed-loop arrays.


## Request path and completed deletions

The README approval commit is 5554cafc0; its 2.279918 ms result names measured
source a885b9082. These are separate commit identities. The 10.137581 ms
request belongs to b9f06c4a7, 2026-11-28 21:56. The requested 92 ms first-token
number has no matching 64/1 row in the inspected receipts; the CSV retains the
actual available first-token fields, without substituting another scene's data.

The request path was compared at 5554cafc0 and 6086a9fe4. The following are
source changes along that path, not independent allocations of the measured
latency difference to individual commits.

| Stage | Confirmed work and present implementation |
|---|---|
| HTTP receive | `os/server/serve.rs::read` grows the connection buffer as needed. d0fcd1248 removed its release on an empty nonblocking read, avoiding allocation on every empty poll. Fragmented reads, restart and reset retirement have a TCP regression test. |
| Tokenize and admit | `retain_wire` invokes the bound tokenizer once and retains the encoded wire across capacity retries. `admit_body` reserves the prompt/KV and calls the existing admission policy. f204a1c45 deferred the admission serial record into RAM. |
| Prompt and prefix | 6e3d3ec7c stopped dividing a complete dense prompt before its final token merely to save a shorter prefix. 2bf02f6ff and 0d8bdc695 removed output's wait for prefix snapshot preparation while retaining the snapshot reader/fence. |
| Step construction | `models/src/qwen3/execution/mod.rs` prepares the metadata, binds a retained Program and creates one GPU node; the owner retains its actual Step ticket and completion proof. |
| Program recording | e4048e537 retained fixed single-request prefill encoding. The current `Preparation::record_dense` checks its geometry cache before recording; repeated same-shape requests use that cache. |
| Upload and launch | The current metadata COPY contains the live rows, positions and KV indices. 449839f16 shrank same-slot descriptor publication; 925ff9e6f also retains coherent command bytes in the shared binding slot. The remaining four-byte descriptor COPY carries the existing submission ordering. No replacement kernel or alternate submission path was added. |
| GPU completion and sampling | The same Program runs the original sampler and publishes readback. Retirement validates the GPU's token values before KV Commit, then releases the retained ticket. Device-return validation remains at this boundary. |
| Serial | FIFO batching, deferred admission and removal of per-round synchronous diagnostics are already on main. The current round profile is recorded in RAM; serving sends the terminal frame and flushes the transport before flushing remaining diagnostic bytes. |
| Response | 576986bd6 removed the final token's repeated decode and serialization. The budget-ending op16 returns the final frame once. Partial writes, render retry, UTF-8 completion and decoder/Request release remain covered. |

The last two confirmed deletions were already pushed before this continuation:
576986bd6 (Decode and serialize the final SSE token once, +667/-75,
production -11) and d0fcd1248 (Keep HTTP input storage across empty socket polls,
+59/-1, production -1). Both issues also existed at the approval version, so
neither is assigned as the sole cause of the historical 2.28 to 10 ms change.
Their earlier physical check requests remain in the existing device ledger.

Check 42 at fb4f8a6f2 includes both changes and completed all 15 requests.
Its first 64/1 latency/TTFT was 8.289678/8.213876 ms; the next four latencies
were 3.697272, 3.748915, 3.547789 and 3.663563 ms (median 3.680417 ms), with
TTFT median 3.607584 ms. Owner wall median was 2.291094 ms; the device interval
median was 1.879552 ms. These are overlapping intervals, not an additive CPU/GPU
partition. Other mainline changes are present in the same check; this receipt
alone does not isolate the effect of either deletion. The recorded latency is
still above the approved 2.279918 ms. This continuation changes data/reporting
only; it introduces no further runtime change or repeat measurement.

## Check 41: accounting for the 60-second termination

Sources: `results/short-requests-startup-20261202.json` records the selected
original timestamps, memory receipt and process observations. The underlying
jobs are `/workspaces/modelos/jobs/bench-short-requests-modelos-1796209714208153465`
(check 41, b5695dd69) and
`/workspaces/modelos/jobs/bench-short-requests-modelos-1796212926256188950`
(check 42, fb4f8a6f2). Their confirmation directories are
`confirmation.GJHp4zwH` and `confirmation.GIWxf9Qc` under
`/workspaces/.agent-state/lanes/ws/codex/design-review/checkpoints-530`.
All times below are UTC on 2026-12-02. Artifact times are recorded write times,
which bracket stages; they are not per-function CPU timers.

| Stage / observed endpoints | Check 41 | Check 42 |
|---|---|---|
| Scene/job name allocated -> CPU math object written | 11:08:34.208 -> 11:08:59.195; 24.987 s | 12:02:06.256 -> 12:02:14.153; 7.897 s |
| Math object -> merged role object | 0.119 s | 0.109 s |
| Merged role -> bzImage written | 13.120 s | 10.293 s |
| bzImage -> boot disk written | 0.514 s | 0.404 s |
| Total name allocation -> boot disk written | 38.739 s | 18.703 s |
| Boot disk -> submission.json saved | 0.861 s | 0.787 s |
| submission.json -> inputs.json saved | 7.741 s | 0.864 s |
| inputs.json -> job.json saved / client start boundary | 0.145 s | 0.131 s |
| job.json -> perf-done.json | 12.286 s, ending with SIGTERM | 37.324 s, including completed client initialization, guest launch and requests |
| perf-done.json -> done.json | 0.640 s | 1.672 s |

Check 41's Rust role archive timestamp is 11:00:28.866, before this job was
named. The boot-build receipt and log do contain CPU math production, merged
role linking, Linux image linking and disk packaging. The build bracket does
not provide separate start/end timers for Cargo-slot acquisition, host-memory
admission, CPU scheduling or each producer. Its 38.739 s cannot be divided
further into those causes using the retained records. It must not be described
as 38.739 s of fresh Rust compilation.

The RSS trace begins only after submission, so it does not observe the preceding
boot-build bracket. In its 20.197-second observation window, the preparation
worker is present from offset 0; a Git child is observed at 7.469-7.676 s;
`perf.py` and its Python benchmark child are observed from 7.882 s. Their
recorded process birth times are 7.770 and 7.830 s after the first sample.
The 100 ms polling interval bounds observation precision. `client.log` is empty;
there is no `client-ready.json`, `client-start.json`, guest directory or QEMU
process. The sampled job-tree peak is 725843968 bytes (692.219 MiB), below its
8589934592-byte host budget, and `memory.json` records no budget-exceeded error.
The `cgroup_error=EBUSY` selects the RSS watchdog; it does not record a guest
memory admission wait or a memory-limit kill.

At the measured commit, `eval/perf.py` starts `perf_client.py` and waits for
`client-ready.json` **before** calling `launch`. `eval/perf_client.py` writes
that marker only after importing the upstream harness and Torch. Therefore the
last approximately 12.3 s were in client initialization before guest launch;
the records do not identify the particular import or its CPU/I/O split. Guest
memory admission, QEMU initialization and GPU boot had not started. No request
latency or first token was produced by check 41.

The wrapper log explicitly says `11:09:33 run20: 60 s reached, SIGTERM perf.py
549733`. `perf-done.json` at 11:09:33.981 records that signal; it is 59.773 s
after the job-name timestamp, followed by cleanup to 11:09:34.621. The wrapper's
60 s is its early-termination threshold, not a guest boot duration. The retained
`run20.sh` applies that threshold at `LIMIT - 120` to allow teardown. No timeout
or benchmark setting was changed during this analysis.

## Check 42: recorded continuation through startup

This existing successful check supplies the following stage observations;
it was not rerun. `job.json` was saved at 12:02:26.741 and `client-ready.json`
was written at approximately 12:02:40.926 (file mtime), a 14.185 s bracket.
The launch object then records `start_ns=1796212960980668139`, 12:02:40.981.
Its guest memory receipt records **5.017290 s** of acquisition wait for
34816 MiB (32768 MiB RAM plus overhead). QEMU is first observed 20.225 s after
the RSS trace's first sample. QEMU's own start-to-resume interval is
**4.721548 s**: socket wait 0.030883 s, greeting wait 2.773669 s, capabilities
wait 1.914985 s, with the remaining milliseconds including pinning and resume.
The client is released at 12:02:55.855; client-done is written at approximately
12:02:56.398 and perf-done at 12:03:04.066 after guest teardown.

Thus check 41 spent about 20.036 s more in the name-to-disk build/preparation
bracket and 6.877 s more freezing inputs than check 42. At the termination point
it had reached client initialization. The records do not establish that
concurrent compilation took its CPU time, and that earlier explanation has no
measured attribution. Check 42's explicit guest-memory wait belongs to check 42;
it is not transferred to check 41.

## Validation and scope

The CSV now holds 600 individual requests, preserving all previous 585 rows and
adding check 42's 15 rows. Existing raw results, job outputs and measurements
remain intact. Startup records link both jobs to their measured commits.
No device/guest was started, and the benchmark, README, paper and design were
left as supplied. Existing four-byte descriptor publication, actual GPU return
checks, KV/prefix fences and hardware mechanisms were retained.

At 6086a9fe4, all four os/models plain/kernel `cargo test --no-run --lib --tests`
checks, the x86_64-unknown-none release role build, and plain/kernel server tests
passed (37 tests in each server configuration). The first models-kernel compile
was terminated by SIGKILL while building core in the default-policy dependency;
the same check subsequently passed without any source change. Both logs are
retained in `coordinator/pod-agents/short-perf/verification/timeline-41/` in the
local workspace state. This continuation has production delta 0; the two prior
runtime fixes together removed 12 production lines, excluding tests.


## Checks 43/44: remaining request time and UART retirement

Existing receipts, without rerunning a scene, were added to the CSV (600 ->
630 rows). The previous 600 rows are field-for-field unchanged. The complete
15-request profiles from each job, their original log line numbers and all six
profile timing fields are in `results/short-requests-phases-20261202.json`.

| Check | Measured commit | Date UTC | 64/1 latency median, all five | Later four | Later-four TTFT | Owner wall | Device interval |
|---|---|---|---:|---:|---:|---:|---:|
| 43 | 925ff9e6f | 2026-12-02T13:09 | 3.516697 | 3.476888 | 3.440844 | 2.139850 | 1.880448 |
| 44 | 878cd9845 | 2026-12-02T14:30 | 3.542742 | 3.537502 | 3.499082 | 2.209931 | 1.880960 |

The all-five medians reproduce the task's 3.517/3.543 ms figures. The first
request is retained separately in the JSON/CSV: 7.974890/7.922082 ms latency/TTFT
in check 43, and 7.865597/7.809385 ms in check 44. The approved measured record
remains 2.279918 ms at a885b9082. Neither it nor any other record was rerun or
reclassified.

`ROLE_ROUND_PROFILE.wall_ns` is not just GPU waiting time. At both measured
commits, `platform::entry` captures `now` before `stage::pass_once`; serving
then admits before `engine::pass_once`. `owner_loop::pass` uses that same
`now` for `posted_at` when it submits, and the `now` of the completion pass
for the other endpoint. Consequently wall includes serving/admission and
preparation in the post pass, intermediate polling passes and device work;
it excludes the completion pass's later retirement/framing work. Device
`kernel_ns` spans the recorded Program, including its ordered COPY/launch and
sampler work. It is not an isolated matrix-kernel timer.

| Request stage | Current source and existing timing boundary | Measured-source a885b9082 path |
|---|---|---|
| HTTP receive and parse | `net::stack::poll` -> `serve::read`; client headers are 1.279500/1.421000 ms later-four medians, including client send, TCP, admission and initial submission. No separate receive CPU timestamp is retained. | `mos_net_poll` -> `receive_one` -> `parse_header`; same direct tap/vhost TCP network in the launch receipt. |
| Tokenize and admit | `retain_wire` -> `text_binding::open` -> upstream `encode_batch`/adopt -> `engine::admit` -> private KV reservation and prefix lookup; encoded bytes survive capacity retries. These occur within the initial wall pass; there are no independent stage timers in these receipts. | `parse_body` posts upstream `mos_text_http_prepare` to the text worker; `poll_text` adopts its wire before `admit`/`mos_admit_batch`. The upstream text encoder also uses `encode_batch`. |
| Step construction and submission | Planner -> `prepare_program_step` -> geometry-cache lookup -> per-slot metadata and COPY operand binding -> GPU post. At 925ff9e6f same-slot coherent command storage is retained; current main also uses the common Program Step. No per-request re-recording or full descriptor reupload is needed on a cache hit. | Owner `post_step` -> `mos_submit` with existing native command production. The earlier approved source and later Rust rewrite are different source paths, so a call-count difference alone supplies no latency amount. |
| GPU and sampling | Recorded target Program includes the original sampler, then its actual completion/readback is polled. Later-four device medians are 1.880448/1.880960 ms. No kernel is changed. | Original target native Program and sampler; the approved receipt has no per-request device interval to subtract from these. |
| Poll and retirement | Later-four owner-wall medians are 2.139850/2.209931 ms. Per-request wall-minus-device median is 0.259930/0.327371 ms. These residuals include preparation, submission, observation and intervening work, not just CPU waiting. `fill/copy/cpu/wait` are recorded zero for every one-token round here; zero does not establish zero cost for those phases. | `poll_step` -> `mos_poll` -> raw output queue -> acknowledgement; no ordinary per-round serial flush in the owner HTTP loop. |
| Decode and reply | `serve::drain` writes headers, decodes/frames one final SSE event, writes its terminal marker, flushes the original transport, then releases the Request. Later-four first-token-to-stream-end medians are 0.036610/0.036521 ms. These host intervals do not isolate server decode CPU time. | `event_one` -> `mos_owner_text_event`, `send_one` -> network flush; terminal text and Request cleanup use their existing output queue. |
| Diagnostics after reply | Before this deletion, terminal release also synchronously called `ring::flush`; the serialized owner could not return to receive/admit until all retained UART bytes were sent. The C owner has no corresponding per-request diagnostic drain. | No UART flush in `release_request` or `send_one` on ordinary successful requests. |

For each request the recorded latency minus wall is 1.253534-1.377041 ms in
check 43's later four and 1.311548-1.416792 ms in check 44's later four.
These are arithmetic residuals between different timing boundaries: they
contain transport/client work outside the owner window and completion-pass
work after its timestamp. They are not an independently measured server stage.
Headers overlap the wall interval, so adding headers + wall is incorrect.
The old source has no corresponding per-request wall or receive/return clock,
which prevents assigning the entire 1.236779/1.262824 ms all-five median gap
from 2.279918 ms to an individual function from these records alone.

One concrete additional wait is removed: terminal HTTP retirement no longer
synchronously empties the UART ring. The completion pass appends its new
220-byte round profile after its last pending-fence poll, so even an otherwise
empty ring owes at least 14 batches at the observed 16-byte FIFO credit; this
is a call/byte count, not a measured UART duration. The existing `poll_serial` call is moved
from two engine-fence branches into the serving pass after transport drainage.
It advances at most one ready FIFO batch per pass, also during idle passes and
between requests. A UART without credit returns immediately. This uses the
same ring, transmitter and byte order, retains all admission/round/prefix
records, and introduces no thread, buffer or timing threshold. Direct rare
output, failure output and full-ring flush behavior remain available. The
change removes the retirement wait as code behavior; its contribution to
physical request latency still needs the requested short-request device
receipt. No numerical speedup is assigned to it.

Host verification at d6b1c7076 before the deletion: server tests 37/37 and
log tests 15/15 in both ordinary and kernel configurations. After the deletion,
server 37/37, log 15/15 and Instance 34/34 tests pass in both configurations; all four
os/models `cargo test --no-run --lib --tests` checks and the real release role
build pass. Existing ring tests cover a busy UART returning no bytes, partial
FIFO drainage, compaction, byte order and direct output finishing a partial
line. Existing server tests cover partial writes, terminal flush/release retry,
framing and decoder lifetime. Logs are retained in the workspace at
`coordinator/pod-agents/short-perf/verification/serial-20261202/`.

The remaining work is physical confirmation of this named retirement wait and
further attribution of the residual outside the owner timing window. The
available receipts do not contain the separate HTTP/tokenize/admit/build/
submit/sample/reply clocks needed for a unique numerical partition. The
single requested physical scenario is short-requests-modelos, comparing this
change with its parent while retaining headers, TTFT, all round fields and
serial record order. No benchmark setting, README, paper, design, kernel or
Image is changed by this continuation.


## Empty output passes and repeated TCP polling

At e150d9103 the serving pass already calls `Net::flush` before admitting
requests and polling the Step. `serve::drain` then unconditionally calls it
again, including every GPU-busy pass with no output. Each call services the
NIC, bounded ingress and egress, socket retirement and listener provisioning.
The approved measured source a885b9082 calls its second `mos_net_flush` only
on receive, output or Step completion (`serve/core/http-owner.c:755-757`).
This repeated work is confirmed by source and a host hardware-seam regression;
its device duration is not present in the existing round fields.

Drain now returns when it wrote zero bytes and has no unacknowledged terminal
rows. The next serving pass advances TCP as before. Initial SSE headers,
partial writes and terminal acknowledgements retain their flush. In particular,
a terminal flush failure leaves the exact handle pending, and its retry still
flushes even when the frame was already queued by the previous call.

The new regression fails on the unmodified implementation: after serving has
polled the fake NIC nine times in total, an empty drain increments it to ten.
With the change, eight waiting passes make eight NIC polls instead of sixteen;
initial headers still cause the output poll. Ordinary and kernel configurations
each pass 38 server tests and one network test, compared with 37 and one on
e150d9103 before the regression. Existing terminal-flush failure, release retry,
partial-write, framing and decoder-lifetime tests retain their results.
The NIC substitute counts calls; the production TCP implementation is used.

The early return adds three production lines (90,409 -> 90,412); the task's
four runtime changes together remove 20 production lines, excluding tests.
The subset's validation records are in
`coordinator/pod-agents/short-perf/verification/tcp-poll-20261202/`, and
`results/short-requests-tcp-poll-20261202.json` records the call counts.
No device was started, and no new latency is assigned to either this deletion
of work or the preceding UART retirement change. The existing 630 request
observations, the 2.279918 ms record, benchmark settings and raw logs remain
as recorded. The requested short-request device check and attribution of the
remaining latency outside the owner window are still outstanding.

All four os/models ordinary/kernel `cargo test --no-run --lib --tests`
checks and the x86_64-unknown-none release role build passed before delivery.


## Check 45 received during delivery

The existing job `bench-short-requests-modelos-1796224133452134674`, dated
2026-12-02T15:09:11.931997+00:00, records measured/framework commit 8cb27e48e.
Its 15 requests are appended to the CSV (630 -> 645); the original 630 rows
remain byte-for-byte unchanged. The original profile fields and log line
numbers are appended to `results/short-requests-phases-20261202.json`.

64/1 latency median is 3.420663 ms over all five requests and 3.409916 ms over
the later four; later-four TTFT is 3.372999 ms. The first request's latency
and TTFT are 7.390764 and 7.346377 ms. Later-four owner wall is 2.140690 ms,
with a device interval of 1.882352 ms. Per-request latency-minus-wall is
1.256069, 1.250336, 1.410556 and 1.064494 ms for the later four. These remain
overlapping host/owner/device boundaries, as described above.

The measured commit precedes both 750e20e7b (UART retirement) and 78eb9a469
(empty-output TCP polling). This receipt therefore records the earlier path;
it supplies no elapsed-time measurement of either change. No request was
started or repeated during this import. The two named changes are registered
for the same short-request device check; their device effect and the remaining
phase attribution are outstanding. This receipt-only update changes no
production source and uses the preceding delivery's unchanged-source checks.


## Remaining latency: explicit server boundaries

The latest available short-request job at this continuation is still check 45,
measured at 8cb27e48e. Its later-four 64/1 median is 3.409916 ms; the approved
record remains 2.279918 ms at a885b9082. The prior UART/TCP changes are newer
than that measured revision. No additional device observation is attributed
to them, and no scene was rerun here.

The existing wall clock ends at the **start** of the completion pass. It does
not bound the work that pass performs before sending the token. Accordingly,
latency minus wall cannot identify a transport wait or a particular CPU
function. The retained receipts contain no clock after compute collection or
HTTP flush. This missing boundary is in `owner_loop::pass` and `serve::drain`,
not an absent GPU device-return check.

The existing deferred diagnostics now retain these owner-clock endpoints;
all numbers use the existing sixteen-digit hexadecimal wire representation.

| Endpoint | Record / field | Exact boundary |
|---|---|---|
| P | REQUEST_ADMITTED.now_ns | Start of the serving/admission pass, unchanged. |
| R | REQUEST_ADMITTED.received_ns | Complete body reaches admit_body, before encode/adopt and engine admission. |
| A | REQUEST_ADMITTED.admitted_ns | A row's engine admission returned successfully. |
| S | STEP_POSTED.submitted_ns | Successful owner post returned; pass_ns joins it to P. |
| O | ROUND_PROFILE.pass_ns | Start of the pass observing completion; old wall_ns remains O minus P. |
| F | ROUND_PROFILE.polled_ns | Compute collection/retirement and token acknowledgement returned. |
| T | REPLY_FLUSHED.framed_ns | Drain has framed/enqueued output, immediately before Net::flush. |
| W | REPLY_FLUSHED.flushed_ns | Net::flush returned successfully, before terminal Request release. |

For this task's single-row, single-round requests, R-P covers receive/parse and
the admission policy walk; A-R covers tokenizer/adopt and reservation; S-A
covers remaining admission and Step preparation/post; O-S spans device execution
and intervening owner passes; F-O covers completion-pass serving, activation,
collection and Commit; T-F covers the remainder of owner dispatch and response
framing; W-T covers the final transport poll. These successive **server**
intervals can be summed to W-P. GPU kernel_ns overlaps them and must not be
added. The GPU may begin before post returns, so O-S is not a pure GPU timer.
The request's full client latency still includes work outside P..W.

This is a boundary record, not a speedup or a new benchmark setting. No queue,
wait, threshold, tokenizer algorithm, validation rule or GPU kernel is added.
The existing ring and one-batch UART progression carry the extra records;
full-ring behavior and partial-write/flush/release retries remain unchanged.
For a partially written stream, T and W belong to the terminal flush attempt,
not the first attempt to frame it. Session/request IDs identify reply records;
instance/pass times and record order join the single-round records. No new
per-connection state or retained timing table is introduced.

Physical work remaining: use the queued short-requests-modelos check covering
these endpoints and the existing UART/TCP deletions to locate the residual,
then remove the identified work. The 2.279918 ms record is not requested again.

Host verification at parent 3c76c00d4 and with the added endpoints: server
38/38, owner loop 15/15 and log 15/15 in both ordinary/kernel configurations,
with identical individual outcomes. All four os/models no-run checks and the
real x86_64-unknown-none release role build pass. The two expanded existing
notes occupy 272 and 256 bytes in the existing 352-byte formatter. Validation
logs are retained under coordinator/pod-agents/short-perf/verification/
boundaries-20261202. This continuation adds 15 production lines; the task's
previous deletions removed 20, leaving a cumulative reduction of 5 lines,
excluding tests. There is no new device latency result for these endpoints.


## Fenced replay without an unchanged descriptor upload

Source baseline: 722b1e94e. The latest retained short-request job at this
continuation is still bench-short-requests-modelos-1796224133452134674,
built from 8cb27e48e. It precedes the UART/TCP changes and the additional
request boundaries at 32da8eb05. No measured latency is assigned to this change.

`ProgramTemplate::prepare` already limits a current slot to its per-Step
patch sites. However, `relocation::apply` still encoded a four-byte descriptor
COPY when none of those sites changed descriptor bytes. The recording's
initial 23 words are that COPY and its acquire. A current slot has the same
installed Program as its preceding successfully fenced Step; the unique slot
lease excludes another writer. The next Step can therefore submit the intact
command suffix starting at word 23. Its ordinary input COPY has its own
release/acquire, and the timing, compute roots, worker dependencies and final
SYS release remain in that suffix. This deletes one device COPY and one
acquire per such replay, and 92 bytes from the submitted pushbuffer. It does
not turn a timestamp, a timeout or a prepared-but-unfinished Step into a fence.

First use, a different installed Program/slot, cancellation and overwritten
recording storage still require the full descriptor publication. Changed
worker/argument descriptors retain their existing partial upload. The new
Channel/Step regression observes the actual GPFIFO address and word count
across first use, a fenced replay, a cancelled replay, full restoration
and another replay. The existing worker relocation tests still compare the
materialized descriptor image with a fresh recording.

The approved measured source a885b9082 runs the older C HTTP owner, which
polls its model Step, services text, polls TCP, admits and posts, then drains
output. Current Rust serving admits before its engine pass and drains in
the same pass. Existing checks 43/44 expose only the outer post-to-completion-
pass-start interval and the overlapping device interval. Their zero
fill/copy/cpu/wait fields do not time the uninstrumented CPU work. In
particular, they cannot divide completion-poll retirement, final sampling/
decode, framing and transport flush. Those boundaries are already recorded
by 32da8eb05 but have no corresponding device receipt yet. The full
3.409916-to-2.279918 ms difference remains to be located using that receipt;
the small redundant upload found here is not asserted to explain it.

Verification and command logs: coordinator/pod-agents/short-perf/verification/
descriptor-replay-20261202. The first local invocations used the shell's
underlying Cargo because its default PATH omitted the coordinator wrapper.
Subsequent baseline and delivery commands explicitly put that wrapper first
in PATH, use four build jobs and run one Cargo at a time. All original logs
are retained. No device was launched or benchmark setting changed.


Delivery verification: baseline Program tests pass 25/25 in each host
configuration; modified tests pass 26/26 in each. Qwen native integration
is 16 passed / the same six failed at 722b1e94e and with this change;
qwen-comparison.json records their names and no new failures. All four
os/models plain/kernel no-run checks and the real x86_64-unknown-none
release role build pass. Production code is 90,498 -> 90,503 (+5, excluding
tests); the earlier short-request changes including boundary records total
-5, so the complete task's cumulative production delta is zero. The extra
recording extent selects the existing command suffix; no alternate execution
path, allocation, per-request graph recording or internal validation was added.


## Check 46: complete request boundaries and empty notification polls

The new retained job `bench-short-requests-modelos-1796227735730800223`
built and measured `1e1b78cee7`. Its receipt date is
2026-12-02T16:09:12.290924+00:00. It includes the UART/TCP changes, the
request-boundary records and the unchanged-descriptor upload removal.
It completed all fifteen requests. This continuation reads that existing
receipt; it launches no device and repeats no measurement. The CSV appends
fifteen rows (645 -> 660), preserving the preceding bytes. Full original
measurements, hexadecimal fields decoded as integers, source line numbers,
server endpoints and per-request intervals are retained in
`results/short-requests-boundaries-20261202.json`.

The first 64/1 request latency/TTFT is 7.817172/7.771231 ms. The later four
latencies are 3.762550, 3.724554, 3.385776 and 3.419390 ms (median
3.571972 ms); TTFT median is 3.530459 ms. These numbers describe the measured
commit as a whole. The existing check 45 at 8cb27e48e remains 3.409916 ms;
this receipt does not isolate each intervening change's contribution.

| Interval | Exact work bounded | Later-four 64/1 median ms |
|---|---|---:|
| P_R_ms | P -> R: pass start to complete-body admission entry | 0.011482 |
| R_A_ms | R -> A: tokenizer/adopt and engine admission | 0.076865 |
| A_S_ms | A -> S: remaining admission, Step preparation and submit return | 0.382377 |
| S_O_ms | S -> O: submit return to completion pass start | 1.750180 |
| O_F_ms | O -> F: serving, activation, compute poll/Commit and acknowledgement | 0.343870 |
| F_T_ms | F -> T: remaining owner dispatch and response framing | 0.004438 |
| T_W_ms | T -> W: terminal transport flush | 0.002608 |
| P_W_ms | P -> W: entire measured server span | 2.579432 |
| client_outside_P_W_ms | Client latency minus the measured server span | 0.986521 |

These are medians of each interval, so the medians need not sum. Every
individual request's seven successive server intervals do sum to W-P.
The GPU interval median is 1.885104 ms and overlaps submission/execution;
it is not an eighth additive interval. The client-minus-server residual has
no pair of synchronized client/guest endpoint clocks to separate connection
setup, ingress, host scheduling and receipt. O-F also includes work before
compute polling; assigning all 0.343870 ms to model retirement would be wrong.
The approved source a885b9082 has no matching per-stage clocks; its
2.279918 ms observation is retained without another run.

Source review locates an extra device operation in every current owner pass:
activation `finish_pass` services both GPU notification rings before the
engine polls the model Step. `DmaRing::take` previously read the producer's
BAR PUT register before testing the coherent entry's VALID bit, even for an
empty ring. The fault and counter consumers each use this same method, so an
empty pair incurred two BAR reads per pass. There is no elapsed timer for
these individual register reads in this receipt; their total time and share
of O-F are not claimed here.

The change combines the entry read with `take`, deleting the single-caller
`peek` path and inlining its sole acknowledgement helper. An empty entry with no retained acknowledgement now returns from
coherent RAM alone. A complete entry or pending acknowledgement still reads
PUT, checks producer status and cursor bounds, observes the acquire fence,
decodes the complete entry, clears VALID, writes GET and reads GET back.
Pending entries survive acknowledgement failure. Error/status observation
for an empty entry is deferred until there is a complete entry; no empty
entry can be delivered or acknowledged. Both original notification mechanisms,
producer stop/drain/restart, access attribution, fault service and Step fences
remain. No GPU kernel, Image or benchmark setting changes.

The regression uses the production DmaRing and a register seam: at the
unmodified 1e1b78cee implementation the empty-poll assertion fails (one BAR
read versus zero). With the change it checks zero reads before/after data,
complete publication and wrap, failed GET and exact retry, overflow and an
invalid producer cursor with VALID retained. Existing fault-buffer and access
notification tests exercise their public consumers in both host configurations.
The remaining task is to measure this named deletion in the existing
short-requests-modelos device queue and resolve the still-unattributed part
of the approved-to-current difference. No device speedup or recovery to
2.279918 ms is asserted.

The availability note receipt-prerequisite-20261202T160937Z.json discovered
this new job and counted all fifteen new records but carried forward its
preceding check-45 missing-boundary text. The complete import above corrects
that local availability description; all original measurement records remain.

Delivery checks: ordinary/kernel each pass notification 2/2, fault buffer 1/1
and access notification 6/6. The latter two groups have the same individual
outcomes as 1e1b78cee. The four os/models ordinary/kernel no-run builds and
the real x86_64-unknown-none release role build pass. Verification and the
original failing empty-poll regression are retained at
coordinator/pod-agents/short-perf/verification/empty-notification-20261202.
The production change removes 18 lines, excluding tests; the complete task's
previous delta was zero, giving a cumulative reduction of 18 lines.

### One-view channel producer, 2026-12-02 16:3x UTC

Source comparison finds another additional operation in A-S, before
Channel::post returns: a885b9082's serve/gpu-native/src/channel.rs retains
its producer cursor after inheritance and advances it on each post.
024028bd5 introduced shared views, and the current channel registry attaches
a Share even to the first, sole view. Consequently the old non-null Share
condition reread USERD+0x8c and rechecked shared FIFO credit on every post,
including the one-view short-request path. USERD is mapped from inherited
RAM in os/gpu/bootstrap.rs; it is not identified here as a BAR register or
assigned a measured latency.

Channel::post now uses its existing view count. A sole view keeps the same
cursor and pending-table credit it already maintains; multiple views still
read the shared producer and check total outstanding credit. Shared
outstanding accounting, the original capacity limit, both publication
fences, doorbell write and SYS release collection remain. No additional
cursor, cached device state, runtime check or alternate submission path is
introduced.

The production Channel regression fails on 17f00c860 at the injected
USERD readback, then passes with the change. It exercises a nonzero inherited
cursor, FIFO wrap, full credit, collection of an actual release, and a second
view joining while six releases remain outstanding. Both views subsequently
append correctly and return every credit. Existing channel, retained-channel,
copy and Program groups are compared with 17f00c860 in both configurations.
Logs are in coordinator/pod-agents/short-perf/verification/single-channel-cursor-20261202.

The latest device receipt remains check 46 at 1e1b78cee. No new device run
has been started, and neither a latency gain for this removal nor a complete
attribution of 3.571972 versus 2.279918 ms is claimed.

### Growth statistics with no waiting state demand, 2026-12-02 16:3x UTC

Resident::poll previously queried both VRAM and RAM Stats before testing
pending_state_tokens. The five-word retry stamp was consumed only when that
demand was nonzero. ObjectMemory::stats calls RangeAllocator::stats_aligned,
which sums live extents and walks their free gaps, so these were two unused
range-table traversals on each eligible Ready-instance activation turn.
This callback precedes the model's post and poll, putting the traversals
inside A-S and O-F of check 46. The receipt does not time them separately.

The pending-zero branch now clears the same growth_attempt/growth_wait
values without computing the unused stamp. The existing nonzero branch
computes the same stats and stamp, compares the same previous attempt and
retains the same reserve, reclaim, park/wake and fence behavior. No remembered
stats, extra condition, table, helper or scheduling delay is added. Both
ordinary and kernel activation, retained-state and Instance test groups are
compared with parent 348cd2455; the initial incorrect objects_tests filter
selected zero tests and was corrected to engine::objects:: for the actual
34-test baseline and comparison. All logs remain in
coordinator/pod-agents/short-perf/verification/idle-growth-stats-20261202.

This is a separate removal of unused owner work, not a measured attribution
of the remaining latency difference. The existing short-requests-modelos
device request will include both this change and 348cd2455; no new device
measurement or benchmark-setting change is made here.

Delivery: 348cd2455 passes ordinary/kernel channel 4, channel registry 1,
copy 4 and Program 22 tests, with the previous 3 channel tests and every
other baseline outcome unchanged. The growth-statistics change passes
ordinary/kernel activation 12, retained-state 3 and Instance 34 tests,
each outcome unchanged from 348cd2455. Each change also passes all four
os/models ordinary/kernel no-run builds and the real release role build.
The first change removes one production line; the second adds one line
while skipping the unused traversals. This continuation's combined
production delta is zero; the complete task remains down 18 production
lines, excluding tests. The remaining work is the device contribution of
these named removals and complete attribution of the measured difference.


### Ordered range statistics, 2026-12-02 16:4x UTC

The current activation callback invokes Retained::write_ram_shares and
write_vram_shares on each serving pass; PrefixCache::fit_share also calls
ObjectMemory::cache_room. These query the range allocator's statistics before
model posting and polling, inside A-S and O-F of the check-46 boundary map.
The approved measured source a885b9082's serve/core/http-owner.c:713-755 does
not run this retained-Image budget callback. Its aggregate 2.279918 ms stays
as recorded; there is no equivalent old per-function clock.

RangeAllocator::stats_aligned previously summed live allocations separately
and restarted the sorted allocation scan at every physical region. The same
ordered tables now advance one allocation iterator across all regions and
accumulate byte totals while measuring gaps. Each allocation is consumed
once. No retained counter, snapshot, extra query API, internal check or
change to allocation/admission is introduced. The same Stats fields and
alignment rule remain, including alignment overflow near u64::MAX.

The existing ordinary/kernel memory baseline passes 11 tests each. The new
byte-occupancy oracle covers all 64 release subsets of six allocations in
three disjoint regions, eight alignments, reversed region insertion and
unsorted reservations; it also covers address-end alignment overflow.
It passes against both the original and merged implementations. Modified
memory groups pass 12 tests each; the original 11 outcomes are unchanged.
Ordinary/kernel Image-activation groups pass the same 12 tests before and
after. Four os/models ordinary/kernel no-run builds and the real release
role build all pass; their original logs are retained in
coordinator/pod-agents/short-perf/verification/range-stats-20261202.

This removal has no independent device duration. The latest available
short-request receipt remains check 46 at 1e1b78cee, before the empty-ring,
sole-channel and unused-growth-statistics changes. Its later-four median
latency is 3.571972 ms and P-W is 2.579432 ms, as recorded above. Neither the
remaining difference from 2.279918 ms nor the measured 0.382377/0.343870 ms
A-S/O-F intervals are assigned wholesale to range scanning. The existing
short-requests-modelos request is extended to this removal; no guest is
started and no approved measurement or benchmark setting is changed.

The production change removes seven lines, excluding tests; the complete
short-request task is down 25 production lines.


## Check 47 and allocation in the per-pass VRAM floor

The existing check 47 job `bench-short-requests-modelos-1796231332674076115` measured
`4539759db9b9e69952420dd7360bc51042b0e628` at 2026-12-02T17:09:15.431675+00:00. All 15 requests completed. Its 15 observations
were appended to the CSV (660 -> 675); the first 660 rows are byte-for-byte
unchanged. The full measurements, original log line numbers, endpoints and
per-request arithmetic are in `results/short-requests-check47-20261202.json`.
No guest was launched and no scene was repeated for this analysis.

| Check | Source commit | Date UTC | Later-four 64/1 latency | TTFT | Server P-W | GPU interval |
|---|---|---|---:|---:|---:|---:|
| 46 | 1e1b78cee | 2026-12-02T16:09 | 3.571972 ms | 3.530459 ms | 2.579432 ms | 1.885104 ms |
| 47 | 4539759db | 2026-12-02T17:09 | 3.496080 ms | 3.438623 ms | 2.665507 ms | 1.884672 ms |

The approved source a885b9082 remains 2.279918 ms. The approval commit is
5554cafc0. Its receipt has no separate TTFT or corresponding server endpoints;
neither those fields nor a numerical per-function attribution can be supplied
from that receipt. Its five measurements remain in the CSV and were not rerun.

| Measured segment in check 47 | Later-four median | Source path and boundary |
|---|---:|---|
| P-R | 0.011968 ms | Completion of the receive pass prefix through the admission-entry timestamp; excludes an earlier TCP handshake. |
| R-A | 0.124657 ms | HTTP body decode, tokenize/adopt, policy admission, KV reservation and prefix lookup. |
| A-S | 0.392505 ms | Remaining serving work, activation callback, planner, metadata preparation, retained Program binding and Channel submission. |
| S-O | 1.782234 ms | Submission return to start of the completion pass; includes GPU progress and intervening owner passes. |
| O-F | 0.351347 ms | Serving/activation before Instance poll, device fence collection, readback validation, Commit, event accounting. |
| F-T | 0.005432 ms | Complete the engine pass, decode the final token once and frame its SSE. |
| T-W | 0.002678 ms | Original TCP transport flush. |

Every individual request's seven segments add to its W-P exactly; medians of
segments need not add to the median of their sum. The device interval overlaps
CPU/submission intervals and is not an additional summand. The later-four
client-minus-P-W median is 0.837333 ms, measured between
different client and server endpoints; it cannot be assigned wholly to TCP.
This version includes 17f00c860, 348cd2455, 59fe453be and 10a8431c0 together
with other mainline changes. Record the version and numbers without assigning
the change to any one of those commits.

One additional operation is explicit in current source: every activation
callback runs `Retained::poll -> write_vram_shares -> fixed_vram_bytes ->
fixed_vram_in -> held_vram`. The old `fixed_vram_in` collected mappings,
metadata and non-KV slots into a fresh Vec, then `held_vram` searched its entire
previous prefix for each ID. The same temporary list was separately allocated
by cold `Resources::new_for_tokens`. The measured-source a885b9082 HTTP owner
has no per-pass retained VRAM-share callback. This establishes additional work
on A-S and O-F; it does not establish that its runtime equals either full
segment or the whole latency difference.

The replacement feeds those same retained IDs directly to one accounting
walk. A local boolean per Object slot records which successfully resolved
VRAM Object has already been counted; it is reset on every call. The live
ObjectMemory lookup still supplies the current namespace, presence, tier and
byte count. Duplicate aliases count once; RAM and KV slots remain excluded.
No persistent counters, alternate admission rule, hardware operation, fence,
or new internal validity check is introduced. Existing fixed-footprint tests
exercise duplicate mappings, split local/KV extents, RAM metadata, explicit
shares and unchanged ledger state.


The existing footprint fixture was temporarily timed in an optimized host
build: 100,000 calls per sample, 64 kept-ID positions from its original five
IDs, with the same real ledger, slots and public accounting function on both
versions. Before: [342, 338, 338] ns/call; after:
[183, 162, 124] ns/call. This is a host accounting-fixture measurement,
not a device request latency or an attribution of the 0.351348 ms completion
segment. The timing loop was removed; its exact source and both raw logs remain
in workspace verification/retained-budget-20261202. The production function
now takes a single pass over the supplied IDs after initializing O local seen
bytes, rather than allocating a list and searching an increasing prefix.

For the next already-requested short-request receipt, existing deferred
round/submission records additionally retain `poll_ns` immediately before
Instance poll and `post_ns` immediately before Instance post. Then O->poll_ns
separates pre-poll serve/activation from actual fence collection/retirement,
and A->post_ns separates the activation/planner prefix from post_ns->S's
Step construction/submission. The original seven endpoints and GPU interval
remain. Records stay within the original 352-byte note buffer (round 297 bytes
including newline; submission 123). No connection state, new logger or timer
based completion was added. The two timestamp reads do not identify the
accounting function's independent device time; they narrow the unresolved
intervals without discarding the prior records.

The full remaining 3.496080-to-2.279918 ms attribution is still outstanding.
There is no receipt containing this accounting change or the two inner
boundaries yet. In the available log, `os/engine/owner_loop.rs` records pass_ns
and polled_ns around an interval that also includes the earlier activation
callback in pass_once; it cannot identify which inner function took the
0.351348 ms. No restored-to-2.28 ms claim is made. Only the named allocation
and repeated-prefix-scan deletion is sent to the existing short-request queue;
benchmark settings, Image, Linux kernel, top-level README, paper and design
remain as supplied.


Validation before synchronization: both ordinary and kernel configurations
pass all 48 focused tests (the same 33 resource/lifecycle/owner tests as the
base, plus 15 existing log tests). The footprint fixture additionally covers
an alias across upstream mappings and slots and a real Object Move to RAM
and back, so each accounting call observes the current placement. All four
os/models no-run checks and the real x86_64-unknown-none release role build
pass. The initial attempt to inline fixed_vram_in missed its existing
lifecycle-test caller and failed compilation; the shared production helper
was retained and its allocation removed instead. That original diagnostic
and all subsequent test/build logs remain in workspace verification.

At the initial cb1e82750 base, production lines are 88,793 -> 88,789: accounting
-8, two existing-record boundaries +4, net -4 excluding tests. This task's
previous recorded deletions totaled 25 production lines. No other lane's
changes are counted as this task's reduction.


## Check 48 and the Channel's live ticket prefix

The existing check 48 job `bench-short-requests-modelos-1796238565658045910`
measured `1c955df981ff8051042835195deca738da696633` at
2026-12-02T19:09:46.026413+00:00. All 15 requests completed. Its observations
are appended to the CSV (675 -> 690), preserving the first 675 rows byte for
byte. Original note text, log line numbers, endpoints and all measurements
are in `results/short-requests-check48-20261202.json`.

| Segment | Later-four 64/1 median, ms |
|---|---:|
| P-R: receive-pass prefix to admission entry | 0.011704 |
| R-A: parse/tokenize/admit/reserve | 0.178760 |
| A-S: activation/planner/build/submit | 0.386041 |
| S-O: submit return to completion-pass start | 1.774810 |
| O-F: serving/activation/poll/retirement | 0.347115 |
| F-T: finish owner pass and frame final token | 0.008173 |
| T-W: TCP flush | 0.003102 |
| P-W: complete recorded server interval | 2.710684 |
| Client latency | 3.557266 |
| Client first token | 3.492495 |
| Device timestamp interval, overlapping the server intervals | 1.881136 |

Each request's seven disjoint server intervals add to W-P. The median of the
individual client-minus-P-W differences is 0.846582 ms. Client and server
endpoints differ; that residual is not a per-function network measurement.
This build precedes fe6ab6c1d, so it has neither that accounting change nor
poll_ns/post_ns. It does not measure the live-prefix change below. The
approved source a885b9082's 2.279918 ms remains as recorded, without a rerun.

One source-level difference from a885b9082 is now removed. Its
`serve/gpu-native/src/channel.rs` held a single pending ticket and checked
that ticket's release directly. Current Channel supports concurrent Ops and
shared views, but before this change both count/busy queries and completion
polling scanned its entire hardware-sized Pending table. Check 48's retained
inputs declare four channels with 1,024 FIFO entries each; each table has
1,023 Pending entries. A short request usually posts one Program, but each
GpuDevice drain check, copy adapter's busy query and unsuccessful Channel
poll still walked unused capacity. These calls occur during submission,
intervening busy passes and retirement; the existing receipt does not time
that scan independently.

Channel now appends original tickets to the occupied prefix of the same
charged table. Its length is the occupancy; no second ticket list or
completion map exists. Count/busy queries use that length. Poll reads only
occupied entries, and only a matching real SYS release permits removal and
returns shared FIFO credit. Removal compacts the remaining prefix in order.
Posting still stops at the original depth, re-arms reused release storage,
and publishes through the same FIFO, USERD, fences and doorbell. Multiple
views, COPY loans, cancellation drainage and hardware capacity remain.
The old initialization fill is also unnecessary: the prefix starts empty
under the original exclusive, already-fenced inheritance contract.

An optimized host fixture uses the same 1,023-entry capacity and one actual
posted ticket with its release still pending. Each of 100,000 iterations
per sample calls count, in_flight and poll. Before: 597, 517, 514 ns per
iteration. After: 5, 5, 5 ns. This is a host metadata/Channel measurement at
opt-level 3, not physical request latency or the role's opt-level 2. The
same fixture and original logs are retained under workspace
`coordinator/pod-agents/short-perf/verification/channel-pending-20261202`;
the temporary timing loop is removed from production and test source.

The retained public-interface regression fills all 1,023 entries, confirms
that a refused extra post changes neither cursor nor release, retires odd
then even tickets by their individual releases, and repeats across FIFO wrap
and reuse. It passes on both the previous implementation and this change.
Existing shared-view/credit, COPY, Program and real GpuDevice integration
coverage is retained. No GPU kernel, Image, benchmark, top-level README,
paper or design is changed, and no guest is started here.

The remaining task is numerical attribution of the whole difference from
2.279918 ms and physical confirmation of these named removals. Check 48's
O-F still spans serving and activation before the Instance poll; the exact
missing inner endpoints are the poll_ns/post_ns fields already added in
fe6ab6c1d at `os/engine/owner_loop.rs`. An existing short-requests-modelos
queue request is extended to this change; it does not request a repeat of
the approved source.


Validation at 883fd6477: ordinary/kernel configurations each pass 16 focused
tests (Channel 5, COPY 4, Program 4, GpuDevice integration 3). The original
four Channel, four COPY and four Program outcomes match the baseline; the
new hardware-capacity regression also passes on the baseline. The extra
baseline host-timing test is temporary, and a gpu::execution:: library
filter selects no tests; GpuDevice is verified by the three real integration
tests instead. All four os/models ordinary/kernel no-run compilations and
the x86_64-unknown-none release role build pass. Logs remain in workspace
verification/channel-pending-20261202. Production Rust delta is zero:
Channel's occupied-prefix bookkeeping replaces the old scans without a net
line increase; this task's prior cumulative reduction remains 29 lines,
excluding tests and concurrent mainline changes.


## 19:44 UTC: empty continuation on every Program poll

Source at the start of this continuation: `788689e8a`. The existing per-request
CSV, check 41/42 startup account, and checks 43–48 phase records remain as
recorded above. No scene was started or repeated for this inspection. Check 48
still names build `1c955df98`: later-four 64/1 latency 3.557266 ms, TTFT
3.492495 ms, P→W 2.710684 ms and GPU interval 1.881136 ms. The GPU interval
is inside the server interval and is not an additional summand. The approved
2.279918 ms record is unchanged and was not run again.

A current-only operation is now located in the poll/retirement path:
`Gpu::poll_batch` calls `Step::continue_round` after every device poll. The
only production `Runtime::continue_round` body is its default, which returns
zero nodes and seals the Step. There are no runtime overrides. Qwen already
seals its bound Program before posting. Flash's `prepare_round` builds all
GPU, COPY and CPU peer nodes before returning its initial ticket; its remaining
open flag merely causes the empty default callback after those nodes fence.
The old measured C path calls `mos_engine_poll` directly and has no generic
continuation scratch allocation or continuation callback.

The existing role archive observed in wrapper slot 2 during this inspection has a
`Gpu::poll_batch` stack frame of `0xa0e8` bytes (41,192 bytes), including ten
4 KiB page-probe stores at entry. These run before the sealed-Step test.
The source of that frame is the inlined `[IDLE; 514]` continuation buffer;
Qwen's sealed hot path never fills it, but still enters that stack frame.
This is a code/assembly observation, not a measurement of device latency.
Assembly and the source/commit account are retained under
`coordinator/pod-agents/short-perf/verification/completion-order-20261202/`.

The change removes the unused runtime callback and the engine's continuation
buffer/call. During mainline synchronization, `5939808a1` moved Flash to the
existing bound-Program builder, which already seals its complete nodes before
posting, just as Qwen does. That ownership change is retained; no ticket
constructor behavior is changed in the synchronized feature. Flash's internal stage results
carry only their node counts; the unused `sealed` field, shared `RoundStage`
type and one-call node wrapper are removed together. Flash retains its existing
514-node preparation capacity. The public Step append/seal mechanism used by
activation remains; accepted work still retires only at its real device fence.

The saved node/word content, dependency ordering, readback, Commit, COPY and
worker release contracts are unchanged. This change makes no claim that the
entire 3.557266→2.279918 ms difference came from the removed stack probes.
The old receipt has no matching inner per-function clocks, and check 48
predates `fe6ab6c1d`'s `poll_ns` and `post_ns` fields. The complete allocation
of A→S and O→F to their internal functions still needs those existing queued
short-request records. Benchmark settings, kernels, Images, the paper,
design and top-level README are untouched.


The 19:29 review's serial path was also checked against the existing check 48
receipt (`results/short-requests-serial-check48-20261202.json`). Its complete
serial file is 17,492 bytes; the ring is 65,536 bytes. The recorded stream
contains 15 admission lines (3,840 bytes), 15 Step-post lines (1,470 bytes),
15 round profiles (4,080 bytes) and 15 reply lines (1,860 bytes), with no ring
drop record. These recorded bytes do not establish a ring-full flush in this
scene. The 11 saved-prefix records and four cancelled-save records call
`Store::record`, which directly appends with `ring::record`, in both
`1c955df98` and the current source; these calls do not synchronously flush.
The ordinary `note` interface does flush before and after its records, but
that interface is not the prefix-record call path. There is no retained UART
start/end timestamp to assign serial time to the next client's receive
interval. The separate serial change is owned by sweep-os-engine. No part
of the approximately 1 ms difference is assigned to serial drainage on this
evidence alone.


Serial is placed explicitly in the phase account. The ordinary
`stage::pass_once` UART batch runs after `serve::drain` and its W timestamp,
so that completion pass's batch is outside P→W. A batch from an earlier busy
pass can fall between S and O, overlapping the GPU interval. Formatting the
round record occurs after F and before T; check 48's later-four F→T median
is 0.008173 ms, encompassing that formatting, observation and reply framing.
T→W is 0.003102 ms and covers the transport flush. A ring-full drain inside
`defer_note` could enter its caller's interval, but the recorded stream and
15-request count above provide no occurrence or duration for one here. Thus
UART is accounted for as work between/after the recorded endpoints, with no
invented UART millisecond component. The 0.347115 ms O→F median still combines
pre-poll serving/activation with Instance retirement until the queued inner
`poll_ns` endpoint is present.


Validation before mainline synchronization: the four os/models plain/kernel
`cargo test --no-run --lib --tests` checks and the real freestanding release
role build pass. Each host configuration passes Step 17, Program 4, owner-loop
17, Instance 35, GPU execution integration 3 and model execution 29 tests;
the same four model tests remain ignored. The two Step tests remain present,
with the removed private callback assertions replaced by public append/seal,
actual completion, failure, cancellation and storage-reuse checks. Baseline
and changed results match, accounting for the one renamed Step test.
The separate sample-policy Instance case started a nested policy build in the
baseline; it was stopped while that build was queued, and the other 35 cases
were compared with the same exclusion. Its original log is retained.

The newly built role archive's `Gpu::poll_batch` entry reserves `0x288`
(648) bytes, compared with the observed old `0xa0e8` (41,192) byte frame.
The ten entry page probes are absent. This is a 40,544-byte reduction in the
entry's local stack reservation; it is not a device-latency result. The exact
commands, outcomes, per-case comparison and both disassemblies remain under
`verification/completion-order-20261202/`. No additional device scene was run.


Mainline synchronization retained `61507d87c`'s direct serial allocator and
`5939808a1`'s BoundProgram/slot ownership inside the original Step ticket.
All production model builders now seal through that existing bound builder;
the synchronized change removes the empty continuation without changing the
generic ticket constructor. Flash node helpers keep the new explicit Program
key argument and return their same node counts directly. The public Step
and ticket storage-reuse tests seal their prepared nodes explicitly. The
first pre-synchronization validation and its original disassembly are retained;
all mandatory build checks and focused tests are repeated after these source
changes.


The next synchronization also retains `9291771f8`'s prefill reset Move:
worker and per-layer COPY nodes append after the actual prelude count. The
count is now the same plain usize returned by prompt_program; the preserved
reset Move is not overwritten. Final validation uses the mandated PATH cargo
wrapper for both compilation and test execution. The earlier direct test
binary invocations remain recorded as intermediate checks, followed by the
wrapper-run delivery checks on the synchronized source.


## 20:16 UTC: check 49 supplies the inner poll/post endpoints

The existing check 49 job `bench-short-requests-modelos-1796242107838935601`
names build/framework `390f22b87`, date 2026-12-02T20:08:50.884559+00:00.
Its 15 requests are added to the CSV (690→705); the preceding 690 rows are
byte-for-byte unchanged. `results/short-requests-check49-20261202.json`
retains every measurement, endpoint, original note and log line number.
No device scene was started or repeated for this account.

For later-four 64/1 requests, latency/TTFT medians are 4.338417/4.270791 ms;
P→W is 2.973842 ms and the overlapping GPU interval is 1.881072 ms.
The endpoint order is P/R/A/C/S/O/B/F/T/W: C is the actual post entry and B
the actual Instance poll entry. Their nine adjacent interval medians in ms
are 0.013283 / 0.290394 / 0.457970 / 0.019093 / 1.665750 / 0.534097 /
0.001364 / 0.010294 / 0.002909. Each request's nine intervals sum to its
W−P; individual medians need not sum. The per-request client-minus-P→W
residual median is 1.325483 ms and is not assigned to a single network call.

Thus the large A→S and O→F intervals are primarily before their actual
post/poll calls: A→C includes activation and dispatch, while O→B includes
serving and activation before the Instance is polled. B→F is approximately
1.4 microseconds in these requests. The removed continuation stack probes
are extra work in that small poll interval, not an explanation of the entire
0.534097 ms preceding it. These records precede this feature and do not
measure its device benefit.

One further source fact in that pre-poll callback is now identified for
continued work: platform entry calls activation.runlists each pass, and
Booted::runlists calls Contexts::get for the provisioned roles and compute
preemption modes. Each get restarts record parsing at the beginning of the
bootstrap operation tape, even though Contexts::parse already validated
those records at input. Its get path and actual replay-input location are
being checked separately; no milliseconds are assigned to it yet.


Delivery synchronization also retains `8a89435a3`'s coherent flag aliases and
the unified COPY Mover. On that parent, all four required no-run builds,
the actual role build and both configurations' Step/Program/owner-loop
38 tests and Flash prompt/composition 8 tests pass. Before this final merge,
wrapper-run focused tests pass 105 cases per configuration with the same
four model ignores; baseline case comparisons are identical. Production
lines are 88,119→88,034 (−85), excluding tests and concurrent changes.
The final archive still reserves 648 bytes for Gpu::poll_batch. Host checks
do not measure a device latency change.


## 20:32 UTC: repeated boot-tape parsing before post and poll

The activation callback in platform::entry runs before the engine scans its
Instances. Every callback calls Booted::runlists. That function obtains four
roles using Contexts::get, then two compute-channel identities to look up the
acknowledged preemption modes. Before this change each get restarts record
parsing at tape offset zero, including input-boundary checks and a second
Context::parse. This repeats after the complete tape and all contexts were
already validated at the original input. The fallback order is eagerly
constructed even when the settled schedule supplies its own levels.

The actual compiled boot input is
`/local-nvme/assets/native-capacity-boot-r3/compiled/plan.bin`, 126,273,664 bytes
and 32,296 operations. Its four native contexts start at operation numbers
32,290–32,293 (zero based). Six queries traverse 193,753 operation headers per
callback, without reading each operation's payload. This is recurring work
inside A→C and O→B, which check49 measures at 0.457970 and 0.534097 ms.
The approved measured source a885b9082 uses the earlier C HTTP owner and has
no Contexts/runlists-refresh traversal in its serving path. Its 2.279918 ms
result is retained as recorded, with no request to repeat it.

A temporary host diagnostic calls the production public Contexts::get
interface with this exact input, reading four role fields and the two compute
channel fields. It uses release compilation, black_box inputs/results, 256
samples and eight rounds per sample; tape read/parse is outside the timer.
On parent edbb35785 the per-round median is 319,193.9375 ns (0.319194 ms).
With one-time context decoding it is 4.25 ns. Both original logs, all sample
values, exact probe source, input path/size and conditions are retained in
`results/short-requests-context-lookups-20261202.json` and the local
`verification/context-decoding-20261202/` directory. The receipt identifies
parent edbb35785 and replacement 48818f84b in `os/gpu/bootstrap.rs`; both
measurements use the recorded 126,273,664-byte boot input and query sequence.
The temporary test is removed from the source after these measurements. This is the cost of those
host metadata reads, not a device latency or an isolated measurement of the
whole activation callback.

Contexts now owns one Vec of decoded Context values and indexes it directly.
The four provisioned entries require 1,152 bytes of metadata from the same
existing allocator, acquired once at parse time. The old tape/count fields,
repeated scan and borrowed metadata lifetime are removed together. External
record bounds and Context ABI validation stay at input, with fallible vector
reservation; ordering, duplicates, empty input and index refusal keep the
same behavior. No per-pass allocation, additional cache, validity scheme,
model path, hardware mechanism, kernel or benchmark setting is introduced.

This removes a confirmed repeated operation from both large measured gaps.
The device contribution and the remaining client/server residual still need
the unified short-request receipt on this revision; host timing is not
substituted for that receipt.


All four required os/models plain/kernel no-run builds and the real role
build pass. In each configuration the existing 11 bootstrap unit cases and
three execution integration cases pass. The same two native-handoff tests
fail before and after at the duplicate-context refusal assertion and the
old CE fixture's Option::unwrap; every case name/result matches the baseline.
The original tests are retained. Validation and comparison logs remain in
`verification/context-decoding-20261202/`. The source replacement removes
13 production lines, excluding test-only signature updates.
