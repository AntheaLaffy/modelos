# 27B cold start phase comparison

The lab receipt is 5.350946163 seconds longer than the g485 QEMU-to-first-token
median. Of that difference, 3.578165068 seconds is inside the Body disk window
and 1.521898010 seconds is between the last disk fence and work_data_ready.
Together these account for 95.31% of the difference. The receipts establish
where the extra time occurs; they change both machine and source revision,
so they do not measure the separate contributions of those two changes.

## Receipts and timing boundaries

- g485 run `47039332097`, runtime `7e87b877c`, five samples:
  `results/bench/20261203T050006Z-7e87b877c-modelos-g485.json`;
  job `/workspaces/modelos/jobs/bench-cold-start-27b-modelos-sample20-1796274659590923095`.
  Its original job directory, including every cold sample, remains present.
- lab run `47207263743`, runtime `1290d0f86`, one sample:
  `results/bench/20261203T213009Z-1290d0f86-modelos-lab.json`;
  job `/workspaces/modelos/jobs/bench-cold-start-27b-modelos-sample20-1796333410269564265`.
  Its `device-bench-modelos-lab-47207263743-1` artifact and extracted logs remain
  under `/workspaces/.agent-state/coordinator/pod-agents/t-2232-cold-start-resume/evidence/`.

Sources are each job's cold-start.json, cold-N/guest/eval-boot.log and
cold-N/guest/launcher.json. Exact integer timestamps, all six samples and
source paths are in `27b-cold-start-comparison-20261203.json` beside this file.
No new guest was started and neither receipt was changed.

The additive comparison below uses g485 cold-1, whose total is exactly the
five-sample QEMU-to-first-token median. A median of one interval need not
belong to the sample containing the median of another interval: g485's
guest-resume median is 6.746782444 seconds (cold-0), whereas cold-1's is
6.669869390 seconds. Its QEMU initialization is 3.957128722 seconds;
3.759912289 seconds is cold-0's initialization. All five remain recorded below.

| Phase in seconds | g485 cold-1 | lab cold-0 | lab minus g485 |
| --- | ---: | ---: | ---: |
| QEMU initialization before resume | 3.957128722 | 4.164632792 | +0.207504070 |
| Resume to observed SERVE_READY | 3.309005359 | 3.354461234 | +0.045455875 |
| SERVE_READY to first disk acceptance | 0.021617416 | 0.022058583 | +0.000441167 |
| First disk acceptance to final disk fence | 2.420448833 | 5.998613901 | +3.578165068 |
| Final disk fence to work_data_ready | 0.848725820 | 2.370623830 | +1.521898010 |
| work_data_ready to request admission | 0.004656727 | 0.004934538 | +0.000277811 |
| Request admission to reply flush | 0.067254513 | 0.061470961 | -0.005783552 |
| Host and guest observation residual | -0.001839278 | 0.001148436 | +0.002987714 |
| QEMU start to first HTTP token | 10.626998112 | 15.977944275 | +5.350946163 |

Guest differences use one guest clock; the resume-to-SERVE_READY row uses the
host serial observation. The residual makes their sum equal the host's first
HTTP token boundary. It includes observation and flush-versus-first-token
boundary differences, and is not a measured compute phase. Initialization is
before guest execution: its +0.207504070 seconds cannot be model activation
work. Guest admission-to-flush is shorter in the lab receipt and does not
explain the longer total.

Within QEMU initialization, greeting wait grows by 0.049755785 seconds and
capabilities wait by 0.157931666 seconds; socket wait changes by -0.000007448
and thread pinning by -0.000175933. These sum to the initialization difference.
The existing cumulative serial markers after resume are:

| Observed marker in seconds after resume | g485 cold-1 | lab cold-0 |
| --- | ---: | ---: |
| Role entry | 0.807283775 | 0.781187363 |
| Image metadata | 0.913783939 | 0.882973980 |
| GPU boot | 1.354510845 | 1.337470884 |
| SERVE_READY | 3.309005359 | 3.354461234 |

These observation offsets do not identify separate CPU execution costs.

| Existing g485 sample | QEMU to first s | Resume to first s | QEMU init s | Disk window s | Disk fence to data ready s |
| --- | ---: | ---: | ---: | ---: | ---: |
| cold-0 | 10.506694733 | 6.746782444 | 3.759912289 | 2.474962765 | 0.869906772 |
| cold-1 | 10.626998112 | 6.669869390 | 3.957128722 | 2.420448833 | 0.848725820 |
| cold-2 | 10.732265187 | 6.831421225 | 3.900843962 | 2.520654412 | 0.869006875 |
| cold-3 | 10.846035256 | 6.782520191 | 4.063515065 | 2.507748879 | 0.861574785 |
| cold-4 | 10.605608542 | 6.651173252 | 3.954435290 | 2.427337817 | 0.857276893 |

## Machine and disk conditions

Both launchers record 32 GiB, eight vCPUs pinned individually to host CPUs
0 through 7, I/O and vhost threads on 20 through 23, and
`pinned_before_boot=true`. Both process-launch commands use `taskset -c 20-23`
for initialization with four preallocation threads, then pin the vCPUs before
resume. Thus the recorded 20-23 process-start mask is not a lab-only restriction
of all guest execution to four CPUs. The lab workflow also invokes the device
batch with `taskset -c 0-23` (preserved workflow log, line 232).
These affinity records do not establish equal CPU frequency, quota or
contention across the two hosts.

The data paths differ: g485 reads
`/local-nvme/model-disks/qwen3.8-27b-nvfp4-recipe-r3/image.bin`, lab reads
`/workspaces/mirror/model-disks/qwen3.8-27b-nvfp4-recipe-r3/image.bin`.
Both use cache=none, aio=io_uring, four virtio-blk queues and four I/O threads.
Both runtime receipts name a 21,235,548,160-byte model Image, the same serving
catalogue (batch 16, context/KV tokens 262144, prefill rows 8192), and both
serial logs record 21,234,802,688 logical Body transfer bytes. Both cold-page
receipts record resident_after=0. The request is the original 128/1 shape;
both guest logs record prompt=125 and output=1, and both receipts return ID 17,
text `2`. No benchmark setting was changed for this comparison.

Dividing logical bytes by the measured disk window gives 8.773 GB/s on g485
cold-1 and 3.540 GB/s on lab cold-0. These are achieved whole-window rates,
including dispatch and overlapping DMA, not independent physical-disk speed
measurements. Read-Step intervals sum to 2.347860755 versus 5.926409295 seconds;
the difference is 3.578548540 seconds, close to the disk-window difference.
DMA spans 2.348347640 versus 5.810584415 seconds and overlaps disk in both
receipts. It must not be added to the disk row. The receipts support a slower
observed load window on the lab backing, but do not separate storage service
from changed queue/owner CPU work inside that window.

## Source changes and repairs already on main

The tail after disk includes code relocation/publication, BAR mapping,
Resources, Acceptance and initial model bindings. Neither log timestamps
these individually; there is no separate template-recording interval.

- `295574133` (06:25) replaced the module CE upload Step and its mapped staging
  command/source with synchronous CPU stores through the retained BAR1 window.
  At `7e87b877c`, Code::advance prepares and polls the CE upload node; at
  `1290d0f86`, it calls Uploaded::load and Space::write_code. The latter source
  maps the BAR1 CPU aperture as Uncached. This is a concrete change of work
  inside the longer tail, not a measured attribution of all 1.521898010 seconds.
- `ff7d439ab` (19:24, included in the lab source) already combined adjacent
  32-bit BAR stores into 64-bit stores.
- `096ffd5f1` (22:45, after the lab receipt) already repairs BAR1's cache mode
  to WriteCombining in both Claim and Space. The fence and posted-write
  readback remain. This directly addresses the synchronous UC publication
  above, without restoring a second upload path. Its device timing is still
  for the scheduled batch; this analysis claims no measured acceleration.
- `9ee56d5e3` (22:44, after the lab receipt) already deletes Body's second
  staging-owner list, repeated per-piece source traversal/layout calculation
  and fallback allocation. Read records are initialized during RAM admission.
  `94cf51ea0` further simplifies those source iterators. No duplicate repair is
  added here.
- `524c1f0ce` enables hybrid sparse KV tails, explaining the logged kv_slots
  change from 8193 to 262145 while kv_bytes stays 0x1e9800000. The serving
  catalogue is unchanged. This hardware mechanism is retained; the slot count
  alone is not evidence of that many fully allocated or zeroed KV rows.

There is no same-machine current g485 cold-start receipt in these runs.
The 21:00 g485 RQ2 run `47201908763`, source `4c6c2747e`, records -15 points
without a new cold-token timing. Its batch preparation is being handled
separately. The evidence does not establish a newly introduced defect beyond
the known UC publication path already repaired on main, nor does it establish
that all of the 5.351 seconds is a machine effect.

## Delivery and remaining measurement

This change adds analysis only: production Rust and test Rust both change by
zero lines. It preserves the original results, Image and benchmark settings.
The next existing g485 RQ2 batch is requested in
`/workspaces/.agent-state/lanes/design-1129/test-requests.md` to retain the current
source commit, cold-start.json, every cold-N boot log and launcher, including
the existing staging and WC repairs. No separate device run is requested.
The remaining measurement is that current g485 result and the same phase
partition against its existing 05:00 receipt; a cross-machine pair cannot
replace it when deciding the size of a source regression.
