# CTA-local command polling for the retained DPS service

Selected question (design section 0/12, C1 attribution and C2): "Linux plus the
same core, model code, numerical semantics, request protocol, capacity and
admission envelope" is the required OS control. Previous state-cost evidence
shows matched command times 4.653/4.638ms but GPU brackets about 1.19ms.

Hypothesis: the resident adapter's all-thread system-scope acquire loop causes
material command/completion cost: 170 CTAs * 320 threads issue polling loads to
one mapped host word. One leader per CTA plus shared-memory broadcast should
reduce that cost without changing model arithmetic or the serving protocol.
The opposing explanation is that model preparation/execution or completion
visibility dominates and the polling change will not help. Both results decide
whether to retain this adapter change and narrow the unexplained wait; neither
establishes a necessary prediction of the OS thesis.

Role: supporting attribution and runnable performance correction, not a SOTA
or intrinsic OS result. This directly tests a source-visible shared bottleneck;
repeating more functional handoffs would add less evidence. The existing raw
GPU bracket cannot measure the intervention, so reanalysis alone is insufficient.
Moving to an unrelated engine would conflate arithmetic and submission. No
paper RQ/design edit is made. Idea-story/evaluation files are absent at reading;
the design and existing closest-work map govern. User forbids other agents, so
plan/result review is self-review with explicit limits.

One matrix: same ModelOS/full-Linux receivers from source pin951e219108bc4933be0697efffa40c8f44ffe164,
each with original all-thread cubin and candidate CTA-leader cubin, three
independent guests each (12 total). Original is the component ablation;
full Linux with the candidate is the strongest runnable same-engine alternative.
It can match/beat ModelOS and thereby contradict an intrinsic OS win. This
experiment does not rerun external SGLang for an unchanged, older DPS engine.

Primary metric: client HANDOFF-to-six-request completion seconds and per-command
wall/wait latency, using existing external monotonic event times. Also report
post-first-token drain, GPU timer bracket and inter-token intervals. Existing
wire token IDs/sequence/ACKs and physical snapshot are the fixed oracles: six
requests,448 logical reference outputs,256 new GPU commands, two duplicate
receipts, stale generation rejection at serial50, final valid checkpoint with
all cursor/ACK/budget/cache bytes and zero remaining token budget. No correctness
check or timeout is relaxed. Frozen FP16 weights are checked against prior
independent FP32 greedy IDs. Per-token request execution remains serial, not a
batch benchmark; six retained requests do not constitute GPU batch six.

Real preflight: one candidate ModelOS guest, retain as cell1 if valid. At most
three setup/path repairs, preserving failures. On success run all remaining
cells, shuffled by fixed seed20261102; one GPU guest per flock acquisition,
release between runs, 16GiB/4vCPU, no host/device rebinding or recovery. Stop on
0xffff. All original images/cubins remain unchanged. Raw path:
/workspaces/kexec/queue-poll/matrix; archive under this experiment directory.
Command: python3 serve/gpu-kexec/queue-poll/run.py modelos eager --variant leader
--output /workspaces/kexec/queue-poll/matrix/modelos-leader-1. Repeat the declared
matrix, then analyze.py MATRIX_DIR. Build uses frozen source and receiver hashes.

Positive: lower candidate command and client drain time with all oracles valid;
report guest-wise N3 medians/ranges and effect on each OS separately. Contradicted:
matched/slower candidate despite valid work, retain baseline and bound the idea.
Inconclusive: GPU/runner failure or mismatched source/kernel, retain failure and
repair only if it remains the highest-value comparison. No significance,
SLO/P99/energy/CPU utilization, fresh boot, full RM adoption or production claim.

## Observation repair, before the accepted matrix

Candidate ModelOS preflight and another shuffled candidate cell pass. The next
Linux-original cell passes the actual client, but its idle-init console marker
is absent: kernel printk includes successor Run /init and BusyBox execution,
while stdout on the same UART loses the KEXEC_TCP_LINUX_INIT diagnostic. The
fixed prior oracle correctly stops the run. Preserve all three pre-repair
guests and do not weaken or reclassify that failed checker result.

Use the native Linux /dev/kmsg sink for that same idle-init marker (precreate
the device node in the existing tiny target initramfs). No kernel, receiver
service, math, numerical oracle, timeout or protocol changes. Both variants
load the same new Linux initramfs. Rerun the complete 12-cell matrix rather
than pool pre/post-repair data; Linux-original-3 is the new path preflight,
followed by the other 11 cells shuffled with the same seed. Pre-repair results
are outside the accepted timing matrix and retained in pre-repair-matrix/.
This is a documented observation/setup repair, not a failed numerical test.

## Publication refresh

The refreshed protected design/operator text adds quote56: at least2x SGLang
on matched hardware/workload, alongside >=1.3x the strongest alternative. This
completed component experiment claims neither threshold. The frozen older DPS
continuation engine remains explicit and is not confused with the now-qualified
AlpinDale TCP hybrid or the optimized DPS prefill configurations. The numerical
oracle, hypothesis and complete matrix are unchanged by that target refresh.
