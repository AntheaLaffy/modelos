# Attribution and removal of per-token retained-state bookkeeping

Selected scope: supporting the C1 path decomposition and C2 recovery boundary in
design sections0/12. Previous real TCP recovery succeeds, but ModelOS command
wall time7.377ms exceeds the identical-DPS full Linux4.640ms; no GPU timing or
state-update decomposition identifies why. Reusing that data cannot separate
GPU work, queue wait, per-token whole-record checksum and console effects.

Hypothesis: execution should mutate a normal active Request object; the retained
representation is serialized/checksummed at quiescent lifecycle boundaries.
Rehashing the entire3368-byte retained record after every token and ACK is
unnecessary for this prototype's planned-handoff/TCP-reconnect contract and may
dominate command cost. The alternative is GPU/completion wait or another OS
cost; hardware timer and phase measurements can contradict the hypothesis.
A positive result selects a lifecycle-aware active representation; a negative
keeps the bounded bottleneck and directs work to submission/clock/polling.
Neither changes the thesis/RQ or proves an OS-only/SOTA win: apply the same
optimization on full Linux. This outranks another functional handoff or another
backend because it addresses a measured slowdown on the existing external path.

One matrix, same frozen DPS cubin/weights/client/frame/ACK semantics:
- eager-verbose: old whole-record physical updates and per-token console output;
- eager: identical state policy with diagnostic output deferred to observation;
- hot: restore once into ordinary kernel active state; mutate per token/ACK,
  serialize and checksum all request data once per completed request. TCP loss
  reconnects to active state; all outgoing request checkpoints must verify.
Both OS profiles x3 policies x3 independent guests =18 measured cells. The
first real eager-verbose ModelOS guest is preflight and remains included on
success; at most3 real preflight attempts. Keep all failures. Common timestamp
instrumentation and native QMP observation apply to every cell; no math edit.

Primary relation: command phase/GPU time and client remaining-delivery time,
with policy component ablations. The strongest runnable alternative is full
Linux with exactly the same server/engine; retain it. The verbose row is an
ablation, not a weak main baseline. Restore numerical/generation/ACK/replay
oracles from the prior TCP experiment unchanged: six requests,448 logical IDs,
256 new GPU commands and two deduplicated replays per guest, stale generation
reject at serial50. Independently decode the final3368-byte checkpoint and
require all cached outputs/ACK counts/budgets/checksum valid. Source preloads
before HANDOFF; report client pause separately from post-handoff completion.

Collect command submit/wait/publish/CRC time, hardware GPU %globaltimer duration,
poll/reschedule counts and ACK checksum time in bounded kernel RAM. Print no
new per-token diagnostics; QMP saves immutable timing/checkpoint bytes only after
client completion, then quits. Existing per-token output is enabled only in the
verbose ablation. Listener log gives exact physical ranges/record size. Sampling
of console markers remains10ms; client uses the same host monotonic clock.
No synthetic workload/control API, new model engine or per-token CUDA calls.

N3 is functional repeated/mechanism evidence, not P99/SLO/energy acceptance.
No arbitrary-kernel-crash or power-loss durability exists under either policy;
the eager checksum was never atomic crash consistency. Hot policy does not
promise each intermediate token is in the outgoing retained representation.
A future mid-request kernel handoff must quiesce and serialize active objects;
this experiment is one-way and does not add that management operation. Request
checkpoint validity is separate from full RM/device/control adoption.

16GiB/4vCPU per GPU guest, each flock /workspaces/gpu.lock and release at exit;
-j4 builds. Stop on vendor0xffff, no host/cluster/other-lane changes. Own scripts
under state-cost and report in docs/gpu-serve/kexec.md; Linux changes public fork.
No protected design/evaluation edits. Self-review only (user forbids agents).


Preparation note: copying the old Linux build cache blocked on folio_wait_bit_common
reading lib/crypto/x86/.sha512-ssse3-asm.o.cmd (own cp PID1634426). Disk had121GiB
free. Stop the own copy/builder and use a fresh Linux output build, preserving
all old measured images; no host/filesystem recovery is attempted. This is setup,
not an executed GPU sample or numerical exclusion. Source/configs are unchanged.

## Revision1: preflight contradicts the initial checksum hypothesis

First real ModelOS eager-verbose guest passes all client/GPU/checkpoint oracles.
Median elapsed7.364ms consists of wait7.361ms, publish2.674us, checksum2.511us;
hardware GPU bracket1.206ms,325 polls and one cond_resched. Checksum/active-state
optimization has no meaningful opportunity here. Do not execute the remaining
18-cell checksum plan just to fill it. Keep this complete preliminary sample and
source pin; remove the unneeded hot-state optimization before publication.
A parser's shadowed client-variable TypeError is fixed by renaming its loop index;
original failure receipt is retained, all unchanged actual data revalidate.

Source inspection finds every non-CPU-serving ModelOS worker runs an unbounded
integer stress loop with cond_resched. The GPU profile starts four of them on
four CPUs, competing with its actual TCP/GPU executor. Full Linux has no such
stress workers. Hypothesis now: this leftover boot proof, not an OS abstraction
cost, explains the observed completion-wait penalty. Park unused GPU-profile
workers interruptibly by default, preserving real CPU-serving worker behavior.
A single opt-in modelos_kexec_busy_probe reproduces the former workload for the
causal ablation. No mandatory synthetic load belongs in a serving profile.

Revised single comparison matrix: ModelOS-busy, ModelOS-parked and full Linux,
three independent guests each (9 final cells). All use eager checksums and defer
per-token diagnostics; no hot-state semantic change. Keep source/cubin/client/
configs identical apart from substrate and the opt-in legacy probe. All original
oracles and native QMP measurements remain. Record wait/reschedules/hardware GPU
and external completion/pause. Busy-vs-parked tests the artifact fix; parked-vs-
Linux is the real same-core comparison. A matched/winning Linux control remains
a negative result for intrinsic OS speedup. This is still supporting path
attribution, not SOTA or offered-load/P99/SLO evidence. Initial verbose sample is
outside the final matrix and is not silently pooled or excluded by performance.
