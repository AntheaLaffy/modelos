# C2: client-observed reconnect and sequenced request continuation

Role: supporting C2, not C1/SOTA. Prior DPS tests verify token/cursor continuity
inside the guest; they do not prove a client receives an unbroken logical output
across TCP loss. This integrated experiment makes the retained-request result
observable from the real external token-ID boundary. The competing explanation
is that retained KV helps only an in-kernel script, while transport loss causes
missing/duplicate delivery or dominates recovery. Both outcomes change the C2
acceptance decision. Repeating console-only recovery or optimizing arithmetic
would not answer this boundary. We reuse prior qualified cubin/math and free-page
evidence unchanged, not add an engine or repeat capacity stress.

Use the existing MOS1 16-byte little-endian frame shape/opcodes for submit/hello/
done, with necessary generation+resume/ACK and sequenced-token extensions. Source
Linux receives actual token IDs from a Workspace client, returns a prefix, records
acknowledged counts, parks six independent requests, and kexecs. No source helper
runs after entry. The successor reconstructs a TCP listener in a kernel thread,
validates retained cursors and resumes by generation/acknowledged sequence.
Client retains identity/sequence and suppresses consistent retransmission. One
prefix ACK is deliberately one behind; additionally disconnect once after a new
token before its ACK, reconnect and require exact output without omission.
A stale generation request must be rejected without changing GPU serial.
This is bounded in-memory reconnect evidence, not durable exactly-once/crash proof.

Strongest runnable causal alternative: full Linux successor using the same
built-in TCP consumer, identical GPU cubin, retained request state and source
preparation. ModelOS uses no target initramfs/userspace; Linux retains ordinary
facilities and a minimal idle initramfs. Both reconstruct NIC/TCP and reuse the
same live GPU data-plane; neither recreates RM. Six paired guests, 3 each, split32
fixed. First real ModelOS guest is preflight and included on success; Linux first
case checks baseline viability. All planned cells must reach terminal state.
A failed Linux path is not a proposed-method win: repair a routine executable
path or report the comparison inconclusive. At most 3 real preflight attempts.

Primary outcomes: actual client reference equality for 6 requests (5x64 +128),
identity/generation/sequence consistency, stale-generation rejection, observed
replays/deduplication, and client pause from received HANDOFF to first valid new
sequence; separately last-prefix→new-token and kexec console marker→new-token
on the same host monotonic clock. Record reconnect attempts, TCP/ACK overhead,
image load boundary and all exclusions. No P99/SLO/energy inference from N=3.
GPU is 16GiB/4CPU under flock /workspaces/gpu.lock for each guest; release after
each, stop on vendor0xffff. Builds -j4. No host/cluster/other-lane changes.

Artifacts: /workspaces/kexec/tcp, serve/gpu-kexec/tcp and experiments/tcp;
report docs/gpu-serve/kexec.md. Small Linux changes in public fork only. No
protected design/evaluation edits. Self-review because user prohibits agents.


## Recorded preflight tuning deviation

The first ModelOS guest passed all real protocol/numerical checks but measured
3.045s client pause. Receiver READY occurred only about 0.402s after kexec;
a new forward connection opened during reboot then waited the client's 3s HELLO
read timeout. This is avoidable reconnect policy, not GPU/OS restore work. Keep
that complete sample under preflight (no failed correctness or hidden execution).
Before the full matched matrix, use a 100ms HELLO read deadline for *both*
successors and restore the same 3s steady receive timeout after a valid HELLO.
Connect timeout remains 500ms, retry delay 10ms and all correctness/ACK/sequence
oracles unchanged. Rerun all measured comparisons under this one shared policy;
the slow-HELLO preflight is not pooled into the final N=3 matrix. This is a
recorded timing-path correction, not an outcome-dependent numerical exclusion.


Linux preflight's external client passed every token/replay/ACK check, but the
initial receipt parser counted each kernel log twice: retained earlyprintk and
the registered serial console both printed identical messages. This is not
extra GPU execution: command serials/IDs/positions/times are identical. Retain
its original checker-failure receipt, normalize only identical record tuples,
and require exactly 256 distinct sequential serials 51..306 and six distinct
completion records. Raw multiplicity must be one, or exactly two in the full
Linux dual-console case. Numerical/sequence oracles are unchanged. Recompute
that preflight rather than rerun to conceal the checker failure. Report the
verbose/dual-console boot profile as a timing confound; do not infer a tuned-Linux
performance advantage from this functional same-core control.


Linux repetitions 2/3 also passed the entire external client and exact GPU serial
checks, but the checker missed the idle init's marker because printk interleaved
inside its console write (`KEXEC_TCP_LINUX_` followed by a BusyBox stack-depth
message and `INIT`). Keep their original checker receipts. Recognize init
execution from the successor's `Run /init as init process`, BusyBox task evidence
and the userspace-only marker prefix after KEXEC_EXEC_BEGIN. This changes only
console observation, not client tokens, ACK/generation oracle, execution or timing.
No GPU rerun is used to hide these complete successful client runs. Source raw
logs retain the interleaving. The six-cell matrix is complete, with all primary
external outcomes independently checked; log parsing failures are disclosed.
