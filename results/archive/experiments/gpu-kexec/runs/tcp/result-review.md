# Result self-review

Run status: valid, complete six-cell matched matrix plus one retained untuned
preflight. Tested hypothesis: supported for client-visible sequenced request
continuation across planned handoff. Research value: supporting C2 evidence.
Paper impact: additional RQ evidence and narrowed uniqueness, not C1 superiority.
Next decision: attribute the per-command slowdown and remove diagnostic/retry
confounds before making a performance claim; retain full Linux as a real control.

All six requests in each guest concatenate to the independent 448-ID reference;
2688 logical tokens include 1536 actual post-handoff generated tokens. Two wire
replays per guest are deduplicated; exactly 256 distinct GPU serials prove no extra
compute for resend. Stale generation rejects at serial50. All budgets/ACK counts
reach completion, while GPU resources intentionally remain retained until VM exit.
The ModelOS server contains no baked-in expected output sequence; clients compare
actual outputs and retained caches originate from source GPU computation.

Both successors execute the same application/cubin/protocol and source preparation.
Full Linux does engage native MM/userspace and the GPU path. Original receipt
parser failures are retained, not treated as baseline runtime failures. Dual
console messages and interleaved user-init output explain those errors from the
unchanged raw data. The slow-HELLO preflight is disclosed with its exact 3.045s
pause; the full matrix uses a common corrected policy, not selected fast samples.
All six final rows exist, all executed outputs are retained, no numerical or
protocol execution failed, and all vendor checks are 0x10de.

Pause 0.475 versus1.355s is specific to verbose boot/TCP retry configuration;
full Linux prints duplicate diagnostics and is not a fully tuned boot baseline.
Listener bind is not client readiness. Command wall7.377 versus4.640ms is a real
negative result for this ModelOS path, but lacks hardware timer decomposition.
Remaining-request completion2.560 versus2.860s does not meet 1.3x. N3 is not a
P99/reliability result; there is no C1/SLO/energy or durable exactly-once claim.
Source preparation, earlier prefixes and image preloading are clearly excluded.

Only self-review is used under the user's no-agent rule. Protected design and
other lanes remain untouched; the public fork holds the tested common source.
This is a finite trusted six-slot C2 test, not a completed Rust service or full
GPU ownership lifecycle. Future evaluation must retain these negative limits.
