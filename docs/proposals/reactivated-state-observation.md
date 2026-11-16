# Reactivated native state observation

The 21 UTC audit found that the second cohort of
`d-state-capacity-06b128-r2` had 29 case-5 streams diverging at output index 2
after KV capacity grew to 32,768 tokens and the Instance was parked and
reactivated. The comparison is against original B1 references, without a
same-batch reference; it does not establish a state error by itself.

The existing `native-placement` client now accepts `--reactivated-case`.
It preserves the original pressure cohort, waits for its capacity rebuilding
to drain, parks and reactivates the same Instance, flushes prefix lookup
through the normal Instance management interface, and runs the selected
original case once at B1. The flush hides new lookup while existing readers
retain their leases. No model math, original reference or sampling changes.

`--observe-logits-step` uses the existing debugger observation only for this
reactivated B1. It records original head/cast operands, top-two values and
whether the preceding output history matches the original reference.
Missing debugger evidence and numerical differences remain observations;
functional completion still means the requested stream finishes.

## Host check after redispatch

The committed WIP in `ac384ef1` passes 31 distinct scoped CPU cases: 19
Python request/placement cases, 11 HTTP route cases, and one owner registry
case. The separately run lifecycle-route case overlaps those 11 and is not
counted twice. The Python cases cover the fresh B1 selection and preservation
of numerical differences and missing optional debugger observations. The
registry case checks that a prefix-flush refusal leaves an activating owner
unchanged. The tests use the canonical Cargo output directory.

Logs for the Rust subsets and a host summary are retained in the lane's
`redispatch-placement-host-r1` directory. These tests exercise host contracts
and simulated control replies, not model inference or numerical state.
The grown-KV case-5 question remains open until the physical observation.

The subsequent real CLI/submission/preparation regression found an unfinished
edge in the WIP: `submit` rejected `reactivated_case` before a job could be
queued. The job controller now serializes that selection in `submission.json`
and passes it through worker preparation to the existing boot inputs. The
regression runs this whole host path and replaces only the memory supervisor
and final VM queue. Its initial TypeError is retained in
`redispatch-placement-host-r1/submission-before-fix.log`.
After the fix, all 20 Python request/placement cases pass in 0.048 s;
including the unchanged Rust subsets gives 32 distinct scoped host cases.

The old RAM receipts were also read directly. `c-native-prefix-ram-r1`
completed its first 128-token request and all placement transitions; its
second HTTP 200 stream timed out before completion. `c-native-prefix-ram-r2`
completed both original 128-token streams with zero ID/text mismatches
across the same Instance's park/reactivation. That second job already
establishes the initial-capacity RAM-hit path, not disk reuse or the
grown-capacity observation. Its physical run is not repeated here.

## Next evidence

One canonical build and one existing placement guest will run the original
128-request pressure cohort, then the selected case-5 B1 after the same
Instance's park/reactivation. Actual capacity, fresh prefill, emitted IDs,
history and optional logit gap must be read together. A B1 match distinguishes
this case from the original batched divergence; a changed output alone still
requires inspecting its same-history operands before assigning a cause.
No SLO, baseline speedup or disk-cache result follows from this diagnostic.

## Physical result

`c-reactivated-case5-r1` completes on clean `a8052e15`: the 128-request
original pressure cohort completes 16,384 tokens, then case 5 completes all
128 original output IDs and text exactly at B1. The same Instance grows
8,192 → 16,384 → 32,768 state tokens, retains 32,768 across explicit
park/reactivation, accepts prefix lookup flush, and executes a fresh 128-row
prefill. The pressure cohort has 116 exact streams out of 128 against B1
references, without a same-batch control; those differences remain recorded.

The optional debugger observes the original operands at output index 2 with
matching preceding reference history: token 3210 has logit 16.375 and token
3019 has 16.25, a gap of 0.125, with zero NaNs. The sampled and reference token
are both 3210. The selector is restored. These are this reactivated B1's
operands, not the original B128 divergence's operands, and do not assign its
cause or establish a near tie in that older run. The requested B1 observation
is complete and shows no state error in this case; C proceeds.

One actual guest, one initial control HTTP 200 and one completed whole job
are added. All 129 requested streams finish; 117 are ID-and-text exact.
Peak supervised process-tree RSS is 34,595,561,472 bytes against the unchanged
36,507,222,016-byte guest-worker limit and separate 8,589,934,592-byte host
allowance. Debugger pauses preclude treating this job as a latency measurement.
Original receipts, individual streams and operands remain under
`/workspaces/modelos/jobs/c-reactivated-case5-r1`.
