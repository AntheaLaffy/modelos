# Step and wake progress, 2026-12-08

The source baseline is `2071172d0`. This change addresses reproducible scheduling
choices, not a demonstrated cause of the 09:00Z device timeout. The original
receipt and logs named in `results/analysis/20261208-rq1-large-count6-timeouts.md`
remain unchanged: `f8f992e35`, exitcode 1, 1223.302 seconds, 1/30 complete and
29 client timeouts. Its guest log has three Request starts, 104 successful fault
placements, and no `place_refused` or `NoSpace` record. Instances 2 and 4 have
started work without a recorded first output. Wake ordering alone cannot explain
an already accepted Step that has not fenced.

## Changes

- Admission formerly put every feasible new deadline before old missed work.
  A request now ages after one measured wake of lateness (zero for a resident
  request). This also removes the quadratic per-Instance reorder after sorting.
- Wake selection formerly preferred every in-share arrival and every on-time
  deadline indefinitely. An expired deadline now ranks by age ahead of new work;
  feasibility and reclaim still belong to the original resource owner.
- Step pacing formerly kept a measured long Step yielding to a continuing stream
  of short on-time work. After one measured Step of lateness, the oldest overdue
  Instance gets a turn and the high runlist, including Batch work. Conflicting
  shared/captured channels drain accepted work before that turn; its memory and
  completion fences are unchanged.
- An overdue prompt selected by the default policy takes a prompt-only turn.
  Reserving a batch slot alone did not reserve its pass row/query budget when
  decode rows were allocated first. Other mixed turns retain causal row ordering.
- The existing optional trace records a failed node completion as `TRACE_STEP_DONE`
  (`step`, `op`, `ok=0`). It has no per-poll scan or timeout completion. Join it
  to `TRACE_SUBMIT instance=... step=...` in the existing trace build.

The previous wake-order comment at `2071172d0` records RQ1 count-6 on
`a3895d9d4`: an 8B wake stood ahead of the 0.6B growth reactivations, and copy m03
completed nothing after 200 seconds (937 of 1800). That recorded condition is
retained here; it is separate from the 09:00Z large-model receipt above.

## Remaining work

The existing device scene must collect the Step tickets for Instances 2 and 4,
plus the existing Flash producer/source/COPY trace and park/wake records. An
accepted node without a matching completion identifies the next device path to
inspect; absence alone does not establish its cause. No device, guest or benchmark
was started for this change, and no completion or performance gain is claimed.

Capacity refusal currently reaches HTTP through `Refusal::KvState` and returns
507 (`os/server/serve.rs`). Ordinary `Error::Capacity`/`Error::State` admission
keeps the unadmitted wire for retry. This change does not implement 429/503 or a
bounded failure response for an already accepted GPU Step. Those require the
server refusal path and, for accepted device work that cannot progress, the GPU
cancel/reset owner to release its actual fences. Request/slot/KV/GDN ownership is
not released from a deadline or an inferred completion. The task's excluded
server/model/tool paths have not been changed.
