# Flash prefill dispatch and cold-start collection, 2026-12-14

Compared the RTX 5090 RQ2 [17:00Z receipt from December 13](https://github.com/yunwei37/modelos/actions/runs/49137576164)
(runtime `a071b3d89`) with the [13:00Z receipt from December 14](https://github.com/yunwei37/modelos/actions/runs/49291935240)
(runtime `77eed934e`). All original measurements and raw logs remain intact.

| Observation | December 13 17:00Z | December 14 13:00Z |
| --- | ---: | ---: |
| Activation job wall time | 46.130 s | 142.400 s |
| Uncached 448-input prefill | 6.696832601 s | 17.090760322 s |
| Cached 447-token-prefix prefill | 0.035412836 s | 0.068106332 s |
| Cold-start job wall time | 68.532 s, passed | 174.600 s, failed |
| Cold process launch to completed reply | 21.564774471 s | 25.160734740 s |
| Cold guest request start to first output | 1.794077700 s | 2.127761590 s |

Activation job suffixes are `1797181409026746987` and `1797253639531566633`;
`perf-done.json.request_breakdown` separates fresh and cached prefill.
Their `guest/eval-boot.log:50,58` records 35 VRAM cache chunks in both cases,
but 2,613 versus 2,761 RAM-seeded experts. Initial Flash activation also slows
from 21.332448159 s to 92.574848216 s before request admission (line 63);
prefill yielding cannot explain that
whole job-wall increase. Lines 65-66 and 120-124 locate the uncached request
and its completed 16-token reply. Host/guest intervals overlap and are not an
additive attribution of the wall-time regression.

Cold job suffixes are `1797181527410771574` and `1797253967262265627`.
Both `cold-0/guest/eval-boot.log:68,122,124` show request start, output and
flushed reply; both `cold-0/client-done.json` record `pass_: true`, one token,
and completed protocol. The failing sample's client completion file was
written at 13:15:37.195Z, followed at 13:15:41.532Z by
`cold-0/perf-done.json` containing `SystemExit('terminated by signal 15')`.
The top-level `perf-done.json` and `cold-start.json` were never published.
The job remains a failed measurement: this is interruption after a completed
cold request, rather than evidence that Flash never emitted its first token.
`eval/job.py::measurements` publishes those aggregate files only after the
sample's measurement/collection call returns. The aggregate point records `censored: true` and `Point time limit reached`.
The cold job took 101.895 s from its controller start to publication of
`cold-0/client-start.json`, versus 13.557 s previously. Most of this job-wall
regression therefore precedes the measured request. This change does not fix
or reclassify that collection failure.

## Bounded arithmetic without one dispatcher round trip per batch

PR #60 (`cc5e32887`) changed `Fills::take` to return after every eight-row
arithmetic batch. On every reentry, `Worker::run_one` resolves the current
core through the APIC-ID register for cache/TLB service, checks the descriptor,
and reads the accounting clock around the callback. Shared-ring traversal and
another platform rendezvous check surround that call. These costs also recur
when Flash is the only runnable ring; one-batch turns amplify them during
CPU-heavy prefill. The receipts establish the slowdown, but do not isolate
these costs or prove #60 accounts for all of it.

The arithmetic callback now claims at most eight original batches (64 rows)
before returning to the shared dispatcher. This amortizes dispatch across a
small burst without restoring the earlier unbounded drain. Each claim still
checks the board fence and source failure, retains exclusive output rows, and
publishes its completion credit. Pending source/COPY work and completed layers
still yield, and original source-quiet, COPY and PLE publication fences remain.
No queue API, placement policy, arithmetic kernel, storage or benchmark setting
changes. Under contention, a ring or TLB request can now wait for up to eight
batches instead of one; the scheduled hardware replay must check that tradeoff.

The existing charged-source test lands eleven credits, checks that the first
callback consumes exactly eight and retains its next source cursor, rejects a
stale fence, then checks complete nonoverlapping row coverage with four helpers,
including zero-row credits. It replaces the former one-credit expectation
without adding Rust test lines. The one-batch implementation fails the new
first-turn assertion; an unbounded drain would consume eleven instead of eight.
These are host ownership/scheduling checks. No device latency improvement or
recovery of the interrupted cold-start job is claimed before scheduled replay.
