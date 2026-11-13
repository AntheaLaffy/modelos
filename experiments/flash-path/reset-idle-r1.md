# Full Flash reset during activation and drained idle time

The affected ring-reader scene spends56.91–60.62 ms per request in reset:
147 copies/464,517,508 bytes of complete ZERO spans. The producer lacks
reliable cell geometry, so the consumer keeps that complete reset. This
change schedules it earlier; it does not infer smaller byte prefixes.

`24636ab2` uses the existing reset post/poll state machine. Initial Flash
activation now waits for the reset's CPU and CE fences before publishing
Ready. After the final Request's transport reference retires, the engine
posts cleanup without waiting. A weak hook in the HTTP owner polls a bounded
provider phase on each pass; pending CE cleanup keeps the owner pollable.
No new thread, GPU kernel, per-request boot image or blocking release loop
is introduced. State remains private to the existing model owner.

A completed reset marks that context clean. A subsequent prompt reuses the
actual completed fence; an arrival while cleanup is pending joins that same
reset and waits for its remaining CPU/CE work. Accepted model computations,
batched prompts, draft work and slot remapping invalidate clean state.
Live or queued Requests prevent background cleanup; their existing foreground
reset and slot-preservation paths remain. The first request's cold activation
still includes initial preparation where activation is request-triggered.

Provider maintenance uses an intrusive list registered at create. Close
joins any background reset before retiring state and removes the registration
only after successful final owner free. Failures retain the error, pending
operation and related objects. The HTTP loop's idle condition includes this
pending work because the CE does not provide a completion interrupt here.

`26d4b11b`'s affected CPU fixture executes actual reset post/poll, engine
initial-activation and idle-post helpers. It checks CPU/CE backpressure,
no Ready/clean before fences, clean reuse without another copy, a new Request
joining pending cleanup, live/queued suppression, error retention and list
unlink on successful retirement. The real full-span reset preparation test
also passes, including two layer planes inside one integral ZERO span.
The complete image, engine and HTTP owner translation units pass syntax
checks with canonical saved flags (0.51 s for the parallel batch).
The first fixture compile exposed only the combined test TU's known weak
function-address warning; the fixture now documents that scope and retains
an uncertain owner while testing retirement of other list members.

The next single affected ordinary five-request scene must show actual idle
reset completion, reuse, near-zero foreground reset time where preparation
finishes before arrival, completion/token counts and output differences.
Activation/idle elapsed time is reported separately. Any remaining cleanup
and queuing after a request's due time stays in HTTP TTFT; this does not
relabel cold activation as retained wake. No new GPU result is claimed yet.
The final standard c1/c4 pass remains after the implementation batch; the
updated target compares medians (Strata about213 ms), not its fastest prompt.
