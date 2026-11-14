# Four-client decode comparison and next movement cost

The current standard c4 remains101.363826tok/s, TPOT32.312533244ms. The
advisor requested investigating the older24.957412654ms fixed450 result
before more prompt work. Both raw jobs completed4/4Requests/512tokens;
neither has an independent Flash exact oracle.

| Retained scene | Older fixed450 | Current full r1 |
|---|---:|---:|
| Raw job | bench-flash-sharegpt-4clients-1794546616156148004 | bench-flash-full-r1-c4 |
| Source commit | 3ef196e3 | d7e3db3d |
| TPOT median ms |24.957413|32.312533|
|128-window decode elapsed ms|3130.487473|4063.491800|
| Routed row-Experts |245760|245760|
| CPU Experts |10781|28399|
| Fully resident layers |2119|395|
| Cache swaps |2186|5685|
| Bytes uploaded |4450636800|11582464000|
| Bytes downloaded |4450636800|11582464000|
| policy span ms (includes dependent phases) |318.725094|750.740535|
| GPU/device span ms |1556.695704|2106.560960|
| PLE span ms |449.194372|63.343876|

These spans overlap/nest; do not add them. Current per-placement host wait
is753.024775ms for5685 posts, including owner scheduling. The exact decode
window/graph/residency/policy source files did not change between the two
commits. Pool capacity changed by about6.29MB against25.74GB. Prompt
implementation, CPU sharing and its numerical execution did change. The
three-prompt first batch also chose different sequence membership before
the final one-prompt batch, despite the same four natural inputs.

The old output sg4-0 uses only IDs0 and271 across all128tokens (69 and59),
sg4-1 has4unique IDs, sg4-2 has4, sg4-3 has22. Current counts are56/84/54/80
with substantially different text. For example the old first output is a
sequence of exclamation marks/newlines; the current first output discusses
the ships in the input. This is direct retained-output evidence, not a new
accuracy gate or proof of numerical correctness. The former low-selectivity
repetitive workload adapts to fewer hot Experts. We cannot attribute the
7.36ms/token difference solely to a decode scheduling change, or revert
needed prompt fixes just to reproduce that easier routing workload. No
specific prompt commit has been isolated by these two jobs. More than
2x additional CPU Experts and2.6x swap traffic are actual current costs.

Next movement implementation batches consecutive policy-selected exchanges
that use different layers' independent spare RAM views, preserving exact
policy order. A repeated layer starts the next batch. Every pair still
downloads its GPU victim before overwriting that slot with the candidate.
One ordered DMA batch/final SYS ticket fences all pair data, then the existing
entry exchanges and one Move publication complete before readers resume.
All source/destination/command objects remain owned. Policy candidates,
scores/decay, interval, swap budget and final contents remain unchanged;
there is no pipelined same-address overwrite or new device code. CPU
transport/data/failure subsets precede one affected standard c4 execution.

Implementationfa4c947e now collects consecutive eligible policy pairs up to
the existing layer count, deferring the first repeated layer to the next
batch. A persistent single Move marks every candidate/victim before posting.
Ordered exchanges share one final SYS ticket and publish only after it fences.
The command area adds8192B to the existing RAM staging object for48layers,
after its immutable warm-upload commands. No new GPU object/channel or
policy knob is introduced. Pending posts without a ticket can retry; an
uncertain post with a ticket advances to its exact poll state instead of
resetting that live ticket on retry. Teardown explicitly retains active
Move/ticket ownership. The standing placement receipt addsbatch_max.

After the implementation push, actual placement loop plus actual Move and
Expert-set exchange pass ASan/UBSan. The fixture verifies a four-pair policy
sequence becomes two batches, repeated-layer spare rotation preserves every
victim/candidate byte, pending fences publish nothing, stale choices skip,
a pinned victim rolls back all begin marks, and unknown post/poll ownership
keeps the whole batch. Its first compile missed the platform typedef prefix;
19f664be fixes only that fixture. Production ordered-DMA encoder tests5/5
pass, including final-only SYS release and dependency-safe transfer mode.
Whole image TU syntax PF0/PF2/PF6 passes about1.91s total. These are CPU
results; actual c4 post reduction, output and serving time remain pending.

The unrelated native neutral-bootstrap unload-name regression still prevents
the existing Flash scenes from reaching Requests. The native lane has its
owned repair request. Continue with the canonical compile/link subset now,
then affected c1 PLE/c4 movement scenes after the shared repair, without
claiming a timing value from failed/pre-request or compile-only jobs.

Actual standard fullr2 observes5694pair exchanges in1037posts, batchmax20,
with732.240155ms host-DMA elapsed versus753.024775ms previously. Throughput
100.834300tok/s versus101.363826 gives no aggregate improvement; routes and
outputs differ. Each direction still moves11,613,388,800B. Detailed current
boundaries and remaining costs are in [full-r2.md](full-r2.md).
