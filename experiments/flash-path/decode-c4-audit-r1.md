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
