# Flash prompt CPU work during expert COPY

The retained [15:00Z count-6 run](https://github.com/yunwei37/modelos/actions/runs/49315896979)
uses runtime `744acb837`. Its `perf-done.json.request_breakdown` records
56.808659182 s prefill and 11.732068754 s decode for the completed Flash
request on instance 3. Instances 4 and 5 reach first output after
31.729448697 s and 31.479148373 s prefill; their decode totals are absent.
These are separate requests. Only 1/30 requests completes in the whole run.

The [13:00Z sessions20 run](https://github.com/yunwei37/modelos/actions/runs/49291935240)
uses runtime `77eed934e`. Its one-client job, suffix
`1797253219046834823`, admits an uncached 113,273-token prompt but records
no first output before interruption. The two- and four-client jobs also
finish no segment. Their original failures and raw outputs remain intact.
The ordinary traces have endpoint profiles, rather than per-layer CPU/COPY
timings, so they cannot rank every remaining cost or establish causality.

The prompt worker publishes its first CPU source board before starting
expert COPY, but previously returned immediately whenever that COPY was
pending. Helpers could consume the board; the walk itself only joined after
COPY completed. This leaves one assigned CPU participant idle throughout
each transfer, even when CPU source rows are already ready. This is the
concrete overlap gap addressed after the ring-capacity and dispatch fixes.

The walk now shares ready work through the same bounded claim operation
used by helpers and ordinary CPU dispatch. It retains its cursor and private
scratch. COPY operands and group tables stay retained until the transfer
completes; the table-ready flag is still published after COPY. CPU board
completion, source-quiet, output COPY and PLE fences keep their ordering.
No additional source request, allocation, transfer, or placement change is
introduced. The eight-batch bound still applies to each callback.

Host checks exercise the retained prompt, source-board and COPY contracts.
They do not establish a latency gain or session completion. The next
scheduled hardware replay must measure both original failing workloads;
no new device run was launched for this change.
