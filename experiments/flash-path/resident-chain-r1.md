# Chain copy-free groups without reordering Experts

The normal CPU-share scene explicitly keeps `resident_prefix=0`. Previously
that also forced a new compute segment before **every** Expert group,
including groups whose blobs already reside in VRAM. Those roots add D
release/acquire, cache refresh, launch and scheduling work with no copy to
order. The ready-chain diagnostic identifies substantial Expert execution
intervals; it does not isolate the cost of a boundary.

The walk now inspects the current group's actual residency and closes the
existing chain only when that next group needs a copy. A valid GPU flag,
nonzero GPU VA and nonnegative slot are all required, matching the walk's
actual blob selection. A fully resident group can follow either another
resident group or a streamed group whose copies are already pending: those
copies still precede the **whole** chain. Before the next streamed group,
the owner closes that chain before queuing the new group's copies.

Expert order, CPU choice, group membership, row maps, ring width, source and
destination bytes, placement and pinning remain unchanged. This is distinct
from the historical `resident_prefix=1` arm, which reordered Experts and
measured worse. No existing scene or policy value is changed. Compact group
buffers are still ordered through dependent QMD completion, as they were
through D between segments. Each gather keeps its R release and q-2 copy
reuse dependency; C/LIST and both real tickets retain their lifetimes.
There is no device-code, native-API, channel or host-wait change.

The actual transport fixture exercises two resident groups following a
pending copy batch, verifies the batch stays pending and the order array
stays unchanged, then verifies a mixed group closes the old chain and
preserves its ring wait. Invalid GPU VA/slot still selects the streamed
boundary. Existing final D/R/C and dual-ticket checks remain, and the
per-prompt `chained_resident_groups` counter resets with other counters.
One ordinary PF0 scene will establish actual root counts, output and timing;
no speedup is inferred before that result. Full standard c1/c4 remains after
the implementation batch, with no reordering/ring-size/mode sweep.


After push, actual transport fixtures pass PF0/PF2 and PF6, including pending
previous copies followed by two copy-free groups and then a mixed group,
unchanged order, preserved ring wait and first-root refresh. Actual metric
observers/reset pass. The actual gather release1 helper survives the actual
native dependent chain and diagnostic tail unchanged. Full prompt image TU
syntax passes; no build object mutated. Driver AST and official scene
dry-run pass. These are host/fence checks; actual GPU root removal and
serving performance remain pending in the one affected scene.


Affected PF0 job `/workspaces/modelos/jobs/bench-flash-resident-chain-r1`
completed5/5 requests/640 tokens on2026-11-14,01:36:08–01:37:52. The driver
queued on the shared build writer until01:35:31, then built successfully
in the sole canonical directory. Each prompt retained49 full roots and
chained43/56/53/140/101 resident groups; actual segment counts were
717/695/565/473/565. All231 paired GPU/wall observations valid. Independent
oracle unavailable5. Raw analysis stays in lane `resident-chain-r1-analysis.json`.

TTFT p50 **373.418838ms**, versus prior PF0 run-cache **399.454696ms**;
TPOT8.341479740 versus8.307549551ms. CPU automatic sharing, traffic and
residency also changed; this one scene per change does not isolate a
26.04ms boundary-only gain or establish the full floor. Mean prompt
350.928898ms, PLE12.985951, pairedGPU154.975066, pairedwall
189.938912, wall-minusGPU34.963846, remaining148.004035ms.
These elapsed partitions are not pure kernel/CE durations. Output positions
versus the preceding cache scene: [{'case': 'sg5-0', 'different': 0}, {'case': 'sg5-1', 'different': 103}, {'case': 'sg5-2', 'different': 0}, {'case': 'sg5-3', 'different': 98}, {'case': 'sg5-4', 'different': 76}]. No independent accuracy claim.
Goal~213ms median and147.70tok/s four-client throughput remains unfinished.
