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
