# RQ4 first-touch replay on both compute channels, 2026-12-03

## Original receipts

Run [47196587718](https://github.com/yunwei37/modelos/actions/runs/47196587718),
source `83c6d9b75`, contains lab job
`bench-agentx-27b-modelos-sample20-1796329811540293921`.
Its original 83,976-byte guest log records completion of Step `0xe2` at
position `0x1fc0`, 64 rows, followed by submission of Step `0xe3` at
position `0x2000`, 64 rows, with no corresponding completion. HTTP admission
continues afterward. This Step crosses the startup KV backing boundary,
not the Image's context ceiling: the same boot reports `kv_slots=0x40001`
(262,145 including sink zero). No replayable fault packet was delivered to the runtime ring.

The actual channel observations in that same log are:

| RM channel | Instance | Primary PDB | Private root | Replay bits |
| --- | --- | --- | --- | --- |
| `0xcaf0000a` | `0x4b0000` | `0x40830` | `0x40000` | enabled |
| `0xcaf00012` | `0x910000` | `0x40800` | `0x40000` | disabled |
| `0xcaf00019` | `0x920000` | `0x40800` | `0x40000` | disabled |
| `0xcaf00021` | `0x930000` | `0x40800` | `0x40000` | disabled |

`Channels::take_compute_for` selects slot 1 for the default Latency class's
High priority, independently of slot 0 being idle. The existing channel test
checks that assignment. The original boot instruction stream explicitly
writes the enabled primary PDB only at `0x4b0200`. `Allocation::binding`
previously observed replay bits but never configured the selected channel;
it returned no binding for `0x40800`. Thus the selected compute channel
lacked both hardware replay enablement and runtime fault attribution when
the request crossed its startup KV heads. This is a concrete missing connection;
the original receipt contains no decoded fault packet establishing whether
another fault-service problem follows it.

The retained NVIDIA source defines primary replay TEX/GCC bits 4/5 in
`src/nvidia/src/kernel/gpu/mmu/arch/pascal/kern_gmmu_gp100.c` and matching
subcontext fields in `src/common/inc/swref/published/volta/gv100/dev_ram.h`
and `kern_gmmu_gv100.c`. Subcontext PDBs start at instance offset `0x2a0`,
stride 16. These are the existing hardware fields, not new model settings.

Run [47191132122](https://github.com/yunwei37/modelos/actions/runs/47191132122),
source `4039471a6`, has no new guest for either 27B or Flash. Its Flash exit 1
comes from the records Cargo child receiving SIGTERM during the build.
The existing action record identifies an exclusive-build-lease / queued-unit
compile cycle. Commit `893142445` already acquires shared build leases before
unit compilation enters the slot queue. No Flash kernel fault is established
by this run, and its original failure and logs are retained.

## Repair and verification boundary

Before handing idle channels to a model, Space now enables TEX/GCC replay on
both acknowledged compute channels, including their matching private-root
subcontext PDBs. It preserves root addresses, apertures and all other flags,
flushes writes, and obtains the Binding only after actual readback. Foreign
roots and COPY channels retain their original settings. Unused allocation
accessors and an unused stored client field are removed in the same change.
Priority, preemption, KV placement, corpora, budgets and frozen plan stay as
recorded. Original measurements and artifacts are unchanged.

The existing identity test now covers RAM and VRAM roots, both RAM aperture
encodings, matching and foreign subcontexts, already-enabled roots, refused
writes, and fault attribution after publication. Test lines decrease.
Host results and the actual trace role build are retained with this task's
verification evidence. They do not supply new device performance numbers.

The next already scheduled RQ4 must show a completed Step beyond position
8,192 and the existing session windows' jobs/hour plus P50/P99 TTFT/TPOT.
Those windows and metric extraction were connected by `a5765ee42`; this
repair does not reschedule or shorten them. If execution still stops, keep
the same pending-Step, PDB, raw ring and termination MMU observations. The
lab receipt's ring1 GET/PUT are both zero and SIZE is `0x80000400`; its
termination fault STATUS is zero, so those registers provide no valid fault
address to classify. No additional device job was manually started.

On parent `9c8350fcf`, all four os/models ordinary/kernel no-run checks pass,
and the actual trace-enabled `x86_64-unknown-none` release role builds.
GPU unit tests pass 105/105 in each configuration, matching the parent's
105/105; all three existing demand integration tests and 21 Python reporting
checks pass. Production Rust decreases by four lines and tests by 23 lines.
The RQ4 dry-run resolves both 20-window jobs with `gpu_started=false`; its
nonzero status lists the existing missing baseline receipt fields. No new
serving measurement is claimed by these host results.

The same four no-run checks, both 105-test GPU configurations, the three
demand tests and trace role build also pass after integrating parent
`096ffd5f1`, including its BAR1 write-combining change. Two existing session
summary tests additionally pass. Detailed logs remain in this task's evidence.
