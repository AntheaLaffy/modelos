# C2 retained-memory cost: return source buddy-free pages

Question (design C2): validated model state survives planned kernel handoff;
what physical-memory cost is necessary to keep the qualified DPS/TMA instance
alive? Prior tests quarantine about 15GiB of a 16GiB guest. The supporting
experiment tests a conservative ownership refinement, not an OS throughput win.

NVIDIA has multiple allocation/pinning paths, so a single nv_alloc_pages hook
would not establish complete DMA coverage. Instead keep every non-scratch source in-use page
and return only source buddy free-list pages. Capture the bitmap after
machine_shutdown stops other CPUs, with interrupts disabled in machine_kexec,
before load_segments. The callback allocates nothing and uses zone trylocks;
an inconsistent/incomplete snapshot fails closed. A conforming driver cannot
still DMA into pages it returned to the buddy allocator. PCP pages and allocated
page cache/old CPU state remain conservatively retained. This is not an exact
GPU-only inventory or a complete lifecycle import.

New kernel protects its existing boot reservations, then quarantines all non-scratch RAM as before, validates the named
bitmap/checksum/count and protected queue, then unreserves only bitmap-listed
normal RAM outside KHO scratch before native memblock_free_all. Native boot
initializes/account/frees these pages; old struct page contents are not imported.
Never free current scratch, the named bitmap or the queue. On bad metadata retain
all old RAM. All GPU code/math/cubins and reference tokens remain unchanged.

One integrated matrix: one policy-off all-RAM-quarantine ablation, three
independent reclaim-on guests, one corrupted-checksum fail-closed control. Source
and receiver images/cubins are identical across cells; flags select policy. The
first real reclaim guest is preflight and included if it passes. Use the exact
qualified DPS/TMA suite: 24 requests / 1792 reference IDs on each OS per guest.
Before target requests, admit and fill an 8GiB ordinary page allocation only if
capacity plus 128MiB headroom is available. Hold it through all target requests,
verify every byte afterward and free it. The all-RAM baseline cannot admit this
same demand; that is a capacity ablation, not a Linux/SOTA baseline or goodput win.

Primary evidence: returned/retained/available bytes and real successful 8GiB
allocation/reuse with intact GPU outputs. Also record handoff pause and warm
128/128 throughput, label filling/checking costs, and retain failures. If GPU
progress fails or the arena corrupts, the free-page transfer is invalid for this
configuration. If metadata fails validation, no page may be returned. N=3 is
functional repeated evidence, not a reliability/tail claim. No GPU-only minimum
memory footprint, complete RM reclamation, production OS or SLO advantage follows.

Reuse the existing full-stack 6.18.57 preparer and selected upstream DPS rather
than alter math or add another kernel backend. Source changes are small separate
public Linux fork commits; no NVIDIA change is required. Actual commands and raw
logs stay under serve/gpu-kexec/buddy and /workspaces/kexec/buddy. Every GPU guest
automatically uses flock /workspaces/gpu.lock; 16GiB/4CPU, -j4 builds, release per
guest, stop on vendor0xffff, no host or cluster changes. Reviews are self-review
only because user forbids agents. Lane ownership forbids editing global design
or evaluation documents; results and proposed updates stay in this report.

## Pre-execution ownership review correction

Before the first guest acquired the shared GPU lock, review identified that
source-free pages could already be reserved by the new kernel outside KHO scratch
(for example a real-mode trampoline). The waiting controller was stopped after
confirming it had no child/guest. No GPU result exists for that draft. The final
receiver snapshots *its own existing reservations* before adding whole-RAM
quarantine, subtracts those from source-free candidates, and still excludes all
scratch. Its temporary reservation bitmap is returned before memblock_free_all.
Both source and receiver ownership must agree before any page is released.
This fixes the plan's stated safety invariant without changing its oracle,
capacity workload or comparison. Record the canceled queue as setup, not a sample.

The same pre-execution review also removed mutex/name lookup and console logging
from the final source boundary: a normal late initcall binds the reserved region;
the IRQ-disabled callback only writes it and uses zone trylocks. The receiver
prints the captured fields. A second waiting controller was canceled without a
child/guest before rebuilding this correction. No GPU execution occurred for
either draft, and neither is counted as a preflight attempt or experiment sample.
