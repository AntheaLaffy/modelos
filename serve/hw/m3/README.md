# M3: GPU bring-up by replay

Target: a checked cubin, then Qwen3-0.6B BF16 exact128/128 B1/B64 serving,
with nv-kernel.o absent. No RM pruning. GSP firmware stays. Current status:
**no checkpoint claimed**. All results below are diagnostics before M5,
using the shared small launcher (8 pinned vCPUs,32768MiB,tap/vhost).

| Item | Current result | Boundary |
|---|---:|---|
| Full-RM producer cubin | 32/32 output words on both boots | Existing L1 integer cubin, not Qwen |
| Fixed allocation tuples | 4899/4899 identical | Address,size,alignment,domain,DMA32,order |
| Mapped host pages | 21626 each;0 outside arenas | Recorded RM system mappings |
| Actual outbound transport | 195 sends,239 pages each;193 sends identical | Includes parameters beyond declared RPC length |
| Mapped CPU writes | 422 /1421181B each;412 identical | Remaining10 words are observed GPU timestamps |
| Additional invariant GR inputs | 708B | Equal in both boots, absent from ordered-write reconstruction |
| Direct launch descriptor | Identical on both boots | BAR mappings,16 host DMA pages,token0x40000002 |
| No-RM consumer | 181 sends,196 replies verified | Pre-warm/watchdog omitted; actual compute0xcec0 stalls |
| Full sequence, no-RM consumer | 129 sends,144 replies verified | No initialization omitted; first3D allocation stalls |
| MMU fault at first GR | Buffer0 GET0,PUT1 | All129 pre-send checks matched native PUT0 |
| Native MMU fault ring | PUT0 at all195 outbound boundaries, both boots | Full-RM producer;32/32 cubin words each |
| First GR fault, unbuffered diagnostic | VA0x120357000,instance0x7e6a99000,INFO0x80100500 | VALID1,PDE fault,virtual read;fault ring disabled only for diagnosis |
| Physical surface CPU writes | 322 records,490552B;identical pair | Actual CPU transfer/PTE inputs,not VRAM observations |
| Fault root after surface replay | Matches native through boundary129 | Same physical0x7e6aa1000;firstGR still faults |
| Fault after physical directory writes | Five directory levels present;type2 PTE fault | Unbuffered diagnostic,VA0x120357000 |
| GPU after failed consumer | Vendor0x10de;fresh CUDA health passes | No host recovery requested |

The current producer pair is /workspaces/hw/m3-capture-r5. Firmware, raw tapes,
objects, local run logs and exported GSP memory remain outside Git. Superseded
producer tapes are removed once neither current scripts nor reports use them.

## Reproduce

`prepare.py` is a one-shot preparer for fresh private worktrees under
/workspaces/hw/m3: full native RM driver7beb63f49b443ef2c0c80af7d7b5c2bc48aa36b5,
Linux6a108415b0178979ecf77b337cbe02581a78d65b, recorder hooks from stock
8776eb83c6f5e3d921503d00824d59d8b9a20852. These pins precede RM-core pruning.
Firmware is reused from /workspaces/l2/firmware/nvidia/615.78.08. The cubin
and launch body are reused from the checked L1 workload, not newly written.

The producer reserves512MiB low RAM at1GiB,2GiB at16GiB and512MiB tape at
24GiB before the buddy allocator. These are **capture-only bounds**, not
measured consumption or the final memory API. RM/adapter heap and page
allocations use deterministic bump arenas; frees are logged without reuse.
Kernel scheduler/IRQ/workqueue allocations are not claimed static. The
coherent/Xen/virtual-GPU fallback paths are not qualified.

`capture.py submit /workspaces/hw/UNIQUE` owns a CPU build on CPUs20–23,
then boots a pair with separate gpu.lock holds. `extend_capture.py` adds
lower transport, PCI cycles, persistent mapped CPU stores and direct-launch
addresses. The append tape freezes only after32 checked output words and is
exported by QMP pmemsave without pausing QEMU. The600s build and90s guest
limits write end markers on failure too. The detached controller owns the
build child; it never depends on an interactive exec surviving a lane yield.

`boot_run.py submit /workspaces/hw/UNIQUE` builds the independent consumer,
then takes gpu.lock for one fresh guest. CONFIG_MODELOS_NVIDIA/L1 are off;
the ELF must lack explicit RM/adapter symbol checks. `compile_boot.py` embeds
ordered RAM/MMIO/PCI/transport inputs; `boot.c` drives live GSP queue cursors,
wrap and backpressure. `cubin.py` reuses L1's launch without RM bridges. Every
live reply is checked. Failed guests export bounded local GSP state, exit,
and are followed by a stock CUDA health guest. Only vendor0xffff or failed
health asks for host recovery. The controller's done.json is the lane marker.

## What replay must type

RPC header length is not the actual allocation-input size: class0xca6f has a
64B header plus376B inline parameters in a4096B queue page. Use actual staged
pages. The only two varying sends are GMC's timer offset and output-only
GET_PCI_BAR_INFO storage; recompute live time and zero unused output fields.
The10 differing CPU stores must match the last observed0xbb0080/84 time
words in both recordings; emit coherent live GPU time for them.

FSP EMEMD is an auto-incrementing data port, never a retryable poll. Other
clock reads are not progress predicates. Every MMU invalidate trigger gets
an explicit completion fence, even if the recorder observed only one read.
PCI config writes are recorded separately; the frozen conventional PCI guest
has no exposed PCIe capability list, so use the same config offsets as RM.
Shared GSP ring words and receive acknowledgements always use live cursors.

## Remaining

The full replay receives an interrupt at send64/reply79, before its first GR
request. Its non-replayable MMU fault ring later has GET0/PUT1. The latched
fault-detail register has VALID clear, so it does not identify a fault address.
Native rings are now sampled before every staged message. New host DMA
allocations are also snapshotted before each first consumer: waiting until GR
was an incomplete recording boundary for earlier firmware requests. Only
producer-pair invariant words missing from ordered CPU writes are replayed.
This is a recording-gap hypothesis, not a diagnosed cause or checkpoint.
The first-consumer snapshots added25228B to the compiled plan, but the full
consumer still stopped at144 replies. Both native captures kept fault-buffer0
PUT0 at all195 outbound boundaries. Thus the native interrupt at boundary64
is not itself evidence of a fault. The consumer now checks PUT against each
recorded boundary, stopping at the first divergence instead of inferring its
time from the later interrupt.
That boundary check passed through send129: the first fault occurs while
firmware handles the first3D allocation, not at the earlier interrupt. The
optional `--fault-capture physical --capture PATH` consumer redirects only the failing
class's hardware fault ring to reserved SYS_COH RAM at0x47f000000, retaining
its configured size. It exports the fresh32B fault entry locally. This changes
guest fault reporting for diagnosis only and is disabled in ordinary replay.
That diagnostic failed to select physical mode: readback kept ADDR_MODE0,
and the latched fault instead named the attempted ring VA0x47f000000. No
original fault entry was obtained. `--fault-capture unbuffered` disables
buffer0 at the same boundary without changing its address, to request the
unbuffered fault registers. Neither mode is a boot fix or final setup.
Disabling the ring exposed a valid PDE fault at VA0x120357000 through VRAM
instance0x7e6a99000. The next consumer reads that instance's base and SC0 roots
and follows the Blackwell VER3 directory levels through physical PRAMIN or
reserved SYS RAM. It restores the BAR0 window selector after each read. This
walk is read-only GPU inspection after failure, not a replacement mapping.
That walk found both root pointers at0x7e6aa1000 and a zero first entry.
The compiler also incorrectly treated SYS unmap snapshots as CPU writes.
Those include firmware staging and DMA mappings after FSP is running; unmap
does not establish CPU ownership or justify overwriting fresh GPU outputs.
The candidate now ignores kind7 observations and retains initial RAM,
observed CPU stores and invariant pre-consumer DMA inputs. Whether that
recording error caused the GR fault remains to be tested.
Removing those unmap restores still left the complete replay at144 replies
with fault-buffer0 PUT1. The native producer now observes VRAM pages around
the failing instance and PDB at boundaries129–131, before and after its first
GR allocation. These kind30/31 records are inspection only; neither compiler
nor replay writes them back. Native conformance is checked before calling a
zero PRAMIN entry a missing GPU mapping.
Both native boots have entry0x7e6aa0012 at0x7e6aa1000 before and after the
first GR allocation, confirming the consumer differs. The recorder missed
bulk `portMemCopy/Set` stores into internal BAR2/PRAMIN mappings that never
register through `memdescMapOld`. Kind32 now records actual CPU-written bytes
using physical BAR identity; the compiler requires identical address/data
streams in both producer boots before admitting them. Kind30 observations
remain read-only and never become replay inputs. The cubin gate is pending.
The extended producer emitted no kind32 BAR bulk stores, and its consumer
still stopped at144 replies. That candidate did not cover the missing root
write. Kind33 now observes the same root/child words at every GSP boundary;
the consumer compares only observations identical in the producer pair and
reports its first root divergence. These observations never become stores.
The first new native capture changes its root from0 to0x7e6aa0012 at
boundary125, after class0x90f1 allocation and before control0x90f10106.
The second capture passed its cubin but the host parser consumed a partial
serial marker. The parser now requires `rm_linked=1` and a newline. `repair.py`
reuses a passed first capture only when its image hash still matches both the
build metadata and actual image; otherwise it builds a fresh pair. A reused
tape is symlinked, never copied. Its GPU guest and candidate have separate
flock holds and always write the job end marker.
The paired consumer confirmed its first root divergence at boundary125,
after124 sends/140 verified replies. The next recorder observes successful
physical `memmgrMemWrite` inputs and page-table fill inputs before transfer
end, as kind34 GPU physical address/data records. The two producer streams
must match exactly. The no-RM consumer applies them through a bounded PRAMIN
writer that restores the selector. No observed VRAM contents become writes;
the inputs come from CPU requests to the memory transfer/PTE layer.
The producer pair recorded322 identical physical writes totaling490552B.
Their replay removes the root mismatch through boundary129, but first GR
still faults and144 replies are verified. The PRAMIN writer now flushes via
an actual PRAMIN read, per `kbusFlushSingle_GV100`; reading the selector alone
does not flush redirected FB writes. The next diagnostic keeps the valid
unbuffered fault path to inspect which lower directory still differs.
That inspection found all five directory levels populated and changed the
fault from type0 PDE to type2 PTE. Leaf mapping uses the separate
`virt_mem_allocator_gm107.c` RmAperture callback. Its CPU PTE input is now
recorded before EndTransfer, alongside directory fills. The native probe
also reads the selected small-PTE page at0x7e6705000, and the failure walker
reports both big/small leaf entries. No token or cubin success is claimed.

Class0xce97 consumed its request (TX head/tail173) but did not reply; neither
mapped CPU stores nor an invalidate fence resolved it. Omitting its internal
warm-up alloc/free pair (RPC sequences128/129) let the consumer verify170
replies, then class0x902d stalled. Source kernel_rc_watchdog.c identifies its
parent channel0x31415900 as the RM2D watchdog. The next diagnostic also omits
that watchdog client's RPCs, following the brief's instruction to continue
other classes. It retains compute and checks every other live reply. If
compute depends on those objects or changed GSP allocations, resolve that
initialization/layout dependency rather than treating this as a successful
bootstrap. No cubin, graphics support or serving claim follows from omission.
Omitting the watchdog advanced to196 checked replies, but actual compute
class0xcec0 also stalled. That necessary class is not omitted. The next
producer snapshots newly allocated DMA inputs before all three GR classes,
starting at the FSP snapshot's high-arena boundary. This excludes pre-existing
GSP rings/logs and captures direct structure assignments missed by the store
macros. The consumer must admit only invariant bytes from the producer pair
and restore the complete original RPC sequence.
That producer pair passed32 words each and added5165056B at80 GR input
chunks. Compile the two snapshots against the ordered-write reconstruction;
only equal words missing from that reconstruction become extra boot inputs.
Differing words are not replayed. The next consumer restores the full195
sends, including both formerly omitted initialization paths. That replay still
stalled at the first GR allocation. The next probe explicitly CLFLUSHes those
post-FSP DMA inputs and drains posted MMIO before each GR request. Native
nv_vm_map_pages selects cached/UC mappings; the consumer writes through its WB
direct map. Noncoherent visibility is a hypothesis, not a measured cause yet.
That visibility probe did not resolve the stall. The next diagnostic uses
literal MMIO reads as well as the existing adaptive gates, to test whether
read-side effects were lost by the repeated-read compaction heuristic. FSP
EMEMD remains a single exact read per record. RPC sequence, inputs and setup
are unchanged. This mode is not claimed faster or complete before the cubin.
Literal reads also stalled at the same GR class (1204732 operations reached).
Next audit the generic Linux PCI/MSI setup, which is outside os_pci's manual
cycle hooks, and the physical base of each NV_PRIV mapping. These are source
coverage gaps; no claim is made yet that either is the cause. The producer
records PCI bytes/info (kinds23/24) and unique MMIO physical bases (kind25).
That pair passes both32-word cubin checks. Both producers enable MSI-X with
9 table entries; PCI command is0x407. Four recorded virtual MMIO bases all
resolve to BAR0 physical0x80000000, so relative BAR identity was correct.
The consumer previously did not allocate IRQ vectors and enabled only memory
decode. Next use pci_enable_device plus all9 MSI-X vectors, with an independent
counting handler and no RM symbol. This restores missing PCI-core setup; its
effect on GR and whether CPU interrupts are actually needed remain unmeasured.
That setup matches PCI command0x407 and9 MSI-X vectors, receives one IRQ, and
still stalls on GR. Source exposes another coverage gap: pointer-based MMIO
through MEM_RD/WR bypasses NV_PRIV; the mapped-memory recorder previously
ignored BAR0 targets. The next producer records real GPU physical scalar
writes/reads (kinds26/28). Stores retain their intended value, including W1C
and write-only registers, rather than reading the register after the write.
`boot_run.py pipeline /workspaces/hw/UNIQUE` combines a producer pair and its
matching consumer in one queued job, releasing gpu.lock between every guest.
The top-level done marker is written only after both stages (including failure).
Freeze only own scripts, guest.py and the stock-health helpers; do not copy
other lanes' source/evidence trees into every local run.
The direct-I/O pair found only2 additional writes and1 read, all BAR1;
the consumer still stalls. IRQ logging locates an earlier problem: at
send64/reply79 CPU top pending=4; later nonreplayable fault buffer GET=0,
PUT=1. GR is downstream of this undrained MMU fault. Next read the latched
fault address/type/instance and export the fixed shadow-buffer region.
The stock CUDA health guest continues to pass; host recovery is not needed.

After(a): production Qwen token gates, then QEMU-start-to-first-token and text
bytes against the current serving image. Quote101 governs the run-time API:
fixed physical addresses are a bring-up recording mechanism only. Add VRAM
object allocation/move/free on memory.rs, owner-callable GPU page-table
updates, and a GSP message path where required. Placement remains mutable.
