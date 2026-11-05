# M3: GPU bring-up by replay

Target: a checked cubin, then the Qwen3-0.6B BF16 B1/B64 service gate, with
nv-kernel.o absent. This is a replacement from the hardware side; no more RM
method pruning. GSP firmware stays. No checkpoint is claimed yet.

The first producer is deliberately full RM: native driver7beb63f4, Linux
6a108415b, with the complete ordered recorder from8776eb83. Those pins precede
L2's RM-core pruning. Existing kernel-only Linux adapters are retained for
capture. The existing32-word integer cubin is unchanged. Final serving uses
the accepted Qwen kernels, not the retired DPS backend.

`prepare.py` mutates only private worktrees under /workspaces/hw/m3. Start from
fresh detached worktrees at those pins; it is a one-shot preparer, with anchored
patches. It reserves512MiB low RAM at1GiB,2GiB at16GiB and a512MiB capture tape at
24GiB using memblock before the buddy allocator. These are provisional
**capture-only bounds**, not measured consumption or the final Image layout.
RM heap allocation, ordinary NV adapter heap/page tables and RM page allocations
use deterministic bump arenas; frees are logged and not reused. Kernel-owned
scheduler/IRQ/workqueue implementation allocations are not claimed static.
Coherent/Xen/virtual-GPU fallback paths are not qualified. Per-page physical
mapping records will identify any DMA memory outside the arenas.

The producer restores full MMIO/RPC/GMC/system-mapping recording, snapshots the
arena contents before FSP consumes boot commands, marks pre-submit/completion,
and freezes the tape after checked GPU output. Recorded physical RAM is a
build input; no driver pointer is blindly promoted into the consumer. Snapshot
coverage and mutable fields are still to be qualified. A second recording
compares allocation order and message words; equality alone is not a replay
admission proof.

`build.py` builds the capture producer on CPUs20–23, without gpu.lock. It writes
build-done.json on failure too. `capture.py submit /workspaces/hw/UNIQUE` queues
one pair with a separate flock per guest, the shared small launcher and a90s
guest deadline. It exports only the frozen tape through QMP pmemsave; it never
pauses the lock-owning process. The job always writes its end marker; guest
faults are followed by a fresh stock CUDA health guest after VFIO teardown.
Only real PCI vendor0xffff or failed health requests host recovery.

Capture-only new records extend L2's <QQQII> format:13=fixed allocation with
size/alignment/domain/DMA32,14=free,15=ordered physical-RAM snapshot. L2 kinds
1–12 retain their meanings. Raw firmware/tapes/objects stay under hw, never in
Git. The baseline serving ELF/config and generated headers were retained while
471117656bytes of superseded hw build objects were removed before this build.

Diagnostic producer pair, same Image, shared small launcher (8 pinned vCPUs,
32768MiB, tap/vhost), fresh VFIO boots; full RM is still linked:

| Item | Result | Boundary |
|---|---:|---|
| Existing integer cubin | 32/32 words correct on both boots | Not Qwen, not checkpoint(a) |
| Fixed allocations | 4899/4899 identical tuples | Address, size, alignment, domain, DMA32, order |
| Mapped host pages | 21626 each; 0 outside arenas | Only recorded RM CPU mappings |
| Boot RAM snapshot | 121290056 B each | Before FSP boot commands |
| Protocol messages | 404/406 byte-identical | 194 RM requests, 210 replies/events, 2 GMC |
| Changed payloads | GMC word520; RM words120,128 | Must type before full replay |
| Pre-first-GMC MMIO writes | 249/250 identical | Difference is SYS_TIMER_OFFSET_0, recompute live |
| Extended transport pair | 239 pages in 195 sends each; 193 sends identical | Still full-RM producer; both checked32 words |
| Direct-submit descriptor | Identical on both boots | GPU/CPU BAR addresses,16 host DMA pages,token0x40000002 |

`compile_boot.py`, `boot.c`, `build_boot.py` start the independent no-RM
consumer. Its current boundary is the first GSP event, **not a cubin**. It
embeds the ordered boot prefix and physical firmware snapshot, types the
secure-timer offset and stages MCTP/NVDM framing without NVIDIA headers or
objects. A fresh live DMA reply is compared with the recorded event; saved
reply bytes are never written into the receive ring. This diagnostic does not
yet qualify later RM messages, page-table updates or direct service launch.

The first RM-free boot passed: 2145 ordered operations, then a live33-byte
GSP event (`0x101c`) matched byte for byte. Kernel time0.240753s at replay entry
to0.851092s at verified reply (0.610339s, one boot). This is **not** QEMU start
to first token, and no cubin ran. CONFIG_MODELOS_NVIDIA/L1 are off; the image
links no nv-kernel.o and none of the six explicit RM/adapter symbol checks.

`build_boot.py --full` extends the consumer to all captured protocol messages
up to the pre-submit marker. Queue heads/tails are live monotonic cursors,
including wrap and backpressure. Host mappings are restored page by page at
their recorded order. The second changed message is GET_PCI_BAR_INFO's
output-only buffer containing uninitialized stack bytes, not a runtime input;
the consumer zeroes that output buffer. GMC's changed word is the live timer
offset already computed during boot. Replies are verified from current DMA.

First full-protocol diagnostic verified36 replies (20 host sends), then
stopped at PCI config alias0x92068: expected0x113f, actual0x193f. Source
`kbifEnableNoSnoop_GB100` clears PCI_EXP_DEVCTL_NOSNOOP_EN via config cycles,
which the original MMIO hook omitted. The consumer now performs that typed
config update before verifying the register. The failed guest left vendor
0x10de and a fresh stock CUDA32x32 health guest passed; no host recovery.
The first update attempt stopped before writing: QEMU's frozen conventional
PCI topology exposes no PCIe capability in the guest list. The adapter's
published GH100 config layout uses device-control offset0x68 directly; use
that offset, as RM does, and verify the live0x92068 alias afterwards.

One subsequent job never acquired gpu.lock: its separately launched CPU
build disappeared when the interactive session ended, and the external
marker wait timed out after1800s. The detached queue controller now owns
the CPU build as a child, with a600s limit and build.log in its local run
directory, before asking for gpu.lock. No new GPU result came from that job.

Quote101 changes the scope after boot: fixed physical addresses are only a
bring-up recording mechanism. Serving must allocate/move/free model objects
through memory.rs at run time, update GPU page tables, and retain a typed
GSP path where required. An initial captured placement is not the final API.

The completed No Snoop config write let the consumer verify119 replies from
104 sends. The next reply (first internal channel, class0xca6f) returned
NV_ERR_INVALID_ARGUMENT. `rpcRmApiAlloc_GSP` leaves the RPC header at64B while
placing376B of allocation parameters after it; GspMsgQueueSendCommand copies
the full4096B queue page. Recording the header length alone lost those actual
inputs. `extend_capture.py` now records those exact transport pages (kind16),
PCI config cycles (kind17), and CPU BAR/DMA physical addresses and work-submit
token for the existing direct cubin (kind18). The full RM producer remains
unpruned. Its queue controller owns the CPU build before either GPU hold.
The first extended producer stopped at compile time: x86 virt_to_phys takes
a non-const pointer. The helper signature is corrected; no GPU was acquired.
The corrected extended producer passed both boots. The consumer now uses its
complete staged queue pages, replays recorded PCI config cycles and attempts
the existing checked integer cubin through its recorded BAR mappings. The
launch body and cubin are reused from L1; no new GPU program or RM bridge.
The two differing sends remain GMC timer offset and output-only BAR info.
Their live-time/output-buffer handling also applies to the full queue pages.
The first consumer of those pages passed the formerly rejected channel
allocation and verified124 replies from108 sends. It then stopped on a false
poll of0xbb0084: the tape reads high/low/high at0xbb0084/0xbb0080, and its
64-bit value tracks wallclock nanoseconds. Those clock reads now join the
other typed time registers; they are not boot progress predicates. Vendor
remained0x10de and the stock CUDA health guest passed.

The next consumer verified144 replies from129 sends, then timed out waiting
for class0xce97. A fresh stock CUDA health guest passed. The next recorder
adds the remaining mapped-memory write path: FB CPU mappings (kind19), and
actual MEM_WR08/16/32/64 plus portMemCopy/Set writes into tracked DMA/FB
buffers (kind20). Persistent RAMFC/PTE/context mappings need not be unmapped
before hardware consumes them. The recorder observes CPU stores, not dirty
snapshots containing GPU output. It excludes the shared GSP rings, whose
framing and acknowledgements use live cursors in the consumer.
That producer pair passed32 output words each and captured422 mapped CPU
writes /1421181B each. 412 stores matched exactly; all10 varying stores
are4-byte halves copied from the last observed0xbb0080/84 timestamp. The
compiler checks that provenance against the second recording and emits live
coherent high/low time reads for those words. It does not replay old time.
Replaying those CPU writes did not resolve class0xce97 (144 verified
replies). The consumer now explicitly fences every MMU invalidate trigger,
using the TRIGGER bit from kgmmuCheckPendingInvalidates_TU102. The tape can
show only one successful read; the old repeated-read heuristic omitted it.
On failure, capture three MiB of the fixed GSP log/trace/context region plus
live GSP/queue/invalidate registers before teardown, for local diagnosis.
