# M3: GPU bring-up without RM

No checkpoint claimed yet. All numbers are pre-M5 diagnostics on the frozen
shared small launcher: 8 pinned vCPUs,32768MiB,tap/vhost,RTX5090 passthrough.
The consumer has CONFIG_MODELOS_NVIDIA/L1 off and checks six RM/adapter symbols
are absent. GSP firmware stays. Nothing below is Qwen serving throughput.

| Item | Result | Boundary |
|---|---:|---|
| Full-RM producer cubin | 32/32 words,both boots | Existing L1 integer cubin;7 through100 |
| Fixed allocations | 4899/4899 identical | Address,size,alignment,domain,DMA32,order |
| Actual outbound transport | 195 sends,239 pages each | Actual staged pages,including parameters beyond RPC length |
| Physical GPU CPU writes | 9399 records,848672B,identical pair | Includes BAR callbacks;no VRAM snapshots |
| No-RM full protocol | 195 sends,211 replies verified | Includes3D warm-up,watchdog and necessary compute class |
| No-RM persistent cubin | No completion;GPGET0xbad0ac00 | Protocol passed;CPU BAR mapping access failed;not checkpoint(a) |
| GPU fault rings after submit failure | Both PUT0 | MMU latched address0x200000 belongs to BAR access |
| GPU after failure | Vendor0x10de,fresh stock CUDA health passes | QEMU exited;no host recovery or settings change |

Current qualified producer pair: /workspaces/hw/m3-bar-pte-r1/capture.
Raw tapes,firmware,objects and local logs stay under /workspaces/hw/,outside Git.

## Reproduce

`prepare.py` is one-shot setup for fresh private worktrees: full native RM
7beb63f49b443ef2c0c80af7d7b5c2bc48aa36b5,Linux
6a108415b0178979ecf77b337cbe02581a78d65b,lower recorder from stock
8776eb83c6f5e3d921503d00824d59d8b9a20852. Firmware is reused from
/workspaces/l2/firmware/nvidia/615.78.08. The checked L1 cubin is reused;
no new GPU kernel is written. This does not further prune RM.

Producer reservations are capture-only bounds:512MiB at1GiB,2GiB at16GiB,
512MiB tape at24GiB. Bump allocations are deterministic;frees do not reuse
storage. Kernel scheduler/IRQ allocations are not claimed static. These
bounds are not measured consumption or the final run-time memory API.

`boot_run.py pipeline /workspaces/hw/UNIQUE` owns a CPU build on CPUs20–23,
then two producer guests and one consumer,each with a separate gpu.lock hold.
`boot_run.py submit /workspaces/hw/UNIQUE --capture PATH` reuses a producer
pair. Every controller writes done.json on success and failure. CPU builds
are bounded at600s;producer guests at90s,consumers at45s. Failed guests exit
before a stock CUDA health guest. Only vendor0xffff or failed health requests
host recovery. Partial producer repair reuses a tape by symlink only after
checking its exact image hash against both metadata and the current image.

## What the replay types

Actual staged MCTP pages are required: logical RPC length can exclude inline
allocation inputs. Two varying sends contain the live GMC timer offset and
output-only PCI BAR storage. Ten differing CPU words are checked against the
last observed GPU timer and replaced by coherent live time. FSP EMEMD is an
auto-incrementing read port. Queue cursors are live;MMU invalidates are fenced.
PCI configuration writes are separate from MMIO. SYS unmap snapshots and
native VRAM observations are never replayed as writes.

The first failure was a zero root at0x7e6aa1000,where both native boots had
0x7e6aa0012. Physical CPU directory inputs repaired all five levels;separate
leaf mapping inputs advanced through the entire195-send protocol. These
inputs are required identical in two boots. PRAMIN writes preserve the
selector and flush by reading PRAMIN itself,per kbusFlushSingle_GV100.

## Remaining

The BAR and explicit SYS callbacks did not repair the cubin's CPU mapping.
The BAR instance walk has four populated directory levels,but PDE0 at
0x7e8f9e010 is0. The next recorder covers successful physical memory copies
as source/destination/size operations. The consumer reads its current GPU/SYS
source instead of copying old captured GPU outputs. Generic SYS transfers
remain separately typed so live timestamps are not treated as invariant. A post-failure BAR walk
may inspect the last latched instance/address with VALID0;it is labelled
diagnostic_only and is not evidence of a fresh valid fault. VRAM observations
remain inspection only. Optional --fault-capture physical/unbuffered changes
guest fault reporting only;physical mode readback stayed virtual on this GPU.

After checkpoint(a): run-time VRAM objects on core memory.rs,an owner-callable
page-table writer and required GSP operations,then exact Qwen128/128 B1/B64
serving without RM. Cold QEMU-start-to-first-token and text bytes are pending.
Bring-up addresses are fixed;serving placement,batches and Steps are mutable.
