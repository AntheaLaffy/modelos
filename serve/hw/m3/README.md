# M3: GPU bring-up without RM

Checkpoints(a) and(b) passed:the checked cubin and production Qwen128/128
B1/B64 HTTP/token gates run with nv-kernel.o absent.
All numbers are pre-M5 diagnostics on the frozen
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
| No-RM persistent cubin | 32/32 words;release1 | Existing cubin;first7,last100;checkpoint(a) |
| Missing GPU copy | One16B VRAM-to-VRAM root copy | Live source0x7e6b68000 to0x7e99b2000;repairs CPU BAR access |
| Text section | 3219888B no-RM;6731184B producer | .text only;two diagnostic builds,not serving image or cold-token comparison |
| GPU after passing consumer | Vendor0x10de | QEMU exited;no host settings change |
| Post-boot runtime C API | MMU fence1 and GSP sequence195 complete | Real invalidate and read-only GET_PCI_BAR_INFO;no RM |
| Runtime Rust objects | Three bindings at one VA;4KiB PTEs;storage reused | KV,Expert,Program;real VRAM pool1MiB and MMU fences;no RM |
| Runtime-mapped program execution | 32/32 words;release1 | Existing unchanged cubin uploaded to Program object;fresh VA0x4000000;no RM |
| Production initialization pair | 38343 allocations,222 CPU aliases,58 resource bindings identical | Two fresh full-RM Qwen generic producer boots;zero dropped records;not a request gate |
| B64 initialization pair | 40166 allocations,272 CPU aliases,58 resource bindings identical | Two fresh full-RM production B64 boots;zero dropped records;execution qualification separate |
| No-RM Qwen bring-up | 254 sends,270 replies verified;provider ready | Pre-M5 diagnostic;complete HTTP/B64 qualification pending |
| No-RM Qwen B1 ID gate | 256/256 exact tokens | Two128/128 requests;original worker oracle;shared launcher;HTTP excluded |
| No-RM Qwen B1 HTTP gate | 256/256 exact tokens and exact final text | Two128/128 text requests;guest HTTP/tokenizer/detokenizer;129 SSE events each;shared launcher;diagnostic |
| No-RM Qwen B64 HTTP gate | 16384/16384 exact tokens and exact final text | Two64-request128/128 batches;guest HTTP/text;actual64-row prefill/decode buckets;shared launcher;diagnostic |

Current qualified producer pair: /workspaces/hw/m3-copy-replay-r1/capture.
The passed image is retained once under /workspaces/hw/m3/checkpoint-a/.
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

The missing operation was one16B copy of a GPU-produced page-table root.
Replaying that copy from the current GPU source repaired BAR access and
completed the cubin. Direct stores and GPU-to-GPU copies are both required.
Old GPU-output snapshots are not substitutes for these operations.

The runtime C interface is runtime.h:physical read/write,MMU post/poll and
GSP post/poll with live sequence numbers. --runtime-probe checks a real MMU
completion and read-only GSP query after the cubin;both passed on hardware.
The Rust runtime crate uses core memory.rs and pins objects through mapping
and unmapping fences. Its three CPU tests cover reuse,partial MMIO failure,
stale objects and rejected VA/root ranges. The kernel adapter compiles;GPU
validation of Rust-managed allocation/rebinding passed via --runtime-objects.
Its fixture borrows only the unused upper1MiB of the checked cubin's contiguous
2MiB local allocation,then maps KV,Expert and Program objects at the same free
VA in turn. MMU fences,PTE readback and storage reuse passed. The original
checked cubin is uploaded to the Program object and executed through its new
VA0x4000000 with an advanced GPFIFO put counter:32/32 outputs matched and
release1 completed. The live upper VRAM pool/page tables are preserved.
This passed execution is not a production Qwen claim. SYS access in the current
C adapter is limited to the bring-up reserved arenas.
The Rust core is rebuilt for x86_64-unknown-none:disabling SSE on the Linux
ABI does not remove that ABI's floating-return requirements. The freestanding
target supplies the correct kernel ABI without enabling FPU use at init.
The freestanding fixture now links and reaches the GPU. Its first runtime
check used the last MMIO invalidate root,which belonged to a BAR context.
Seed the model root from the actual recorded VAS/control,context-share and
channel associations instead:the checked model's root is0x40000. No GPU
address space is inferred from whichever unrelated invalidate ran last.
VER3 leaf and directory apertures differ:VID is0 in a PTE but1 in a PDE.
The translator and Rust PTE writer now use their respective encodings;PTE
aperture1 is peer memory and is rejected by this single-device adapter.

Next:integrate the production Image and exact Qwen128/128 B1/B64 serving without RM. Cold QEMU-start-to-first-token and text bytes are pending.
Bring-up addresses are fixed;serving placement,batches and Steps are mutable.

## Production initialization capture

`generic_run.py submit /workspaces/hw/UNIQUE` snapshots the generated generic
provider headers under the shared build lock,then uses a private Linux tree
and build output. It reuses the matching immutable Qwen payload by path,size
and generated header hashes;no payload is copied and no shared build file is
changed. The producer still links full RM. Each of two fresh guests records
initialization only,under a separate shared-launcher GPU hold. CPU alias runs
and live channel submit tokens are exported as typed handoff metadata before
any production setup submission. The existing generic provider must then
finish its original setup packets. This does not qualify exact tokens or
throughput,and does not yet build the RM-free Qwen consumer.

The production producer must enable MTRR/X86_PAT,as the existing generic
restore build does. A diagnostic without them cleared a2MiB BAR range in
about0.36s and hit the90s initialization bound. No token or replay result
came from that guest. Its exit left vendor0x10de and stock CUDA health passed.

With WC enabled,the full-RM generic producer reached provider ready at5.58s
on the guest boot clock,222 allocations and198 mappings. This is initialization
only,not QEMU-start-to-token. Its512MiB tape overflowed by50783 records,so
that recording is rejected. The production-only tape bound is now2GiB at the
same24GiB address;LOW/HIGH allocation addresses and32GiB guest RAM stay the
same. That reservation is a capture bound,not final model memory usage.

The production initialization pair is retained under
/workspaces/hw/m3-generic-capture-r4/. Each tape is about1.15GB. The pair proves
fixed allocation/alias/submit-token identity,not byte equality of clocks or
read polling. generic_boot.py builds a separate no-RM consumer from this pair.
It removes RM constructors from the CPU restore adapter,validates every alias
against an owned SYS arena or the actual PCI BAR,and uses the unchanged
production submissions and GPU programs. The initial diagnostic checks the
captured program's final sampler output;complete128/128 B1/B64 requests remain
a separate gate. Six RM/adapter symbols and CONFIG_MODELOS_NVIDIA are checked
before a GPU guest is queued. No shared native source/build is modified.

The no-RM generic consumer passed the full254-send/270-reply initialization
and reached provider ready. Flattening the family submissions then completed
the root fence but left one side counter at1586 instead of1590. This is not
an accepted execution result. Use the production Engine entry points so its
per-program QMD versions and boundary resets run as usual;retain all fences.
The production Engine entry points then passed both128/128 B1 oracle cases:
256/256 exact tokens,with the reference digest recorded. This is an ID-boundary
gate. The subsequent guest HTTP/text gate also passed both cases,256/256
tokens and exact final text,with129 SSE events each. The B64 HTTP gate then
passed two64-request batches:16384/16384 tokens and exact final text,with
actual64-row prefill/decode graph buckets. Matched cold qualification remains
pending.

`generic_http_run.py` snapshots the existing M1 owner HTTP/text/Step sources,
locked TCP stack and tokenizer component into the private build. It adds no
server implementation. The gate sends text directly to the
shared launcher's guest TCP endpoint and checks both token IDs and final text,
including per-token SSE. It records no throughput or cold-time result.

B64 initialization is built from the existing compiled production Image at
/workspaces/serve/dma-account-r6/image. generic_inputs.py derives GPU mapping
metadata from its state-data.h and reuses the existing generic installer;
it retains the Image's typed resource catalog instead of reopening raw
capture/evidence directories. The B64 native output is separate from B1.
Only CPU bindings are generated;GPU programs and parameters stay opaque.

The B64 producer pair is /workspaces/hw/m3-generic64-capture-r3/. The consumer
keeps separate native and no-RM build outputs and the B64-generated Rust object
bounds. It checks completed prefill/decode graph buckets for64 live rows as
well as exact HTTP output. Owner transport/platform sources are selected
explicitly:the shared cache may contain a threaded control. The immutable
text/TCP components that passed B1 are pinned by path and digest in the local
http-components.json;no new component implementation is built here.

Checkpoint(b) is qualified by /workspaces/hw/m3-generic-http-r1/ for B1 and
/workspaces/hw/m3-generic64-http-r3/ for B64. These are pre-M5 diagnostics;
no throughput claim is made. The B64 no-RM Image completed254 sends/270 replies
at boot,then served without RM or libcuda. GSP firmware remains.

cold.py queues five fresh guests per before/after service Image,interleaved,
with separate GPU holds. The no-RM cold build removes the boot-time request
fixture. Per-file read-only DONTNEED plus mincore verifies cold file pages;
no host cache setting changes. The shared launcher records QEMU Popen and
initial vCPU resume clocks. Results cover128/1 text HTTP/SSE to the first
exact token,including QEMU initialization,and separately subtract that init.
The existing RM baseline is m1-chunk-runtime-r2/owner;both must have identical
payload hashes. These are whole-Image diagnostics,not an isolated RM causal
timing,and the host is not quieted. Section sizes are extracted from each
exact compressed kernel;only .text is called text.
