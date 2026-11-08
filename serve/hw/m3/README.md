The private Linux/worktree builders are retired. Initialization recording now
uses `bootstrap/capture.py` and `kernel/capture` with the shared Linux source
under `/workspaces/modelos/sources/linux`; serving validation uses the canonical
`./modelos test cpu|gpu` launcher. The capture/restore interfaces and retained
captures described below remain; the old private-builder recipes are history.

# M3: GPU bring-up and Qwen serving without RM

Checkpoints (a), (b) and (c) passed. These are **pre-M5 diagnostics**, not final
performance tables. All guests use the shared small launcher: 8 pinned vCPUs,
32768 MiB, tap/vhost and RTX 5090 passthrough. The consumer disables
CONFIG_MODELOS_NVIDIA/L1 and checks six RM/adapter symbols are absent.
GSP firmware stays. No GPU kernel was authored or changed.

| Item | Result | Boundary |
|---|---|---|
| (a) Checked cubin | 32/32 words, release 1 | Existing integer cubin; no RM |
| Runtime objects/PTEs | KV, Expert and Program rebound at one VA; 32/32 cubin outputs through the new Program mapping | Standalone no-RM fixture; owned 1 MiB VRAM pool, 4 KiB PITCH PTEs, MMU fences, storage reuse |
| (b) Qwen B1 HTTP | 256/256 exact tokens and exact final text | Two 128/128 requests; tokenizer/detokenizer inside guest; per-token SSE |
| (b) Qwen B64 HTTP | 16384/16384 exact tokens and exact final text | Two 64-request 128/128 batches; actual 64-row prefill/decode graphs; same HTTP boundary |
| Qwen bring-up protocol | 254 sends / 270 verified replies | No RM; subsequent serving uses direct channels/doorbells |
| (c) QEMU to first token | RM 32.641 s [32.084, 41.478]; no-RM 32.040 s [31.173, 43.767] | Median [min,max], 5 fresh guests each; 128/1 B1 text HTTP/SSE, exact first token |
| Initial vCPU resume to first token | RM 5.484 s [5.386, 5.511]; no-RM 5.030 s [4.659, 5.194] | Same guests, with QEMU initialization subtracted per run |
| Kernel .text | RM 11656496 B; no-RM 8192912 B | Exact compressed kernels used for (c); decrease 3463584 B |
| Kernel .rodata | RM 127939072 B; no-RM 171837872 B | Same kernels; increase 43898800 B, including serialized bring-up data |

Cold results compare the existing RM service Image
`/workspaces/serve/m1-chunk-runtime-r2/owner` with the no-RM service Image.
Both use the identical 2293163344-byte payload, SHA256
`807facdb23a1f87e8f5d866186278a25a0ff0239d7ac493780e511273979a413`.
Per-file read-only DONTNEED followed by mincore verified zero resident pages
for kernel, payload and tokenizer before every guest. Files are on Workspace
storage. The host was not quieted; QEMU initialization dominates and total
latency ranges overlap. These are whole-Image measurements, not an isolated
RM timing attribution or an NVMe bandwidth result. No throughput was measured.
The cold no-RM build executes no request fixture before the measured request.

## Replay and ownership boundary

Bring-up has fixed physical addresses; serving batches and placement are
not declared immutable. Capture reserves 512 MiB at 1 GiB and 2 GiB at
16 GiB. Tape starts at 24 GiB, bounded at 512 MiB for the cubin producer or
2 GiB for production. The diagnostic consumer still reserves these windows;
unused space, including the tape window, is not reclaimed yet. These bounds
are not measured model usage, and no RAM-capacity gain is claimed.

The next native producer requests a separate 4-GiB contiguous VRAM object
and a 32-GiB VA reservation at `0x4000000000`. Both must actually be returned
by RM in the producer guest before record41 is emitted. A failed allocation,
short/shifted extent or absent channel emits no ownership record. The mock-RM
contract test checks these conditions; it does not establish GPU ownership.
Retained 64-MiB placements and the pinned control Image stay unchanged. The
larger placement requires fresh paired captures and replay/consumer gates;
editing the old manifest or treating a VA hole as a reservation is forbidden.

The compiler preserves actual staged MCTP pages, ordered CPU writes, physical
GPU writes/copies, firmware boot, PCI configuration and gating polls. It types
live timers and queue cursors. SYS-unmap and GPU-output observations are not
replayed as writes. A required 16-byte GPU root copy is performed from its
**live** source; stale VRAM snapshots cannot substitute for it. PRAMIN writes
flush through PRAMIN itself. Production execution retains the existing Engine
entry points, QMD versions, graph resets and every cross-channel fence.

[runtime.h](runtime.h) provides owner-serialized physical access, MMU post/poll
and live GSP post/poll. [The Rust allocator/PTE writer](../runtime/README.md)
uses core `memory.rs`, pins objects through mapping/unmapping fences and
quarantines uncertain writes. Its hardware fixture qualifies allocation,
rebinding and execution through new 4 KiB mappings. **Live Qwen KV/expert
relocation is not qualified**: production starts with inherited mappings.
Existing large/sparse mappings are rejected, and general M4 RAM requires
registering owned ranges beyond the current bring-up arenas. This is not a
claim of complete M4/M5 memory management or removal of the Linux scheduler.

## Reproduce

Native input pins: Linux `6a108415b0178979ecf77b337cbe02581a78d65b`, full RM
`7beb63f49b443ef2c0c80af7d7b5c2bc48aa36b5`, recorder base
`8776eb83c6f5e3d921503d00824d59d8b9a20852`. Firmware is reused from
`/workspaces/l2/firmware/nvidia/615.78.08`. `prepare.py` is one-shot preparation
of fresh private trees; do not rerun it on a prepared tree.

Qualified local inputs: cubin producer pair
`/workspaces/hw/m3-copy-replay-r1/capture`; B1 pair
`/workspaces/hw/m3-generic-capture-r4`; B64 pair
`/workspaces/hw/m3-generic64-capture-r3`. The original checkpoint (a) Image is
retained once under `/workspaces/hw/m3/checkpoint-a/`. Production consumers
also need their pinned private native headers/build metadata and immutable
Image payloads. The canonical producer uses the compiled Image mapping/resource metadata. HTTP installation selects the
published owner sources explicitly and pins existing text/TCP components by
path and digest in `/workspaces/hw/m3/http-components.json`.

From this checkout, submit **one job at a time**:

```sh
python3 serve/hw/m3/boot_run.py submit /workspaces/hw/UNIQUE --capture /workspaces/hw/m3-copy-replay-r1/capture --runtime-objects
python3 serve/hw/m3/generic_http_run.py submit /workspaces/hw/UNIQUE_B1
M3_GENERIC_BATCH=64 python3 serve/hw/m3/generic_http_run.py submit /workspaces/hw/UNIQUE_B64
python3 serve/hw/m3/cold.py submit /workspaces/hw/UNIQUE_COLD
```

Controllers own CPU builds on CPUs 20–23, then short, separate GPU flock holds.
They write done.json on success and failure. The lane waits by writing the
marker path to `/workspaces/.agent-state/lanes/hw.wait` and ending its turn.
No shared source/build, host setting or module is changed. Raw tapes and
local results stay under `/workspaces/hw/`, outside Git. Qualification paths:
B1 HTTP `m3-generic-http-r1`, B64 HTTP `m3-generic64-http-r3`, runtime execution
`m3-runtime-execute-r1`, cold pair `m3-cold-pair-r2` (all under that directory).
