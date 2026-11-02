# Conservative RAM reuse while the selected DPS instance survives kexec

The receiver can reuse source buddy-free RAM while the qualified DPS/TMA GPU
instance remains live. Three independent 16 GiB / 4-vCPU KVM/VFIO guests return
12.739–12.819 GiB and each allocate, fill, hold, check and release an ordinary
8 GiB arena during 24 new GPU requests. Policy-off and bad-checksum controls
return no pages and deny the same arena. All five guests pass all 17,920 token
comparisons, including 8,960 in the kernel-only receiver. This is a supporting C2
capacity experiment, not a best-system throughput or completed service claim.

## Method and ownership

The old source retains every non-scratch page not on its actual buddy free lists.
This avoids pretending one NVIDIA allocation hook covers user pins, node
allocations and every DMA path. Zero page refcounts are not used: an allocated
compound tail can have zero refs. A late initcall caches the named physical
snapshot range. After device shutdown and stopping other CPUs, immediately before
x86 kexec segment loading, an allocation-free callback with IRQs disabled walks
buddy heads/orders under zone trylocks. It performs no mutex lookup or console
output at this boundary. Missing/incomplete metadata fails closed; PCP pages and
allocated source page cache/CPU state remain retained. Safety assumes the trusted
source driver obeys page/DMA lifetime rules; this is not a complete GPU-only
ownership inventory.

The source reserves `2M:2M:modelos-free` and publishes a 56-byte little-endian
header plus a free-PFN bitmap, with version, max PFN, count, protected queue PA,
IRQ-disabled flag, completion status and FNV-1a checksum. The DPS handoff remains
in its separate named 1 MiB range. The new kernel locates both by KHO's named
physical-memory handoff. All source/target boots enable KHO. Scratch is exactly
1 GiB via `kho_scratch=512M,512M,0`; these fields mean global low, global extra,
per-NUMA allocation, respectively. It is not the malformed single-value form.

Before merging whole non-scratch RAM reservations, the receiver captures its own
already-existing memblock reservations (including any new trampoline/boot pages).
It validates bitmap bounds, checksum, population, normal RAM membership, named
ranges, DPS checksum/probes and queue bit. It subtracts those new boot reservations
and all KHO scratch, then unreserves only eligible source-free runs before native
`memblock_free_all()`. Native boot initializes/account-frees pages; old `struct
page` contents are not imported. The temporary new-boot protection bitmap is also
freed. Every old non-scratch in-use page stays unavailable. Invalid metadata keeps
all old non-scratch RAM quarantined. Corrupt control flips a bitmap bit after
checksum calculation and is rejected before any release.

With `modelos_buddy_arena`, the receiver requires 8 GiB plus 128 MiB headroom,
allocates 4096 order-9 blocks, fills every byte with a per-block pattern, holds
all blocks across all 24 GPU requests, scans every byte with `memchr_inv`, then
frees all blocks. Zero bad blocks and zero live test blocks are required. Global
free-page counters also reflect unrelated boot allocations/statistics and need
not return to precisely the earlier count; this is not an all-kernel leak claim.

GPU code is reused unchanged from the previously qualified DPS/TMA handoff:
same FP16 weights/cubin, atomic scheduling, TMA helper code/mappings and CPU
publisher/producer. Old Linux executes the full CUDA stack for preparation;
ModelOS executes no libcuda, no new RM initialization and no userspace. Both source
shutdown probes succeed. Receiver logs show CPL 0 and `pid1_mm=none`; it receives
no initramfs. These are new whole requests on a surviving Model Instance, not an
interrupted Request's KV/cursor continuation. The pre-existing PCI-master and
NVIDIA keep-shutdown path is unchanged.

## Results

Each guest checks five 64-output prompts and one 128/128 case over four rounds
on each OS (24 requests / 1792 IDs per OS). `analyze.py` reparses arrays against
the committed reference, not just a PASS flag. It independently decodes QMP-saved
snapshots, recomputes checksums/counts and verifies the queue was never marked
free. All five original 2 MiB snapshots are archived as lossless gzip; QMP reads
occur after all timed requests and arena checks. All image/initrd/cubin hashes
match across cells; only command-line policy differs.

| Guest | Returned GiB | Remaining non-scratch reserved GiB | Free before arena GiB | Arena outcome | ModelOS tok/s | kexec to first complete request s |
|---|---:|---:|---:|---|---:|---:|
| corrupt-1 | 0.000 | 14.994 | 0.676 | denied | 446.772 | 0.703 |
| reclaim-1 | 12.739 | 2.255 | 13.415 | 8 GiB intact, freed | 446.991 | 1.312 |
| reclaim-2 | 12.819 | 2.175 | 13.495 | 8 GiB intact, freed | 446.329 | 1.306 |
| reclaim-3 | 12.811 | 2.182 | 13.487 | 8 GiB intact, freed | 445.893 | 1.308 |
| retain-1 | 0.000 | 14.994 | 0.676 | denied | 445.899 | 0.703 |

Across the three reclaim guests, median returned RAM is **12.811 GiB** and
remaining non-scratch reservation is **2.182 GiB**, down from 14.994 GiB in the
policy-off ablation (about 85.4% less reservation). The remainder includes old
in-use pages and protected new-boot reservations; it is not measured GPU-only
minimum RAM. Median arena fill cost is **0.625 s**; later full scan/free costs
**0.554 s**. The median source-quiesce-to-first-completed-new-request pause is
**2.113 s** (2.109–2.621); from the `kexec -e` marker it is **1.308 s**
(1.306–1.312). Both include receiver reclaim and arena fill; the later scan/free
is outside that pause. Source preparation, image preloading and gateway reconnect
are excluded. Markers have 100 ms polling resolution. This is first whole
64-output request delivery, not streaming TTFT or first resumed token. The retained
ablation is 0.703 s from kexec without filling 8 GiB; faster handoff is not claimed.

Warm 128/128 B1 ModelOS throughput is median **446.329 tok/s**
(445.893–446.991). Corresponding Linux runs remain approximately 446–447 tok/s.
Throughput excludes arena initialization/checking and serial reporting. There is
no measured OS throughput advantage, no TCP/SLO result and no SOTA comparison.
The causal comparison here is real memory capacity versus whole-RAM quarantine.
This does not displace the project's tuned framework baselines.

All guests exit normally; vendor is `0x10de` before/after each. Each run acquires
and releases `/workspaces/gpu.lock`; no guest is retained. Builds use `-j4` and
no host/cluster/device binding changes were made. The preflight is `reclaim-1`
and is included in N=3. Two earlier waiting controllers were canceled before
acquiring the GPU and had no guest; they are setup corrections, not omitted GPU
samples. Preparatory compile errors and final build logs remain in `preparation/`.

## Source and reproduction

Exact measured Linux commits in [yunwei37/linux](https://github.com/yunwei37/linux):

- Source snapshot: `9d2e1a00ad851a756422c854b4ddda6708adaf3d`, based on the already
  tested full Linux keep-master source; opt-in
  `CONFIG_MODELOS_KEXEC_FREE_SNAPSHOT=y` requires X86_64, KEXEC_CORE and
  KEXEC_HANDOVER. Source keeps its ordinary full driver/MM/userspace facilities.
- Receiver: `fbdace04e7494d0081c8fb28b841cfa46a401b94`, based on `f8f3a7681`.
  Existing `CONFIG_MODELOS_KEXEC_DPS=y`, receiver KHO and trimmed configuration
  remain; runtime `modelos_reclaim_buddy` selects release and
  `modelos_buddy_arena` selects the allocation workload. No migration/rmap/LRU
  restoration or NVIDIA changes are introduced by this step.
- Forwardports `6c337db88` and `7fa5c218e` preserve the newer trim lane changes.
  Branch integration tip `c4fb402b9f042b88e90806e2d38abc5912d53e2e` includes the exact
  measured commits through tree-preserving provenance merges. That newer combined
  tree was not rebuilt/tested here; the five rows measure the exact pins above.

Snapshot support increases source `bzImage` from 14,423,040 to 14,431,232 bytes
(+8192); receiver grows 734,208 to 738,304 (+4096). Uncompressed `vmlinux` files
are 52,644,496 → 52,645,048 (+552) and 10,174,704 → 10,179,568 (+4864),
respectively. These are artifact file sizes against the immediately prior frozen
profiles, not exclusively executable text. Raw resolved configs and artifact
hashes/sizes are in `source.config`, `receiver.config` and `provenance.json`.

Prerequisite: reproduce the [qualified DPS handoff](../dps/README.md) and retain
its frozen `/workspaces/kexec/dps` data/root, compatible full source headers/module
build and `build-dps/.config`. Clone/worktree the two exact Linux pins into
`/workspaces/kexec/linux-stock-buddy` and `/workspaces/kexec/linux-modelos`, keeping
other lanes' trees untouched. `build-source.sh` merges the tiny source fragment
onto `build-stock-live/.config`, preserving vermagic 6.18.57. `build.sh` builds
the receiver and derives a publisher plus source init from frozen root commit
`9df5feb5fc5fc26a0e490f25d6c93939818ade4f`; it packages only the old full Linux
initramfs. Each receiver has no initramfs. On the declared VFIO Workspace:

```sh
bash serve/gpu-kexec/buddy/build-source.sh
bash serve/gpu-kexec/buddy/build.sh
python3 serve/gpu-kexec/buddy/run.py reclaim --output /workspaces/kexec/buddy/new-reclaim-1
# Repeat with new output paths for reclaim-2/reclaim-3; one retain and one corrupt.
# Each controller automatically wraps itself in flock and quits its own QEMU.
python3 serve/gpu-kexec/buddy/analyze.py serve/gpu-kexec/experiments/buddy
```

For a fresh matrix, put exactly the five new run directories under one analysis
parent; do not mix prior samples. Do not run `--locked` manually. The controller
stops on bad vendor and never attempts recovery. Raw large images/weights/trees
stay outside Git. `raw-sha256.json` authenticates the archived logs/results/bitmaps.
The pinned build inputs are available from the public Linux branch; configs and
userspace test adapters remain in this repository.

## Limits and next acceptance boundary

The returned pages are only known-free pages, not old in-use CPU pages, firmware,
page tables, or GPU pin allocations. GPU-owned resources remain quarantined until
VM exit; no RM control-plane adoption, new GPU allocations or lifecycle cleanup
is established. The 8 GiB overwrite does not touch every returned byte or prove
arbitrary future DMA safe. The test assumes the same QEMU/VFIO physical mapping
and no emulated IOMMU; it does not establish bare-metal GB10 portability, crash
recovery, repeated kexec within one VM, or no-reset module reload. Warm DPS runs are
one batch-one stream; no isolation, concurrent RequestDomain or network result.

Next high-value step is explicit lifecycle/ownership transfer for the retained
GPU ranges, with allocation and release through the imported instance, followed
by exact external service-boundary C2 recovery/latency comparison. A minimal
GPU-only reservation would require coverage of every pin/allocation path and
independent stress validation. This conservative capacity result is a prerequisite
and does not alone establish the project's target significant performance lead.
