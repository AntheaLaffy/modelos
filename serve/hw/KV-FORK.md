# KV page-table fork: no-go for the present serving path

Do not build an OS-only conversation fork now. SGLang/vLLM already share complete
prefix KV blocks without copying them; the measured RM path is available on
stock Linux at4KiB, and going to CPL0 did not reduce its latency. An OS fork has
not demonstrated incremental memory or TTFT savings over that policy.

Quiescent scratch-allocation diagnostics, RTX5090 / RM615.78.08. Shared plan-v2
small launcher:8 pinned P-core vCPUs,32768MiB,tap/vhost,default power/clocks;
not quiet-host final results, no model/TCP or new GPU kernels. Each row has200
samples after8 warmups. Values are microseconds, median(P99):

| Mapping extent | Stock CUDA VMM | Linux RM ioctl | ModelOS CPL0, existing RM entry points |
|---|---:|---:|---:|
| 4KiB | rejected, status801 | 31.635 (35.273) | 33.207 (36.453) |
| 64KiB | rejected, status801 | 31.339 (36.860) | 33.048 (36.571) |
| 2MiB | 23.068 (25.967) | 22.254 (24.916) | 23.114 (26.787) |

Boundary: CPU API-return latency for replacing an alias of preallocated scratch
memory, allocation excluded. CUDA measures unmap+map+setAccess with its reported
minimum/recommended2MiB granularity; copy readback passes outside timing. RM
measures unmap+map with deferred-TLB-invalidation flags clear, so the driver's
ordinary invalidations are included. This is not a GPU-event latency for a live
attention context or a write-fault/COW handler. Explicit
GMMU_COMMIT_TLB_INVALIDATE returns0x7e(test-only path disabled) on both sides;
its rejected call is outside timing and no independent invalidate-only latency
is claimed. The three routes do not perform identical frontend bookkeeping.
RM accepted requested4KiB/64KiB/2MiB mappings/physical attributes; raw PTE bytes
and attention loads were not inspected. Every guest exited with real PCI
vendor0x10de. A private init probe calls existing driver APIs before replay;
production kernel source/driver policy is untouched.

The stock-Linux runtime query GPU_GET_INFO_V2(index0x2b) returned status0,
SPLIT_VAS_MGMT_SERVER_CLIENT_RM=1. In this driver, virtmemConstruct leaves
bRpcAlloc clear for that mode; virtmemMapTo/Unmap use the local dmaAllocMap/
dmaFreeMap path, rather than MAP_MEMORY_DMA/UNMAP RPC to GSP. CPU-side RM
therefore manages these GPU VA mappings/page tables. gmmu_walk builds entries
and updates them through memmgrMemWrite/MemCopy. Default page-table placement is
vidmem with CPU write-combined access and a permitted sysmem fallback; actual
aperture/cache behavior for every table was not sampled. GSP still handles
firmware/channel work; this flag is not a trace showing that all RM operations
avoid RPC. CUDA does not expose raw PTE pointers. A kernel/UVM/RM component can
manage finer pages on Linux too, as the4KiB RM mapping experiment demonstrates.

## Existing sharing and what could change

The inspected SGLang0.5.23 tree stores token-slot indices in its radix cache;
requests point at the same KV pool slots, and attention gathers through those
indices. `page_size=1` means one **token slot**, not a4KiB hardware page. vLLM
0.32.0's block_pool hashes/refcounts full physical KV blocks and reuses them in
request block tables. It already avoids full-prefix copies and recomputation
([APC documentation](https://docs.vllm.ai/en/v0.10.1/features/automatic_prefix_caching.html)).
Neither mechanism needs a GMMU remap per request.

Strata0.1.45.3, source586dc5e4, uses a kernel-visible logical-to-physical page
table for attention/streaming(page_size4 cells). Its conversation snapshot and
borrow path copies KV/running checkpoints between active pools and host-owned
ConversationBuffers, or between device pools; its VMM implementation supports
pool residency/growth. Finding cuMemMap in that source does not show a
prefix-COW implementation. Recurrent GDN state, PLE history, indexer tails and
MTP state also require correct branch snapshots; KV PTE aliases alone do not
fork the engine. An ordinary refcounted KV-page/slot implementation would be
available to Linux too. No Strata product code was changed.

For BF16 K+V, bytes/token = layers*2*KV_heads*head_dim*2:
Qwen3-0.6B=114688(112KiB), Qwen3-8B=147456(144KiB), using the
[official8B geometry](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json).
Flash-Next has12 full-attention layers,2 KV heads,dimension256: BF16 KV=24KiB,
configured INT8+FP16 group64 scales=12.375KiB/token. Strata's actual FP32 pooled
indexer adds1.5KiB/token, giving13.875KiB/token, excluding padding, the moving
spare row, recurrent/PLE fixed state and the separate MTP layer. Its planning
helper currently counts the pooled key as1byte, while conversation_snapshot
and idx_pooled store4-byte floats: it underestimates by1152bytes/token,36MiB at
32768 tokens. This is a candidate for core, not a product modification here.

At112/144KiB per token a4KiB GMMU page covers2 tokens of each separate K/V
buffer;2MiB covers1024. SGLang already shares down to1 token, and512-token trace
blocks below are aligned to existing software blocks. There is no extra
full-prefix saving from a different indirection mechanism at this resolution.

The grouped decode kernel loads one32-bit slot index per token per KV-head tile,
then uses it for K and V; page_size1 specializes away page division/modulo.
For head_dim128 BF16, logical index bytes / K+V bytes are4/512=0.78125%; with
cross-head cache reuse the unique index payload is4/4096=0.09766%. Applying
those ratios to the brief's historical1.41GB attention reads gives1.38–11.02MB
of index payload/read instructions, not measured extra DRAM traffic. The
0.969ms attention class does **not** isolate gather time; byte ratios cannot
be turned into a measured latency fraction. A matched kernel ablation was not
run because the plan freezes kernels and this brief forbids new kernels.

## Trace estimate, not serving performance

`kv-fork.py` reads both full public
[Mooncake FAST25 traces](https://github.com/kvcache-ai/Mooncake/blob/395dc5c4585cc2ba1c02f8a9cb6a0e623500fd49/FAST25-release/README.md),
revision395dc5c4. Identical anonymized hashes denote512-token prefix blocks.
Conversation/tool-agent have12031/23608 requests; unlimited-cache reuse avoids
37.34%/57.03% of input tokens. Filtering input+output<=8192 leaves6461/18326
requests, with38.68%/79.38% reusable input tokens. Last partial blocks and the
final input token are not assumed reusable. These are CPU simulations with
instantaneous completion, no active-request pinning and no cross-model reuse.

On that8K-compatible subset, an8GiB KV-only LRU budget for Qwen3-0.6B avoids
16.39%/74.24% of input tokens. Grouping each64 consecutive arrivals into a
*hypothetical simultaneously resident cohort*, full-block sharing saves a
median3.45/23.95GiB of0.6B BF16 KV versus duplicating all full input blocks.
This is gross payload saving, not an observed resident set, a claim that the
cohort fits32GiB, or a replay with measured service times. Existing radix/block
sharing obtains the same saving under the same cache policy. Additional GMMU
fork saving at the trace's512-token resolution is0bytes and0prefill tokens;
thus additional recomputation TTFT saved is0 in that model. No incremental
wall-clock milliseconds or tok/s have been measured. Finer-than512-token sharing,
real eviction/admission costs and Strata's snapshot copies remain unquantified.


Reproduction on the frozen g485 artifacts: prepare the private NR_CPUS20 image
with serve/eval/prepare-image.py, then run remap-native-build.py before queuing
remap.py. Compile remap-rm.c against the matching stock SDK/common/unix include
directories and libdl into /workspaces/hw/remap-rm. `remap.py submit JOB` takes
separate GPU flocks for stock Linux and CPL0; `--resume-linux-job PREVIOUS`
retains a valid Linux half after a native startup failure, and `--owner-only`
queues just the read-only runtime ownership query. All raw JSON/logs/downloads
stay under /workspaces/hw; only scripts and this aggregate report are published.
