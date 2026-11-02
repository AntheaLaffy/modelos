# DPS multi-sequence work (operator quote 55)

The accepted 740.884 tok/s B1 engine and its upstream checkout remain the
controls. This extension adds page-size-1, separate token-major K/V pools,
matching the layout witnessed in SGLang 0.5.23 by the kernels lane. The
request block table uses 32-bit page IDs; this is not a binary-compatible
SGLang CSR attention ABI. All outputs stay FP16 DPS, compared to CPU/FP32.

[Reference cases](reference.json) retain the five original short streams and
the established 128/128 case, then add an independently generated 64/1,
512/128 and 1024/128 case using CPU FP32 eager attention. Long prompts are
explicit token arrays made from repeated rain-context text followed by the
first original chat prompt; this is not a natural-language quality score.
The [model image](model.json) preserves every previously accepted FP16 weight
byte and appends 2048-position RoPE tables. The original model is untouched.
`serve/megakernel/batch-reference.py` reproduces these artifacts without GPU.

Each batch size checks all five 64-token streams in every sequence slot,
then a warm run and three timed complete outputs for every measured shape.
B1/B4/B16 fixed cohorts and in-flight admission/cancellation are separate
workloads. Cancellation must reach a quiescent GPU acknowledgement before
its pages are freed. A replacement request must reuse freed pages and all
remaining outputs/cancelled prefixes must match, with zero final owners.

The command ABI reserves the first 8192 bytes, including the established
L1 completion and timestamp area. Early smaller-prefix pilots are retained
as superseded controls; they are not used for native long-prompt claims.

## Accepted batch engine on stock Linux

The paged, device-table engine passes **40,356/40,356** independently
rechecked output IDs. This includes all five original 64-token streams in
every slot of B1/B4/B16, full warm and three timed outputs for every shape,
and the B4/B16 continuous-arrival/cancellation/reuse tests. Each measured
128/128 cohort checks all 128 generated IDs per request before its rate is
eligible. The reference is CPU/FP32; DPS weights, activations and KV are FP16.

Rates below are complete output tokens divided by warm request time,
including admission, page allocation, prefill, submit, generated-ID delivery
and page reclamation. Printing, model loading, boot, tokenization and TCP
are excluded. Three timed repeats follow one warm run; all raw repeats and
IDs are in [the accepted result](dps-batch-request-qualified/result.json).

| Input/output | B1 tok/s | B4 tok/s | B16 tok/s |
|---|---:|---:|---:|
| 128/128 | 622.249 | 1160.213 | 1299.979 |
| 64/1 | 43.569 | 46.038 | 46.528 |
| 512/128 | 355.091 | 501.361 | 538.646 |
| 1024/128 | 220.574 | 274.028 | 290.116 |

The older specialized B1 path remains the **740.884 tok/s** control.
The new general batch path regresses B1; it is accepted for the requested
paged multi-sequence behavior, not as a replacement B1 speed record. The
operator's SGLang B4/B16 context numbers (2339/6965) remain substantially
faster. Those external BF16 numbers are not a matched precision or newly
qualified CPU/FP32 comparison; see the kernels lane's numerical
[baseline](../../kernels/BASELINE.md).

## Implementation and configuration

[Builder](../../../serve/megakernel/prepare-batch.py),
[GPU worklist](../../../serve/megakernel/dps-batch.cuh),
[shared host API](../../../serve/megakernel/batch-host.h) and
[AOT patch](../../../serve/megakernel/dps-batched.patch) preserve the accepted
DPS tile arithmetic. The patch changes request scheduling and KV addressing,
replaces the scalar entry with a four-pointer `qwen_dps_batch` entry, and
strips Torch host exports for standalone AOT loading. It is an AOT adapter,
not a drop-in replacement for the upstream Torch extension. No fork is
needed; the upstream checkout remains clean at
`5bb05f54c1339a8d1ccc8968ca2278772f38b120`.

- Guest: stock Linux 6.12.113, NVIDIA 615.78.08, 4 vCPU, 24 GiB;
  RTX 5090 / SM120, 170 SMs. GPU use is serialized with `gpu.lock` and
  the lock is released between guests. PCI vendors remain `0x10de`.
- Launch: 170 CTAs, 320 threads/CTA (10 warps), cluster size 1, CLC off,
  static DPS tickets, two 32768-byte weight stages, one scheduler stage.
  Dynamic shared allocation 81920 bytes (required shared structure 81664),
  168 registers/thread, zero stack or register spills. These settings are
  unchanged across batching controls; configs/build logs accompany each run.
- Sixteen request slots; context capacity 2048; output capacity 256;
  layer-major prefill chunks of at most 128 positions, interleaved sequences
  for decode. Separate activation/synchronization state per request/position.
- Separate K/V arrays `[layer, pool_page, kv_head, head_dim]`, page size 1,
  8 KV heads and head dimension 128; int32 per-request block tables copied
  once into device memory at admission. This adopts the actual token-major
  SGLang layout documented in [EXTRACTION](../../kernels/EXTRACTION.md).
  It does not claim compatibility with SGLang's CSR metadata ABI.
- Linux batch engine pool: 32768 pages, scratch 4026531840 bytes. Page IDs
  are deliberately permuted, not contiguous; no prefix sharing is used.
  Model image SHA256 and exact frozen host/GPU source hashes are in each
  result's `host-config.json` and `config.json`.

A single GPU launch stays resident while requests join an active decode.
The CPU is the single owner of the free-page stack. `db_submit` publishes
request IDs and pages; `db_cancel` and `db_reclaim` require the matching ID,
so a stale cancellation cannot target a reused slot. GPU terminal state is
published after a quiescent boundary/system fence. Only then can CPU reclaim
pages and admit a replacement. The fixture joins after decode has produced
at least eight IDs, cancels one request, checks its exact prefix, reuses 89
freed pages, checks every survivor and replacement, and verifies all owners
are zero. B4 and B16 pass. [CPU API checks](host-api-check.json) additionally
cover bounds, duplicate submission, release-before-ack rejection and stale
handles; those tests simulate acknowledgements, while GPU tests check the
real lifecycle. Admission/cancellation is serviced at iteration boundaries;
new prefill chunks can delay existing decode. This is a bounded research
scheduler, without a latency/QoS or production-soak claim.

## One-variable controls and rejected candidates

| Control | 128/128 B1 / B4 / B16 tok/s | Decision |
|---|---|---|
| Mapped host page tables, ABI2 | 497.159 / 1042.564 / 1211.693 | Exact 40356 IDs; slower metadata path |
| Stage page tables once on GPU | 619.417 / 1149.539 / 1294.224 | Accepted mechanism; only table location changes from mapped control |
| Quiescent cancellation table-copy guard | 620.525 / 1148.675 / 1295.111 | Correctness guard, no claimed speed gain |
| Request-ID API validation (final) | 622.249 / 1160.213 / 1299.979 | Same cubin; stale-handle guards and requalification, no claimed gain from timing noise |
| Serial decode tickets, same final cubin | 618.778 / 618.934 / 608.151 | Exact 39060 IDs; loses inter-sequence overlap |
| Compact 4096-page pool, same cubin | 618.506 / 1148.668 / 1294.520 | Exact 18852 IDs; no speed win and insufficient B16 long-context capacity |
| Contiguous-KV early pilot | excluded | Does not provide requested paged KV; retained raw log, older ABI metadata |
| Profile timestamps/barriers | excluded | Exact tokens; instrumentation changes timing |

Each row changes one mechanism relative to its named parent; these are
controls, not a multiplicative chain of speedups. Final-vs-serial B4/B16
numbers reflect scheduling overlap while retaining scalar GEMV-style math.
The compiler emits [scalar FMA instructions and no tensor-core MMA](sass-mechanism.json).
This offline SASS inspection is not a runtime utilization profile. The
engine has not gained the batched tensor-core GEMMs that make large-batch
serving libraries fast.

## Prefill/decode attribution

A separate [instrumented run](dps-batch-device-profile/result.json) brackets
prefill and decode inside the GPU kernel. These medians include the added
barriers and are excluded from accepted rates. One hardware launch serves
a whole cohort; continuous arrivals/cancellation also occur within one
launch. GPU phase measurements show why long contexts remain expensive:

| Batch | Input/output | Prefill ms | Decode ms |
|---:|---|---:|---:|
| 1 | 128/128 | 45.035 | 155.171 |
| 1 | 64/1 | 23.004 | 0.003 |
| 1 | 512/128 | 187.031 | 168.346 |
| 1 | 1024/128 | 391.182 | 184.566 |
| 4 | 128/128 | 173.755 | 258.858 |
| 4 | 64/1 | 86.927 | 0.003 |
| 4 | 512/128 | 718.420 | 295.340 |
| 4 | 1024/128 | 1504.855 | 342.645 |
| 16 | 128/128 | 690.156 | 876.761 |
| 16 | 64/1 | 344.333 | 0.003 |
| 16 | 512/128 | 2859.467 | 937.139 |
| 16 | 1024/128 | 6020.450 | 1020.041 |

Long-context time is dominated by prefill. The new path improves overlap;
it does not turn prefill into a tensor-core matrix-matrix engine. The
signed CPU-request minus GPU interval mixes different clocks and includes
admission/poll/delivery/reclaim; it cannot be called pure launch or OS time.

The matched native OS comparison is published separately after binding the
same cubin and page-pool dimensions through recorded L1 bring-up. The
historical B1 OS pair is not reused as a batch result.
