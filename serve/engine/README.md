# Production-engine optimization

Qwen3-0.6B BF16; SGLang 0.5.23, Torch 2.14.1+cu130, CUDA Graph.
RTX 5090, all 170 SMs; Linux 615.78.08; 4 vCPU / 24 GiB.
OpenAI per-request HTTP includes tokenization: 32 requests, one warm repeat,
then median of three; prefix cache flushed after upstream warmup.
Ledger uses native batched HTTP/SSE without tokenization.
Primary B1/B4/B16 targets: 1515 / 4787 / 14319. Cells: matched stock -> patch.

| Shape / metric | B1 | B4 | B16 |
|---|---:|---:|---:|
| 128/128 output tok/s | 756 -> 760 | 2339 -> 2783 | 6943 -> 9182 |
| 64/1 requests/s | 166 -> 169 | 348 -> 327 | 594 -> 570 |
| 512/1 prompt tok/s | 58179 -> 62184 | 109617 -> 114399 | 136152 -> 143920 |
| 1024/1 prompt tok/s | 77316 -> 80360 | 123466 -> 127428 | 148078 -> 151935 |
| 4096/1 prompt tok/s | 83085 -> 83739 | 106122 -> 107000 | 108041 -> 109133 |

9408/9408 tokens exactly match stock SGLang BF16: five short streams plus 128/128,
at each batch size. CPU/FP32 milestone: timed 2688/2688; short 3123/6720
(the stock BF16 short streams also differ). B1's primary difference is under 1%.
Against ledger's strongest B16 7159.6 this is 1.282x; 2x remains unmet.
64/1 remains below the strongest eligible stock configuration; retain stock there.
All measurements are Linux; no OS speedup is attributed.

Accepted changes, in order:
- Existing Triton M16 body: 6943 -> 8573; body 1.335 -> .855 ms.
- B4 ATen/Triton selection: 2339 -> 2669.
- B16 KV cap 8 -> 2: 8687; attention .204 -> .192 ms.
- B16 exhaustive GEMM search: 8782; body .855 -> .837 ms.
- Existing FlashInfer warp O/down at M16, compute warps 4 -> 1: 9006;
  body .837 -> .770 ms. Other projections retain Triton.
- Existing dynamic-M Triton prefill gate-up: 9122; B16 prefill body
  10.369 -> 9.630 ms; decode unchanged.
- B4 warp O only: 2747 (independent repeat 2742); body .788 -> .747 ms.
  Down retains stock selection. M4-O alone measured 757/8953 at B1/B16.
- Existing fused QK norm/RoPE: match stock's FP32 RoPE expression order,
  replacing separate rounded FP32 operations in the generated header.
  Matched B4 2747 -> 2783; B16 8953 -> 9182. Initial matched B16 profile:
  norm+RoPE 73.3 -> 43.9 us/step; decode span 1.577 -> 1.532 ms.

Configurations: bases triton-b16 / triton-autotune / triton-b16-exhaustive;
KV caps 8/8/2; features row-warp,prefill-gate,warp-b4-o,qk-stock-fma.
Context/chunk 8192, memory .85, max requests 128; Triton attention; graph buckets
1/4/16/64. Warp row: 160 threads, N16/M8/K256, 8 stages, 98976 B SMEM,
CLC/TMA/PDL off. Fused QK: 256 threads, 48 registers, 0 B SMEM, PDL on.
Prefill gate-up: M64/N128/K32, 128 threads, 3 stages, 24576 B SMEM, 126 registers,
CLC/TMA off. The patch changes two FP32 RoPE expressions in SGLang's existing
diffusion/qknorm_rope.cuh at build time; installed package sources stay intact.
Generated headers, cubins and raw files remain under /workspaces/engine.

Rejected controls:
| Result | Candidates |
|---|---|
| Token mismatch | Global Lt, FlashInfer Lt/TinyGEMM, original QK fusion, NGRAM, B4 warp down, row compute-warps 2/4, FlashInfer decode |
| Qualified slower | cuTile 6024; split-K 8305; PDL 8525; KV=1 8516; warp MLP stages 2/3/4 8902/8884/8948; head Triton/warp 9038/9037 |
| No clear gain | TMA selector, MLP fusion, KN packing |
| Unqualified | Broad prefill GEMM / FlashInfer GEMM token failures; persistent TMA prefill fault |
| Head bounds | Norm/low-rank bounds retain at least 97.5% of vocabulary; no accelerated head adopted |

Optional warp dependency:

    /workspaces/venvs/perf-sglang/bin/python -m venv /workspaces/engine/tools/installer
    /workspaces/engine/tools/installer/bin/python -m pip install --no-cache-dir --target /workspaces/engine/vendor/cutedsl 'nvidia-cutlass-dsl[cu13]==4.8.1' 'cuda-bindings==13.4.4'

Run bash serve/engine/run.sh NAME VARIANT REFERENCE_GATE BATCH_CSV SHAPE_CSV FEATURES.
First run baseline for the stock oracle. Each job freezes its Python source;
the wrapper holds /workspaces/gpu.lock and checks the GPU before/after the guest.
Next: B4 non-attention GEMMs; keep at most one GPU job queued.
