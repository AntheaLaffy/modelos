# Executed production kernels

Capture: `20261102T061714Z-capture`. SGLang 0.5.23 BF16, `--attention-backend triton`, CUDA graphs enabled. All four VFIO devices were healthy and unchanged at exit. This capture is instrumented and is not the throughput baseline.

The observer retained 51 loaded CUDA ELF modules (191,708,784 bytes), 142 distinct Triton launch classes, and 153 phase/geometry classes from templates actually replayed after startup. There are no module-dump gaps or graph-hook errors. 0 direct-call identities remain ambiguous (small-copy/metadata helpers); they are marked explicitly in [inventory.json](inventory.json).

The raw binaries/PTX remain under `/workspaces/kernels/20261102T061714Z-capture/`. Compiler PTX/cubins are in `triton/<compiler-key>/`; the actual driver-reported loaded ELF is `module-<pid>-<module-id>.cubin`. These are different identities: for 128-token prefill the compiler and driver text hashes differ. The exact loaded binary, rather than a similarly named compiler-cache entry, is bound by the native fixture. No NVIDIA proprietary binary is added to Git.

Triton module identity is linked by exactly one module-load callback during initialization of the corresponding function handle, plus ELF entry/parameter checks. Other CUDA entries are matched by symbol and parameter ABI; full-container ambiguity is retained even when entry payloads are identical. No CUDA API runs inside the CUPTI callback.

The table is one representative per symbol and traffic phase; [families.json](families.json) has full names, full hashes, sources, parameter bytes and text hashes. [inventory.json](inventory.json) contains every retained geometry and graph attribution, including candidates. Graph parameters are observed at instantiate time: graph-exec updates, device-buffer contents and DAG edges are not recorded. This is not a portable whole-model replay recipe.

| Phase | Exact entry (abbreviated) | Grid / block | Registers | Dynamic / API static shared bytes | Driver cubin SHA256 (prefix) |
| --- | --- | --- | ---: | ---: | --- |
| 128-128-b1 | `_ZN6sglang20store_kvcache_kernelILl2048ELl2048ELj128ELb1ElEEvNS_18StoreKVCacheParamsE` | `[128, 1, 1]` / `[32, 4, 1]` | 34 | 0 / 0 | `0bbbed583c5d101c` |
| 128-128-b1 | `_fwd_kernel` | `[1, 16, 2]` / `[256, 1, 1]` | 255 | 65536 / 1024 | `c609cd92cead2f53` |
| 128-128-b1 | `_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIfNS0_9ArgMaxOpsIfEEjlLi4ELi4EEEEEvT1_` | `[1, 19, 1]` / `[512, 1, 1]` | 40 | 8192 / 1040 | `14cfcf9a79e7a415` |
| 128-128-b4 | `_ZN6sglang20store_kvcache_kernelILl2048ELl2048ELj128ELb1ElEEvNS_18StoreKVCacheParamsE` | `[128, 1, 1]` / `[32, 4, 1]` | 34 | 0 / 0 | `0bbbed583c5d101c` |
| 128-128-b4 | `_fwd_kernel` | `[1, 16, 2]` / `[256, 1, 1]` | 255 | 65536 / 1024 | `c609cd92cead2f53` |
| 128-128-b4 | `_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIfNS0_9ArgMaxOpsIfEEjlLi4ELi4EEEEEvT1_` | `[1, 19, 1]` / `[512, 1, 1]` | 40 | 8192 / 1040 | `14cfcf9a79e7a415` |
| 128-128-b1 | `kernel_cutlass_kernel_flashinfernormkernelsrmsnormRMSNormKernel_object_at__tensorptrbf16g...` | `[32, 1, 1]` / `[128, 1, 1]` | 46 | 8208 / 0 | `22a702f2aaa497a6` |
| 128-128-b1 | `_ZN7cutlass7Kernel2I66cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_tn_align8E...` | `[16, 8, 1]` / `[128, 1, 1]` | 88 | 49152 / 0 | `1c54dc88b4166bc8` |
| 128-128-b1 | `_ZN6sglang22fused_qknorm_half_warpILb1E13__nv_bfloat16EEvNS_12QKNormParamsE` | `[384, 1, 1]` / `[128, 1, 1]` | 40 | 0 / 0 | `26b620d2083c4db3` |
| 128-128-b1 | `_ZN6sglang17fused_rope_kernelILb1ELl128ELb1E13__nv_bfloat16S1_lLj16EEEvNS_15FusedRopePara...` | `[384, 1, 1]` / `[128, 1, 1]` | 34 | 0 / 0 | `98d7e3a2a56c4f2b` |
| 128-128-b1 | `_ZN7cutlass7Kernel2I66cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_64x6_tn_align8E...` | `[16, 2, 5]` / `[128, 1, 1]` | 96 | 98304 / 0 | `1c54dc88b4166bc8` |
| 128-128-b1 | `_ZN8cublasLt19splitKreduce_kernelILi32ELi16Ei13__nv_bfloat16S1_fS1_Lb0ES1_S1_S1_Lb1ELb0EL...` | `[32, 8, 1]` / `[32, 16, 1]` | 42 | 0 / 0 | `cb7ede34ccb3a384` |
| 128-128-b1 | `kernel_cutlass_kernel_flashinfernormkernelsfused_add_rmsnormFusedAddRMSNormKernel_object_...` | `[32, 1, 1]` / `[128, 1, 1]` | 68 | 16400 / 0 | `71b65da4629a8346` |
| 128-128-b1 | `_ZN7cutlass7Kernel2I67cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x3_tn_align8...` | `[16, 6, 1]` / `[128, 1, 1]` | 158 | 73728 / 0 | `1c54dc88b4166bc8` |
| 128-128-b1 | `_ZN6sglang18act_and_mul_kernelI13__nv_bfloat16LNS_14ActivationKindE0ELb1ELb0ELb0ELb0ELb0E...` | `[96, 1, 1]` / `[256, 1, 1]` | 39 | 0 / 0 | `4b066432c7a0802e` |
| 128-128-b1 | `_ZN8internal5gemvx6kernelIii13__nv_bfloat16S2_S2_fLb0ELb1ELb1ELb0ELi6ELb0E18cublasGemvPar...` | `[1024, 1, 1]` / `[16, 4, 1]` | 164 | 272 / 0 | `dc4d0f9a9a0ed68a` |
| 128-128-b1 | `_fwd_grouped_kernel_stage1` | `[1, 8, 8]` / `[128, 1, 1]` | 84 | 21504 / 0 | `5ef8293978645de0` |
| 128-128-b1 | `_fwd_kernel_stage2` | `[1, 16, 1]` / `[128, 1, 1]` | 26 | 0 / 0 | `068617969477e9f9` |
| 128-128-b4 | `kernel_cutlass_kernel_flashinfernormkernelsrmsnormRMSNormKernel_object_at__tensorptrbf16g...` | `[32, 1, 1]` / `[128, 1, 1]` | 46 | 8208 / 0 | `22a702f2aaa497a6` |
| 128-128-b4 | `_ZN7cutlass7Kernel2I66cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_tn_align8E...` | `[16, 8, 1]` / `[128, 1, 1]` | 88 | 49152 / 0 | `1c54dc88b4166bc8` |
| 128-128-b4 | `_ZN6sglang22fused_qknorm_half_warpILb1E13__nv_bfloat16EEvNS_12QKNormParamsE` | `[384, 1, 1]` / `[128, 1, 1]` | 40 | 0 / 0 | `26b620d2083c4db3` |
| 128-128-b4 | `_ZN6sglang17fused_rope_kernelILb1ELl128ELb1E13__nv_bfloat16S1_lLj16EEEvNS_15FusedRopePara...` | `[384, 1, 1]` / `[128, 1, 1]` | 34 | 0 / 0 | `98d7e3a2a56c4f2b` |
| 128-128-b4 | `_ZN7cutlass7Kernel2I66cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_64x6_tn_align8E...` | `[16, 2, 5]` / `[128, 1, 1]` | 96 | 98304 / 0 | `1c54dc88b4166bc8` |
| 128-128-b4 | `_ZN8cublasLt19splitKreduce_kernelILi32ELi16Ei13__nv_bfloat16S1_fS1_Lb0ES1_S1_S1_Lb1ELb0EL...` | `[32, 8, 1]` / `[32, 16, 1]` | 42 | 0 / 0 | `cb7ede34ccb3a384` |
| 128-128-b4 | `kernel_cutlass_kernel_flashinfernormkernelsfused_add_rmsnormFusedAddRMSNormKernel_object_...` | `[32, 1, 1]` / `[128, 1, 1]` | 68 | 16400 / 0 | `71b65da4629a8346` |
| 128-128-b4 | `_ZN7cutlass7Kernel2I67cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x3_tn_align8...` | `[16, 6, 1]` / `[128, 1, 1]` | 158 | 73728 / 0 | `1c54dc88b4166bc8` |
| 128-128-b4 | `_ZN6sglang18act_and_mul_kernelI13__nv_bfloat16LNS_14ActivationKindE0ELb1ELb0ELb0ELb0ELb0E...` | `[96, 1, 1]` / `[256, 1, 1]` | 39 | 0 / 0 | `4b066432c7a0802e` |
| 128-128-b4 | `_ZN7cutlass7Kernel2I68cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x4_tn_align...` | `[24, 4, 1]` / `[128, 1, 1]` | 226 | 65536 / 0 | `1c54dc88b4166bc8` |
| 128-128-b4 | `_ZN7cutlass7Kernel2I67cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x128_64x3_tn_align8...` | `[24, 2, 3]` / `[128, 1, 1]` | 158 | 73728 / 0 | `1c54dc88b4166bc8` |
| 128-128-b4 | `_ZN7cutlass7Kernel2I68cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align...` | `[8, 32, 1]` / `[32, 1, 1]` | 124 | 16896 / 0 | `6bdc5d10d01e5a6a` |
| 128-128-b4 | `_fwd_grouped_kernel_stage1` | `[4, 8, 8]` / `[128, 1, 1]` | 84 | 21504 / 0 | `5ef8293978645de0` |
| 128-128-b4 | `_fwd_kernel_stage2` | `[4, 16, 1]` / `[128, 1, 1]` | 26 | 0 / 0 | `068617969477e9f9` |

## Backend and KV layout

Attention prefill uses SGLang `extend_attention.py::_fwd_kernel`. Decode uses `decode_attention.py::_fwd_grouped_kernel_stage1` and `_fwd_kernel_stage2`. The captured shapes include prefill Q `[128,16,128]` and K/V `[128,8,128]`; Q stride is `[4096,128,1]`, K/V stride `[1024,128,1]`, and output stride `[2048,128,1]`. Runtime scalar/shape specializations are retained in the Triton records.

Adopt the actual SGLang token-major separate K/V layout and page size **1**. Its attention inputs use CSR-style `qo_indptr` (int64), `kv_indptr` (int32), and `kv_indices` (int64), with sequence lengths and split metadata. A helper named `create_flashinfer_kv_indices_triton` does not change the selected attention backend. No attention source rewrite or block-table compatibility alias is introduced.

The observed linear path is `torch.nn.functional.linear` into NVIDIA cuBLAS/cuBLASLt: GEMV at B1 decode and GEMM/split-K choices in replayed templates. No Triton GEMM is established by this run. Names containing `relu` are library implementation symbols and alone do not establish the configured epilogue. Full cuBLAS/cuBLASLt call logs are losslessly gzip-compressed in the raw capture directory.

RMSNorm/fused-add-RMSNorm run FlashInfer CuTe norm kernels; RoPE, QK-norm, SiLU-and-mul and KV-store run SGLang JIT CUDA kernels. Greedy sampling calls PyTorch `torch.argmax` and its `ArgMaxOps` reduction, rather than an invented SGLang sampler kernel. Package-specific licenses and source commits are in [PROVENANCE.md](PROVENANCE.md).

## Retention and qualification

Duplicate modules across this lane's closed runs are hard-linked without changing paths or bytes. cuBLAS logs were compressed losslessly; original hashes are retained in `/workspaces/kernels/compression.json`. Capture failure logs, successful stock controls and native failures remain available. No other lane's files were cleaned.

Binary extraction is verified independently from native execution. See [BASELINE.md](BASELINE.md) for the unchanged BF16 engine's failed strict short FP32 gate and [BREAKDOWN.md](BREAKDOWN.md) for the limits of six-layer attribution. Native Qwen verified tokens and native serving throughput remain unqualified.
