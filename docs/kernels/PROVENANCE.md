# Kernel provenance

Source identity is verified independently of execution. Binary and launch evidence is recorded in `inventory.json` after capture.

Installed prefix: `/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/`. Upstream repositories: [SGLang](https://github.com/sgl-project/sglang), [FlashInfer](https://github.com/flashinfer-ai/flashinfer).

| Installed path / copied source | Upstream commit | License / patch |
| --- | --- | --- |
| [sglang/kernels/ops/activation/softcap.py](../../serve/kernels/upstream/sglang/kernels/ops/activation/softcap.py) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/ops/attention/kv_indices.py](../../serve/kernels/upstream/sglang/kernels/ops/attention/kv_indices.py) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/ops/attention/position.py](../../serve/kernels/upstream/sglang/kernels/ops/attention/position.py) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/ops/memory/common.py](../../serve/kernels/upstream/sglang/kernels/ops/memory/common.py) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/ops/memory/small_copy.py](../../serve/kernels/upstream/sglang/kernels/ops/memory/small_copy.py) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/ops/attention/decode_attention.py](../../serve/kernels/upstream/sglang/kernels/ops/attention/decode_attention.py) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/ops/attention/extend_attention.py](../../serve/kernels/upstream/sglang/kernels/ops/attention/extend_attention.py) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/ops/attention/metadata.py](../../serve/kernels/upstream/sglang/kernels/ops/attention/metadata.py) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/ops/attention/score_mod.py](../../serve/kernels/upstream/sglang/kernels/ops/attention/score_mod.py) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/jit/csrc/elementwise/rmsnorm.cuh](../../serve/kernels/upstream/sglang/kernels/jit/csrc/elementwise/rmsnorm.cuh) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/jit/csrc/elementwise/fused_add_rmsnorm.cuh](../../serve/kernels/upstream/sglang/kernels/jit/csrc/elementwise/fused_add_rmsnorm.cuh) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/jit/csrc/elementwise/qknorm.cuh](../../serve/kernels/upstream/sglang/kernels/jit/csrc/elementwise/qknorm.cuh) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/jit/csrc/elementwise/rope.cuh](../../serve/kernels/upstream/sglang/kernels/jit/csrc/elementwise/rope.cuh) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/jit/csrc/elementwise/activation.cuh](../../serve/kernels/upstream/sglang/kernels/jit/csrc/elementwise/activation.cuh) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/jit/csrc/elementwise/kvcache.cuh](../../serve/kernels/upstream/sglang/kernels/jit/csrc/elementwise/kvcache.cuh) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/jit/include/sgl_kernel/impl/norm.cuh](../../serve/kernels/upstream/sglang/kernels/jit/include/sgl_kernel/impl/norm.cuh) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/jit/include/sgl_kernel/runtime.cuh](../../serve/kernels/upstream/sglang/kernels/jit/include/sgl_kernel/runtime.cuh) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | Apache-2.0; original notices retained; no patch |
| [sglang/srt/layers/sampler.py](../../serve/kernels/upstream/sglang/srt/layers/sampler.py) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | Apache-2.0; original notices retained; no patch |
| [sglang/srt/layers/linear.py](../../serve/kernels/upstream/sglang/srt/layers/linear.py) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | Apache-2.0; original notices retained; no patch |
| [sglang/srt/layers/quantization/unquant.py](../../serve/kernels/upstream/sglang/srt/layers/quantization/unquant.py) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | Apache-2.0; original notices retained; no patch |
| [flashinfer/norm/kernels/rmsnorm.py](../../serve/kernels/upstream/flashinfer/norm/kernels/rmsnorm.py) | `d84335d8c54e0c8f9f7e22faa15c7e34a58abf94` | Apache-2.0; original notices retained; no patch |
| [flashinfer/norm/kernels/fused_add_rmsnorm.py](../../serve/kernels/upstream/flashinfer/norm/kernels/fused_add_rmsnorm.py) | `d84335d8c54e0c8f9f7e22faa15c7e34a58abf94` | Apache-2.0; original notices retained; no patch |

Full upstream paths, fetch results and wheel RECORD verification are in [sources.json](sources.json).

Copied package licenses: [SGLang](../../serve/kernels/upstream/LICENSE.sglang), [FlashInfer](../../serve/kernels/upstream/LICENSE.flashinfer). Files without an individual header retain their original bytes and the package license.

NVIDIA cuBLAS/cuBLASLt binaries are proprietary CUDA components, not Apache-2.0 SGLang source. PyTorch and FlashInfer-generated kernels retain their separate upstream license identities. Their executed modules are identified by the captured module paths,
entry symbols and parameter ABI in `inventory.json`; license identities remain separate.

| Dependency | Version | Reported commit | Preserved license |
| --- | --- | --- | --- |
| nvidia-cublas | 13.1.1.3 | `unknown` | [LICENSE.nvidia-cublas](../../serve/kernels/upstream/LICENSE.nvidia-cublas) |
| triton | 3.8.0 | `unknown` | [LICENSE.triton](../../serve/kernels/upstream/LICENSE.triton) |
| flashinfer-python | 0.7.2 | `d84335d8c54e0c8f9f7e22faa15c7e34a58abf94` | [LICENSE.flashinfer](../../serve/kernels/upstream/LICENSE.flashinfer) |
| torch | 2.14.1 | `5c4886908584029761b579af026dcfb627c84070` | [LICENSE.torch](../../serve/kernels/upstream/LICENSE.torch) |
| nvidia-cutlass-dsl | 4.8.0 | `unknown` | [LICENSE.nvidia-cutlass-dsl](../../serve/kernels/upstream/LICENSE.nvidia-cutlass-dsl) |
| sglang-kernel | 0.4.10 | `unknown` | [LICENSE.sglang](../../serve/kernels/upstream/LICENSE.sglang) |

PyTorch sampling uses `torch.argmax`; its installed `Reduce.cuh` and `SharedReduceOps.h` match their wheel RECORD entries. Relative to the commit in `torch/version.py`, the wheel adds header guards. The full diffs are retained in `serve/kernels/installed-*.patch`, with upstream commits, installed paths and patch descriptions
in [dependencies.json](dependencies.json). No arithmetic edit was made to these files.
