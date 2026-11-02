# Kernel provenance

Source identity is verified independently of execution. Binary and launch evidence is recorded in `inventory.json` after capture.

Installed prefix: `/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/`. Upstream repositories: [SGLang](https://github.com/sgl-project/sglang), [FlashInfer](https://github.com/flashinfer-ai/flashinfer).

| Installed path / copied source | Upstream commit | SHA256 | License / patch |
| --- | --- | --- | --- |
| [sglang/kernels/ops/attention/decode_attention.py](../../serve/kernels/upstream/sglang/kernels/ops/attention/decode_attention.py) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | `7a3b66ce3daabbb027efd860411cd9abe4b399b1f2cfc3ed5c6c01731eb9fa0a` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/ops/attention/extend_attention.py](../../serve/kernels/upstream/sglang/kernels/ops/attention/extend_attention.py) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | `be3baffc80ef9fe484d0b896842522b02bf671785088e05a66ca4dcdb2e8a9b3` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/ops/attention/metadata.py](../../serve/kernels/upstream/sglang/kernels/ops/attention/metadata.py) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | `8aa5db57763f5ecfb01a05beba74791d0bf3921952c789d8a8432abf25c231ca` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/ops/attention/score_mod.py](../../serve/kernels/upstream/sglang/kernels/ops/attention/score_mod.py) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | `127e2e6466bbfac3c2189cc4f2a9d7751fd819b30d25de65378d66ae63bbafa6` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/jit/csrc/elementwise/rmsnorm.cuh](../../serve/kernels/upstream/sglang/kernels/jit/csrc/elementwise/rmsnorm.cuh) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | `52f4acbc6c5f82dabb90ac1ef80d8e030e69be68c1790583f462a9d641eb8410` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/jit/csrc/elementwise/fused_add_rmsnorm.cuh](../../serve/kernels/upstream/sglang/kernels/jit/csrc/elementwise/fused_add_rmsnorm.cuh) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | `31f906f1b51f64e6c5cf57e79f8d6acb0278ccd2547349aaf133b3fe4457bcee` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/jit/csrc/elementwise/qknorm.cuh](../../serve/kernels/upstream/sglang/kernels/jit/csrc/elementwise/qknorm.cuh) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | `d7cdf1c52c5a2e8d433bd33867edfc8e6723732ec3c4cadff03f572653c89859` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/jit/csrc/elementwise/rope.cuh](../../serve/kernels/upstream/sglang/kernels/jit/csrc/elementwise/rope.cuh) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | `46780a3c1b3339a5f925f463f9589b39b95cc1f6689c3b7e3384eccc0b35ac73` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/jit/csrc/elementwise/activation.cuh](../../serve/kernels/upstream/sglang/kernels/jit/csrc/elementwise/activation.cuh) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | `1f2274f0fab1538a632869ab2f857a6ddc42dfbd8ba56bf5c26adbeb6289a0f3` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/jit/csrc/elementwise/kvcache.cuh](../../serve/kernels/upstream/sglang/kernels/jit/csrc/elementwise/kvcache.cuh) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | `8b4cc36204b5623608c2467974bcd2a8daf283e96cdbd2f7ee268b07fa0f12e6` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/jit/include/sgl_kernel/impl/norm.cuh](../../serve/kernels/upstream/sglang/kernels/jit/include/sgl_kernel/impl/norm.cuh) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | `d8dbe98b5a69faf48aa39f13c73306c0882dd92cfaea2fbdb42541692283c0cd` | Apache-2.0; original notices retained; no patch |
| [sglang/kernels/jit/include/sgl_kernel/runtime.cuh](../../serve/kernels/upstream/sglang/kernels/jit/include/sgl_kernel/runtime.cuh) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | `1f989a2dee7a32ab519eeb49adf407c5e4054195faa77aa92ce4211343973213` | Apache-2.0; original notices retained; no patch |
| [sglang/srt/layers/sampler.py](../../serve/kernels/upstream/sglang/srt/layers/sampler.py) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | `b9b0c965731104a5a7a1565bc5927d1ddb6dea278f19e3beb981382c468d63e6` | Apache-2.0; original notices retained; no patch |
| [sglang/srt/layers/linear.py](../../serve/kernels/upstream/sglang/srt/layers/linear.py) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | `2c1031cfaafe329a71ac5faf6215a8eb21206b79f8a5e7d821f21bb810c13afc` | Apache-2.0; original notices retained; no patch |
| [sglang/srt/layers/quantization/unquant.py](../../serve/kernels/upstream/sglang/srt/layers/quantization/unquant.py) | `297e54fd105e974cdf401e5b4d20253a22c16f90` | `bb993843187c2c7ee12fc88fe74c20c2f0bbcbfd63686a6d40e2911927c696ae` | Apache-2.0; original notices retained; no patch |
| [flashinfer/norm/kernels/rmsnorm.py](../../serve/kernels/upstream/flashinfer/norm/kernels/rmsnorm.py) | `d84335d8c54e0c8f9f7e22faa15c7e34a58abf94` | `7d42251b7a880af07799b26ddcfc768857d74c617755f1bcd35623cba241f114` | Apache-2.0; original notices retained; no patch |
| [flashinfer/norm/kernels/fused_add_rmsnorm.py](../../serve/kernels/upstream/flashinfer/norm/kernels/fused_add_rmsnorm.py) | `d84335d8c54e0c8f9f7e22faa15c7e34a58abf94` | `e2ed311cf8e4fe9fea3f6aa997ac220322acc6781524b129e9ffbeb8f19c2d5e` | Apache-2.0; original notices retained; no patch |

Full upstream paths, fetch results and wheel RECORD verification are in [sources.json](sources.json).

Copied package licenses: [SGLang](../../serve/kernels/upstream/LICENSE.sglang), [FlashInfer](../../serve/kernels/upstream/LICENSE.flashinfer). Files without an individual header retain their original bytes and the package license.

NVIDIA cuBLAS/cuBLASLt binaries are proprietary CUDA components, not Apache-2.0 SGLang source. PyTorch and FlashInfer-generated kernels retain their separate upstream license identities. Their executed modules must be matched by hash before native use or redistribution.

| Dependency | Version | Reported commit | Preserved license |
| --- | --- | --- | --- |
| nvidia-cublas | 13.1.1.3 | `unknown` | [LICENSE.nvidia-cublas](../../serve/kernels/upstream/LICENSE.nvidia-cublas) |
| triton | 3.8.0 | `unknown` | [LICENSE.triton](../../serve/kernels/upstream/LICENSE.triton) |
| flashinfer-python | 0.7.2 | `d84335d8c54e0c8f9f7e22faa15c7e34a58abf94` | [LICENSE.flashinfer](../../serve/kernels/upstream/LICENSE.flashinfer) |
| torch | 2.14.1 | `5c4886908584029761b579af026dcfb627c84070` | [LICENSE.torch](../../serve/kernels/upstream/LICENSE.torch) |
| nvidia-cutlass-dsl | 4.8.0 | `unknown` | [LICENSE.nvidia-cutlass-dsl](../../serve/kernels/upstream/LICENSE.nvidia-cutlass-dsl) |
| sglang-kernel | 0.4.10 | `unknown` | [LICENSE.sglang](../../serve/kernels/upstream/LICENSE.sglang) |

PyTorch sampling uses `torch.argmax`; its installed `Reduce.cuh` and `SharedReduceOps.h` match their wheel RECORD entries. Relative to the commit in `torch/version.py`, the wheel adds header guards. The full diffs are retained in `serve/kernels/installed-*.patch`, with upstream and installed hashes in [dependencies.json](dependencies.json). No arithmetic edit was made to these files.
