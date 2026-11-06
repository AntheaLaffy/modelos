# Captured production GPU programs

This is the GPU Op implementation of the one ModelOS image, built with
`./modelos build`. It is not another build/run profile. Ordinary Linux/CUDA
captures the selected production SGLang programs and independent output oracle;
ModelOS restores their data and submits the opaque command bytes directly.
GPU instructions, parameter blocks, QMDs and dependencies are not rewritten.

`capture.py` and `compile.py` retain programs sharing one captured address space
and KV layout. The compiler requires paired before/after/sampled checkpoints
and checks captured sampled tokens against the independent worker. Separate
captures with different mappings cannot be concatenated into a family.
`engine.h` selects captured buckets, fills typed request/attention tensors,
posts submissions and polls root plus dependent completion words. `gpu-step.rs`
exposes this as an asynchronous Step Op; `backend.h` binds the one C ABI.

The canonical CPU adapter is `serve/platform/restore.c`. Paired bring-up
metadata is compiled by `serve/image/aliases.py`; it supplies data headers,
never another copied owner or runtime source. RM-free initialization comes
from `serve/hw/m3/boot.c`. Runtime object allocation and page-table updates use
`serve/hw/runtime` and the same `memory.rs` table as host objects.

The first combined image passes complete HTTP/SSE exact IDs and final text at
128/128 B1 and B64, 64/1 and 512/1. Earlier separate M1 assets qualified
B24/B48 and bounded chunk/prefix behavior; that does not qualify them in this
image. The stopped full-family capture has an incomplete 1024-prefix tail
program, which is excluded rather than repaired with fabricated checkpoints.
No final throughput/SLO or live Qwen KV relocation is established.

HTTP, tokenizer and decoder run in the single owner loop over the polled NIC
and smoltcp. The old external gateway, threaded transport, RM service build and
independent launchers are superseded. Stock-Linux SGLang/vLLM/TensorRT-LLM
controls remain baselines with frozen setup/tuning.

Historical commands and boundaries are in the
[archived adapter README](../../../experiments/pre-one-system/docs/generic-README.md).
Current paths, build inputs and qualification limits are in
[getting started](../../../docs/getting-started.md),
[architecture](../../../docs/architecture.md) and
[the merge report](../../../docs/proposals/one-system-merge.md).

KV metadata publication retains the bank index lists and tracks each device
row's bank, borrowed prefix, offset and valid length. Stable rows append only
new indices. Row movement, prefix/bank changes or program selection invalidates reuse.
Actual recorded host writes invalidate the cache when they overlap its input
binding. Command-page residency is independent of KV input lifetime. Both 32-bit and 64-bit bindings preserve
the original compact indptr ABI; a shifted compact row must still be uploaded.
No new GPU kernel or attention ABI is introduced by this optimization.

The same build-side capture hook also writes `model-bindings-PID-RUNNER.json` from
the runner's named parameters, named constant buffers and actual MHA K/V
storage views. `serve/image/model.py` records configuration identity, tensor
names, dtypes, shapes, strides, backing storage and view extents without copying
GPU data or launching work. Programs name their matching declaration; tied
weight names remain explicit aliases. This supplies
semantic input for native Image construction; it contains no graph schedule
and declares no free VRAM. A consumer must still verify each backing against
the paired checkpoint/mapping ownership and payload hashes. Older captures
without this file are not silently upgraded or considered native-ready.

Optional engine profile version4 keeps words0..9 and14..15 at their preceding
boundaries; words10/11 count index bytes written/reused and12 counts copy ranges.
They are work counters, not an exclusive wall-time split or GPU-time saving.
