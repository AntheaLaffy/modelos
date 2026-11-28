# Architecture export

CPU tools for the quotes 471/472 path: library model -> torch.export ->
FlashInfer Trace Definition coverage -> MOSARC01 -> production composer comparison.

Use the existing perf-sglang environment (torch 2.14.1, Transformers 5.19.0).
The exporter calls Transformers modules and torch.export directly; it does not
implement a model, tensor computation, device code, or a replacement exporter.

```bash
P=/workspaces/venvs/perf-sglang/bin/python
A=/workspaces/.agent-state/lanes/ws/arch
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 $P tools/arch/arch.py export-q27 \
  --model /local-nvme/models/qwen3.8-27b-nvfp4 --output $A/q27-export
$P tools/arch/arch.py definitions --output $A/flashinfer-trace
$P tools/arch/arch.py coverage --bundle $A/q27-export/bundle.json \
  --definitions $A/flashinfer-trace --output $A/q27-coverage.json

# Run builds/host comparisons only without a QEMU guest and under tree.lock.
export CARGO_TARGET_DIR=/workspaces/core/mtp-build/cargo
export MODELOS_QWEN35_IMAGE=/local-nvme/model-disks/qwen3.8-27b-nvfp4/image.bin
cargo run --manifest-path tools/arch/Cargo.toml -- dump q27-decode $A/reference 1
$P tools/arch/arch.py lower-q27 --bundle $A/q27-export/bundle.json \
  --bindings $A/reference/q27-decode.json --sample --output $A/q27-decode.bin
$CARGO_TARGET_DIR/debug/modelos-arch-host compare $A/reference/q27-decode.bin \
  $A/q27-decode.bin 64 1 $A/q27-decode-comparison.json
```

For prompt bindings, use `dump q27-prompt $A/reference 128` and compare at
128 rows. The host utility also dumps the installed Flash prompt graph with
`dump flash $A/reference 1`.

The lowering takes topological source-module regions from the exports and the
actual config's layer_types. It does not take the reference's stage order,
layer ranges, or residue masks. Native graph data supplies backend buffer sizes,
port signatures and fused operation ABIs; this dependency is explicit and
remains necessary until native binding metadata is independent of arch.rs.
The sampler is a deployment suffix, not part of the exported CausalLM logits.
Native final_norm can retain the MTP target through its existing ABI.

Comparison walks both graphs through os/model/graph.rs, resolving every stage
and operand against the same symbolic ports and arena. Differences are numbers,
not an admission or correctness gate. This establishes schedule/ABI equivalence,
not numerical equivalence of opaque native operations.

The export scope is BF16 logical prefill on meta, one real layer per type,
batch 1, sequence 2, no cache. Shapes and the full 64-layer order come from the
local HF configuration. It does not load weights or exercise NVFP4/FP8 packing,
cache mutation, MTP, dynamic shapes, or GPU execution. Runtime graph selection
has not been switched to this tool's output.

Coverage retains original Definition names, constant axes, input/output shapes
and dtypes in the downloaded dataset; it reports each ATen linear and composite
GDN/attention/rotary/norm region with candidate Definitions and axis differences.
An axis match still needs semantic, dtype, layout, and weight adapters.
In particular Qwen RMSNorm uses 1+weight, and qk16/v48/d128 GDN has no same-shape
definition in the downloaded set. Missing coverage is not renamed support.

Sources:
- https://nvidia.github.io/TensorRT-LLM/features/auto_deploy/transforms/export.html
- https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace
- https://github.com/flashinfer-ai/flashinfer-trace/blob/main/definition.md

Raw exports, downloads, logs and comparison receipts stay in the lane directory.

## Flash

Download only the public model config into the lane's `flash-hf` directory
using `huggingface_hub.hf_hub_download("Qwen/Qwen3.8-Flash-Next", "config.json",
local_dir=...)`, then use the same existing environment:

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 $P tools/arch/arch.py export-flash \
  --model $A/flash-hf --output $A/flash-export-library
$P tools/arch/arch.py coverage --bundle $A/flash-export-library/bundle.json \
  --definitions $A/flashinfer-trace --output $A/flash-coverage.json
# Same no-guest/tree.lock requirement as the Q27 host commands above.
$CARGO_TARGET_DIR/debug/modelos-arch-host dump flash $A/reference-flash-current 1
$P tools/arch/arch.py lower-flash --bundle $A/flash-export-library/bundle.json \
  --bindings $A/reference-flash-current/flash.json --deployment --output $A/flash.bin
$CARGO_TARGET_DIR/debug/modelos-arch-host compare $A/reference-flash-current/flash.bin \
  $A/flash.bin 48 1 $A/flash-comparison.json
```

Flash exports actual GDN, indexed-attention and PLE layer representatives,
embedding, final hyper-connection mixer and logits head. The existing library
`batched_mm` expert path preserves all 512 experts and the top-10 router on
meta. No weights are loaded and no expert implementation is added.

Native lowering uses exported module regions and residual injections, the
config's layer_types and PLE locations, and existing fused backend signatures.
It derives where a preceding combine can provide the next norm. Host route
readbacks and expert groups are explicit native boundaries; `--deployment`
adds the existing MTP prompt and JOIN descriptors. Embedding replication across
hyper-connection streams remains a native binding operation. No reference
stage ranges/order or periodic attention assumption is used.

The default sequence2 indexed-attention export includes the real QSA indexer
and tail selection. It cannot cover a complete compressed block. A sequence8
attempt with the unmodified library fails at modeling_qwen4_exp.py:728:
`GuardOnDataDependentSymNode: ((u0//4)) > 0`, for the visibility `nonzero`
count. `--sequence 8` exposes that error; no visibility-mask assumption is
inserted. Long pooled QSA remains inside the opaque native `qsa` binding and
is not established by this export. See the
[PyTorch control-flow contract](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/export/programming_model.html)
and the [original QSA implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py).

Coverage includes original Definition I/O/axis descriptions and reports
unmapped HC, PLE, QSA indexer and IQ3_S composites. Existing DSA and FP4/FP8 MoE
definitions do not silently become equivalent operations. The tool remains
dependent on native ABI metadata; it has not replaced the runtime architecture
or vocabulary implementations.
