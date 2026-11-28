# Architecture export and independent dataflow lowering

The generator reads only library ExportedPrograms, their HF configuration,
and original FlashInfer Trace Definition JSON. It reads no native architecture
graph, scratch layout, or operand signature. This is a CPU graph artifact,
not a runtime replacement.

Earlier commits 7df6800d5/c4c449608 reused native buffer/operand ABIs; their
zero-difference results were binding-reuse checks, not independent generation.
Those lowering commands have been removed. Raw earlier receipts remain in the
lane directory.

```bash
P=/workspaces/venvs/perf-sglang/bin/python
A=/workspaces/.agent-state/lanes/ws/arch
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
$P tools/arch/arch.py export-q27 --model /local-nvme/models/qwen3.8-27b-nvfp4 \
  --output $A/q27-independent-export
$P tools/arch/arch.py definitions --output $A/flashinfer-trace
$P tools/arch/arch.py lower --bundle $A/q27-independent-export/bundle.json \
  --definitions $A/flashinfer-trace --output $A/q27-independent.bin

# Only the comparison side reads today's hand-written graph. Run builds and
# host tests under tree.lock, without a QEMU guest, in the sole build directory.
export CARGO_TARGET_DIR=/workspaces/core/mtp-build/cargo
export MODELOS_QWEN35_IMAGE=/local-nvme/model-disks/qwen3.8-27b-nvfp4/image.bin
cargo build --manifest-path tools/arch/Cargo.toml
B=$CARGO_TARGET_DIR/debug/modelos-arch-host
$B dump q27-prompt $A/reference-independent-current 128
$B compare-independent $A/reference-independent-current/q27-prompt.bin \
  $A/q27-independent.bin 64 128 $A/q27-independent-comparison.json
```

The exporter calls the original Transformers modules and torch.export on meta.
At 128 tokens, one real decoder layer per kind, embedding, final norm and logits head are
exported. Full-attention receives the Transformers create_causal_mask result,
represented as an explicit live mask port. The 128-token export matches the native supported prompt shape. The older unmasked layer export
is retained as historical evidence and is not used for the independent graph.

PyTorch's run_decompositions({}) functionalizes mutations. The compiler takes
weights/live inputs from the library graph signature, tensor extents from
FakeTensor metadata and library symbolic bounds, and operands/literals/outputs
from actual FX argument trees. Storage facts are byte capacities determined by
liveness, with persistent hidden/logits values between fragments. Layer order
comes from the actual config.layer_types. No attention periodicity is assumed.

Each MOSARC01 operation name is a JSON ATen vocabulary descriptor, containing
the real target, nested arguments, output references and metadata. Scalar and
dtype literals are retained. These descriptors fit the existing graph format;
the production parser and composer consume them in the host comparison.
The native runtime does not interpret this vocabulary yet. Unsupported source
operations are retained as ATen instead of silently changed to a fused kernel.

The host report records raw native versus ATen instance counts and projects
contiguous source-module regions for a stage-by-stage listing. Every native
compound operand interface is shown beside its independently derived FX
boundary values. Region names are descriptive: matching names do not prove
argument, numerical or kernel equivalence. Storage/layout, logits versus native
sampling, and absent native state/cache/MTP are explicit differences.

## Definition gaps

Original nearest schemas and named adapters are included in the graph manifest:

- GDN: gdn_prefill_qk16_v32_d128_k_last is nearest; the exact
  gdn_prefill_qk16_v48_d128_k_last Definition is missing. gdn_gva48_k_last
  records changed geometry, GVA replication/L2 normalization and state layout.
  The real exported recurrence remains ATen.
- RMSNorm: rmsnorm_h5120 is nearest. qwen_fp32_offset_weight_rmsnorm keeps
  the exported FP32 (1+weight), multiplication and final cast. Rounding the
  effective weight back to the Definition's BF16 input changes the operation;
  no equivalent fused Definition is claimed.
- Attention: gqa_paged_prefill_causal_h24_kv4_d128_ps1 is nearest; the exact
  gqa_ragged_prefill_causal_h24_kv4_d256 Definition is missing.
  dense_causal_gqa_head256 records the head-width/layout gap. Dense attention
  with the causal-mask input remains ATen.

All dimensions in these gap records are inferred from exported parameter
shapes. Named adapters document retained source computation or missing schema
adaptations; they do not introduce device code or claim new kernel support.

## CPU Trace reference adapters

`adapters.TraceAdapters` composes original downloaded Definition references;
it does not copy/rewrite their norm, attention or recurrence implementations.
It introduces no device code or native dispatch.

- `qwen_offset_rmsnorm` passes FP32 hidden/effective `1+weight` to the
  original h5120 reference, then performs the source output cast. This is an
  explicit widened reference ABI; the base BF16 kernel schema is unchanged.
- `grouped_causal_attention` uses h8/kv1/d256, partitioning query heads within
  each KV group and padding/cropping only heads. q24/kv4 and q24/kv2 each
  compose four stock calls. It is dense causal attention, not Flash's QSA.
- `gdn_gva48` composes two qk16/v32/d128 references: two V heads per Q/K,
  then the third duplicated/cropped. Source-normalized Q/K and k-last state
  are explicit. The original Definition computes FP32 sigmoid(b); source
  BF16 beta rounding and chunk/sequential accumulation are separate differences.

```bash
# Under tree.lock, with no QEMU guest; CPU only.
$P tools/arch/validate_adapters.py --definitions $A/flashinfer-trace \
  --output $A/trace-adapters-cpu.json
```

The fixed 128-token arithmetic check records differences against original
Transformers operations, including both source beta precisions and a BF16
effective-weight control. Numbers do not serve as acceptance gates. These are
CPU reference compositions, not evidence that native GPU kernels accept the
widened dtype ABI. Source ATen is retained until canonicalization and native
binding are implemented.

## Independent Flash graph

```bash
# Use the public config already downloaded under the lane's flash-hf directory.
$P tools/arch/arch.py export-flash --model $A/flash-hf --sequence 2 \
  --output $A/flash-independent-export
$P tools/arch/arch.py lower --bundle $A/flash-independent-export/bundle.json \
  --definitions $A/flashinfer-trace --output $A/flash-independent.bin
# Same tree.lock/no-guest requirement as all host commands above.
$B dump flash $A/reference-independent-flash 2
$B compare-independent $A/reference-independent-flash/flash.bin \
  $A/flash-independent.bin 48 2 $A/flash-independent-comparison.json
```

Flash exports one original decoder layer per kind and the real PLE layer,
final HC mixer and logits head. An original Qwen4ExpTextModel retains one
original indexed layer to export the model scaffold. The compiler selects its
actual FX prelude and live-out edges: stream repeat, causal mask and RoPE.
Those values persist across the 48 layers in the config. Direct layer input
aliases connect them by source dataflow; the PLE token input aliases the
original model's input_ids, as in the library forward. No repeat/mask/rotary
operation or operand signature is supplied by native architecture code.

The only external live tensor is token IDs. Weights and immutable model
buffers have their own roles from export signatures. Tensor extents and the
QSA symbols' original library bounds determine buffer capacities. Importing
the original model module registers its ModelOutput pytree before loading the
scaffold; no custom deserializer is added.

The host report keeps positional comparisons and also aligns same layer/name
regions by occurrence, recording both original indices. Shared/routed branches
can have a different source order. Missing native readbacks, expert-group
dispatch, JOIN and MTP stay native-only; source mask/rotary/logits or unfused
regions remain export-only. Name alignment does not establish interface or
kernel equivalence.

The default sequence2 QSA export covers the real tail path, not complete-block
pooling. A sequence8 library export fails at modeling_qwen4_exp.py:728 on the
data-dependent nonzero visibility count; the original failure is retained.
No visibility specialization, fabricated pooling node or replacement forward
is inserted. A longer independent pooled-QSA graph remains open.

Original Trace schemas accompany explicit gaps for GDN v48, grouped/shifted
RMSNorm h2560, QSA h24/kv2/d256, 512-expert IQ3_S MoE, HC and PLE. The original
library batched_mm path retains all experts/top-10 in BF16 on meta. It does not
prove native IQ3_S packing or execution. No device code is introduced.

Both independent generators produce JSON ATen vocabulary descriptors inside
MOSARC01. The native runtime has no interpreter for these descriptors yet;
this work does not replace its architecture or vocabulary implementation.

Sources: [torch.export](https://docs.pytorch.org/docs/stable/export),
[Trace Definitions](https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace),
[QSA source](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py).
Raw exports, downloads, logs and comparisons remain in the lane directory.
