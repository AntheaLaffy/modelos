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

## Flash export

export-flash still exports the original library GDN, indexed-attention, PLE,
embedding, final HC mixer and head from a local HF config. Use the library's
batched_mm experts, retaining all 512 experts and top-10 routing on meta.
Independent Flash lowering follows the Q27 comparison; no ABI-copying Flash
lowerer remains.

The sequence2 QSA export covers the tail, not complete-block pooling.
A sequence8 export fails at modeling_qwen4_exp.py:728 on the data-dependent
nonzero visibility count. No mask specialization or replacement implementation
is inserted. HC/PLE/QSA/IQ3_S also lack exact Trace Definitions in this dataset.

Sources: [torch.export](https://docs.pytorch.org/docs/stable/export),
[Trace Definitions](https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace),
[QSA source](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py).
Raw exports, downloads, logs and comparisons remain in the lane directory.
