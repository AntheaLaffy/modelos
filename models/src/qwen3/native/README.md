# Original Qwen operator recipes

The native `model::Forward` and paged `paged_ops::Forward` describe complete
current-round operands for the selected original numerical backend. The model
Program compiler lowers them into the one GPU recorder. No kernel arithmetic,
allocation, upload, state publication or device owner lives here.

`workspace::WorkspaceLayout` and `paged_workspace::Layout` size caller-owned
scratch from the checked Image. The paged layout retains two distinct residual/normalized
versions and one temporary lifetime ordered by the original dependent kernel
chain. KV stays distinct per layer, with the library's existing split bounds. It constructs fresh
single-Request prefill/continuation/decode operands; actual metadata still uses
the one original serializer. Compute geometry comes from the actual device.

Dependencies are the Image's model view, original entry contracts and retained
mappings. Source identities and binary specialization limits remain explicit.
The matching Python source/export package stays in root `models/qwen3/native`.

Run `qwen_program actual_image_automatic_prefill128_decode1` through Cargo's
`models/Cargo.toml` test target and canonical Cargo directory. It follows actual
Image modules and owner/Commit code; device initialization, arithmetic and
fences are emulated, so it is not a new GPU parity or performance result.

The production paged kernel adapters have functional names: `linear`,
`paged_attention`, `paged_attention_stage`, `paged_kernels`, `embedding_norm`,
`qk_rope`, `residual_norm`, `group_copy`, `paged_metadata` and `greedy`.
`paged_ops` lowers the shared forward Ops to original paged entry arguments.
Original module origins and entry symbols stay unchanged.

`selection` holds the original matrix entry tables. The native library work
rule reads tile geometry from the same table as argument construction; the
paged adapters select original entries by semantic Op and current row count.
The Image still checks exact module/entry and argument resources. No numerical
recipe, split bound or kernel binary changes in this table consolidation.

`paged_workspace` reserves the complete Image row/batch envelope. Temporary
QKV/attention/MLP tensors may be overwritten only after the previous block's
consumers complete in the same linked Program. Normalized/residual inputs and
outputs use separate alternating banks; their producing kernel cannot overwrite
a version it is still reading. This is a lifetime/ownership plan, not a changed
kernel, reduced envelope, new allocator, or device timing claim. The actual-image
CPU fixture checks the two live versions, all separate KV layers, original
argument factories and a bounded emulated allocation; real fences/math still
require the failed-boundary GPU continuation.

The kept forward uses the original SGLang attention entries for both model
sizes. The unused FlashInfer launch/plan and sampling-counter copy factories
have been removed with their parameter-only tests. Original captures and
reference metadata remain records; they are not alternate runtime APIs.
