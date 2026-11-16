# Original Qwen operator recipes

The native `model::Forward` and paged `vllm_forward::Forward` describe complete
current-round operands for the selected original numerical backend. The model
Program compiler lowers them into the one GPU recorder. No kernel arithmetic,
allocation, upload, state publication or device owner lives here.

`workspace::WorkspaceLayout` and `paged_workspace::Layout` size caller-owned
scratch from the checked Image. The paged layout retains separate original
layer lifetimes and the library's existing split bounds. It constructs fresh
single-Request prefill/continuation/decode operands; actual metadata still uses
the one original serializer. Compute geometry comes from the actual device.

Dependencies are the Image's model view, original entry contracts and retained
mappings. Source identities and binary specialization limits remain explicit.
The matching Python source/export package stays in root `models/qwen3/native`.

Run `qwen_program actual_image_automatic_prefill128_decode1` through Cargo's
`os/Cargo.toml` test target and canonical Cargo directory. It follows actual
Image modules and owner/Commit code; device initialization, arithmetic and
fences are emulated, so it is not a new GPU parity or performance result.
