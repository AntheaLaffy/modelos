# Hybrid Qwen architecture

The module composes original SGLang, PyTorch, FlashInfer and cuBLAS entries
through the common `KernelBinding`/`Sequence`. Leaf builders borrow actual
`MappedRange`s; callers retain their owners, exclude conflicting aliases and
publish state at the common completion fence. GPU arithmetic stays in the
original binaries.

`image::Schema` interprets the model's opaque `modelos.qwen3_5` Image input:
scalar/strided tensor views, shared physical extents, hybrid layer kinds,
Gated DeltaNet dimensions and original FP4/FP8 shape templates. The common
native directory carries byte extents and original modules. The model owns
all arithmetic dtype, packing and specialization facts. Its source producer
is `models/qwen3_5/image.py`, using the same native v3 header, descriptor,
binding and module loader as the existing Qwen path.

The current constructors and Image metadata have CPU source comparisons.
Complete architecture composition, activation and native inference remain
under implementation; Image publication alone establishes none of those.
