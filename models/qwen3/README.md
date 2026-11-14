# Qwen3 architecture

The public adapter in mod.rs checks the architecture's named tensors and
rotary storage against the admitted Image geometry. Both retained numerical
Program variants use this same adapter. It allocates no storage and performs
no device work. Generic directory bounds and wire parsing belong to os/image.

qwen3.h is the current Linux owner ABI. The existing native descriptor CPU
contract in tests/test_native_descriptor.py checks actual retained 0.6B/8B
manifests through the Rust adapter and C caller. Composition and the remaining
native owner move here as they join the shared engine.


`producer.py` is the checkpoint-packing interface. It owns Qwen3's tensor
groups, geometry checks, sharded Q/K/V and gate/up ordering, and literal BF16
byte packing. Dimensions come from checkpoint configuration; placement stays
with the runtime. The former `serve/image/native_model.py` is removed.
Its three existing packing checks now live beside it in `test_producer.py`.
Strict JSON and source labels are shared through `serve.image.metadata`.
