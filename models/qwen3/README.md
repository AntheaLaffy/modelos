# Qwen3 architecture

The public adapter in mod.rs checks the architecture's named tensors and
rotary storage against the admitted Image geometry. Both retained numerical
Program variants use this same adapter. It allocates no storage and performs
no device work. Generic directory bounds and wire parsing belong to os/image.

qwen3.h is the current Linux owner ABI. The existing native descriptor CPU
contract in tests/test_native_descriptor.py checks actual retained 0.6B/8B
manifests through the Rust adapter and C caller. Composition and the remaining
native owner move here as they join the shared engine.
