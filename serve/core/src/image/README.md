# Model Image metadata and activation

../image.rs admits native model directories and owns bounded reads.
layout.rs derives private storage from admitted model geometry. flash.rs and
tensors.rs admit immutable Flash identity, original Program banks and exact
Tensor/control initialization sources. Wire references are directory offsets;
published pointers borrow the original immutable Image RAM.

activation.rs sequences raw-directory discovery, Program loading, Tensor
initialization, provider binding and the initialized state fence. loader.rs
owns the underlying source borrow, disk binding, charged metadata and Tensor
lifetime. Pending or unknown fences retain all affected owners. Retirement
hides public views before releasing storage and consumes each borrow once.

The C headers in ../../ expose the current Linux/provider boundary. Port
tables carry ABI sizes and callbacks, not model geometry. The existing Tensor
component remains behind that boundary; its pin and fence contract is shared
with checkpoint operations.

Rust unit tests sit beside their code. ../../tests/test_image_loader.py and
../../../image/test_flash_descriptor.py exercise actual Rust admission and
lifetime APIs with explicit host fences. They do not qualify GPU arithmetic
or reference-model output.
