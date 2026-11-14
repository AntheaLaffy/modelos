# Host ABI support

image_host.rs links the actual Rust Image implementation into C and Python
protocol fixtures. It supplies no alternate decoder, allocator or GPU math.
The shim lives under support so Cargo does not run a second copy of the core
unit tests as an integration target.
