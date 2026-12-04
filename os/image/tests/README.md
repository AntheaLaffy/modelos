# Host ABI support

image_host.rs links the actual Rust Image implementation into C and Python
protocol fixtures. It supplies no alternate decoder, allocator or GPU math.
The shim lives outside the core Cargo crate so Cargo does not run a second copy of the Image
unit tests as an integration target.

Native Rust fixtures serialize current directory metadata from the retained
Image manifest and read its original banks. They use `Directory` and
`NativeDirectory`; `InputHeader` is only for explicit capture/preview inputs.
