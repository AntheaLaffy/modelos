# Original device programs

Original CUBINs and capture-derived Programs are model inputs, not alternate
runtime owner loops. `capture/` is the public build-time workflow for named
bootstrap inputs; runtime admission and execution live in `os/dev/gpu`.

The tools depend on retained original recordings, immutable producer metadata
and original CUDA workers. They never synthesize replacement GPU arithmetic.
Run `python3 -m unittest tests.test_native_boot_promotion tests.test_boot_hardware`
for the touched bootstrap publication/emission boundary. A fresh Rust capture
observer is still unfinished; these checks do not qualify physical replay.
