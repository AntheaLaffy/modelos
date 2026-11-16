# tests

Integration tests: Rust tests that link the runtime and cross more than one
module, plus the Python fixtures the guest harness shares. A test that belongs
to one module lives beside it as `*_tests.rs`; this directory is for the ones
that need a whole Image, a linked library or a second module.

## What it is

- Rust integration tests: `native_image.rs`, `boot_catalogue.rs`,
  `flash_program.rs`, `gpu_execution.rs`, `gpu_rendezvous.rs`,
  `net.rs`, `qwen3.rs`, and the rest — each names its subject.
- `fixtures/` — inputs the tests share.
- `rust_runtime.py` — builds the OS library and the host/guest static
  libraries the Rust tests link.
- `cpu.py`, `idle.py`, `image.py` — guest-side fixtures the harness uses.
- `test_*.py` — harness tests over the job, capture and result paths.

## Public interface

`tests::rust_runtime.os_library(output, kernel=)` and
`tests::rust_runtime.native_library(...)` are what a fixture uses to link; the
integration test names are the rest of the interface.

## Depends on

Nothing under `tests/` is library code; the Rust tests link the crate
`rust_runtime.py` builds and the Python harness tests link `eval/`.

## Test

```sh
./modelos test unit                    # the OS library's own tests
cargo test --manifest-path os/Cargo.toml   # including the integration tests
```

A guest test needs QEMU/KVM and the prepared inputs; see
[getting started](../docs/getting-started.md).

`observe_logits_gdb.py` is an optional host-debugger helper for the existing
native-request guest. It reads the original operands after model retirement,
using the artifact's DWARF and actual Mapping/root. Its snapshot decoder in
`support/gpu_observation.py` creates no runtime mapping or device program.
Run its scoped CPU checks with `python3 -m unittest tests.test_gpu_observation`;
those checks do not qualify GPU arithmetic or physical page-table access.

The optional logits debugger reads the one native Qwen round record and its
retained workspace through actual artifact DWARF. Host factory inspection
checks this view after prefill/decode retirement; it is separate from reading
real GPU operands and does not qualify new numerical values.
