# Model object core

`src/objects.rs` is allocation-free Rust shared by the kernel service and a
Linux control. An Instance exclusively owns its Engine. Transports receive
session-bound, generation-checked Request handles, never arena addresses.
Admission reserves the complete image-declared host/device envelope. Output
completion and transport retirement are separate; uncertain device work is
quarantined rather than recycled. Engines implement load/reserve,
`run_batch(phase, work, outputs)`, release and unload. Batch size must reflect
the backend's actual ABI.

CPU contract checks (no GPU):

```sh
CARGO_TARGET_DIR=/tmp/modelos-core cargo test --manifest-path serve/core/Cargo.toml
```

The CPU engine is a deterministic contract fixture, not a model or performance
baseline. Retain/restore, prefix sharing, training Jobs/Tasks, device-reset
recovery and adversarial isolation are not implemented. No C1/C2 acceptance
follows from these tests. The first engine binding targets existing AlpinDale
prefill/decode without changing its kernels.
