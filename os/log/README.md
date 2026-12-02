# Runtime diagnostics

`log` is the one owner-core serial, formatting and deferred-ring interface.
`write_byte`/`write_str` use the original polled UART; `put`/`put_hex` format into
caller storage; `ring::record` retains diagnostic lines while the serving pass
advances one ready UART batch, including between requests. Request retirement
does not wait for the port. Direct output and a full deferred ring still flush
preceding bytes in order. Overflow drops whole lines and retains its count.

Dependencies are core atomics and the actual UART port. No clock, allocator,
model policy or second output implementation lives here. The boot envelope
re-exports these same functions for its existing callers. Retain single-writer
ownership when recording or flushing; no runtime lock or timing policy is added.

Run `cargo test --lib log::tests` through `os/Cargo.toml`, with the canonical
Cargo target. These tests never touch the physical UART. A real guest receipt
is needed to qualify serial output, independently of CPU formatting checks.
