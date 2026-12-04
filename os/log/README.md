# Runtime diagnostics

`log` is the one owner-core serial, formatting and deferred-ring interface.
`write_byte`/`write_str` use the original polled UART; `put`/`put_hex` format into
caller storage; `ring::record` retains diagnostic lines while the serving pass
advances one ready UART batch, including between requests. Request retirement
does not wait for the port. Direct output and a full deferred ring still flush
preceding bytes in order. Overflow drops whole lines and retains its count.

The existing Cargo `trace` feature enables per-round `ROLE_ROUND_PROFILE`
and per-row `TRACE_REQUEST` records through this same ring and UART. Both carry
`instance`/`step`; request rows carry the admitted session/request and actual
position/row count. Fields are hexadecimal. The widest profile is 290 bytes
including newline, within the 320-byte formatter buffer. Trace recording uses
the same deferred ring and bounded UART drain as admission records. Recording
fault packets and Step object tables never synchronously flushes the UART; whole-line overflow
retains the ring's dropped count, and rare/direct output keeps its existing
ordered flush. The feature remains off by default.

Dependencies are core atomics and the actual UART port. No clock, allocator,
model policy or second output implementation lives here. The boot envelope
re-exports these same functions for its existing callers. Retain single-writer
ownership when recording or flushing; no runtime lock or timing policy is added.

Run `cargo test --lib log::tests` through `os/Cargo.toml`, with the canonical
Cargo target. These tests never touch the physical UART. A real guest receipt
is needed to qualify serial output, independently of CPU formatting checks.
