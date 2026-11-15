# os/server

The HTTP/SSE server inside the Image: connection storage, head parsing, body
decoding, admission into an Instance, and the text path.

## Public interface

`server/mod.rs` exports `http` (request line and head, `Route`, `BODY_BYTES`),
`body` (`Request`, `decode`, `decode_words`, `align`, `MAX_REQUESTS`,
`MAGIC`, `VERSION`), `serve` (`Transport`, `accept`, `read`, `admit_body`,
`frame`), `admit` (`admit`), and `event` (the SSE frames a Step's completion
publishes).

- `serve::Transport` is the one seam to the network. The kernel build's
  implementation is `platform::net` over the NIC ABI; a test supplies its own,
  so the same admission runs in both.
- `body::decode` reads a body as words; a body follows a variable-length head,
  so it is **not** word-aligned and `body::align` copies it into caller words
  first. Both entry points stay.
- `admit(instance, session, now, requests, handles)` maps each decoded Request
  through `sched::admit` to `Instance::admit`, reporting the index of the one
  that was refused and keeping the ones already admitted.

## Depends on

`os::engine` (Instance, `sched`), `os::platform::net` (kernel build only).

## Test

```sh
cargo test --lib --manifest-path os/Cargo.toml server::
```
