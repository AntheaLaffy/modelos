# Production CPU text component

One Rust crate, `modelos-production-text`, and nothing between it and its two
callers. Its `#[no_mangle]` entries (`mos_text_*`) are the component's whole
API: a host loads `libmodelos-text.so` with `dlopen`, and the role image links
`text-aot.a`, which is the same crate compiled as a staticlib.

`build.sh` builds both from the current sources into the Workspace's sole build
directory, `/workspaces/core/mtp-build`, under the same two build leases
(`.build.lock` and the directory lock) that `tools/build.py` takes:

```sh
os/server/text/build.sh
# built /workspaces/core/mtp-build/text/libmodelos-text.so and text-aot.a
```

It takes no output-directory argument. There is no Wasm step, no WABT, no
generated C, and no `bridge.h`.

The role staticlib enables `freestanding` and the pinned getrandom crate's
upstream `rdrand` backend. Its existing CPUID/self-test and hardware failure
checks supply both ahash and std's libc entropy entry; no Linux entropy syscall
is assumed. The normal host library uses its OS backend. A hardware refusal
remains an error, never a fixed seed. The focused CPU check is:

```sh
RUSTFLAGS='--cfg getrandom_backend="rdrand"' CARGO_TARGET_DIR=/workspaces/core/mtp-build/cargo \
  cargo test --manifest-path os/server/text/Cargo.toml --features freestanding --lib entropy::tests
```

This verifies host hardware fill and ABI bounds, not guest initialization or
model arithmetic. The next original native-request guest supplies that receipt.


## What the component does

Hugging Face `tokenizers` 0.23.2 supplies the BPE encoder and the streaming
and full decoder; the model's `tokenizer.json` is an input asset passed to
`mos_text_init`. The algorithm and vocabulary are the upstream ones, unedited.

Each Image brings its own tokenizer part, so one process can serve more than
one. `mos_text_init` takes a `binding` number and stores that Image's
tokenizer under it; every other call takes the same number and uses it. A
Request remembers the binding it was opened with, so a decode uses the
tokenizer that encoded it even after another Image binds. A rebind of one
binding replaces only that slot, and the previous tokenizer stays allocated
because an open `DecodeStream` borrows it for `'static`. The Image carries two
bindings today, numbered 1 and 2.

The entry points, in the order a caller uses them:

| Call | Purpose |
| --- | --- |
| `mos_text_alloc` / `mos_text_free` | a buffer the component may read and write |
| `mos_text_init(json, bytes, slots, binding)` | bind one Image's tokenizer part |
| `mos_text_encode(text, output, capacity, binding)` | encode one prompt, returning the wire result |
| `mos_text_reset(slot, binding)` | open a fresh Request in a slot, decoding with that binding |
| `mos_text_step` | advance the owner: adopt fenced encoder rows, serialize events |
| `mos_text_http_prepare` / `mos_text_step` | turn bytes into a Request's first events |
| `mos_text_http_available` | whether a prepared Request is waiting to be adopted |
| `mos_text_http_adopt` | adopt a prepared Request into the owner's state |
| `mos_text_http_event` | one SSE event for the next token |
| `mos_text_http_drop` | drop a Request explicitly and release its decoder |
| `mos_text_http_image` | which binding serves a request body, from its model name |
| `mos_text_live` | how many Requests the owner holds |
| `mos_text_profile` | encoder and owner totals, read and reset |

`mos_text_http_event` borrows the Request's accumulated IDs and text and
writes through a `Cursor` backed by the caller's bounded buffer, so a token
serializes no intermediate JSON value and allocates no `Vec`. Cumulative
per-token snapshots, terminal length and abort reasons, JSON escaping, and the
explicit drop are the protocol. A capacity error is returned before any failed
result is copied.

`mos_text_live` and `mos_text_profile` may be read once the encoder and
network Ops are fenced. Closing the component refuses while a Request is live;
`mos_text_http_drop` after terminal network cleanup is what permits retirement.
The encoder and owner totals are separate figures, not an exclusive
decomposition of one pipeline.

`getrandom` is routed to the envelope's `mos_random_fill`, so the component
carries no OS entropy dependency on either target.

## Why this is its own package, not a module of `modelos-core`

`os/Cargo.toml` is `#![no_std]` and has no allocator: every buffer in the
runtime is an object the caller charged. This component is the opposite - it
holds `String`, `Vec`, a `Mutex` and a `OnceLock`, on `std`, with
`tokenizers` 0.23.2 (78 crates) behind it. Making it a module would either put
`std` and its allocator in every kernel link or need a feature that no kernel
build sets, and the second is a package boundary spelled as `cfg`.

It is also built twice over a different profile: `cdylib` for the host's
`dlopen`, `staticlib` for the Image. Its `mos_text_*` entries are that
package's whole API and nothing in `os/` calls them.

## What is historical

The old Linux-task and socket bindings, the standalone linker, and the frozen
AOT object lived under `experiments/pre-one-system/serve/cpu-text/`, which has
been deleted. The qualification that ran there is recorded in `results/` and
stands as recorded; neither path is a current ModelOS installation. Only the
canonical build links the role image.

Upstream code keeps its licenses and attribution:
[Hugging Face tokenizers](https://github.com/huggingface/tokenizers).