# Text component

## What it is

`modelos-production-text` uses the pinned upstream Hugging Face `tokenizers`,
serde and serde_json for encoding, streaming decoding and HTTP wire/SSE frames.
Its public interface is `mos_text_*`, consumed by `os/server/text_binding`.
Each Image supplies its tokenizer, name and binding key. Unbound slots stay
empty; extending the registry does not clone or leak unused tokenizers.
Previously live tokenizers remain retained while DecodeStreams borrow them.

## Public interface

`mos_text_*` entrypoints, consumed by `os/server/text_binding`.

## Depends on

The role links the staticlib through `./modelos build`. Its `freestanding`
feature uses getrandom0.3.4's existing CPUID-checked RDRAND backend, including
its hardware failure behavior, for both ahash and std's libc entropy call.
The normal host library keeps OS entropy. No tokenizer algorithm, vocabulary,
random algorithm or fixed seed is supplied by ModelOS.

The role's single `os/memory/heap` obtains backing only through original
ObjectMemory. Initial capacity follows the tokenizer's input bytes; allocation
pressure adds retained RAM Objects. Freed payloads coalesce within each Object,
never across distinct Objects. There is no independent text-memory ceiling.
The serialized serving core owns this std component and its private ELF TLS.
Normal activation/error receipts report retained Object and free payload bytes.

The standalone `os/server/text/build.sh` uses the same build leases and sole
`/workspaces/core/mtp-build` output. It builds the host `libmodelos-text.so`
and role `text-aot.a`; the canonical builder links the role image.

## Test

CPU checks do not qualify guest initialization or model arithmetic. The unified
`./modelos test boot --mode native-request` supplies the actual first request.
Upstream [tokenizers](https://github.com/huggingface/tokenizers) retains its license.

```sh
CARGO_TARGET_DIR=/workspaces/core/mtp-build/cargo cargo test --manifest-path os/Cargo.toml --lib memory::heap::tests
RUSTFLAGS='--cfg getrandom_backend="rdrand"' CARGO_TARGET_DIR=/workspaces/core/mtp-build/cargo cargo test --manifest-path os/server/text/Cargo.toml --features freestanding --lib entropy::tests
```
