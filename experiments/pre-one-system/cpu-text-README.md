# Historical CPU text preparation notes

Superseded by serve/cpu-text/README.md and the canonical ./modelos build.
The following notes retain their original experiment boundary and paths; they
do not describe the current image or qualify a later component build.

# Production CPU text component

This reuses Hugging Face `tokenizers` **0.23.2**, the version installed with the
SGLang service, including its existing BPE encoder and `DecodeStream`. No
tokenizer algorithm, vocabulary or GPU kernel is written here. The model's
existing `tokenizer.json` is an input asset, not generated or checked into Git.

The small Rust ABI adapter builds to Wasm, then WABT **1.0.36** compiles it to
native C. This removes dependence on userspace TLS and OS services from the
production algorithm. The generated object references only memcpy/move/set,
the WABT memory/table/trap adapters and one host entropy callback. C99 disables
WABT's native TLS; explicit memory bounds replace signal handlers and its
segment-base optimization is disabled. The tokenizer is one serialized owner.
The host supplies entropy; it is not a fixed substitute for random initialization.
HF's pure-Rust regex feature supports this target. Both the ordinary Rust build
and the AOT C build reproduce all input IDs and final streaming decoded text
for the existing 240-prompt, 29958-output-token service oracle.

Those are **CPU-only functional counts, without TCP or GPU timing**. This is
preparation for the ring-0 gateway, not a serving result. The kernel memory/table adapters, FPU/stack context and direct HTTP/SSE
transport are implemented and awaiting the GPU-backed TCP milestone.
The Linux control must use the same component before attributing any improvement
to the OS.

```sh
bash serve/cpu-text/build.sh /workspaces/serve/text-build
```

The build uses the Workspace Rust source, clang, WABT and the locked Cargo
dependencies. All caches and generated C/Wasm/objects stay under `/workspaces`.
`libmodelos-text.so` is the CPU control artifact; `bridge.h` is the host API.
`mos_text_reset` starts a request's production stream decoder and the final step
reconciles it with the same production full decoder, including incomplete UTF-8.
No new verification suite or GPU recording is introduced.

Upstream algorithms and generated/runtime code retain their Apache-2.0
attribution: [Hugging Face tokenizers](https://github.com/huggingface/tokenizers)
and [WABT](https://github.com/WebAssembly/wabt/tree/1.0.36/wasm2c).


`http-service.c` is shared with the stock-Linux control. It accepts the existing
SGLang HTTP/SSE client, uses the same production tokenizer/decoder and JSON
library, and forwards model work through the unchanged Rust binary TCP service
on loopback. Kernel handlers run on CPU 1; GPU scheduling remains on CPU 0.
The native component uses preallocated linear memory and a dedicated stack;
Linux uses the same AOT algorithm with ordinary allocation, pinned handlers and
busy-poll-capable sockets. The initial adapter still includes a loopback TCP
hop; it does not claim a copy-free or one-doorbell request path.

Build the kernel object with `link-kernel.sh`, freeze it and the shared library
in a run-owned runtime directory, then set `MODELOS_TEXT_RUNTIME` while building
or rebuilding an image. The image binds the existing model tokenizer asset at
a reserved guest RAM address. Its runner routes the timed HTTP/SSE client
directly to the guest and checks the original IDs and final text. GPU recording
and kernel code are unchanged. The frozen runtime avoids mixing a queued image
with a later CPU-component build. The Linux compiler control links the same
component and requires a separately forwarded HTTP port.

The native gateway listens on guest port 8000. The compiler guest's existing
SGLang HTTP process keeps that port, so the same-component Linux gateway uses
8001; the same benchmark client reaches each through its explicit host forward.
Both forward to their unchanged Rust binary service on 7373.

HTTP request IDs remain owned through terminal SSE publication. Only the HTTP
owner's final cleanup releases the text slot; terminal serialization does not.
`http-lifetime.py LIBRARY TOKENIZER_JSON` exercises the terminal/write/cleanup
interleaving against the actual production AOT library with one slot. This is
a CPU-only lifetime regression, not a GPU serving or throughput result.

`owner-platform.c` is the M1 direct-call platform. One owner switches to the
existing reserved text stack and enters the same AOT algorithm, without a text
mutex, HTTP workers or a socket backend. `serve/core/http-owner.c` owns bounded
HTTP framing, per-request raw token queues and partial TCP writes through
`serve/net/net.h`. A terminal text slot is dropped exactly once after its SSE
is copied to TCP; a lost connection waits for its GPU fence before release.
Owner builds may link tokenizer-kernel.o, bridge-kernel.o and kernel-runtime.o
without the historical blocking http-kernel.o; the production tokenizer and
serde_json algorithms stay unchanged. These changes are pre-M5 diagnostics.
