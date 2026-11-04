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
preparation for the ring-0 gateway, not a serving result. Kernel memory/table
adapters, FPU/stack context and direct HTTP/SSE transport remain to be connected.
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
