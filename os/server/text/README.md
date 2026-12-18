# Production text component

This crate uses the pinned upstream Hugging Face `tokenizers` and serde for
request encoding, incremental decoding and SSE framing. Its one public
interface is `mos_text_*`, consumed by `os/server/text_binding`. The role
supplies its existing std services and one Memory heap over charged, pinned
Object-backed regions. No tokenizer algorithm is authored here.

The existing Image-binding table shares one upstream tokenizer for inputs
with identical bytes. Input ownership is retained independently of the FFI
caller's buffer. Every Request retains the exact
tokenizer its stream opened with, including across a rebind. Registering a
binding establishes initial decoder credit. The serving owner's connection-table
reservation grows that same table through `mos_text_http_reserve`, before more
JSON bodies are prepared. Allocation refusal retains the old logical credit;
growth never truncates other bindings' live decoder slots.
The token event at the output budget decodes the complete IDs and serializes
the final frame once. Earlier tokens use the upstream incremental stream;
abort events consume no token. Render retries retain the same finish reason.
Streaming stop searches scan only un-emitted text, including withheld prefixes,
so already-published output is not searched again for each token.
Chat messages with non-null `function_call` are refused before transcript
encoding. Tool declarations, assistant `tool_calls` and `tool` messages use the Qwen ChatML
`<tools>`, `<tool_call>` and `<tool_response>` forms; generated `<tool_call>` blocks are held back from `content`
(including split opening-tag prefixes) and returned as `tool_calls` with the terminal frame.
Thinking is enabled by `enable_thinking: true` at the top level or in `chat_template_kwargs` (the latter wins when both are present).
`preserve_thinking: true`, likewise, re-emits non-empty assistant `reasoning_content` of earlier turns inside `<think>` blocks.
An explicit `tool_choice: "none"` also accepts omitted or empty tool declarations.
There is no data digest, second tokenizer cache or diagnostic export.

A distinct tokenizer still parses synchronously. Sharing removes repeated
cold parsing of identical parts; it does not qualify arbitrary cold
initialization alongside a serving model.

The canonical `./modelos build` links this crate's freestanding staticlib into
the sole role runtime. CPU ownership and entropy checks use the same crate:

```sh
RUSTFLAGS='--cfg getrandom_backend="rdrand"' \
CARGO_TARGET_DIR=/workspaces/core/mtp-build/cargo \
cargo test --locked --release --target=x86_64-unknown-linux-gnu \
  --manifest-path os/server/text/Cargo.toml --features freestanding --lib
```

`tests/text_runtime.py` checks the real tokenizer and role services without
host libc. Host checks establish neither guest initialization nor model
arithmetic; the existing `modelos test boot --mode native-request` does that.
