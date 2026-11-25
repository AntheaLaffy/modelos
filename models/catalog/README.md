# Catalogue

One TOML per model, and the one place a model's identity is stated. A row says
what to boot: the `name` a request may ask for, the `key` the Image carries,
the `architecture` whose Step graph composes it, and the `source` checkpoint
it was built from.

`[serving]` says what the runtime may shape: `batch` Requests per body,
`context` tokens, the `kv_tokens` the KV Objects hold, and the `prefill_rows`
one prompt Step takes. These are inputs to placement, not defaults a model
inherits from another.

A build reads the catalogue to name its Images; nothing at run time selects a
model by name except a request that must agree with the Image it reached
(`mos_text_http_image`, whose names come from the bound Images).

`flash.toml` is the Flash architecture's row; `qwen3-0.6b.toml` and
`qwen3-8b.toml` are the two dense Qwen3 models; `qwen3guard-gen-0.6b.toml` and
`qwen3guard-gen-8b.toml` are full-weight public fine-tunes of them, RQ1's
distinct model weights.
