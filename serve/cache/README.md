# Prefix checkpoints

The exact-token compressed radix index stores complete saved checkpoint positions.
It borrows immutable keys until removal and uses caller-owned node storage, with no
hashes or token-length ceiling. Lookup with `prompt_length - 1` leaves the final
input row to compute when logits were not saved. It does not truncate a recurrent
Flash checkpoint to a shorter common prefix.

This module is metadata only. The provider must bind the model, tokenizer/layout,
adapter version and sharing scope, publish only after its save fence, and hold a
reader through restoration. Flash checkpoint bytes and positional plans live in
`serve/offload`; asynchronous Request restore belongs to `serve/core`. No serving
cache hit, long-context GPU execution or performance result follows from this index.

Focused CPU check: `python3 -m unittest tests.test_prefix_cache`.
