# DPS multi-sequence work (operator quote 55)

The accepted 740.884 tok/s B1 engine and its upstream checkout remain the
controls. This extension adds page-size-1, separate token-major K/V pools,
matching the layout witnessed in SGLang 0.5.23 by the kernels lane. The
request block table uses 32-bit page IDs; this is not a binary-compatible
SGLang CSR attention ABI. All outputs stay FP16 DPS, compared to CPU/FP32.

[Reference cases](reference.json) retain the five original short streams and
the established 128/128 case, then add an independently generated 64/1,
512/128 and 1024/128 case using CPU FP32 eager attention. Long prompts are
explicit token arrays made from repeated rain-context text followed by the
first original chat prompt; this is not a natural-language quality score.
The [model image](model.json) preserves every previously accepted FP16 weight
byte and appends 2048-position RoPE tables. The original model is untouched.
`serve/megakernel/batch-reference.py` reproduces these artifacts without GPU.

Each batch size checks all five 64-token streams in every sequence slot,
then a warm run and three timed complete outputs for every measured shape.
B1/B4/B16 fixed cohorts and in-flight admission/cancellation are separate
workloads. Cancellation must reach a quiescent GPU acknowledgement before
its pages are freed. A replacement request must reuse freed pages and all
remaining outputs/cancelled prefixes must match, with zero final owners.

The command ABI reserves the first 8192 bytes, including the established
L1 completion and timestamp area. Early smaller-prefix pilots are retained
as superseded controls; they are not used for native long-prompt claims.

Implementation and the matched OS gate are in progress. Final measurements,
full configuration, rejected controls and the identical-cubin comparison
will be added after their independent numerical gates complete.
