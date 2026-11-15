# Original Qwen operators

This module describes the selected original Qwen kernels and composes their
arguments. `model::Forward` is the native forward interface; `vllm_forward` and
`vllm_output` compose the retained 8B numerical variant. Original specialization
bounds remain explicit. No device code or replacement mathematics is defined.

`metadata::Metadata` writes the native token/position/causal ABI from owned
known prompts and generation-matched Memory reservations. Its KvAssignment
borrows the real pool Mapping and existing logical slots: it does not allocate,
initialize or Commit KV. `KvAssignment::from_memory` borrows an actual
KvReservation pin, checks Object generation and every logical slot, and refuses
pending writers/stale consumed positions. The external integer-slot constructor
is removed; Engine borrows only its admitted Memory reservations. Validation
precedes private output mutation. Physical initialization and prefix restoration
remain explicit unsafe provider obligations, not metadata-derived receipts.
`vllm_metadata::Metadata` is the one paged FA2 metadata serializer. Engine's
VllmInputs adapts these same reservations and owned prompts to that existing
interface; its charged page/sequence/layer records are CPU preparation data,
not a second codec, allocation loop or compiled Request/layer limit.

Dependencies are the public Image/Model binding, shared Work/identity values
and the one GPU recorder. Engine owns resource preparation, posting, drainage
and publication. CPU fixtures of original module ABI, metadata, requests and
commands run with `qwen_native_program`, `qwen_program` and `qwen_metadata`
Cargo targets in `os/Cargo.toml`, using the sole mtp-build/cargo directory.
Physical input initialization, device execution and serving still need their
actual fences and call-site receipts; CPU fixtures do not qualify them.
