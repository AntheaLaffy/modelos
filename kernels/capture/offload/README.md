# Original-engine capture and linking

These offline modules are part of `modelos capture`. `context_capture` and
`capture_requests` run the original engine using an explicitly supplied
published observer. `capture_state`, `capture_program` and `capture_frames`
recover named allocations, publication order and original command bytes.
Recorded CPU stores and inline QMD framing use `recording/decode.py`.

`link_programs` relocates typed QMD-v5 chain links and PCAS/inline-QMD addresses
in Python. Kernel payloads, arguments and counter bytes remain unchanged.
QMD-free transport publications remain explicit external dependencies.

`source_annotations` binds observed host-writer ranges in the original source;
`source_layout` describes the original Q8 observation ABI. The former observer
compiler's executable-ownership source was removed with the C runtime, so that
dead compiler is deleted. Existing published observers and all raw captures
remain. Rebuilding a fresh observer is not qualified here.

Run `python3 -m unittest discover -s kernels/capture/offload -p 'test_*.py'`.
These CPU parser/linker checks establish no capture completeness, GPU replay,
model output agreement or performance result.
