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

`cpu_layers_audit` reads raw headers and proves whether each layer's operands
were published before shared-buffer reuse. In the retained matrix recording,
all 141 non-final layer instances lack such publications; the three final
layers have their existing window fences. This is a coverage observation,
not an every-layer reference.

For the missing versions, `eval.strata.cpu_capture` selects an optional
`cpu_layers` observation through the existing offload GPU queue. It uses the
unchanged annotated engine and an explicitly published observer. GDB binds
literal exported function entries after DSO loading and reads input, router
IDs/weights, original placement and CPU results at dispatch phase 1, before
return and next-layer reuse. `cpu_layers_request` uses the retained request
and engine arguments; `cpu_layers_gdb` supplies the debugger-side observer.
No original function is called by the debugger, no operand/result is changed,
and no new recorder, C/C++ wrapper or numerical implementation is compiled.
The program's genuine SIGTRAP write-watch events are forwarded individually;
globally passing SIGTRAP would also pass debugger/loader traps. Source, host
debugger tools, original engine and observer are read-only shares of their
canonical paths; the existing boot base and model disk are reused. These are
untimed references; subsequent ModelOS layer checks run in no-GPU guests.

`cpu_layers_request`/`cpu_layers_gdb` are the one read-only original-engine
CPU-layer observation path, orchestrated by `eval/strata/cpu_capture.py`. The
legacy ModelOS guest debugger calculator and its diagnostic allocation C ABI
have been removed; their historical numerical/AP receipts remain evidence.
Current ModelOS execution uses the production CpuQueue through the model Step.

Context capture defaults to Strata `--prefill auto` and one slot. An explicit
`prefill` or `slots` input retains the corresponding original engine choice.
The queued adapter shares the checkout, published engine and observer read-only;
only request bytes are copied as evidence. It boots the canonical build
`arch/x86/boot/bzImage` and `init.cpio.gz` under the existing build leases.
Those must be the Linux capture kernel and matching modules/initrd from the
one source/build; the serving role is rebuilt afterward in that same output.
No capture or automatic-chunk qualification follows from this host preparation.
