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

The capture root is the existing `stock_root`, exported read-only, and the
workspace export supplies the original Strata installation directly. The
retired packaged runtime is not required. `kernel/capture-init` is the initrd
entry point for the canonical baseline Linux config, whose 9p, virtio, ext4
and DRM drivers are built in. Install Linux and the matching original NVIDIA
modules with Kbuild's `modules_install` into the build's `init-root`, using
the existing stock root's `usr/sbin/depmod`. The original BusyBox applets and
NVIDIA firmware are initrd inputs; the exported root needs an empty `out`
mount point. Install that entry point as `init` and archive the staging root
with the existing `cpio --null -o -H newc | gzip -n -1` packaging into the
canonical `init.cpio.gz`. No source tree or userspace root is copied.

The capture input's optional `memory_mib` sets its diagnostic guest RAM
(default 32768). The existing launcher and job supervisor use the same count.
This leaves the original engine's `auto` chunk selection unchanged and does
not change any serving benchmark configuration.

Prefill observation additionally needs `MODELOS_STRATA_CAPTURE_PREFILL=1`
and the observer's `modelos_strata_prefill_select` and
`modelos_strata_prefill_boundary` exports. The worker sets that original
flag and records the observer path. A successful request without prefill
transactions supplies window evidence only. `observer-prefill.patch` adds
the existing segmented observer's prefill hooks, unchanged, to the selected
row observer. It changes neither numerical code nor the recording format.
Rebuild the selected observer in its existing output with its original
NVIDIA include paths and retained `uvm-sizes.h`/`alloc-sizes.h` inputs; no
header generator or new interposition implementation is needed.
The same patch removes the selected observer's historical 8 GiB byte cap:
it cut off a wide prompt's checkpoint despite successful prefill boundary
publication. The existing output writer still reports real I/O failures;
there is no replacement byte threshold. Partial recordings remain evidence.
It also carries the segmented observer's existing private-page handling:
changed non-file-backed pages are serialized as payload. Only an unobserved
change invalidating a file-backed reference stops that path. The earlier row
observer stopped on a non-file-backed page even though it could record the
changed bytes directly.

`output_tokens` sets the diagnostic request's output budget (default 128);
the queued adapter passes it to the original generator unchanged. A completed
bootstrap is written before the main request starts, so a later failure
retains that result. A 64-token capture matches the existing ModelOS
functional check's output length while keeping the whole real-agent prompt.

The observer's fixed instruction-store journal reuses retired slots. Its
original record layout and in-flight capacity stay the same; separate
completion sequences distinguish successive uses of a slot. This removes
the historical lifetime limit that exited after 524,288 stores even when
the writer had already flushed them. The host fault/trap regression writes
two pages concurrently across multiple wraps and reads the resulting store
records with the existing decoder; it uses no CUDA or GPU.

`capture_frames --transfers FILE` accepts explicit producer declarations of
input moves supplied by the caller. The JSON array names each `publication`
and its source, destination and byte count. The frame retains the declaration,
original commands, completion and journal writes; the linker keeps it as an
external dependency instead of importing private driver control QMDs as model
compute. This does not classify transfers from instruction bytes. Undeclared
publications follow the original descriptor recovery. Flash's MTP graph already
copies residual rows into the declared `Rin_` input before its captured work;
the same-source input ports and original copy call identify that dependency.
