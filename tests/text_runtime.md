# Text runtime service census

`python3 tests/text_runtime.py --output <retained-job-directory> --dry-run`
describes the check; omit `--dry-run` to compile and run it. `--prepare-only`
checks the actual compile/link without entering the tokenizer.

The host executable links the canonical production text staticlib, the actual
`os/platform/support.rs` and `os/memory/heap.rs`, unchanged musl string/math
objects and compiler support. It has no libc, dynamic loader or host allocator.
Linux is used only by the harness loader for file reads, backing mappings,
installing ELF TLS and exiting. Runtime std calls resolve to the role support.
The role's privileged abort/pause are intercepted to report and exit on a host.
The separate harness panic handler reports harness failures. No service success
is fabricated and no production support, TLS or heap source is rewritten.

The tokenizer is read from the selected boot Image's declared disk extent and
compared literally to its declared source, then retained as raw input. The
production API executes `Tokenizer::from_bytes`, encode and streaming decode
with final complete decode; the decoded text must equal the supplied bytes.
Each wrapped role-support/allocator invocation records its name and first
argument. The ELF undefined-symbol inventory is reported separately: unused
imports are not called-service evidence. Math/string primitives are original
musl implementations, not role stubs. Their calls are not traced recursively.

The first subprocess gets exactly 64 MiB for the role coalescing heap. If it
fails, a separately reported diagnostic subprocess gets 512 MiB by default,
to expose the remaining service path and its actual peak. It does not count as
a 64 MiB success. Peak live usable payload excludes allocator headers and
fragmentation; retained capacity and free payload at termination are separate.
The input and TLS mappings are outside that allocator and reported separately.
Each subprocess has a 1 GiB address-space and 180-second wall limit. Logs and
results stay in the supplied job directory. This is a host check, with no VM,
privileged TLS-register execution, model arithmetic or serving qualification.

## Retained first run

`/workspaces/modelos/jobs/text-runtime-services-r1/` holds both raw runs and
the full import inventory. The actual staticlib had 61 unresolved imports and
50 wrapped names. These are counts of symbols, not demonstrated requirements.

The 64 MiB subprocess exhausted the heap during `Tokenizer::from_bytes`: its
61,185,088 live usable payload bytes plus allocator metadata occupied the full
67,108,864-byte region, leaving zero free payload when a 64-byte allocation
failed. It did not reach encode. The separately labeled 512 MiB subprocess
completed initialization, encoded `Hello, world!` to `[9707, 11, 1879, 0]` and
decoded those four tokens to the exact original bytes. Peak live usable payload
was 118,634,768 bytes (113.139 MiB); ending live payload was 27,700,912 bytes.
The 11,422,654-byte Image tokenizer mapping and 256-byte TLS template are
separate. These are neither a 64 MiB success nor a total-memory peak including
heap metadata. The trace adds substantial overhead; times are not performance
results.

The successful path observed the allocator family (`malloc`, `free`, `calloc`,
`realloc`, `posix_memalign`) and `open64`, `__errno_location`,
`sched_getaffinity`, `pthread_key_create`, `pthread_setspecific`. The failing
path additionally reached `write`, `getenv` and fatal `abort`. No `syscall`
was observed. Native entropy is the existing upstream RDRAND backend; direct
or inlined calls within one staticlib member are outside linker wrapping
visibility. The host loader's TLS setup does not qualify privileged guest TLS.
The full import inventory remains relevant to linker admission, while only
the observed calls describe this particular tokenizer path.

If the remaining std surface is too large, wasm32 under a Rust no_std
interpreter is an alternative for the coordinator to assess; the C era used
wasm2c without native TLS. No alternative runtime is implemented by this check.
