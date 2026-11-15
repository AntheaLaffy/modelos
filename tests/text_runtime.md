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
