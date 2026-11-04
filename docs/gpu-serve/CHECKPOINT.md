# Public Linux checkpoint control

Qwen3-0.6B BF16; the same tuned production kernels and Rust/Linux control
library used in COLD.md. B1 128/1, text HTTP/SSE TCP including tokenizer and
detokenizer; the first token is gated against the independent original worker.
Public cuda-checkpoint 615.78.08 and unmodified CRIU 4.2.1 with its CUDA plugin
operate on the live process tree. Checkpoint files use the local disk tier,
with one image for three fresh restore guests. Image creation is untimed.

| Linux configuration | Checkpoint finding |
|---|---|
| Original libuv I/O configuration | CRIU rejects `anon_inode:[io_uring]` while collecting memory mappings; no restore-to-token number exists. The pre-checkpoint HTTP first token passes 1/1. |
| Guest `kernel.io_uring_disabled=2`, public semaphore link-remap and file-lock support | Public CUDA/CRIU dump succeeds. Cross-guest restore also requires private IPC tmpfs contents; the target now gives CRIU its own `/dev/shm` and `/tmp` to serialize. Restored-token qualification is pending. |

The [CRIU io_uring issue](https://github.com/checkpoint-restore/criu/issues/2131)
and the documented [Linux setting](https://docs.kernel.org/admin-guide/sysctl/kernel.html#io-uring-disabled)
explain this compatibility restriction. The setting applies only inside the
private guest and is also applied before restore. A failed public checkpoint
is not evidence of an OS speedup, and the factory-versus-image table alone
does not isolate the OS. No new ring-0 path trial is part of this control.
