# Public Linux checkpoint control

**Historical diagnostics.** These measurements predate the frozen plan-v2 setup and quiet-host protocol. They guide work and must all be rerun through `serve/eval/guest.py`; they are not final evaluation tables.

Qwen3-0.6B BF16; the same tuned production kernels and Rust/Linux control
library used in COLD.md. B1 128/1, text HTTP/SSE TCP including tokenizer and
detokenizer; the first token is gated against the independent original worker.
Public cuda-checkpoint 615.78.08 and unmodified CRIU 4.2.1 with its CUDA plugin
operate on the live process tree. Checkpoint files use the local disk tier,
with one image for three fresh restore guests. Image creation is untimed.

| Linux configuration | Checkpoint finding |
|---|---|
| Original libuv I/O configuration | CRIU rejects `anon_inode:[io_uring]` while collecting memory mappings; no restore-to-token number exists. The pre-checkpoint HTTP first token passes 1/1. |
| Guest `kernel.io_uring_disabled=2`, public semaphore link-remap and file-lock support, private IPC tmpfs | Public CUDA/CRIU dump and three fresh-guest restores pass; all three restored HTTP first tokens match exactly. |

The [CRIU io_uring issue](https://github.com/checkpoint-restore/criu/issues/2131)
and the documented [Linux setting](https://docs.kernel.org/admin-guide/sysctl/kernel.html#io-uring-disabled)
explain this compatibility restriction. The setting applies only inside the
private guest and is also applied before restore. A failed public checkpoint
is not evidence of an OS speedup, and the factory-versus-image table alone
does not isolate the OS. No new ring-0 path trial is part of this control.

| Cold artifact pages, guest Popen → first exact HTTP/SSE token | Median seconds [min–max] | First-token gate |
|---|---:|---:|
| ModelOS ahead-of-time image restore (COLD.md) | 10.133 [9.986–10.827] | 3/3 |
| Same-kernel Rust/Linux, public CUDA/CRIU restore | 22.026 [21.661–22.457] | 3/3 |
| Same-kernel Rust/Linux, graph factory (COLD.md) | 37.751 [37.676–42.902] | 3/3 |
| Stock SGLang, graph factory (COLD.md) | 64.057 [63.226–64.911] | 3/3 |

Every row uses the model, precision, B1 128/1 shape and text TCP boundary above;
these are separate three-guest experiments. Linux now restores the actual live
control, including its retained production CUDA graphs, without rebuilding the
factory. Its CRIU restore command takes 13.910–14.605 seconds; that interval is
inside the end-to-end row. The dumped process tree includes the production
factory's retained CPU state as well as the GPU state, while ModelOS restores
its purpose-built image. The remaining difference is therefore not an isolated
OS result. The prior factory-only 3.7x ratio must not be credited to the OS.
