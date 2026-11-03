# Serve: current image and production-batching handoff

The working service remains AlpinDale FP32 decode plus the existing tensor
prefill, through in-guest TCP and the HTTP/SSE gateway. Four requests are
serial B1 GPU graphs with fair CPU interleaving; this is **not GPU batching**.
The rates below are the previously accepted warm full-path measurements,
not new experiments. BF16 weights/FP32 activations differ from SGLang BF16,
so this table shows the remaining target, not a precision-matched 2x claim.

| Shape | Current HTTP/TCP | 2x SGLang target | Remaining work |
|---|---:|---:|---|
| 128/128 B1 | 755?760 output tok/s | 1,515 | Production baseline / matched precision |
| 128/128 B4 | 650?652 output tok/s | 4,678 | Genuine production GPU batching |
| 128/128 B16 | not implemented | 13,930 | Qualified native production backend |
| 128/128 B64 | not implemented | 12,411; 27,267 against vLLM | Backend and batch capacity |
| 64/1 B1 | 85.6?86.5 requests/s | 359 | Replace slow prefill with production kernels |
| 4096/1 B1 | not implemented | 178,442 prompt tok/s | Production long-context prefill |

**Accepted changes this pass:** none to the service image. DPS integration
and its pending test work are stopped; no new raw evidence is committed.
The existing 13,852-token CPU/FP32 milestone remains historical acceptance.
Future iteration gates use 128/128 and the five short streams against stock
SGLang at the same precision; strict CPU/FP32 is a milestone, not every run.

**Polling:** kexec's 4.604?1.577 ms gain concerns the resident DPS outer
command adapter. The current finite-Graph service has no such command loop;
Alpin's CTA synchronization already polls only on `threadIdx.x == 0`.
Preserve that leader/broadcast pattern in the production backend; do not
credit the DPS timing gain to this service.

**Next:** consume kernels lane's passing full-Qwen B1 path, including
production prefill, then its B4/B16 variants. TCP admission must form one
backend batch over request-owned KV/budgets and pass that view once to the
production executor; grouping CPU waiters and running B1 graphs serially
does not qualify. Cancellation releases a domain only after its GPU work
is quiescent. Native production Qwen is currently unqualified, so no new
GPU-batched service rate is reported. No second inference engine is built.
Kernel gain and OS gain remain separate; this pass measures neither. The
>=2x best-tuned SGLang and >=1.3x strongest-alternative lines remain open.
