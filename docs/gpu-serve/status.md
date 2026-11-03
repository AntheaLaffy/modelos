# Production Qwen over Rust objects and TCP

RTX 5090 VFIO, Qwen3-0.6B BF16, 4 vCPU / 24 GiB; five warm repetitions,
median. Both columns use SGLang's upstream `one_batch_server.run_one_case`
HTTP/SSE client/recorder. ModelOS includes the external token-ID gateway and
in-guest TCP; tokenization is excluded. Cubins stay workspace-only.

| Shape | ModelOS decode / full-request tok/s | SGLang decode | Ledger target | Token gate |
|---|---:|---:|---:|---|
| 128/128 B1 | **342.06 / 336.55** | 754.9 | 1,514.6 | 448/448: long + five short streams |
| 128/128 B4 | **762.13 / 751.03** | 2,393.6 | 4,787.1 | 512/512; cancellation/isolation pass |
| 128/128 B16 | pending native provider | 7,159.6 | 14,319.1 | not qualified |
| 64/1 B1 | pending production prefill plan | 145.0 | 359.0 | not qualified |

Decode uses the upstream `128*B/(latency-last_ttft)`; full request uses
`128*B/latency`, including prefill, copies, submission, scheduling and TCP drain.
**754.9 is a decode-window baseline.** B1 reaches 45.3% of it; B4 reaches 31.8%
of its baseline. Neither performance target is met; no OS gain is established.

B1 full latency is 380.33 ms: native prefill averages 5.27 ms, decode 373.44 ms
(**2.941 ms/forward**), remaining path about 1.62 ms. CPU submission is 3.59 ms
per request, included in those phases. Decode includes GPU execution, the 342
production nodes' WFI ordering and polling; pure kernel work is not separated.

Accepted: production prefill/decode now runs through Rust **Image / Instance /
Request**, replacing the C domain scheduler. The short-stream profiles preserve
the witnessed three-token prefix; measured 128-token requests run full prefill.
CPL 0, `mm=none`, no initramfs/libcuda and static entry audit pass. This path
uses no handwritten prefill; the old image remains a control.

Accepted: B4 executes one real GPU batch per forward, with Request-owned KV
indices and fenced cancellation; 28/28 Requests retire with zero live arenas or
user tasks. It is a **fixed full cohort** (four HTTP prompts): new cohorts wait for the old one to
drain, without continuous batching. The B1 image admits one active Request.

Build: `bash serve/gpu-l1/production/build.sh [private-root] [qualified-kernels-bundle]`.
Run: `flock /workspaces/gpu.lock /workspaces/venvs/perf-sglang/bin/python serve/gpu-l1/production/run.py --root private-root`.
Defaults select B1; pass the qualified B4 bundle for B4. Raw files stay in
`/workspaces/serve/`. Next: a passing native B16 provider (current fixture: zero
tokens), object/transport capacity for 16, and a witnessed 64-token prefill plan.
