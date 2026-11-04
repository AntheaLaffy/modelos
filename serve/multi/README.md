# Two Images on one RTX 5090

The first capture attempt is blocked by the shared GPU reservation: serve
holds `/workspaces/gpu.lock` and core already has the one permitted waiter.
The multi lane has queued no GPU guest. No switch has been measured, so no
OS speedup, negative performance result, or mixed-trace acceptance is claimed.

The pair is Qwen3-0.6B BF16 and HuggingFaceTB/SmolLM2-135M BF16
(`93efa2f097d58c2a74874c7e644dbc9b0cee75a2`). The installed SGLang has
`LlamaForCausalLM`; this second model has not yet been served in this guest.
Qwen uses hidden 1024 / 28 layers / 8 KV heads; SmolLM uses 576 / 30 / 3.
Their safetensors files total 1,503,300,328 and 269,060,552 bytes respectively;
these are file sizes, not measured GPU transfer counts.

| Boundary: switch initiation to first sampled token | ModelOS ms / bytes moved | Same-kernel Linux, process/context per model | vLLM sleep |
|---|---|---|---|
| Resident to resident; internal, pretokenized | Unmeasured: capture blocked | Unmeasured | Unmeasured |
| RAM weights to resident; internal, pretokenized | Unmeasured: capture blocked | Unmeasured | Unmeasured |
| Local-disk weights to resident; internal, pretokenized | Unmeasured: capture blocked | Unmeasured | Unmeasured |
| HTTP/SSE over TCP, tokenization included | Unmeasured | Unmeasured | Unmeasured |

Preparation and capture use the existing `modelos image build`, with its
mutable paths redirected into `/workspaces/multi`. The private compiler copy
retains the original production capture and native restore implementations.
It reads the installed bootstrap source/build assets; it does not modify
`/workspaces/kernels`, `/workspaces/serve/current-image`, or other lane outputs.
The image compiler source revision is recorded outside Git. The CLI refuses
busy GPU locks rather than adding another waiter.

```sh
cd /workspaces/worktrees/multi
/workspaces/venvs/perf-sglang/bin/python serve/multi/capture.py prepare
# Run individually when a GPU slot is available; each command builds one Image.
setsid nohup /workspaces/venvs/perf-sglang/bin/python serve/multi/capture.py qwen > /workspaces/multi/qwen.log 2>&1 </dev/null &
# After qwen completes and releases the lock:
setsid nohup /workspaces/venvs/perf-sglang/bin/python serve/multi/capture.py smollm > /workspaces/multi/smollm.log 2>&1 </dev/null &
```

Preparation completed and the capture attempt returned
`BLOCKED: gpu.lock busy; no GPU job queued`. Images, separate GPU address
spaces, switch instrumentation, RAM/local-disk transfers, same-kernel Linux
and vLLM controls, and the paired HTTP service remain pending. The current
single-image runtime does not establish multi-model switching. Aegaeon and
Prism artifacts have not been tried. No disk-tier file was created. Continue
with the two captures when the GPU slot is available, then try separate GPU
address spaces before relocation. Run the mixed trace only if matched
switches beat the best Linux control by at least 10x.
