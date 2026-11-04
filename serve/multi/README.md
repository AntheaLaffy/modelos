# Two Images on one RTX 5090

Both production Images restore at their original GPU VAs in separate GPU
address spaces. All 30 ModelOS and 24 Linux resident first-token checks pass.
The resident result is negative for the 10x hypothesis: Linux worker-local
medians are 1.345500 ms (Qwen) and 0.707256 ms (SmolLM), versus ModelOS
1.338124 / 0.685285 ms, only 1.006x / 1.032x. This comparison excludes
prefill, tokenization and TCP; Linux dispatch medians including Unix IPC are
1.643922 / 0.971993 ms. CUDA Graph and the production sampler come from the
original SGLang workers; copied-input/control bytes differ, and exact cubin
hash identity has not been independently established. No causal OS gain is
claimed. The vLLM sleep secondary baseline is queued; no mixed trace will run.

The pair is Qwen3-0.6B BF16 and HuggingFaceTB/SmolLM2-135M BF16
(`93efa2f097d58c2a74874c7e644dbc9b0cee75a2`). The installed SGLang has
`LlamaForCausalLM`; this second model has not yet been served in this guest.
Qwen uses hidden 1024 / 28 layers / 8 KV heads; SmolLM uses 576 / 30 / 3.
Their safetensors files total 1,503,300,328 and 269,060,552 bytes respectively;
these are file sizes, not measured GPU transfer counts.

| Internal first native decode token after stock prefill snapshot | Median ms | Copy bytes | Zero bytes | MMIO store bytes | Linux control |
|---|---:|---:|---:|---:|---|
| Qwen3-0.6B / resident | 1.338124 | 110886 | 0 | 32 | 1.345500 ms / 4938 API-copy B |
| Qwen3-0.6B / ram-retained-allocation | 205.215346 | 1247220006 | 2510278656 | 32 | Pending |
| SmolLM2-135M / resident | 0.685285 | 61650 | 0 | 24 | 0.707256 ms / 4938 API-copy B |
| SmolLM2-135M / ram-retained-allocation | 98.071316 | 290058450 | 1275056128 | 24 | Pending |

Timing includes captured input reset and sampling, excludes prefill,
tokenization and TCP. Resident cases have no weight copies. RAM cases empty
nonqueue state outside timing, retain physical allocations/VA reservations,
and time the existing snapshot zero/copy restore plus first token. These are
rematerialization results, not allocation eviction or disk activation. Byte
counts are software-issued copy/zero/MMIO sizes, not measured PCIe traffic;
RAM zero timing also contains the existing restore's serial progress logs.
Linux resident control passed; Linux RAM/disk, local disk and matched
ModelOS HTTP/SSE remain unmeasured. The vLLM secondary baseline includes
text tokenization, TCP and fresh prefill; its totals must not be divided by
the ModelOS snapshot-decode timings.

Preparation and capture use the existing `modelos image build`, with its
mutable paths redirected into `/workspaces/multi`. The private compiler copy
retains the original production capture and native restore implementations.
It reads the installed bootstrap source/build assets; it does not modify
`/workspaces/kernels`, `/workspaces/serve/current-image`, or other lane outputs.
The image compiler source revision is recorded outside Git. The milestone job uses one outer GPU lock and removes nested lock
acquisitions from its private compiler copy.

```sh
cd /workspaces/worktrees/multi
/workspaces/venvs/perf-sglang/bin/python serve/multi/capture.py prepare
# Run individually when a GPU slot is available; each command builds one Image.
setsid nohup /workspaces/venvs/perf-sglang/bin/python serve/multi/capture.py qwen > /workspaces/multi/qwen.log 2>&1 </dev/null &
# After qwen completes and releases the lock:
setsid nohup /workspaces/venvs/perf-sglang/bin/python serve/multi/capture.py smollm > /workspaces/multi/smollm.log 2>&1 </dev/null &
```

The milestone runner is `serve/multi/job.py`, started by
`/workspaces/multi/run-job.sh` under one outer `flock`. Its 29-minute timer
starts after acquiring the lock. It writes the exit code to
`/workspaces/multi/RESUME` at the end, success or failure. ModelOS internal
resident-switch and RAM-rematerialization measurements come first; RAM
measurements retain allocation reservations and are labelled accordingly.
Disk, Linux controls, vLLM sleep and paired HTTP remain pending. Aegaeon and
Prism artifacts have not been tried. No disk-tier file was created. The mixed
trace requires at least a 10x win over the best matched Linux control.
