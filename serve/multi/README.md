# Two Images on one RTX 5090

Both production Images restore at their original GPU VAs in separate GPU
address spaces. All 30 ModelOS first-token samples (24 resident, six RAM) and all 24
Linux resident checks pass.
The resident result is negative for the 10x hypothesis: Linux worker-local
medians are 1.345500 ms (Qwen) and 0.707256 ms (SmolLM), versus ModelOS
1.338124 / 0.685285 ms, only 1.006x / 1.032x. This comparison excludes
prefill, tokenization and TCP; Linux dispatch medians including Unix IPC are
1.643922 / 0.971993 ms. CUDA Graph and the production sampler come from the
original SGLang workers; copied-input/control bytes differ, and exact cubin
hash identity has not been independently established. No causal OS gain is
claimed. The vLLM sleep secondary baseline also passed. The measured
resident control rejects the 10x hypothesis, so this experiment stops under
the requested rule and no mixed trace runs.

The pair is Qwen3-0.6B BF16 and HuggingFaceTB/SmolLM2-135M BF16
(`93efa2f097d58c2a74874c7e644dbc9b0cee75a2`). Both models have run through the original SGLang workers in the stock
guest, Image capture, and paired ModelOS restore.
Qwen uses hidden 1024 / 28 layers / 8 KV heads; SmolLM uses 576 / 30 / 3.
Their safetensors files total 1,503,300,328 and 269,060,552 bytes respectively;
these are file sizes, not measured GPU transfer counts.

| Internal first native decode token after stock prefill snapshot | Median ms | Copy bytes | Zero bytes | MMIO store bytes | Linux control |
|---|---:|---:|---:|---:|---|
| Qwen3-0.6B / resident | 1.338124 | 110886 | 0 | 32 | 1.345500 ms / 4938 API-copy B |
| Qwen3-0.6B / ram-retained-allocation | 205.215346 | 1247220006 | 2510278656 | 32 | Not measured before stop |
| SmolLM2-135M / resident | 0.685285 | 61650 | 0 | 24 | 0.707256 ms / 4938 API-copy B |
| SmolLM2-135M / ram-retained-allocation | 98.071316 | 290058450 | 1275056128 | 24 | Not measured before stop |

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

The secondary vLLM result has a different boundary: HTTP/SSE on loopback TCP,
text tokenization and a fresh 65-token prefill, one output token, three
samples per row. Sleep is level 1; CPU-backup bytes are counted by its
allocator. Resident request-path bytes were not measured. Wake accounting
writes a small local measurement file before returning the HTTP response;
its cost is included in the HTTP wake/first-token totals. These figures do
not establish a matched ModelOS HTTP or RAM speedup.

| vLLM / model | Resident HTTP first token ms | RAM wake HTTP ms | RAM wake to HTTP first token ms | CPU backup copied to GPU B |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 10.913834 | 37.190678 | 45.176101 | 1266679808 |
| SmolLM2-135M | 10.581208 | 14.367658 | 23.414316 | 291504128 |

Preparation and capture use the existing `modelos image build`, with its
mutable paths redirected into `/workspaces/multi`. The private compiler copy
retains the original production capture and native restore implementations.
It reads the installed bootstrap source/build assets; it does not modify
`/workspaces/kernels`, `/workspaces/serve/current-image`, or other lane outputs.
The image compiler source revision is recorded outside Git. The milestone job uses one outer GPU lock and removes nested lock
acquisitions from its private compiler copy.

```sh
cd /workspaces/worktrees/multi
cp serve/multi/run-job.sh /workspaces/multi/run-job.sh
chmod +x /workspaces/multi/run-job.sh
# Choose one milestone only; remove the preceding RESUME before submitting it.
rm -f /workspaces/multi/RESUME
setsid nohup flock /workspaces/gpu.lock /workspaces/multi/run-job.sh serve/multi/job.py > /workspaces/multi/job.log 2>&1 </dev/null &
# Other milestones, submitted individually, are linux-pair.py and vllm-sleep.py.
```

The milestone runner is `serve/multi/job.py`, started by
`/workspaces/multi/run-job.sh` under one outer `flock`. Its 29-minute timer
starts after acquiring the lock. It writes the exit code to
`/workspaces/multi/RESUME` at the end, success or failure. ModelOS internal
resident-switch and RAM-rematerialization measurements come first; RAM
measurements retain allocation reservations and are labelled accordingly.
The stop decision leaves true allocation-eviction activation, local-disk
activation, Linux RAM/disk controls, and paired ModelOS HTTP/SSE unmeasured.
Aegaeon and Prism artifacts were not tried. No disk-tier file was created.
These internal measurements reject a 10x resident-switch improvement; they
do not complete a matched end-to-end serving comparison.
