# Production kernel reuse

The target is the **actual SGLang 0.5.23 BF16 Triton attention path** in
`docs/perf/results/20261101T200049Z-sglang/server-command.json`, with CUDA
graphs, radix cache, 8192-token chunked prefill and context length 2048.
The comparison guest is stock Linux 6.12.113 / NVIDIA 615.78.08 on the same
VFIO RTX 5090, four vCPUs and 24 GiB. It is not the kernel-only ModelOS guest.

The capture tools in `serve/kernels/` are builder tools. CUPTI records actual
module-load events and launch geometry, resources and parameter bytes;
`sitecustomize.py` records actual Triton launcher calls, signatures,
specialization constants and tensor shapes. Triton's requested dump flags
are enabled. A cached cubin alone is not evidence of execution. CUDA graph
replay is not a new CPU launch of every node; capture-time launches and
per-request eager launches must be distinguished using the recorded phase.

Sources are copied byte-for-byte from the installed package. `sources.json`
checks wheel RECORD hashes and the peeled upstream v0.5.23 commit
`297e54fd105e974cdf401e5b4d20253a22c16f90`. Original file notices and the
package Apache-2.0 license remain in `serve/kernels/upstream/`.
CUDA/cuBLASLt and PyTorch kernels require their own provenance and license;
they must not be relabeled as Apache-2.0 SGLang source.

Reproduce in the Workspace:

```sh
bash serve/kernels/prepare.sh
python3 serve/kernels/provenance.py
flock /workspaces/gpu.lock python3 serve/kernels/guest.py capture
python3 serve/kernels/inventory.py /workspaces/kernels/<capture-run>
flock /workspaces/gpu.lock python3 serve/kernels/guest.py measure
```

Each guest releases the shared lock at exit and records device state before
and after; `0xffff` or the fleet stop marker prevents further GPU work.
Private init/job files do not modify other experiment lanes. Cubins, PTX,
temporary init trees and kernel builds stay under `/workspaces/kernels/`.

Acceptance is pending until measured evidence is recorded: extracted source
is not extraction of every launched binary, and a native arithmetic fixture
is not a qualified Qwen serving path. BF16 production output is compared to
the independently recorded CPU/FP32 IDs before attributing a mismatch to the
native loader. No ModelOS token count or throughput is claimed by this file.

The [unmodified SGLang baseline](BASELINE.md) records 128/128 and 64/1
B1/B4 measurements. The original BF16 engine already fails three of the
five strict CPU/FP32 short streams. That numerical gate remains failed
when judging an unchanged-cubin serving path.

The observer reads parameter sizes and register counts from the loaded
CUDA ELF, checked independently with `cuobjdump`; the Triton hook binds
metadata to the exact function handle. It calls no CUDA API inside a CUPTI
callback, following [NVIDIA's callback contract](https://docs.nvidia.com/cupti/main/main.html#cupti-callback-api).

The [executed-kernel inventory](EXTRACTION.md) distinguishes replayed graphs
from startup probes and links actual driver module identities. The [six-layer
attribution](BREAKDOWN.md) keeps the unmatched native measurements unknown.

[Native reuse evidence](NATIVE.md): the unchanged SGLang small-copy kernel
passes three CPL 0 repetitions. The unchanged 128-token production attention
binary now also passes three repetitions with the complete stock QMD resource
profile; copied-kernel Qwen serving and native token/throughput gates remain
incomplete.
