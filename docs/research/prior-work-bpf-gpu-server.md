# Lessons from bpf-gpu-server

Literature and source audit: 2026-10-31 UTC. No experiments were run for this
survey. Source snapshot: `58e4617122490a9ddbe509cf486a76ff254a6f8f`.
`V` means read in the original repository; it does not mean reproduced
by the ModelOS research lane. Numerical precision below follows the cited
finding rather than rounding values from the project README.

## What was implemented

The project formerly called BPFusion separates serving transport from model
arithmetic. Its path is ordinary Linux TCP/HTTP, eBPF framing and admission,
a shared request queue, a resident GPU dispatcher of previously captured CUDA
graphs, completion coordination, and Linux TCP replies. Userspace loads weights,
captures graphs, and initializes the service. The kernel-owned variant removes
the userspace accept/launch/reply loop after initialization; it still consumes
Linux networking, kernel-worker, interrupt, and GPU-control resources.

The internal control is efficient native epoll using the **same resident
executor and wire protocol**. Official optimized vLLM is a separate service
reference with its own API, scheduler, cache, and capacity. Comparing the
kernel-owned path only with a Python per-token loop would miss this distinction.
**[V: README, opening and “Results and boundaries”](https://github.com/yunwei37/bpf-gpu-server#results-and-boundaries).**

## What the completed comparisons actually showed

### Sustained LLM serving

Finding 0078 reports Qwen2.5-0.5B FP16 on RTX 5090, a remote client, an offered
192 requests/s for 60 seconds plus full drain, and five paired process blocks.
The following are means of cell metrics, not pooled-request percentiles.

| Metric | BPF network | Native, same executor | Official optimized vLLM | Evidence |
| --- | ---: | ---: | ---: | --- |
| Delivered tokens/s | 11645.24 | 11645.24 | 12244.67 | V, 0078 results table |
| Completion P99 (ms) | 3304.05 | 3313.97 | 610.73 | V, same table |
| Owned-group CPU (ms/attempt) | 0.835 | 0.812 | 8.545 | V, same table |

The BPF-minus-native completion-P99 difference was -9.929 ms with nominal
paired t95 interval [-64.178, 44.319] ms. This establishes neither superiority
nor equivalence. The old 6.36 ms gap remained unattributed. Client receive gaps
were affected by scheduling lag and token coalescing; they were not GPU token
execution times. **[V: 0078, table and qualification paragraphs](https://github.com/yunwei37/bpf-gpu-server/blob/58e4617122490a9ddbe509cf486a76ff254a6f8f/docs/findings/0078-sustained-official-vllm.md).**

### Fixing common executor capacity was consequential

Finding 0080 used the same remote offered load and increased the native resident
executor's active capacity. This was a shared capacity result, not an eBPF win.

| Path | Completion P99 (ms) | Delivered tokens/s | Evidence |
| --- | ---: | ---: | --- |
| Native resident, 16 banks | 3337.271 | 11639.616 | V, 0080 opening results |
| Native resident, 32 banks | 217.356 | 12265.069 | V, same paragraph |
| Contemporaneous optimized vLLM | 405.869 | 12249.355 | V, same paragraph |

All 172800 measured requests completed without observed failures. The offered
ceiling was 12288 tokens/s, so these values cannot rank maximum throughput.
Mean TPOT worsened, and device-wide energy per attempt exceeded the official
reference by 0.335718 J, interval [0.322754, 0.348683] J. The receipt also records whole-host CPU measurements. **[V: 0080, results and adverse evidence](https://github.com/yunwei37/bpf-gpu-server/blob/58e4617122490a9ddbe509cf486a76ff254a6f8f/docs/findings/0080-resident-queue-relief.md).**

### The bounded small-graph search also ended negatively

Finding 0081 compared BPF-owned progression (K) with native timed epoll (N),
using unchanged cuBLAS 8x8 FP32 and cuFFT 32-complex64 work through the same
dispatcher. Screening covered 60 cells and 2520000 requests; confirmation used
five counterbalanced process pairs per selected point and 600000 requests.

| Confirmation, 1000 requests/s | Group CPU K/N, nominal t95 | Scheduled P99 K/N, nominal t95 | Evidence |
| --- | --- | --- | --- |
| FFT, unrestricted | 1.011 [0.995, 1.027] | 1.254 [0.514, 3.058] | V, 0081 confirmation table |
| GEMM, unrestricted | 1.019 [0.967, 1.074] | 1.160 [0.497, 2.706] | V, same table |
| GEMM, one logical CPU | 1.129 [0.956, 1.334] | 2.589 [1.196, 5.607] | V, same table |

Lower ratios favor K. No point met the predeclared useful-advantage criterion;
the single-CPU tail was adverse. The mechanism was movement of work from user
time into system time, rather than elimination of TCP/completion work. These
are instrumented finite comparisons, not universal equivalence or production
SLOs. **[V: 0081, protocol, confirmation table, and CPU interpretation](https://github.com/yunwei37/bpf-gpu-server/blob/58e4617122490a9ddbe509cf486a76ff254a6f8f/docs/findings/0081-small-graph-network-cpu.md).**

## Meaning for ModelOS

The following are design implications, not additional measured results:

- Preserve the same-executor comparison. Megakernel fusion, batching capacity,
  and moving the loop to the GPU can explain gains independently of OS changes.
  ModelOS's OS claim needs Linux plus the same runtime and generated GPU code.
- Removing a userspace worker is not a total-CPU saving. Driver workers,
  networking, IRQ/softirq processing, and completion coordination remain
  relevant costs even when application CPU use falls.
- Capacity, admission, and queue stability can dominate completion tails.
  Compare them explicitly before attributing a latency difference to privilege
  boundaries or scheduling.
- Keep useful artifacts: queue ownership, graph-adapter boundaries, numerical
  replay, and cancellation/lifetime reasoning. They do not establish safety for
  arbitrary generated GPU code or protection between privileged requests.
- Do not reopen the closed transport performance search as the motivation for
  ModelOS. Its result supports investigating different OS mechanisms; it does
  not predict whether ModelOS's state lifetime or isolation mechanisms succeed.

The current repository calls itself a qualified-stack research prototype and
closes the bounded performance search. Its README does **not** establish a
blanket project abandonment date: maintenance and reusable integration remain.
This corrects the seed list's over-broad “closed as an OSS prototype” wording.
**[V: README, “Results and boundaries” and “Supported limits and remaining work”](https://github.com/yunwei37/bpf-gpu-server#results-and-boundaries).**
