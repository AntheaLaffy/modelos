# ModelOS

ModelOS is a research OS built around model Requests, Steps and model objects.
ModelOS boots directly using early boot code from the Linux source; cores
then run the owner or CPU Ops, or sleep. The
service image has no Linux tasks, periodic tick, buddy/SLUB allocator, sockets,
or NVIDIA RM. A polled NIC and smoltcp carry text HTTP/SSE; the owner performs
HTTP, tokenization, batching and GPU post/poll. The host object allocator and core roles
can change at runtime without processes or host-page abstractions; production
GPU mappings still use the captured initial placement.

There is **one build and one image**. The CPU-only boot uses those same bits
without a GPU and runs a recorded fixture, not CPU LLM arithmetic. The first
combined GPU image passes Qwen3-0.6B BF16 exact IDs and final text at 128/128 B1
and B64, 64/1 and 512/1. Combined B24/B48, chunk/prefix assets, live Qwen object
migration and M5 offload/multi-model integration remain unfinished. The latest qualified pair (source `c33f97a`, fifty complete requests per shape)
has no slower median at those four shapes or at resume to first token than the
pinned comparator. Later candidates require their own gates. No final SLO,
throughput or causal OS speedup claim is established.

```sh
./modelos bootstrap
./modelos build
./modelos test unit
./modelos test cpu
./modelos test gpu
./modelos test perf
```

The current full bootstrap/build still needs prepared local capture assets and the pinned Linux
source. [Environment inputs and bootstrap](docs/environment.md) lists the pinned public unit setup,
verified cache and remaining clean-machine blockers. It produces a kernel plus one disk Image; see
[getting started](docs/getting-started.md) for inputs and exact paths. Tests use
the shared launcher and GPU reservation. Only `unit` needs no VM. CPU fixture
qualification does not require a GPU; GPU execution currently targets the
RTX 5090 32 GiB in the frozen KVM/VFIO setup.

Ordinary Linux/CUDA and a full driver remain necessary for offline capture.
Firmware, weights and licensed cuBLAS programs are local inputs, not binaries
shipped in this repository. The older bootstrap path is not qualification of
the newly merged image on a clean machine.

- [Architecture](docs/architecture.md): implemented mechanisms and limits.
- [Status](docs/STATUS.md): code and qualification boundaries.
- [Target OS](docs/design.md): coordinator-owned design.
- [Evaluation plan](docs/osdi/plan.md): frozen setups and baselines; final scenes follow M5.
- [Conformance](docs/conformance.md): text accounting and symbol observations, not a gate.
- [Merge evidence](docs/proposals/one-system-merge.md): exact gates, pair and cold boundaries.
- [Results](results/README.md) and [experiments](experiments/README.md): retained evidence.
- [Contributing](CONTRIBUTING.md), [licensing](NOTICE) and [release export](docs/release-export.md).

Original ModelOS code uses [MIT](LICENSE), with GPL and third-party exceptions
in NOTICE. Forks, upstream code and local licensed inputs retain their terms.

Host roots are configured once in [`paths.toml`](paths.toml) and retained with queued jobs.
`./modelos audit` reports engineering candidates; `--json --details` includes their locations.
It has no thresholds and never changes build or job admission. Counts are lexical leads,
not a classification of memory safety checks or proof that code is unused.
