# Documentation

Start with [getting started](getting-started.md), the
[implemented architecture](architecture.md), and [source-backed status](STATUS.md).

| Read | Purpose / currency |
|---|---|
| [Operator words](user-instruction.md) | Governing instructions; Claude edits only |
| [Design](design.md) | Target contracts; use STATUS for implementation |
| [Evaluation plan v2](osdi/plan.md) | Current setup, boundaries and work order |
| [Clean bootstrap](../bootstrap/README.md) | Isolated pinned Ubuntu; CPU validated, GPU freeze command pending |
| [Local export](release-export.md) | Tagged tree without history; findings require coordinator review |
| [Results](../results/README.md) | Numeric reports, missing provenance and empty final tables |
| [Rust core](../serve/core/README.md) | Current objects and bindings; historical commands are scoped |
| [Production adapter](../serve/gpu-l1/generic/README.md) | Image tools and bounded gates |
| [CPU text component](../serve/cpu-text/README.md) | Native HTTP/tokenizer option; GPU qualification pending |
| [Strata port](osdi/strata.md) | Offload progress; old setup, incomplete optimization parity |
| [Kernel build/trim](kernel-trim/README.md) | Pinned forks and historical checkpoints |
| [Test plan](test-plan.md) | Existing suites; CPU CI is the quick check |
| [Research](research/README.md) | Literature, distinct from measurements |
| [Retired experiments](../experiments/README.md) | DPS, L2, kexec, OMP; not serving defaults |
| [Maintenance](maintenance/README.md) | Directory inventory, freeze moves, scan findings |
| [Historical full index](maintenance/legacy-index.md) | Old navigation; claims may be superseded |

All pre-v2 measurements are **measured under the old setup**, including guides
that still say “current” inside a dated result. Proposals and historical reports
do not override the operator record or current evaluation plan.
