# Documentation

Every link below resolves. The design, the paper, the story and the benchmark
settings are the operator's; guides and indexes are edited freely.

## Users

| Document | Contents |
|---|---|
| [Getting started](getting-started.md) | Host requirements, prepared inputs, `./modelos build` |
| [Environment](environment.md) | Pinned unit setup, cache, remaining clean-machine blockers |
| [Bring-up](bring-up.md) | Boot sequence and what each stage proves |

## Developers

| Document | Contents |
|---|---|
| [Engineering](engineering.md) | The runtime's structure and the reasons behind it |
| [Repository layout](repo-layout.md) | Every directory, its owner and its public interface |
| [Conformance](conformance.md) | Text accounting and symbol observations (not a gate) |
| [Kernels](kernels/README.md) | Kernel sources, configs and trimming |
| [Kernel trim](kernel-trim/README.md) | Pinned forks and historical checkpoints |
| [Bare metal](bare-metal.md) | Machine-level notes |
| [Release export](release-export.md) | Tagged tree without history |

## Research

| Document | Contents |
|---|---|
| [Design](design.md) | The target contracts (operator-owned) |
| [Evaluation plan](osdi/plan.md) | Setups, baselines and work order |
| [Related work](related-work.md) | Literature index |
| [Research notes](research/README.md) | Surveys and closest-work readings |
| [Proposals](proposals/) | Design proposals awaiting the coordinator |
| [References](references/) | Papers and upstream sources |

## Project records

| Document | Contents |
|---|---|
| [Operator words](user-instruction.md) | Governing instructions (the coordinator edits only) |
| [Todo](todo.md) | Current lane goals and order |
| [Audit](audit/) | Dated control and reproduction records |
| [History](history/) | Decisions with their dates |
| [Reports](reports/README.md) | What a guest or a lane proved, with its evidence |
| [Maintenance](maintenance/README.md) | Directory inventory and move receipts |

## Superseded

[`tmp/`](tmp/) holds documents that a later one replaced, kept for reference
only: `STATUS.md`, `architecture.md` and the migration and handoff records. A
document there describes its own date, never the current tree.
