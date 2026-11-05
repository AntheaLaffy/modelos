# Repository layout

The [root README](../README.md), [implementation status](STATUS.md) and
[current index](README.md) are the reader entry points.

| Tree | Use |
|---|---|
| `serve/core` | Rust objects and native bindings; active core lane |
| `serve/gpu-l1/generic`, `production`, `serve/kernels` | Active production capture, restore and serving |
| `serve/cpu-text` | Native CPU text/HTTP component |
| `serve/eval` | Shared plan-v2 guest launcher and quiet-host helper |
| `serve/gpu`, `engine`, `hw`, `multi`, `perf` | Active hardware/accounting/baseline/lifecycle tools |
| `kernel` | Public source pins, configs and integration/build tools |
| `tests` | Existing suites; Rust core CPU checks also run in CI |
| `experiments` | Retired DPS, L2, kexec and OMP code |
| `results` | Numeric registry, final-table destinations and historical evidence |
| `docs` | Guides, design, research, historical reports and maintenance receipts |
| `tools` | Repository inventory/result indexing and deferred migrations |

The [complete directory inventory](maintenance/directories.md) covers every
original top-level/serve directory and the current compatibility aliases. Its
[JSON](maintenance/directory-inventory.json) retains conservative consumers
found by full-path and bare-name references across tracked files.

Old retired-code paths are filesystem symlinks; canonical browsing starts in
`experiments`. Moved evidence is in `results/archive`. Input-bearing evidence
remains where frozen tools read it, including `git show HEAD:path` consumers.
No required source input was deleted. See [move receipts](maintenance/README.md)
and the [freeze commands](../tools/freeze_moves.py).

Large models, firmware, captures, build trees and raw profiles remain outside
Git. The two previously committed queue-poll cubins are reported for coordinator
disposition. [Historical layout prose](maintenance/legacy-layout.md) is retained
for provenance; it is not a current ownership or status authority.
