# Frozen suite dry-run review, 2026-12-04

Source: `dc5f9a112`, after the six 05:28 lab preparation changes were merged.
No GPU, guest, extra device workflow or performance measurement was started.
The frozen plan, scene settings, corpus bytes and Rust sources are unchanged.

Two preparation repairs follow from the review:

- The existing read-only input service exposes the original XSched pair corpus
  through `assets/xsched-corpora`, while the repository symlink targets
  `/local-nvme/timing/inputs/baselines/xsched`. Add that destination mapping to
  the existing input preparer. Actual preparation fetched the original
  184,712,232-byte, 725-row corpus at its sole local target. Both older RQ3
  MPS/time-slice controls then passed dry admission; no corpus was regenerated.
- A successful suite `--dry-run` previously returned 1 solely because no new
  measurements were produced. Return 0 when every planned job resolves, retaining
  `gpu_started=false`, `complete=false`, `batch_complete=false` and the explicit
  no-new-measurements notice. A genuine preflight failure still returns 1 and
  retains the remaining independent configurations. Regression tests cover both.

## Complete configuration coverage

Each original pending scene was passed through the actual `prepare` and
`bench.cmd_run(..., dry_run=True)` paths, with hourly real-traffic preparation.
RQ1's rotating names were enumerated rather than counting only the current
rotation point. This includes the complete native RQ3 pairs/triples, even those
that would be deferred to another hourly slot. Passed historical controls were
reused rather than submitted again. No once-only attempt marker was consumed.

| Part | Resolved / checked configurations | Pending baselines included |
| --- | ---: | ---: |
| RQ1-small | 32 / 32 | 6 |
| RQ1-large | 6 / 6 | 0 |
| RQ4 | 17 / 17 | 15 |
| RQ2 | 15 / 15 | 10 |
| RQ3 | 28 / 28 | 6 |
| RQ5-M1 | 6 / 6 | 6 |
| Total | 104 / 104 | 43 |

All six actual lab `suite.py --dry-run --part ...` commands also return 0.
Their resolved job counts are respectively **2, 0, 1, 3, 8, 0**. The two empty
parts do not establish workload coverage: the existing workflow maps lab's
RQ1-large slot to RQ1-small, and pending RQ5/M1 baselines belong to g485.
The table above separately records their full configuration coverage.

## Inputs and observations

The four local small-model native Images and the 27B native Image pass the
current `read_published` reader with transport version 2. No Image was copied,
rebuilt or rewritten in this review. The remote Flash pack remains its existing
owner's input. Field tests cover the six canonical RQ1 measurements, null
percentiles, RQ2 workload/model boundaries, RQ3 mechanism/control matching,
W2 window exports and M1 stage receipts.

The input inventory contains 180 paths: 151 present locally and 22 additional
paths visible on the existing g485 input transfer. Seven other owner-specific
paths are absent locally and are not exported by that transfer: the NVIDIA
615.78.08 download, ServerlessLLM source/store, two lifecycle prompt files and
two original serve corpora. Their exact paths and affected scenes are retained
in `owner-input-inventory.json`. Configuration admission is not a claim that
these g485 deployments were executed or that their entire inventory was
verified from lab. Missing package/model-loader components already itemized in
`baselines-once-20261204.md` remain separate deployment limitations.

Host verification: all four os/models ordinary/kernel-feature
`cargo test --no-run --lib --tests` combinations and the actual release
`x86_64-unknown-none` role build pass, using two build jobs. Rust production and
test changes are both **0 lines**. The code count at the source revision is
**74,356 production Rust lines**. Shell syntax, Python compilation and focused
suite/receipt/Image checks pass. The final related Python run executes 205 tests: 202 pass, two skip, and
one retains the same missing `qwen3-8b-entry-inputs/provenance.json` fixture error as origin/main;
its original-module comparison is retained separately, with no new failure.

Raw logs, the full per-scene results, generated corpora/configurations, input
inventories, Image admission and test/compiler logs remain in
`/workspaces/modelos/evidence/t-0609-lab-eval-suite-dryrun-all/`.
New GPU completion, latency, SLO, mechanism and stage observations remain the
existing hourly batches' work; no host dry-run supplies those numbers.
