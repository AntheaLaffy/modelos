# Historical evidence

These records preserve completed, failed and not-run observations. They are
**measured under the old setup**, not plan-v2 final tables. File contents and
basenames were preserved; only relative links in Markdown were repaired.
Original immutable Git commit links and recorded hashes remain authoritative.

| Evidence | Canonical location |
|---|---|
| CPU test runs and failed/not-run suites | [docs/test-results](docs/test-results/README.md) |
| Independent audit evidence | [docs/audit/evidence](docs/audit/evidence/) |
| Production-kernel baseline runs | [docs/kernels/results](docs/kernels/results/README.md) |
| Kexec bootstrap/build records | [kexec results](experiments/gpu-kexec/results/README.md) |
| Kexec individual experiments | [kexec runs](experiments/gpu-kexec/runs/) |
| L2 reductions and controls | [L2 results](experiments/gpu-l2/results/README.md) |

Filesystem aliases preserve old script paths. Editable Markdown links use the
canonical destinations. Protected design/operator/plan links are left unchanged;
their exact migration map is in `docs/maintenance/link-moves.json` for coordinator.
GitHub does not traverse directory symlinks as a checkout does.

`docs/perf/results`, `docs/megakernel` evidence, the input-bearing parts of
`docs/gpu-serve`, `docs/kernels`, and kernel-trim evidence stay in place because
active/frozen tools read them (including `git show HEAD:path`). The
[inventory](../../docs/maintenance/directories.md) and freeze script record the
remaining moves. No external raw archive was removed or copied into Git.
