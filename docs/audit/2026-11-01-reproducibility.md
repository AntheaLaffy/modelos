# Clean reproduction audit — 2026-11-01

Baseline project: `8f15de15f2d6466264242fb7372368e9fc254cb5`.
Workspace: `yunwei356/modelos-dev`, root user, Debian 13. The audit used existing
tools/dependencies, four build jobs, private mount namespaces and clean detached
source copies. No owner tree, driver binding, GPU lock or GPU device was changed.

Artifacts are retained under `/workspaces/build/audit/20261101-engineering/`.
The source checkout and compiled outputs in that directory are audit artifacts,
not another Coder Workspace, agent, runner service or product branch.
The stock checkpoint cache and installed CPU venv were exposed read-only;
the test runner exported new flat weights and regenerated references.

## Commands and results

| Component | Documented command | Result and elapsed wall time |
| --- | --- | --- |
| Trim CPU | `JOBS=4 kernel/build.sh modelos-trim-cpu` with the documented `LINUX_SRC`/`BUILD_ROOT` overrides directed into the audit directory | **PASS, 92 s**, including public shallow clone/fetch and compilation. Linux `870b4eab...`; bzImage 644096 bytes. Common ELF audit passes. |
| CPU serving, after a fresh documented trim bootstrap | `JOBS=4 serve/build.sh` | **FAIL, exit 128, <1 s**. Its local clone requests `v6.18.57`, absent from the freshly provisioned shallow fork cache. No compiler ran. **A02**. |
| L1 initial clean entry | `JOBS=4 serve/gpu-l1/build-modelos.sh` | **Prerequisite failure, exit 1, 4 s** after the public sources were available: the required ptxas executable was absent in the isolated view. This is not a product compile failure. |
| L1 documented full reference preparation | `JOBS=4 serve/gpu/prepare-reference.sh` | **Prerequisite failure, exit 2, 50 s**: this CPU Workspace lacks `/usr/src/linux-headers-6.12.113+deb13-{common,amd64}`. The stock driver core compiled, module headers were unavailable. No GPU was touched. |
| Offline Qwen L1, after compiler/firmware provisioning | `L1_QWEN=1 JOBS=4 serve/gpu-l1/build-modelos.sh` | **PASS**; prerequisite provisioning plus clean build took **188 s**. Public Linux `f929f7155...`, NVIDIA `3751c479...`. bzImage 95462400 bytes; common ELF audit passes. No guest was launched. |
| Refreshed generalized L1 | Same documented L1 command, with documented `L1_KERNEL_BUILD` selecting fresh output | **PASS, 100 s** at project `9981f57`, public Linux `bb3f4e4518b13a26d48cc71a45dc7654da709d94`, unchanged NVIDIA `3751c479...`. Fresh kernel output; existing compiler/firmware and the unchanged pinned driver-core build were reused. bzImage 95458304 bytes; common ELF audit passes. No guest was launched. |
| Unified CPU entry | `JOBS=4 tests/run.sh all` | **FAIL, exit 1, 540 s** including setup. Fresh run `2026-11-01-184226Z-763846`: unit PASS **73.636 s**, kernel PASS **263.223 s**, integration FAIL **187.0 s**. Integration's independent runtime passes; static four-symbol failure remains. |

The 188-second L1 figure includes only the necessary compiler/firmware portion
of the existing `serve/gpu/prepare-reference.sh` recipe plus the builder:
`python3 -m venv`, its exact `pip install nvidia-cuda-nvcc-cu12==12.9.86`,
the NVIDIA 615.78.08 `.run` download/extraction, and firmware copy to the
documented reference-root path. The unavailable stock-driver module build is
not required by the offline L1 link. The audit did not install packages globally
or change product scripts to bypass a dependency. Compilation-only time within
that 188-second combined interval was not separately measured.

The private L1 CPU clone built the exact public source commits. Public fetches
also established the existence of NVIDIA `194190ef...`, `9fddf51d...` and
`61dcc937...`. Fresh kernel tests reconstructed the committed fork series from
pristine upstream `2ff600d29ee478d0a8d46ef8a58afb5e038fe692`, checked the tree,
and then built and booted both C/Rust profiles. CPU boot guests used 1 GiB;
the service guest used 4 GiB. All were stopped via their existing controllers.

## A02 — High: clean CPU bootstrap relies on an undocumented cached tag

`serve/build.sh:10-13` clones `--branch v6.18.57` from
`/workspaces/src/linux`, then requires upstream commit `2ff600d...`.
`kernel/build.sh:9-13` provisions that cache with a shallow clone of
`modelos/v6.18.57` and fetches only its selected pin. Following the README's
documented clean trim build therefore produces a cache without the upstream
tag required by the serving builder:

```text
Cloning into '/workspaces/src/linux-serve'...
fatal: Remote branch v6.18.57 not found in upstream origin
```

The unified CPU suite can get farther because it uses a pre-existing object
store containing the upstream ref and deepens disposable history. That is a
different starting condition; its eventual static failure does not disprove
the direct clean-bootstrap failure. A full-history project checkout is also
needed by `serve/build.sh:15-21,63`, which reads patches from project commits
`3e2e2c4...` and `7bc9d72...`.

**Instruction → serve (`serve/build.sh`, CPU reproduction documentation): make
the documented clean bootstrap acquire the exact public upstream base and
required historical project objects without relying on an incidental local tag,
preserve existing owner trees, and validate the recipe from an empty source view.**

## Fixed paths and source split

| Source location | Assumption | Status |
| --- | --- | --- |
| `kernel/build.sh:5-6,35` | `/workspaces/src/linux`, `/workspaces/build`; overrides exist; jobs default 4 | Documented, clean build succeeds. Its latest pin advanced after the audit baseline; no claim is made that this run tested that later pin. |
| `serve/build.sh:4-6,11,16-21,63` | `/workspaces/src/linux-serve`, `/workspaces/build/serve/kernel`, local upstream ref and historical project patches | Fixed paths are documented; missing upstream-ref provisioning is **A02**. This is an independent historical serving recipe, not the canonical trim tree. |
| `serve/gpu-l1/build-modelos.sh:5-13,30` | Separate L1 fork pins but the same `linux-serve` basename; ptxas fixed to a Python 3.13 venv unless overridden | Clean L1 build succeeds in its isolated view. CPU serve and L1 source revisions are incompatible if pointed at the same existing source directory; both reject mismatches instead of resetting owner work. |
| `serve/gpu-l1/modelos.config:858-859` | Firmware absolute directory under reference-root build | Provisioned by the documented reference recipe; not an extra runtime filesystem dependency. |
| `tests/run.py:22,222-237`, `tests/sandbox.sh:5-9` | Cached CPU venv/model checkpoint/Linux object store; root mount namespace | Documented prerequisites. The runner builds a clean snapshot and retains literal failures. |

Separate canonical trim and L1 pins are intentional experiments, not by
themselves a stale-pin defect. The missing integration is recorded in the
design audit; the audit did not unify pins or delete live serving patches.

## Evidence and limits

Bounded raw results are linked from the [audit index](README.md). Full logs,
clean clones, ELF/configs and the uncompressed fresh test evidence stay in the
audit directory. `tests/repository/docs/test-results/2026-11-01-184226Z-763846/`
contains the original `run.json`, runtime arrays and compressed build logs.
Original fresh run SHA256:
`0d5bfea836eb7c82ce054784bda1aa2f8e56e8d4b0368e6e8bb8451aa86a4a5b`.

Audit harness mistakes were corrected before accepting any result: the first
private model/venv bind lacked recursive submount propagation, and an initial
L1 view hid its own paths. Their logs remain outside Git as rejected harness
attempts; neither is charged to a product lane. The accepted outcomes above
come from corrected namespaces with unchanged documented builders.

No GPU acceptance was rerun, no >4-GiB guest was started, and no runtime/model
performance is inferred from these shared-host build durations.

Refreshed generalized-image SHA256:
`8c1591ce94ce62d12c7f3d82c26bea23d82d3f06829fadd0bb11b1e416b8c7b3`.
This fresh offline build is separate from the owning lane's two accepted
historical GPU runs, whose 640 token values and console/manifest hashes were
checked read-only by this audit.
