# ModelOS

ModelOS is a research OS for model serving. A trimmed Linux kernel runs a Rust
model-object core and GPU inference in ring 0, without user processes or libcuda
on the serving node. Ordinary Linux and the full NVIDIA stack capture the
production engine before deployment. Kernel drivers, page tables, interrupts,
NVIDIA RM and firmware remain.

**Working prototype, incomplete evaluation.** Qwen3-0.6B production Graph
capture/replay, bounded TCP serving and Image/Instance/Request ownership work.
Training Jobs, general asynchronous Tasks and reusable device recovery do not.
The default text gateway remains external; an in-kernel HTTP/tokenizer option
exists but lacks final serving qualification. Production chunked prefill and
prefix-cache coverage are incomplete. The 2× SGLang target and a causal OS
performance advantage have not been demonstrated. See the code-backed
[status table](docs/STATUS.md), not older experiment headlines.

## Try it

Linux x86-64 and Rust **1.98.1** suffice for the GPU-free core check:

```sh
git clone https://github.com/yunwei37/modelos.git
cd modelos
cargo build --manifest-path serve/core/Cargo.toml
cargo test --manifest-path serve/core/Cargo.toml
```

This checks object ownership and scheduling with a CPU fixture; it does not
run an LLM. [CI](.github/workflows/ci.yml) builds the same core without a GPU.

The GPU prototype currently targets an RTX 5090 **32 GiB** in KVM/VFIO.
[Clean-machine bootstrap](bootstrap/README.md) constructs an isolated pinned
Ubuntu build environment without the prepared Workspace. Its CPU path has
passed a fresh-container check; the GPU continuation awaits the freeze run.
Supply licensed driver/firmware/cuBLAS and weights in a local input manifest.
[Getting started](docs/getting-started.md) also retains the existing image interface:

```sh
export PATH="$PWD:$PATH"
modelos image build --help
modelos image run --help
```

`modelos` is the single product entry point; it dispatches bootstrap/serve and
forwards image commands to the existing compiler CLI.
Low-level builders and measurement controls are internal tools. GPU work needs
exclusive hardware access; installation and CI start no GPU jobs.

## Find things

| Location | Purpose |
|---|---|
| [docs/README.md](docs/README.md) | Short documentation index |
| [docs/architecture.md](docs/architecture.md) | Implemented components and limits |
| [docs/design.md](docs/design.md) | Coordinator-owned target contracts |
| [docs/osdi/plan.md](docs/osdi/plan.md) | Evaluation v2; final tables not run |
| [serve/core](serve/core/README.md) | Rust ownership/scheduling core and bindings |
| [Production adapter](serve/gpu-l1/generic/README.md) | Captured production-image path |
| [results](results/README.md) | Numeric index, provenance gaps and final-table destinations |
| [experiments](experiments/README.md) | Retired DPS, L2, kexec and OMP work |
| [Maintenance](docs/maintenance/README.md) | Directory consumers, migration receipts, release findings |

Read [CONTRIBUTING.md](CONTRIBUTING.md) before changing shared work. Original
ModelOS code uses [MIT](LICENSE), with explicit GPL/third-party exceptions in
[NOTICE](NOTICE). Forks, copied upstream sources, firmware and locally extracted
cuBLAS code retain their own terms.

For a local publication tree, see [export instructions](docs/release-export.md).
Export never publishes; the coordinator reviews its findings and the operator
must authorize publication.
