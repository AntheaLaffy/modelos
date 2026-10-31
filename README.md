# ModelOS

ModelOS is a research prototype of a **model-specialized operating system**: a
machine dedicated to running AI models should not run a general-purpose OS with
a model runtime on top that re-implements scheduling, memory management and
isolation. ModelOS collapses the two layers. Model execution is the OS's native
abstraction: scheduling, memory ownership, isolation and lifecycle are organized
around model instances, inference requests and training jobs instead of
processes.

The implementation starts from the Linux kernel source: it keeps the hardware
drivers and low-level mechanisms, removes the process/user-space/POSIX layer,
runs the model runtime in a single privileged address space, and compiles the
model into megakernels at load time instead of using a serving engine such as
vLLM.

## Status

Early research. Nothing here is a working system yet.

| Track | Where | State |
| --- | --- | --- |
| Story, abstractions, claims, evaluation plan | [docs/design.md](docs/design.md) | draft |
| Operator instructions (governing) | [docs/user-instruction.md](docs/user-instruction.md) | living |
| Related work and literature numbers | [docs/related-work.md](docs/related-work.md), `docs/research/` | in progress |
| Kernel trimming and boot in a VM | `kernel/`, `docs/kernel-trim/` | starting |

## Layout

```text
docs/        design, operator instructions, related work, research notes
kernel/      Linux configs, patches and build/boot scripts (no vendored Linux tree)
```

The Linux source tree is kept outside this repository (in the Workspace at
`/workspaces/src/linux`); only configs, patches and scripts are committed.

## License

Not yet chosen; the repository is private.
