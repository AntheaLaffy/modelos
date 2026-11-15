# ModelOS

ModelOS is a research OS whose unit of work is the **Request**, whose round is
the **Step**, and whose memory is **model objects**: weights, KV, experts and
programs placed by the runtime, not pages handed out by an MMU. It boots from
the early x86 code in the Linux source tree and then owns the machine: no
tasks, no periodic tick, no buddy/SLUB, no sockets, no NVIDIA RM. A polled NIC
and Rust HTTP/SSE serve text; the owner core does HTTP, tokenization, batching
and GPU post/poll, and worker cores run Ops. The CPU Expert path is linked
and one Expert's ring-0 call matches its host reference, but no model request
dispatches to a worker core yet, so an AP currently serves preparation and
then waits.
Core roles and object placement can change between Steps. The invariants and
the target contracts are in [the design](docs/design.md).

## Status

The runtime is Rust in `os/` and `models/`, and the C envelope is out of the
tree. As of the 2026-11-15 review the entry links — `start_kernel`,
`role_fault` and the boot envelope are Rust — but a boot does not yet reach a
served Request:

- the boot allocator and object table work, so an **Instance can be created**;
- `Gpu::load` records metadata; the real model binding and per-Work builders
  are being wired, so **no model has run end to end in the current tree**;
- a native Image's selected model is admitted, bound and served on the control
  plane: its header, directory and body are read, its tokenizer is bound to
  that Image, and `GET /modelos_stats` answers 200 — with no model arithmetic
  in that path;
- the NIC is a Rust device driver (`os/nic`, polled through
  `os/net`); a real guest answers HTTP 200 on it;
- the CPU worker path runs the production Expert objects through
  `ProductionKernels`, and one Expert's ring-0 call has matched its host
  reference; a full model request on the CPU has not run, and no model
  request reaches a worker core yet;

Previously measured numbers belong to earlier trees and earlier setups; they are
kept in [`results/`](results/README.md) with their boundaries. Nothing in this
README re-states them. The current review list is [`docs/todo.md`](docs/todo.md).

## Quick start

```sh
./modelos build          # one kernel and one Image; needs the pinned inputs below
./modelos test unit      # the OS library tests (cargo test --lib); no VM, no GPU
```

`./modelos build` needs the pinned Linux source and the prepared local inputs
(toolchain, firmware, weights, licensed programs); see
[getting started](docs/getting-started.md) and
[environment](docs/environment.md). CPU and GPU guest suites need QEMU/KVM and,
for GPU, the frozen VFIO devices under the one GPU lock; see
[evaluation](docs/osdi/plan.md).

## Layout

| Directory | What it is |
|---|---|
| `os/` | The runtime: engine, server, platform, image, memory, devices |
| `models/` | Model adapters, one module per model family, as data over Ops |
| `kernel/`, `kernels/` | Public source pins, configs, capture and the role crate |
| `eval/`, `bench/` | Guest/launcher harness, baselines, benchmark scenes |
| `tests/` | Integration tests and shared fixtures |
| `tools/` | Build, paths, receipts and repository scripts |
| `docs/` | Design, engineering, guides, research and project records |
| `results/` | Retained measurements and their boundaries |
| `serve/` | Older serving tree; empties into `os/` as it is rewritten |

[Repository layout](docs/repo-layout.md) has the full form, with each
directory's owner and its one public interface.

## Reading

- [Design](docs/design.md): the target contracts.
- [Engineering](docs/engineering.md): how the runtime is put together.
- [Getting started](docs/getting-started.md) and [environment](docs/environment.md): inputs and paths.
- [Documentation index](docs/README.md): everything else, by reader.
- [Contributing](CONTRIBUTING.md): one tree, commits, tests.
- [License](LICENSE) (MIT) and [NOTICE](NOTICE) for GPL and third-party exceptions.
