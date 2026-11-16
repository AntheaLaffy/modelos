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

The runtime is Rust in `os/`, model adapters included (`os/models/`); the C envelope is out of the tree.
A boot reaches a served Request, and a native Image's selected model answers
one:

- the entry is Rust (`start_kernel`, `role_fault`, the boot envelope), and it
  runs every boot stage as an owner pass — disk, payloads, GPU restore, the
  Image's header/directory/body, its tokenizer, and acceptance;
- a native Image's model is admitted, bound and served on the control plane,
  with no model arithmetic in that path; a GPU request has answered with an
  exact 128-token Qwen3-0.6B response, receipt and evidence in
  [`docs/reports/native-request.md`](docs/reports/native-request.md);
- the CPU Expert path is linked and one ring-0 call matches its host
  reference, but no model request reaches a worker core yet, so an AP serves
  preparation and then waits.

Numbers belong to the tree that measured them, with their boundaries, in
[`results/`](results/README.md). The current work list is
[`docs/todo.md`](docs/todo.md).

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
| `os/models/` | Model adapters, one module per model family, as data over Ops |
| `models/` | The Python half those adapters share: catalogs and the image builders `kernels/capture` imports |
| `kernel/`, `kernels/` | Public source pins, configs, capture and the role crate |
| `eval/`, `bench/` | Guest/launcher harness, baselines, benchmark scenes |
| `tests/` | Integration tests and shared fixtures |
| `tools/` | Build, paths, receipts and repository scripts |
| `docs/` | Design, engineering, guides, research and project records |
| `results/` | Retained measurements and their boundaries |

[Repository layout](docs/repo-layout.md) has the full form, with each
directory's owner and its one public interface.

## Reading

- [Design](docs/design.md): the target contracts.
- [Engineering](docs/engineering.md): how the runtime is put together.
- [Getting started](docs/getting-started.md) and [environment](docs/environment.md): inputs and paths.
- [Documentation index](docs/README.md): everything else, by reader.
- [Contributing](CONTRIBUTING.md): one tree, commits, tests.
- [License](LICENSE) (MIT) and [NOTICE](NOTICE) for GPL and third-party exceptions.
