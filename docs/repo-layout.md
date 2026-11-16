# Repository layout

One tree, one kernel, one build directory and one Image at any time; see
[contributing](../CONTRIBUTING.md). Each row gives the directory, who owns it,
and the one interface it presents to the rest of the tree.

## Runtime

| Directory | Owner | Public interface |
|---|---|---|
| `os/lib.rs` | flash | The crate: `Image`, `Instance`, `Envelope`, `memory`, `gpu` |
| `os/engine` | flash | `Step`, `Op`, `Device`, `Worker`, `owner_loop::pass_once`, `boot_stages::Owner` |
| `models/src/qwen3/execution` | codex | `Binding`, `Round`, `Plan`: the model-compiler seam |
| `os/server` | flash | HTTP/SSE framing, body decode, admission |
| `os/platform` | flash | `boot::Stage`, `entry::start_kernel`, `envelope`, `processor`, `wait`, `mmio` |
| `os/image` | codex | `Image`, `Envelope`, `NativeHeader`, `BootCatalogue`, `ModelSource` |
| `os/memory` | codex | `ObjectMemory`: placement, `Commit`, pinning, Moves |
| `os/resources` | codex | `Error`, `Range`, `ObjectId`, `SourceExtent` (shared leaf) |
| `os/gpu` | codex | `Device` ops over channels, faults, BAR, page tables |
| `os/disk` | codex | `DiskDevice`, NVMe queues, `BlockQueue` |
| `os/nic`, `os/net` | flash | The polled virtio-net device and the stack over it; `net::{Transport, Flush}` are the traits `server::serve` takes |
| `os/pci.rs` | flash | Config space and BARs, shared by the devices |
| `os/boot` | flash | The kernel-side link: the `obj-y` list and `head.S` the Image enters (its Rust half is `engine::boot_stages`) |

## Models and kernel

| Directory | Owner | Public interface |
|---|---|---|
| `models/src/` | codex | `activation::FACTORY` implements the OS model traits; per-family tensor views and Program builders |
| `models/` | codex | Python inputs beside the Rust crate: `catalog` (one TOML per model, its Image key and geometry) and the builders `kernels/capture` imports |
| `kernel/role` | flash | The `staticlib` the kernel image links (`start_kernel`) |
| `kernel/configs` | codex | The one generated Linux configuration |
| `kernels/capture` | codex | The capture root: the one offline input producer |

## Harness, evidence and tools

| Directory | Owner | Public interface |
|---|---|---|
| `eval/` | flash | Job model, guest launch, baselines, counters |
| `bench/` | flash | Scenes, corpora, agreement checks |
| `tests/` | flash | Integration tests and shared fixtures |
| `tools/` | flash | `build.py`, `paths.py`, receipts, `test_runtime.py` |
| `results/` | — | Retained measurements; `index.jsonl` plus plan tables |
| `docs/` | coordinator | Guides, design, paper, project records |
| `references/` | — | Papers and upstream sources behind `docs/` |
| `LICENSES/` | — | The full text of each licence the tree uses |

## Rules for a directory

- One owner writes it; another lane may edit it and announces the edit in
  `COORDINATION.md`.
- Its README says what it does, its one public interface, what it depends on
  and how to test it.
- `os/resources` is the leaf everything may depend on; no runtime module
  reaches into `tests/` or re-exports another module's types.
- Doc comments: every module file opens with `//!`, every public item carries
  `///`. A rewrite ships its README and doc comments in the same commit.
