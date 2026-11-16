# Model implementations and inputs

The Rust crate `modelos-models` lives in `src/`. It implements OS model traits
and builds Programs from admitted Image facts and original tensor/code views.
The executable supplies `activation::FACTORY` to the OS entry; the OS does not
import architectures. Image owns allocation and initialization fences, and the
original Instance owns scheduling, device submission and canonical Commit.

The public Rust interface is the factory plus `qwen3` and `flash` builders.
Dependencies point from this crate to `modelos-core`. See [src](src/README.md)
for the current execution boundary and unqualified features.

The Python namespace remains `models.flash` and `models.qwen3`, beside the
unchanged `catalog/` inputs. Capture tools use their `prepare`/`encode`/`metadata`
interfaces. Cargo's `src/` layout avoids a Python module-name collision; no
compatibility copy, forwarding Rust module or duplicate input package exists.

Run `cargo test --manifest-path models/Cargo.toml` with the canonical
`/workspaces/core/mtp-build/cargo` target. Python input checks run through
`./modelos test unit`. CPU command/schema tests emulate device math and fences;
only the retained unified boot request receipts qualify actual GPU inference.

Capacity growth uses the same activation factory and forward compiler. The
model's token-capacity layout query supplies exact state and metadata extents;
the OS reserves backing and rebuilds through its existing owner Steps.
