# tools

## What it is

Build, path and repository scripts. Nothing here runs inside the Image: each
tool reads the tree, the build directory or the retained evidence, and writes a
receipt, a report or an artifact.

## Public interface

| Tool | What it does |
|---|---|
| `build.py` | The one build: the kernel, the Image, and the `runtime-build.json` receipt |
| `test_runtime.py` | `./modelos test unit` — all discovered Rust targets and Python framework checks; failures are combined in `unit.json` |
| `native_input.rs` | Read the retained version-2 transport extents; published metadata is located by `image::Directory` from the final sector |
| `paths.py` | `paths`, the host roots from `paths.toml` |
| `runtime.py` | Partial-link a `staticlib` down to its own ABI roots |
| `audit.py` | Engineering candidates over the tree (no thresholds, no gate) |
| `repo_inventory.py` | The tree's shape, per top-level path |
| `catalog_results.py`, `index_result.py` | `results/index.jsonl` management |
| `capture_provenance.py`, `capture_timeline.py` | Trace a capture to its source |
| `export_release.py` | A tagged tree without history |

## Depends on

`paths.py` for the host roots; the toolchain under `paths['toolchain']`; the
canonical Cargo target directory in `.cargo/config.toml` (never override it).
The Image metadata publisher selects that same `<build>/cargo` directory
explicitly, so the host-test wrapper does not redirect its executable into
a rotating test slot. Its release optimization level is 2, matching the role.

## Test

`tools/` has no test suite of its own; the command that exercises the build
path is `./modelos build`, and the test path is `./modelos test unit`.

`./modelos build --debug-info` keeps DWARF in the same canonical runtime and
kernel for debugger observations. It preserves the release optimization level,
creates no second image or symbol artifact, and records the flag in the build
receipt. Changing the flag replaces that same build rather than reusing an
artifact with different debug metadata.
