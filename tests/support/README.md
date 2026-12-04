# Test support

The helpers the Python tests build fixtures with, so a fixture is encoded in
one place and the tests read it back through the same functions.

## What it is

`paths.rs` is the one place a Rust test names a host root: it reads the
repository's `paths.toml`, so a test builds `{local_nvme}/assets/...` or
`{boot_base}/compiled/plan.bin` from the same configuration the CLI and the
queued workers read. `present` asserts the file exists, so a test that needs
an asset names the one it wanted instead of returning quietly on a host
without it; `flash_parts` honours `MODELOS_FLASH_PARTS` as the Flash tests
already did.

`hybrid_input.rs` reads the published Image's final-sector directory and borrows
its native Live metadata; the transport page supplies only the source extents.
Retained previews supply the same directory suffix and extract its Live part
before binding the native schema.

`flash_image.py` encodes a Flash Image: `encode`, `source_catalog`,
`programs` and `tensors` produce the catalogue, Program and tensor bytes the
Rust readers are tested against. `checkpoint.py` builds a placement object
(`placement_object`) for the checkpoint tests. `window.py` supplies the
capture window records.

Test scaffolding only: nothing here ships, and no test asserts on this module
itself.

## Public interface

`flash_image.{encode, source_catalog, programs, tensors}`,
`checkpoint.placement_object`, `window`'s record builders, and
`paths::{root, asset, boot_asset, native_image, flash_parts, present}`.

## Depends on

The standard library and the Image format the Rust reader parses. It reads no
device and starts no guest.

## Test

Each helper is exercised by the tests that import it: `test_boot_catalogue.py`
and `test_flash_parts.py` for `flash_image`, `test_framework.py` for
`checkpoint`. Run `python3 -m pytest tests/`; a helper with no importer would
show up as dead weight.
