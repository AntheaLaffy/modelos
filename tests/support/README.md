# Test support

The helpers the Python tests build fixtures with, so a fixture is encoded in
one place and the tests read it back through the same functions.

## What it is

`flash_image.py` encodes a Flash Image: `encode`, `source_catalog`,
`programs` and `tensors` produce the catalogue, Program and tensor bytes the
Rust readers are tested against. `checkpoint.py` builds a placement object
(`placement_object`) for the checkpoint tests. `window.py` supplies the
capture window records.

Test scaffolding only: nothing here ships, and no test asserts on this module
itself.

## Public interface

`flash_image.{encode, source_catalog, programs, tensors}`,
`checkpoint.placement_object`, and `window`'s record builders.

## Depends on

The standard library and the Image format the Rust reader parses. It reads no
device and starts no guest.

## Test

Each helper is exercised by the tests that import it: `test_boot_catalogue.py`
and `test_flash_parts.py` for `flash_image`, `test_framework.py` for
`checkpoint`. Run `python3 -m pytest tests/`; a helper with no importer would
show up as dead weight.