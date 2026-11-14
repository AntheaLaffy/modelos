# tests

Unit tests for the C and Rust that runs in the image, and the Python that
checks it. Tests live next to the code they test where the code has its own
module (`serve/*/tests/`, `serve/replay/tests/`); this directory holds the
tests that cross modules and the C object tests built as small programs.

```sh
./modelos test unit     # the Python and host-side C tests, no VM
./modelos test cpu      # boots the image without a GPU, runs the fixture
./modelos test gpu      # boots the image on the GPU
./modelos test perf     # the timed scenes
```

## Naming

- `test_*.py` — Python tests, run by `unittest`. A test that needs an image
  or a GPU says so and is skipped under `unit`.
- `*.c` — a self-contained program linked against the module under test, with
  a `main` that prints its result. These exist for code that cannot be linked
  into Python, mostly the object tables and the ring.

## Which test to add

A test catches a bug a consumer could see: an API contract, a boundary, a
rounding rule. It is not a test of wiring, of a printed message, or of a
default that nothing depends on. When a changed contract breaks an existing
test, update that test; do not re-pin the old behaviour.

A GPU behaviour with no unit-testable surface is proven by a run, and the run's
job directory is the evidence. `tests/` does not simulate a GPU.

`run.sh` is not the runner any more — use `./modelos test`.