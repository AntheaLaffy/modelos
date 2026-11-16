# models

The Python half of the model adapters. `kernels/capture` imports
`models.flash...` and `models.qwen3...` from the repository root to build and
check an Image; the Rust adapters that consume that Image's records are in
`os/models/`.

## What it is

- `flash/` - the Flash Image builders: programs, weights, state, tiers, the
  Live records and the prompt encoder.
- `qwen3/` - the Qwen3 Image producer: tensor layout, copy ranges, groups.
- `catalog/` - one TOML per model, naming its Image key and geometry.

No `.rs` file lives here. `706b982b` moved all sixty to `os/models/`, because
this directory is a Python package resolved from the repository root.

## Public interface

`models.flash.{programs,weights,state,tier,live,prompt}` and
`models.qwen3.producer`, each with the `prepare`/`encode`/`metadata` entries
`kernels/capture` calls.

## Depends on

The selected Image's records and the checkpoints outside the checkout. Nothing
under `os/`; the direction is one way, `os/models/` -> here by reading the
same catalogs.

## Test

`./modelos test unit`, and `tests/test_flash_prompt.py`,
`tests/test_vllm_image.py`, `models/qwen3/test_producer.py`.
