# Training input tools

Build-host PyTorch references and backward, optimizer and LoRA exporters.
They retain original worker inputs, outputs and compiled kernel metadata;
the model recipe and text are inputs, not runtime configuration code.

The public input API is `reference.prepare` / `reference.verify`. Existing
worker orchestration remains `eval/training.py` in the one job framework;
`modelos capture environment --training DIR` only prepares its pinned inputs.
Runtime Jobs and Steps remain in `os/engine/training.rs`.

These tools depend on the original framework environment, model files and
capture ABI readers. Import/freeze/metadata checks run in `tests/test_framework.py`.
No GPU training or performance qualification follows from moving this package.
