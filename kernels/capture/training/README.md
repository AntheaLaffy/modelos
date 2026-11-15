# Training capture inputs

This package exports original-framework backward, optimizer and LoRA inputs
and packages their compiled kernels and model Image data. Runtime training
belongs to `os/engine/training.rs`. Original-worker guest orchestration is
`eval/training.py`; numerical guest checks are in `tests/gpu_native/`.

Use the common capture package and the canonical build/job framework. These
exporters record actual source-worker inputs and outputs; preparing an input
is not a ModelOS training or performance result. Historical qualification
notes are retained in `docs/tmp/training-tools-history.md`.
