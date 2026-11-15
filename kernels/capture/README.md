# Capture inputs

This package owns offline original-device capture input handling. replay.py
checks paired bring-up records; program.py imports their named instructions
and emits a binary bootstrap. linears.py and attention.py run original CUDA
workers and admit an already published observer. oracle.py and rotary.py retain
original-worker reference/coefficient production. Evaluation orchestration is
in eval/native.py; no runtime owner or model inference is defined here.

The old native Rust shell and its C-binding diagnostics are removed. The dead
C observer compiler and generated C hardware-header writer are removed too.
No raw recording, existing observer library or model payload was deleted.

A new Rust observer/producer that regenerates every capture input is not yet
implemented. Existing raw inputs and published observers remain readable; this
relocation is not proof of fresh capture, GPU replay, serving or reproduction.
The remaining serve/kernels recorder tooling needs consolidation here after
its actual replacement covers every selected input. Never copy the retired C
reference back into this tree to make a capture build pass.
