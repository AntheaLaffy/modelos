# Flash architecture

The prompt catalogue binds original Strata and NVIDIA modules at activation.
Its binary part owns module extents, mangled entry names, MMQ and quantization
rows, NVIDIA device-symbol ownership, and the source engine's prompt chunk.

`prompt.h` names stable architecture operations. Optional operation slots remain
empty when the selected Image does not carry them; variable MMQ entries follow
those slots. No generated C model table participates in this binding.

The Rust reader checks the full part before publishing borrowed views. Its
layout and binding functions size the charged RAM Object from the admitted
counts and the Engine's actual prepared-entry size and alignment, then
materialize the entry views into that same Object. The
Engine retains its immutable Image and charges its per-Image prepared entries,
module addresses and template offsets to one RAM Object through retirement.

Run `python3 -m unittest models.flash.test_prompt` for the encoder/actual Rust
ABI checks. This checks host metadata; real output agreement is reported by
the shared three-model smoke, not inferred from metadata admission.

programs.py selects the original opaque Strata/NVIDIA modules and binds
them to these operation roles. It never compiles device code. prompt.py
encodes the immutable catalogue that the Rust reader admits.

weights.py owns GGUF geometry and original tensor placement; state.py
owns the original Flash state-shape metadata. The generic Image producer
calls these adapters. Their remaining generated weight/state C tables still
need the runtime binding migration; checkpoint encoding and Commit belong
to Memory.
