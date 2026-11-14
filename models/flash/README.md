# Flash architecture

The prompt catalogue binds original Strata and NVIDIA modules at activation.
Its binary part owns module extents, mangled entry names, MMQ and quantization
rows, NVIDIA device-symbol ownership, and the source engine's prompt chunk.

`prompt.h` names stable architecture operations. The catalogue includes the
original fused device histogram role. Earlier wire versions are rejected;
original module bytes remain unchanged. Prompt catalogue version 4
carries original weight views, GGUF geometry, scalar bit patterns and format
block geometry, and retains the original fused histogram role introduced by
version 2, plus the original device placement role. Versions 1, 2 and 3 are
rejected. Optional operation slots remain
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
calls these adapters. Weight facts are encoded into the selected Image and admitted by weights.rs.
The Weights subrecord version 3 carries original rotary operands and the
execution-only GDN convolution offset and PLE convolution address. Versions 1
and 2 are rejected. GDN base/stride and PLE history borrow Memory's canonical
bound running layout after its initialization fence. Their old generated C
constants are deleted. QSA pool and indexer operands borrow that same canonical Memory layout, including
the original GPU page-table address. Workspace capacity uses every bound layer.
No generated GDN, PLE or QSA state tables or model-count compile guards remain;
checkpoint encoding and Commit belong to Memory.

The charged prompt workspace also owns the per-layer CPU/GPU observations.
Its extents use the admitted layer count, and binding zeroes those arrays
before their first use. Runtime allocation and retirement stay with the
Engine's existing Object and fence ports.
