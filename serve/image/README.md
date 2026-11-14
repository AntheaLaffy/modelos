# Model Image inputs

This directory builds and validates immutable model inputs. Device code comes
from original engine binaries; these tools describe and package it.

- Native weights, rotary coefficients and Programs are laid out by
  native_image.py. native_descriptor.py publishes their semantic directory:
  model identity, geometry, serving demand and typed tensor/Program extents.
- model_disk.py attaches model inputs separately from the system boot Image.
  The owner reads the directory at activation. Core identity and capacity come
  from the loaded Instance through the C/Rust ABI, rather than generated Rust
  constants or a build-time VRAM reservation.
- native_boot.py packages device initialization. Captured device initialization
  is not a model identity or a native serving schedule.
- strata_data.py, strata_programs.py and strata_graphs.py describe retained
  Flash inputs. Their generated C binding and the legacy paired-training C
  descriptor still need migration to finish activation-only model binding.
- text.py and strata_tokenizer.py bind the actual tokenizer inputs.

The runtime owner is in ../engine; the core Image/Instance contract is in
../core. CPU producer tests validate layouts and directories without qualifying
GPU arithmetic. Functional GPU acceptance must compare actual outputs with the
reference engine; it is separate from timing.
