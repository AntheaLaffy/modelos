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
  Flash inputs. flash_descriptor.py appends model identity to the immutable
  initialization source, together with original Program banks and aliases.
  Rust checks Program and Tensor/control bank/span/alias tables and sizes
  mutable metadata from admitted counts. The Image loader owns source borrows
  and fences through retirement. These tables have no generated C binding.
  Original graph templates, context, counters, ranks and wait patch points
  also enter the runtime directory; no Graph C arrays or shape maxima remain.
  Draft/live ports, prefill geometry, tokenizer offsets and Expert topology
  still need migration from generated C tables. Paired training requires a runtime Job descriptor before admission.
- text.py and strata_tokenizer.py bind the actual tokenizer inputs.

The runtime owner is in ../engine; the core Image/Instance contract is in
../core. CPU producer tests validate layouts and directories without qualifying
GPU arithmetic. Functional GPU acceptance must compare actual outputs with the
reference engine; it is separate from timing.

## Flash device rendezvous

`strata_waits.py` binds the Image's `offload_programs.wait_program` descriptor
(`module`, `entry`) to the original ELF ptr/u32 parameter ABI and compares its
complete text directly with the loaded Program banks. `strata_graphs.py` requires
all plain window waits to lower. It emits causal ranks, publication ownership
and live parameter patch points; the native wait-chain backend posts hardware
semaphore acquires with TSG switching. Runtime operands come from the live slot's
controls and must name that Instance's bounded handshake flags. A malformed
binding fails preparation. There is no policy knob or spin fallback.

Run the adjacent CPU functional checks with
`python3 -m unittest serve.image.test_strata_waits`. They compile the actual
owner translation unit, relocate every retained window publication, and exercise
the native lowering against its original QMD/CB operands. Device execution and
reference-output acceptance are separate functional checks; this is no timing
qualification. Conditional and copy-with-wait Programs retain their original
semantics until their effects can be expressed by the same Program compiler.

Native bootstrap publication replaces the selected base's `bootstrap.json`
atomically and references retained producer tapes. Replacing generated named
bring-up objects is serialized by the canonical build writer. Existing tapes
and job recordings stay untouched; no second active base is created. The
adjacent `test_native_boot_promotion.py` checks preservation on both a valid
replacement and an incomplete-recording rejection.


Architecture-specific checkpoint packing belongs to `models/<architecture>`.
Qwen3's public builder is `models.qwen3.producer`; immutable input JSON and
source labels share `metadata.py`. The former `native_model.py` and its
duplicate location for Qwen tensor semantics are removed.


Native runtime publication uses `native_descriptor.encode` and the v3 model
disk directory. The unused `native_image.emit_header` path, which baked model
geometry and tensor/program tables into C, has been deleted together with
its old fixture path. Metadata checks use the actual runtime directory;
the Rust/C decoder checks remain the serving ABI evidence.

Original-engine source arguments are read once by metadata.source_arguments,
which recognizes config.json or capture-config.json explicitly. A producer's
frozen source_args must agree with that run. Context and prompt chunk sizes
therefore come from the original run rather than a default or file-layout
inference. tools/offload/initial_sources.py supplies same-capture Tensor input
metadata; program_family no longer relocates a sibling capture by allocation
order.
