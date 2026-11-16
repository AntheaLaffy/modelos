# Image input serializers

The public offline interface is `modelos capture`; `tools/build.py` consumes
the selected `inputs.json`. Runtime readers and activation live in `os/image`.

`initializers` binds Tensor sources; `code_banks` admits original code banks;
`program_templates` describes original QMD/PB templates; `semaphores` lowers
declared dependencies. `tokenizer_import` reads original model metadata.
`paged_programs` and `paged_image` describe the original paged input family.
`entry_library` admits observed ELF entries without packing captured arguments.
The model/family/origin identifiers in their data remain the producer's own.

Dependencies are the original immutable checkpoint/capture inputs and the
sole canonical build directory. The Flash weight pack stays readonly beside
its small cold-parts disk. The canonical system publisher produces one GPT/ESP;
its transient raw writer input is removed before publication.

Metadata checks are in `tests/` and `kernels/capture/offload/test_*.py`.
The explicit `rebuild.json` recipe drives full byte reconstruction without
publishing another Image; its receipt grants no inference or performance result.

Entry-library provenance records original paths/module IDs and launch ABI. It
compares original bytes and decoded entry referents directly; no input, output
or report digests are computed.

`python -m kernels.capture.image.native_compile MODEL BASE OUTPUT --dry-run`
shows the source instantiations for a model Program bank. Elementwise kernels
use the requested Image dimensions; attention reuses the base only when its
compiled Q/KV/head geometry matches, otherwise it instantiates the same
upstream source. This does not publish an Image or qualify inference.
