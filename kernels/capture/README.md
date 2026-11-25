# Capture and Image inputs

`./modelos capture` owns offline original-device input reconstruction and
Image packaging. It reads retained checkpoints, ELF files, recordings and
producer receipts. Runtime activation lives in `os/image`.

```sh
./modelos capture inputs kernels/capture/image/inputs.json
./modelos capture verify kernels/capture/image/inputs.json
./modelos capture rebuild kernels/capture/image/inputs.json --sources kernels/capture/image/rebuild.json --output /workspaces/core/mtp-build/capture/reconstructed
```

`inputs` describes producers; `verify` re-encodes bootstrap/directories and
admits original inputs; `rebuild` compares full source banks and metadata.
The recipe explicitly marks seven old 0.6B ELF roles as existing-Image binary
observations. They have no fresh upstream compiler provenance claim.

`image/` holds serializers, initializers, code banks, program templates,
semaphores, tokenizer import and paged input contracts. `recording/` reads raw
records; `offload/` recovers original-engine publication/link metadata;
`environment/` prepares pinned host inputs. `cpu.py` compiles unchanged
Strata/ggml/musl objects; `mmq.py`/`mmq.rs` read original host launch metadata.
Use `./modelos capture --help` for publication and reference subcommands.
A full-weight fine-tune's Image is `capture weights` over its checkpoint, then
`capture finetune BASE --weights W --catalog C --output O`: its own weights and
rotary rows with the base Image's unchanged Program bank and numerical records.

Inspection and nonpublishing reconstruction hold both canonical SH leases;
Image publication takes both EX, and the derived MMQ tool has its own writer
lock. Generated input objects stay in the sole build; every model has one Image.
Raw evidence stays. Live capture requires an explicit published observer.

Offline training exporters live in [tools/training](../../tools/training/README.md);
worker orchestration stays in `eval`. The [reconstruction report](../../docs/reports/capture-image-consolidation.md)
records exact byte checks, CPU cases and their qualification boundaries.
