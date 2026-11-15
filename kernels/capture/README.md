# Original capture and Image production

`./modelos capture` is the offline entry. It owns `image` packaging,
`recording` readers, original-engine `offload` capture/link metadata,
the pinned host `environment`. Offline training exporters are in `tools/training`. The production CPU
compiler is `cpu.py`; it compiles unchanged Strata/ggml kernels into the
canonical build. Evaluation and original-worker orchestration live in `eval`.

The selected input list is `kernels/capture/image/inputs.json`. Run:

```sh
./modelos capture inputs kernels/capture/image/inputs.json
./modelos capture verify kernels/capture/image/inputs.json
./modelos capture environment --help
```

`inputs` describes source records and producers. `verify` re-encodes the
bootstrap and native directories, checks declared bank padding and admits
Flash parts, tokenizer and original reference. Its receipt explicitly excludes
fresh capture, body reconstruction, GPU execution and numerical qualification.

For an explicitly relocated checkpoint mapping (Image disk path to checkpoint
path), add `--checkpoints SOURCES.json` to `verify`. `--plan-only` validates
source shard ranges and every semantic tensor extent; omitting it streams the
existing checkpoint packer into a byte comparator against the selected Image.
This never creates a packed weight copy or a second Image. Kernel, rotary and
Flash initializer reconstruction need their own original-source receipts.

`rebuild` reconstructs and compares every selected input against an explicit
retained-source recipe. The current recipe is `image/rebuild.json`:

```sh
./modelos capture rebuild kernels/capture/image/inputs.json \
  --sources kernels/capture/image/rebuild.json \
  --output /workspaces/core/mtp-build/capture/reconstructed
```

The output contains partial input objects and a receipt. It never publishes
a second model Image, boot Image or base. The source recipe explicitly records
which original module bytes have only existing-Image provenance. Recompiling
the current upstream source did not reproduce those old ELF bytes; no fresh
compiler/capture origin or clean-machine qualification follows.

The publication commands are `boot`, `weights`, `programs`, `image`, `publish`
and `parts`. `import-boot` imports an original compiled bring-up recording;
`promote-boot` regenerates its paired handoff metadata from the retained
producer receipt. `flash` rebuilds cold Program/initializer inputs from an
explicit source recipe and can compare them with the sole selected parts disk.
`native-source` checks full original ELF and rotary inputs and emits a source
manifest for `programs`. `mmq` obtains the unchanged ggml launch configuration
through a Rust bridge. No CUDA context is created by these offline commands.

When an old packaging cache has gone, `record-programs` can explicitly retain
selected ELF bytes from their existing Image as raw input evidence. Its
receipt identifies the Image extent and makes no claim of fresh upstream
compilation/capture provenance. Such records preserve original opaque code;
they do not qualify it as a new production export. Publication uses the
canonical serializers and both exclusive build leases. Inspection and nonpublishing reconstruction hold both shared leases;
the derived MMQ compiler has its own exclusive lock. Raw recordings are inputs, never
disposable output. A new model Image replaces its previous publication; never
retain a second model Image or build tree.

`reference` records the original running worker with the manifest's existing
prompts and lengths. Original CUDA workers in `linears.py`, `attention.py`,
`rotary.py` and `offload` keep kernel payloads unchanged. Published observers
remain explicit inputs. The retired C observer and alternate capture-kernel
builder depended on removed sources and are deleted. A fresh observer rebuild
is not qualified by the retained-input checks.

The normal build consumes these inputs through `native.prepare_program` and
`image` admission; runtime readers and activation are in `os/image`. No model
inference, extra guest launcher or alternate kernel build lives here.
