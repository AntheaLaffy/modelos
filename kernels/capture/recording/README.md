# Recording readers

These host tools read original module, graph, launch and allocation recordings.
They do not execute model Steps or provide GPU arithmetic.

`entry_identity.fingerprint(path, name)` returns original normalized section
bytes, relocation referents and supported metadata for direct comparison. No
input, output or report digest is computed. The entry library consumes this
representation; the inventory reader supplies ELF sections and parameter ABI.

Run the selected `tests.test_entry_identity` metadata cases and the retained
original-module case. These are CPU serializer checks, not GPU qualification.

`worker_reference.py` records original-worker reference responses and
`reference_probe.py` reads the worker's Image layout. Their names describe
functions; original engine/module provenance inside records stays unchanged.

`bench/scripts/kernel-capture.sh` wraps a scene's selected stock launcher.
Its `timeline_capture.library` selects the existing host observer. Optional
`python_hooks` records Triton's original cubins and launch metadata and
PyTorch's instantiated decode graph templates. The closed-loop client labels
reference and production phases in the job's `kernel-capture/phase` file.
The hooks observe calls without changing model arithmetic or engine settings;
instrumented times are diagnostic. Triton artifacts use process-local IDs.

For Qwen3.8-27B NVFP4, dry-run and submit the scene
`qwen38-27b-nvfp4-sglang-capture`. It retains the accepted stock launcher and
three floor shapes, with one paired repeat each for extraction. The existing
uninstrumented run remains the timing baseline. Read the result with:

```sh
python3 -m kernels.capture.recording.inventory JOB/kernel-capture --output JOB/kernel-inventory.json
```

The inventory distinguishes witnessed launches from loaded-only modules and
reports unresolved identities and graph observation errors. Parameters from
graph templates are observed at instantiation; graph-exec updates and DAG
edges require the observer's separate raw records. A dump is a program input,
not evidence that a native ModelOS request completed.

The `qwen38-27b-nvfp4-source` scene observes the original model loader after
post-processing. It streams named text-model tensors in physical storage
order, preserving shape, strides, original VAs and aliases. Only a chunk is
copied to CPU at a time; vision parameters are outside the selected prefixes.
The resulting payload is raw source evidence, not a native model Image.
Failures are named in `tensor-error-*.json` while the stock engine continues.
The scene mounts the guest's existing dedicated job export with `cache=none`
so host phase publications are visible to the observers. This does not change
the baseline launcher or its timing scene.

`layout.py` compiles a host-only member-layout observer for the original
SM120 NVFP4 CUTLASS Params type. It includes the installed original headers;
it defines no device function and calls no CUDA initialization or launch API.
The replaceable executable lives under the sole build; `--receipt` names a
new raw evidence directory so later compilations preserve earlier logs and
results. Dry-run its input plan before starting the detached host build.
All type observation uses FlashInfer's original vendored CCCL include order.
`--attention-config FILE` additionally includes the existing generated
FlashInfer config and reports its full `PagedParams` pointer/scalar layout.
This file is an explicit immutable source input; it is neither copied nor
regenerated. Observing a type does not qualify its runtime argument binding.

The post-load observer can select an explicit offline `producer` callable,
`directory` and `arguments` instead of the full tensor export. This uses the
same original-loader return hook and restores its profiler before observing.
For `models.qwen3_5.probe.capture`, the stock model's own linear methods warm
and capture one graph per distinct loaded storage/geometry at the requested
row count. The retained inputs, two output samples and tensor identities are
source evidence. An observer error is still recorded explicitly while the
stock engine continues; a successful frontend alone does not prove extraction.
Graph memset nodes retain the original driver descriptor, including pitch
and element width. Logical payload and the full pitched address span are
reported independently; inspection changes neither graph nor memory.

The inventory reads raw CUPTI JSONL incrementally, counting every event while
retaining only the module/launch/graph records its report consumes. Activity
and API timeline rows remain in the original raw files. Their volume does
not require a second in-memory copy during module/ABI resolution.
