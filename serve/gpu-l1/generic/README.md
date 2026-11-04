# Production image TCP adapter

Qwen3-0.6B BF16 uses the accepted SGLang 0.5.23 kernels and mega tuning from
`serve/kernels`. Linux SGLang is the comparison, not a second service engine.
This adapter retains prefill and decode programs in one captured GPU address
space. It uses the generic image compiler and restore runtime;
GPU instructions, QMDs, parameter blocks and dependencies remain opaque.
Only named integer input/attention tensors and sampled output slots are typed.

The reference guest requires the ordinary CUDA stack. The ModelOS guest has
no CUDA userspace, libcuda, init or initramfs. Core Rust Image/Instance/Request
objects own admission, scheduling and lifetime. Stable per-request KV rows
are shared across the captured graph buckets; a newcomer never causes a
resident's prefill to run again. Unsupported shapes fail admission.

On the Workspace, with at most one GPU job queued:

```sh
PATH="$PWD/serve/kernels:$PATH" modelos image build --engine sglang \
  --model /workspaces/models/qwen3-0.6b/hf --batch 4 --config CONFIG \
  --serve --reference QUALIFIED_CAPTURE/reference.json --output IMAGE
/workspaces/venvs/perf-sglang/bin/python serve/kernels/modelos image run IMAGE
```

`CONFIG` is the kernels lane's accepted command/requests directory, including
its tuning environment. Optional `family_cases` in requests.json adds input shapes to the image. The builder
gets full references from the original worker before compiling prefill. The family
records paired prefill/decode programs;
it must not concatenate independent snapshots with different VA/KV layouts.
Use `--fresh-reference` when changing the bucket or KV configuration: it warms
each shape and obtains full outputs from the unmodified worker before capture.
The resulting `reference-cache.json` can be supplied with `--reference` while
keeping `--fresh-reference` on a retry of that same profile. A cache from
another profile is regenerated before it can qualify the image.
Images and traces remain in `/workspaces/serve`, never in Git. The existing
SGLang HTTP/SSE client talks through the external framing gateway and the
in-guest TCP service; every timed output is checked. Image restoration is a
cold cost and is excluded from warm request throughput.

`--batch` on image run selects a captured reference batch. `--batches 1 4`
measures several batches in one guest. Building with `--benchmark-batches 1 4`
keeps capture, binding and the first TCP measurements under one GPU reservation.
`--shape ledger` measures 128/128 plus 64/1, 512/1 and 1024/1 at B1; larger
batches use 128/128. The image must contain those captured input shapes. `--gate-shape` on the
low-level production runner scopes qualification to exactly the requested shape;
its reported token count must not be described as the full image gate. Prefix
cache and chunked prefill are not yet implemented by this image adapter.

The composed provider is control-only (`production/run.py --composed-control`).
The native build tree is a shared cache; image run uses the image's frozen
`bzImage` and `memory.bin`.
