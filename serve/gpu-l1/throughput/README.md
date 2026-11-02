# L1 throughput controls

These tools keep the original FP32 token gate and the perf lane's frozen
HTTP/SSE metric contract. They are a functional-engine optimization study;
they do not establish an OS advantage or a production backend.

- fast.py generates and compiles ordinary CUDA candidates. The compiler
  report and cubin/source hashes accompany every candidate.
- prepare-reference.py builds the full stock guest; prepare-thin.py
  builds a small stock-only initrd using the existing read-only reference
  root. Thin controls disable recording unless --record-full is passed.
- rebind.py binds compiler code/constants/resources and typed launch
  geometry into the captured SM120 ABI. No instruction bytes are patched.
- torch-control.py measures an independent HF/SDPA PyTorch CUDA Graph.
- analyze-stages.py checks all 448 reference outputs and produces the
  stock body-time table.

Example (use the documented reference prerequisites in docs/gpu-serve/l1.md):

~~~sh
python3 serve/gpu-l1/throughput/fast.py --stage tree64-reduce --upload \
  --out /workspaces/build/gpu-serve/throughput/tree64-reduce
python3 serve/gpu-l1/throughput/rebind.py /workspaces/build/gpu-serve/throughput/tree64-reduce
python3 serve/gpu-l1/throughput/prepare-thin.py
flock /workspaces/gpu.lock python3 serve/gpu-l1/record.py \
  --build /workspaces/build/gpu-serve/throughput/thin \
  --reference-root /workspaces/build/gpu-serve/launch/root \
  --variant /workspaces/build/gpu-serve/throughput/tree64-reduce/parallel.cubin --extended --batch-prefill --prefill-tile 64 \
  --name l1-throughput-tree64-reduce-reference --workload parallel \
  --expect 'GRAPH_QWEN_PASS cases=6 tokens=448' --timeout 1000 --workspace-readonly
python3 serve/gpu-l1/throughput/analyze-stages.py
~~~

Never run a VFIO guest without the shared GPU flock. Check the post-exit
vendor receipt and stop GPU work on 0xffff. Generated weights, cubins,
kernel trees and raw traces remain outside Git.


For the selected token-qualified network image, use the public source pins
and CUDA hashes in serve/sources.env and selected.json:

~~~sh
L1_TCP=1 L1_LAUNCH=fast bash serve/gpu-l1/build-modelos.sh
python3 serve/gpu-l1/throughput/freeze.py fast --name my-run \
  --destination /workspaces/artifacts/gpu-l1/my-run
flock /workspaces/gpu.lock env \
  L1_KERNEL_BUILD=/workspaces/artifacts/gpu-l1/my-run \
  L1_GATE=tcp L1_UEFI=1 L1_RUN_TAG=my-run L1_FULL_MATRIX=1 L1_TIMEOUT=600 \
  python3 serve/gpu-l1/throughput/run-native.py
python3 serve/gpu-l1/throughput/analyze-native.py my-run
~~~

Use a new output directory/tag for each run. The frozen artifact owns its
ELF, image, config, CUDA sources/cubin, generated resource/launch headers,
model manifest and RoPE/header overlays; the original flat weights remain
at their hash-checked model path. A dirty Linux patch is recorded explicitly.
The strict public build requires a clean pinned Linux/NVIDIA tree.

The gateway acknowledges four persistent binary sessions at startup, with
connection/handshake costs recorded separately from warm inference timing.
Every HTTP request still crosses in-guest TCP and the entire submission,
scheduling, GPU work, SSE response and client-drain path. No inference is
performed in the gateway. Opcode 5 negotiates persistence; legacy one-shot
clients remain supported. The analyzer verifies all 304 requests, at least
13,852 output tokens, cancellation followed immediately by same-socket reuse,
four pooled startup connections, no replacements in the 192-request matrix,
canaries, arena release, runtime context and the final-ELF audit. Exact totals
can grow by one if cancellation races an already-produced correct token.

Use SLO goodput alongside raw throughput: every request must satisfy TTFT
<=1 second and every ITL <=50 ms. A correct run can fail that latency SLO.
Warm closed-loop throughput is not cold startup, open-loop capacity, energy
measurement or proof of an OS advantage. Full results and limitations are in
[the lane report](../../../docs/gpu-serve/l1.md).
