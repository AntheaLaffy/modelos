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
