# Reports

What a lane or a guest proved, with the evidence it rests on. A report says
which commit, which job and which boundary, and links the raw evidence that
stays outside Git. It is not a gate and not a measurement table: numbers live
in [`results/`](../../results/README.md) with their boundaries.

| Report | What it records |
|---|---|
| [First native GPU request](native-request.md) | One 128/128 Qwen3-0.6B request answered on the GPU, exact against a retained vLLM reference |
| [Production CPU Experts](cpu-experts.md) | `CpuKernels` over unchanged vendor kernels, with no C bridge |
| [Capture and Image tools](capture-image-consolidation.md) | One `./modelos capture` entry, rebuilding and comparing every selected input |

## Writing one

State the commit, the job name, the exact command and what the result does
not cover. Keep the evidence bounded: a report links a raw directory rather
than copying it, and no benchmark, paper, story or design setting changes
because of it.