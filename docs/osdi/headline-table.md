# Models per GPU at the same SLO (headline)

> Dated record, not current evidence (`docs/README.md`): the order of work is `docs/todo.md`, the numbers and their receipts are `docs/numbers.md`.

| Results line | System | Models | p99 first token (ms) | p99 per token (ms) | Peak RAM (GB) | Peak VRAM (GB) |
|---|---|---|---|---|---|---|
| sim-headline-qwen06b-modelos | modelos | 64 | 339.5 | 1.09 | 31.46 | 4.96 |
| sim-headline-qwen06b-vllm-sleep1 | vllm-sleep1 | 5 | 111.4 | 1.09 | 27.29 | 5.96 |
| sim-headline-qwen06b-linux-resident | linux-resident | 16 | 56.9 | 1.09 | 19.36 | 31.36 |
| sim-headline-qwen06b-serverlessllm | serverlessllm | 64 | 339.5 | 1.09 | 19.36 | 31.36 |
| sim-headline-qwen06b-one-process | one-process | 64 | 339.5 | 1.09 | 19.36 | 31.36 |
| sim-headline-qwen8b-modelos | modelos | 2 | 90.4 | 1.03 | 32.0 | 18.39 |
| sim-headline-qwen8b-vllm-sleep1 | vllm-sleep1 | 1 | 106.5 | 1.0 | 16.0 | 16.8 |
| sim-headline-qwen8b-linux-resident | linux-resident | 1 | 52.0 | 1.0 | 16.0 | 16.8 |
| sim-headline-qwen8b-serverlessllm | serverlessllm | 1 | 52.0 | 1.0 | 16.0 | 16.8 |
