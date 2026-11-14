# Recorded runs

Machine: g485 RTX 5090 VFIO. Dates and complete versions are in each run manifest/environment.
Quote 50-52 extensions: [prefill/NVFP4 matrix](../prefill-matrix.md), [Flash-Next cold/warm matrix](../flash-matrix.md), [extended validation](extended-validation.json). These use separate reporters and measurement boundaries.
This is an evidence index; a passing harness process is not a correctness or 1.3x acceptance claim.

| Run (UTC) | Engine | Process completed | Qualification | GPU stop |
| --- | --- | --- | --- | --- |
| [20261101T184739Z-trtllm](20261101T184739Z-trtllm/manifest.json) | trtllm | False | failed/superseded attempt | False |
| [20261101T185155Z-trtllm](20261101T185155Z-trtllm/manifest.json) | trtllm | False | failed/superseded attempt | False |
| [20261101T185222Z-vllm](20261101T185222Z-vllm/manifest.json) | vllm | False | failed/superseded attempt | False |
| [20261101T185515Z-trtllm](20261101T185515Z-trtllm/manifest.json) | trtllm | False | failed/superseded attempt | False |
| [20261101T185548Z-l1](20261101T185548Z-l1/manifest.json) | l1 | True | harness completed | False |
| [20261101T185700Z-eager](20261101T185700Z-eager/manifest.json) | eager | True | harness completed | False |
| [20261101T185902Z-sglang](20261101T185902Z-sglang/manifest.json) | sglang | False | failed/superseded attempt | False |
| [20261101T190054Z-vllm](20261101T190054Z-vllm/manifest.json) | vllm | False | failed/superseded attempt | False |
| [20261101T190433Z-megakernel](20261101T190433Z-megakernel/manifest.json) | megakernel | False | failed/superseded attempt | False |
| [20261101T190445Z-profile](20261101T190445Z-profile/manifest.json) | profile | True | harness completed | False |
| [20261101T190532Z-sglang](20261101T190532Z-sglang/manifest.json) | sglang | False | failed/superseded attempt | False |
| [20261101T190642Z-vllm](20261101T190642Z-vllm/manifest.json) | vllm | False | failed/superseded attempt | False |
| [20261101T190839Z-ncu](20261101T190839Z-ncu/manifest.json) | ncu | False | DRAM counters unqualified | False |
| [20261101T190848Z-trtllm](20261101T190848Z-trtllm/manifest.json) | trtllm | False | failed/superseded attempt | False |
| [20261101T191019Z-megakernel](20261101T191019Z-megakernel/manifest.json) | megakernel | False | failed/superseded attempt | False |
| [20261101T191043Z-vllm](20261101T191043Z-vllm/manifest.json) | vllm | False | failed/superseded attempt | False |
| [20261101T191213Z-sglang](20261101T191213Z-sglang/manifest.json) | sglang | False | failed/superseded attempt | False |
| [20261101T191359Z-megakernel](20261101T191359Z-megakernel/manifest.json) | megakernel | False | custom kernel numeric checks FAILED | False |
| [20261101T191732Z-vllm](20261101T191732Z-vllm/manifest.json) | vllm | True | harness completed | False |
| [20261101T192119Z-vllm](20261101T192119Z-vllm/manifest.json) | vllm | True | harness completed | False |
| [20261101T192431Z-sglang](20261101T192431Z-sglang/manifest.json) | sglang | True | harness completed | False |
| [20261101T192803Z-ncu](20261101T192803Z-ncu/manifest.json) | ncu | True | DRAM counters unqualified | False |
| [20261101T192856Z-eager](20261101T192856Z-eager/manifest.json) | eager | True | harness completed | False |
| [20261101T193025Z-vllm](20261101T193025Z-vllm/manifest.json) | vllm | True | harness completed | False |
| [20261101T193320Z-trtllm](20261101T193320Z-trtllm/manifest.json) | trtllm | False | failed/superseded attempt | False |
| [20261101T193353Z-sglang](20261101T193353Z-sglang/manifest.json) | sglang | True | harness completed | False |
| [20261101T193707Z-ncu](20261101T193707Z-ncu/manifest.json) | ncu | True | DRAM counters measured | False |
| [20261101T193737Z-megakernel](20261101T193737Z-megakernel/manifest.json) | megakernel | True | custom kernel numeric checks FAILED | False |
| [20261101T193826Z-sglang](20261101T193826Z-sglang/manifest.json) | sglang | True | harness completed | False |
| [20261101T194311Z-trtllm](20261101T194311Z-trtllm/manifest.json) | trtllm | False | failed/superseded attempt | False |
| [20261101T194359Z-vllm](20261101T194359Z-vllm/manifest.json) | vllm | False | failed/superseded attempt | False |
| [20261101T194608Z-sglang](20261101T194608Z-sglang/manifest.json) | sglang | True | harness completed | False |
| [20261101T194959Z-sglang](20261101T194959Z-sglang/manifest.json) | sglang | True | harness completed | False |
| [20261101T195307Z-vllm](20261101T195307Z-vllm/manifest.json) | vllm | True | harness completed | False |
| [20261101T195636Z-trtllm](20261101T195636Z-trtllm/manifest.json) | trtllm | False | failed/superseded attempt | False |
| [20261101T200049Z-sglang](20261101T200049Z-sglang/manifest.json) | sglang | True | harness completed | False |
| [20261101T200411Z-trtllm](20261101T200411Z-trtllm/manifest.json) | trtllm | False | failed/superseded attempt | False |
| [20261101T201239Z-trtllm](20261101T201239Z-trtllm/manifest.json) | trtllm | False | failed/superseded attempt | False |
| [20261101T201705Z-trtllm](20261101T201705Z-trtllm/manifest.json) | trtllm | False | failed/superseded attempt | False |
| [20261101T203224Z-trtllm](20261101T203224Z-trtllm/manifest.json) | trtllm | True | harness completed | False |
| [20261101T203503Z-trtllm](20261101T203503Z-trtllm/manifest.json) | trtllm | True | harness completed | False |
| [20261101T203728Z-trtllm](20261101T203728Z-trtllm/manifest.json) | trtllm | True | harness completed | False |
| [20261101T205409Z-vllm](20261101T205409Z-vllm/manifest.json) | vllm | True | harness completed | False |
| [20261101T205739Z-sglang](20261101T205739Z-sglang/manifest.json) | sglang | True | harness completed | False |
| [20261101T210231Z-trtllm](20261101T210231Z-trtllm/manifest.json) | trtllm | True | harness completed | False |
| [20261101T210532Z-eager](20261101T210532Z-eager/manifest.json) | eager | True | harness completed | False |

Small result JSON/console files are retained here. Large traces, request-level output and caches remain outside Git at each manifest's `raw` path.
Failed bootstrap trials are superseded by successful runs, when available; they are not zero-throughput measurements.
