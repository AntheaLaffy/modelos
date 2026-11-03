# B16 decode accounting

Accepted engine: 9210.60 output tok/s, BF16 128/128, per-request OpenAI HTTP
including tokenization, Linux 4 vCPU / 24 GiB, driver 615.78.08.
Ledger target: 14319 tok/s, from its stronger batched HTTP boundary excluding
tokenization. No OS gain is claimed.

| Kernel class | Normal ms / decode | DRAM read GB / decode |
|---|---:|---:|
| Body GEMMs | .7680 | .88121 |
| Attention | .3170 | .35239 |
| Head | .1885 | .31120 |
| Norm / RoPE | .1272 | .000164 |
| Activation | .0324 | .000008 |
| KV store | .0231 | .000021 |
| Other GPU | .0292 | .002894 |
| Graph gaps, less overlap | .0368 | 0 |
| GPU total | **1.5223** | **1.54789** |
| HTTP equivalent | **1.7371** | — |

Normal CUPTI averages 127 decode steps, context 129–255. Separate NCU application
replay counts all nodes at context 193, preserving preceding cache state
(`--cache-control none`); per-class node counts match the timing trace.
NCU durations are not used as normal latency. The .2149 ms boundary difference
includes prefill, host work and harness differences; it is not an OS measurement.
The older 1.431 GB ledger point was a shorter context. At the measured 1704.9 GB/s
streaming peak, this midpoint's read-only floor is .9079 ms.

Body GEMMs deliver 1147 GB/s and attention 1112 GB/s; head delivers 1651 GB/s.
The dominant opportunities are weight/KV traffic and small-kernel latency, not
graph gaps alone. Making the head free still leaves .4312 ms to remove for the
1.1174 ms HTTP-equivalent target. With all GEMM/attention reads at that streaming
peak, retaining current other kernels, graph gaps and boundary difference gives
about 1.372 ms (11666 tok/s); also making the head free gives about 1.189 ms
(13457 tok/s). These are conditional budget calculations, not physical ceilings
or proofs that 2x is impossible: fusion and boundary work can also change.

Reproduce with `bash serve/engine/account.sh UNIQUE_NAME`, then
`account_table.py --timing TRACE --counters CSV --http-result RESULT --out PRIVATE_JSON`.
Raw traces and counters stay under `/workspaces/engine/`.
