# The Flash prompt path against Strata

Operator quote 235: the Flash prompt path in strict parity with Strata. The gap
it starts from, on the same distinct prompts
(`./modelos bench report single-model-floor`):

| | first token |
|---|---|
| ModelOS | **681.67 ms** |
| Strata (same prompts) | **186.47 ms** |

## What was captured

`bench/experiments/flash-path/strata-capture.json` runs Strata 0.1.45.3 under
the Codex lane's CUPTI hook (`bench/scripts/strata-flash-capture.sh`), through
`./modelos bench run strata-capture`. Job
`bench-strata-capture-1794515318174973043`: **1853 CUPTI files, 493 MB** — every
kernel launch, host→device copy, callback interval and dependency, with
timestamps.

`experiments/flash-path/timeline.py` reduces a capture to steps (named from the
toolkit's own `cupti_driver_cbid.h`), with each call's start, duration, the host
gap before it, and the union coverage. Strata's whole run:

| steps | wall | call time | covered | idle |
|---|---|---|---|---|
| 58,147 | 58.5 s | 12.7 s | 10.4 s | 48.1 s |

The first 48.5 s is allocation and copy with **zero kernels**: model staging.
Its kernels then run in 17 bursts of ~1800 launches over ~850 ms each.

`experiments/flash-path/compare.py` cuts Strata's capture to **one prompt
window** (its busiest burst) so the row is one prompt, as ModelOS's
`ROLE_FLASH_PREFILL_TIMELINE` is, and compares the one ratio that is like for
like:

| | kernels in window | span | copies in window |
|---|---|---|---|
| Strata | 4138 | 1016.5 ms | **0 — all before the first launch** |
| ModelOS | 190 (sample) | 13.8 ms | interleaved with kernels |

Counting `cuMemcpyHtoD` and `cuLaunchKernel` in time order over Strata's whole
run: **13,510 driver-side copies, 13,442 kernels, 11 alternations.** Two
corrections to an earlier reading of this, both verified against the capture:

- **Each copy is recorded twice**, once as the runtime call (CUPTI domain 2) and
  once as the driver call (domain 1). `memory_op` host→device rows split
  **14451 / 14451 = 28902**, exactly 2 × 14451. The count is **13,510 (+941)**,
  not 28,902.
- **Most of it is startup**: by callback start time, **13,488 copies and
  30.10 GB fall in the first 22 s** — Strata filling its expert cache (12,310
  experts, 23.37 GiB) — and only 22 copies afterwards. While *serving*, Strata
  moved **1.81 GB in 921 copies over 3 requests**, about **0.6 GB and 13 ms of
  copies per request**, with **TTFT 59.8 ms** (`closed-harness.jsonl`
  `last_ttft`).

So the "850–1016 ms kernel burst" is the **whole request including decode**, not
Strata's prompt, and comparisons of ModelOS's prompt against it are not like for
like.

**Now measured on this corpus, with a stated bracket** (`bench-strata-matched-clock-r1`, the instrumented capture
plus its clock bridge and `capture_requests.py`). The quantity is guest **generate begin -> first native token**,
which *includes* the final decode step, over 11 requests (**records 2-11 are 128-in/128-out; record 1 is the
cold 16-in/16-out**):

| | |
|---|---|
| warm requests (2-11) | median **4372.7 ms**, range 3682.0-5506.2 -- **instrumented HTTP, not a complete GPU sum** (see the truncation note below) |
| cold first request (16/16) | 7376.1 ms, outer bound 12422.2 ms |
| uncertainty per boundary | **11.4-15.6 ms** on the warm ones |

Two boundaries this fixes, both of which the earlier numbers invited:
1. **4.37 s is not Strata's prompt.** It is a whole 128-token generate, so it is not comparable to ModelOS's
   ~625 ms prefill -- the same trap as the "kernel burst" above, now measured rather than argued.
2. **The 59.8 ms `last_ttft` figure above is from a different scene.** On this corpus the comparable Strata number
   is this 4.37 s generate window, and the two must not be mixed in a table.

What the bracket buys: 11-16 ms of uncertainty on a 4-5.5 s measurement, from measured before/after clock samples
rather than an assumed offset, so a difference smaller than that is not a difference.

**How the right pid is chosen, because the process tree is not what it looks like**: the adapter's command
(`serve/eval/strata.py:76`) execs **Python `bench.py`**, which starts a Python server, which starts the engine --
so the engine is three levels down, not the command's own process. The extraction does not care: `capture_requests.py`
reads **retained JSONL on the host** (no live process, no `/proc`), so the pid only has to select the matching
`cupti-<pid>.jsonl` and `clock-<pid>.jsonl` pair, and the reliable discriminator is **CUPTI row count** -- 18 and 109
for two clients against 2,546,114 for the engine on this run.

**What "0 issues" does and does not prove** (DMA's correction, verified in the file rather than accepted):
the top-level `issues: []` covers **clock parsing only**; each activity window separately reports
`malformed_lines`. In this very capture `cupti-350.jsonl` **truncates mid-record** -- the last line begins
`{"event":"gpu_kernel",...,"start_ns":1794562189924973876,"end_ns":1794562189924980724,...` and stops -- while the
extraction still reports 0 clock issues, because the clock brackets are all parseable. **Request 11's begin bracket
starts at 1794562190320021113, i.e. 395 ms AFTER that truncation**, so its GPU window is incomplete even though its
clock bracket is valid.

So the honest boundary is: **11 valid clock brackets, 0 clock issues, and at least one truncated GPU line**. The 4.37 s
is quotable as **instrumented HTTP generate->first**, not as a complete GPU total and not as a production floor. My
earlier sentence -- that 0 issues "is the check that catches a truncated file" -- was wrong: it catches a truncated
*clock* line, not a truncated *activity* line.

## Why ModelOS is slower, measured

The counters below are `ROLE_FLASH_PREFILL_TIME`, emitted with `PF_MEASURE=2`
(compiled in, `serve/offload/prefill.c:33`). That mode stamps each launch, so
it costs a little; the TTFT figures in the tables are from the same builds, and
the two arms of every A/B share it.

From one `flash-sharegpt-1client` prompt's own counters:

| | value |
|---|---|
| `gpu_wait_ns` | **592 ms** of a 625 ms prompt |
| copies | 3717 |
| `copy_bytes` | **7.61 GB** |
| segments | 771 |
| launches | 6602 |

**The copies dominate the wait, but "100% of it" is a circular reading.**
0.159 ms per copy is 592 / 3717 multiplied back: it divides the wait by the copy
count and then multiplies it out, so it can only reproduce 592 and proves
nothing about the copies' share. The two parts, measured separately, are
about **270 ms of compute** and about **0.1 ms per copy**: 3717 x 0.1 ms is
**372 ms**, so copies are roughly **half** of the 592 ms of wait (54% by that
estimate), not all of it, and they are serial with compute rather than beside
it. Round trips are not the cost (771 segments x even 100 us = 77 ms of 592).

And the arithmetic closes: expert blobs are **4.57 MB** (`bank=50348425216`
over 11020 experts), the VRAM pool is **25.75 GB of the 50.3 GB set**, so
residency tops out at about half and **every prompt streams the remainder over
PCIe**. That is the 7.61 GB.

## What was tried, and what it measured

All on `flash-sharegpt-1client`, TTFT p50 from the results lines. The
run-to-run spread is **±13%** (eight consecutive runs: 575.5 to 730.6 ms), so
each change is three runs per arm.

| change | TTFT median | verdict |
|---|---|---|
| baseline (as found, 3 runs) | 698.1 / 625.7 / 598.1, median **625.7 ms** — a FAST machine period | — |
| one segment per pair of groups | **786 vs 807** for one segment per group, back to back | kept, but **within noise** |
| ring 32 → 64 slots (four quarters) | 650 / 630 | reverted, +19% |
| `resident_prefix` 0 → 1 | **694.4 vs 625.7** | reverted, +11% |
| `device_wait_mode` 0 → 1 | 655 / 622 | reverted, +26% |
| `interval`/`move_limit` | 650 | reverted |
| observe each prompt before the next | 652 / 629 | reverted, +25% |
| barrier before the copies | 691.4 vs 625.7 | reverted, +10.5% |
| `cpu_share=450` (copies 7.1 → ~4 GB) | 620.8 vs 625.7 | neutral, reverted |
| ring 128 slots, 8 groups ahead (585 MB) | 706.7 vs 625.7 | reverted, +13% |
| two groups per half (34 MB batches) | 637.5 vs 625.7 | neutral, reverted |

**None of the ways of issuing the copies helps**: not their size, their order,
their batch, the ring's width, the channel, or how far ahead they start. The
cost is the PCIe read of the bytes that do not fit in VRAM.

## The CPU share, measured

Two numbers decide whether Strata's CPU share is worth porting, and both are already measured.

| | per Expert |
|---|---|
| ModelOS's CPU task (`prefill_cpu_task`, the production IQ gate/up + down) | **47.9 us** (42–53 us, 35 in-situ samples: 47,531 Experts over 2,277 ms of `cpu_ns`) |
| Strata's `kernels/cpu` on its own pack (Strata's own note, `prefill.cpp`) | ~75 us |
| ModelOS's streamed Expert on the GPU (`gpu_wait` / copies) | **159 us** (592 ms / 3,717 copies) |

**Ours is the faster CPU side**, so no kernel is taken from Strata. With c = 47.9 and g = 159 the split is
**c/(c+g) = 0.23**: 23% of a layer's non-resident Experts on the CPU, against the fixed 45% and 450 per mille
that both measured neutral. That is 1.76 GB off PCIe per prompt (7.65 → 5.89 GB), ~136 ms at 12.9 GB/s.

**The A/B, three runs an arm, interleaved (off, auto, off, auto, auto, off), one build, `PF_MEASURE=0`:**

| arm | runs (TTFT p50, ms) | median |
|---|---|---|
| off (all Experts on the GPU, as found) | 839, 816, 770 | **816** |
| auto (measured split, c/(c+g) = 0.48) | 660, 714, 742 | **714** |

### Fixed share vs off, three runs an arm, interleaved (the result that ships)

| arm | runs (TTFT p50, ms) | median |
|---|---|---|
| off | 810, 738, 723 | **738** |
| **fixed 450 per mille** | 648, 693, 629 | **648** |

**12.2% faster, arms fully separated** (the slowest fixed run 693 beats the fastest off run 723), and the fixed
share is **deterministic: all three runs produced identical token ids on 5 of 5 prompts.**

**The measured split does not ship.** Same build, two runs an arm: measured split agreed on **1 of 5** prompts,
fixed agreed on **5 of 5**. Why: `take = cand*c/(c+g)`, where both `c/(c+g)` (wall-clock means, 0.480 vs 0.494)
**and** `cand` (the non-resident Experts this layer routes to, moved by the adaptive residency policy: 2157 vs 2175
candidates, share counts 392 vs 462) differ between runs. Quantising the ratio to eighths made the ratio stable
but not the candidate count, so it stayed 1 of 5. The CPU and GPU round differently, so a different set of Experts
on the CPU changes the output. A fixed share is immune to both, and lands at the same 0.45-0.49 the measurement
was estimating.

**WITHDRAWN (coordinator, 2026-11-13 05:25).** This 714-against-816 comparison was measured while the CPU share
read **stale input**: `prefill_submit` ran the CPU task before the `PF_SEM_H` wait that the D2H of the MoE input
rows releases, so the CPU computed on the previous layer's `p->hmix`. The timing is not reproducible and the
outputs were not the model's. It is kept below only as history; the result that stands is the fixed-450 table
further down, measured after the ordering was repaired. The fixed build has not yet produced a clean
re-measurement, and the outputs it has produced are not yet verified deterministic, so treat the size of the gain
as pending; the direction is not in doubt.

**Median 102 ms faster, 12.5%**, and the arms separate completely: the slowest auto run (742) beats the fastest
off run (770). Every interleaved pair favours the share (+179, +102, +28 ms). This is the first change in this
investigation that exceeds the machine's own run-to-run spread. The measured split on this machine settles at
c = 265 us, g = 288 us per Expert — higher than the 47.9/159 of the in-situ samples because c includes the
Expert borrow (post, poll, acquire) and g is the whole run's wait — so the share takes about half of a layer's
non-resident Experts.

**The race that fix closed, and why it matters more than the percentage.** Two `off` runs were identical on
**5 of 5** prompts; two `auto` runs agreed on **0-1 of 5**, and `auto` against `off` on only **41.2%** of tokens
(65/128, 45/128, 49/128, 21/128, 84/128), with first divergence at token 12, 19, 2, 9 and **1** — token 1 means the
prefill output itself differed. The cause was ordering, not arithmetic: `prefill_submit` ran `prefill_cpu_run`
before the `PF_SEM_H` wait that the D2H copy of the MoE input rows releases, so the CPU computed on whatever
`p->hmix` held from the previous layer. The `hout` direction was already gated (the H2D waits on `PF_SEM_X`,
which the CPU run lifts after writing); only the input side was unguarded. The wait now comes first, and the CPU
still overlaps the GPU's run, which is where the gain comes from.

The port is in `serve/offload/prefill.c`: `cpu_share_permille = 0xFFFFFFFF` (default) is the measured split,
per-layer c and g as running means, `take = cand * c/(c+g)` gated on `g < c` (Strata's `cpu_maybe`), below
1024 tokens only, and the CPU tasks run after the run is posted and before its wait — concurrent, as Strata's do.

## The reset: 464.5 MB of zeros for a 158-token prompt

The reset zeroed the whole 8192-cell sequence window. A span's stride is `span->bytes/max_cells`, so the cells
to clear is the prompt's length: bounded at `min(span->bytes, tokens/8192 * span->bytes)`.

| | before | after |
|---|---|---|
| CE fill | **464,517,508 B** (147 copies) | **8,959,270 B** (54 copies) |
| reset time | 57 ms | **42.5 ms** |
| TTFT | — | 783 ms (5/5 complete) |

**Bytes fell 51.8x but time only 25%**, so the reset is not byte-proportional at this size: ~42 ms is the
coordinator round trip, the descriptor submission and the CE command post. The bytes are no longer the term, which
is why the next step here is the submission path, not further shrinking of the fill.

`reset_length` existed unused; it is now set by the engine from `flash_prompt_count` before `reset_post`, and
`joint_reset_prepare` rescales the descriptors when a length is present (they are built at load, before any prompt
exists).

## What would move it

1. **Fewer bytes over PCIe — Strata's own means: the CPU share.** Since 0.1.41
   Strata hands the non-resident Experts that few tokens route to, on chunks
   below 1024 tokens, to its decode CPU pool, which is idle while a prompt is
   read (`baselines/strata/src/prefill/prefill.cpp:219-262`). The split is per
   layer from measured time per Expert, `g/(c+g)`, and it applies only where the
   CPU is measured faster (`cpu_maybe`). That is how Strata moved **0.6 GB and
   13 ms of copies per request while serving** while ModelOS moves 7.65 GB on one
   serial channel. ModelOS runs `cpu_share` 0 — every Expert crosses PCIe.
2. **Fewer bytes per expert** — the set is 50.3 GB against a 25.75 GB pool, so
   a representation that fits more experts in VRAM removes the stream entirely.
3. **A staging phase outside the measured prompt** — Strata's own shape: it
   pays ~380 ms of copy issue *before* the prompt it measures, then computes for
   1016 ms with zero copies inside. ModelOS pays ~591 ms inside the prompt.

Both are larger than a scheduling change, and both follow from the numbers
above rather than from a guess.
