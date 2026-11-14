# serve/replay — Step replay on a null GPU

`docs/design.md` line 71: "the owner loop is deterministic given its completion
events, so a recorded event log replays on a null GPU with a cost table;
scheduling, batching and placement changes are then evaluated in CPU minutes".

This directory is that null GPU. It reads a recorded Flash job, fits what each
Op cost, and replays the job with no device present.

    modelos replay /workspaces/modelos/jobs/<job>

## Where the recording comes from

The owner already writes it. `serve/core/engine.c` emits one `ROLE_FLASH_PROMPT`
line per request, one `ROLE_FLASH_PREFILL_TIME` and `ROLE_FLASH_PREFILL_STAGES`
line for its phases, one `ROLE_FLASH_DECODE` line per report interval, and one
`ROLE_FLASH_KERNEL` line per Program. Those lines were written for a human to
read; `events.py` reads them back. Nothing in the guest changed for this.

## Three facts the replay has to get right, each measured

1. **A phase line is not a second interval.** `serve/platform/profile.h` says so
   at the top ("Elapsed CPU/owner/device intervals overlap"). Summing a request's
   prompt phases predicts 3.2 to 4.1 s where the GPU took 0.87 to 1.42 s;
   `complete_wait_ns` equals `gpu_wait_ns` to within 1% because they are one
   interval reported twice. A prompt is priced at `total_ns`, a decode report
   interval at `step_ns`.
2. **The first token arrives during the prompt, not after it.** On every
   recorded request the observed first token is the prompt's `total_ns` plus 30
   to 41 ms. Adding the first decode window's whole cost overpredicts by about
   the prompt itself. What follows the prompt is a tail, fitted from the job.
3. **`step_ns` spans `windows` windows.** A window's cost is `step_ns /
   windows`. That per-window cost is nearly flat in rows (10.2 to 10.9 ms from
   142 to 380 rows) and moves with the CPU share of routed rows: fitted over one
   236-window deployment, `per_window_ms = 8.08 + 102.5 * cpu_rows / routed`,
   R² 0.81. `route` decides that share, so the replay prices it.

## What it predicts

First-token time and per-token time, both compared against the job's own
`requests-observed.jsonl`. A constant fit is printed as such, because a
constant cannot rank a change -- the table says which of its numbers are
predictions.

Over two retained jobs, reproducible with `./modelos replay <job>`:
first token 0.72-1.17x (the worst row is one inflight request, `sg5-0` in
`bench-flash-kv-disk24-r2`), per token 0.69-0.93x. Per request on
`bench-flash-share-strata-r2-auto-ab-1`: first 0.98, 1.02, 1.03, 0.99, 0.99
and per token 0.88, 0.80, 0.74, 0.70, 0.78. The per-token side is
consistently under 1: the fit prices a window from its row count, and the
observed step also carries the CPU share, which `route` sets.

## Limits

- A prompt's cost is not a function of its token count in any recording here:
  every Flash request is 142 to 158 tokens, so no slope is fittable. Within a
  scene the prompt is a constant.
- A multi-client scene needs its rows attributed by case id, which the serial
  line does not carry. `replay.compare` pairs by service order, which is what a
  single-client scene produces; say which you read.

## Layout

- `events.py` -- the line grammar and `requests()`.
- `cost.py` -- the fit, its residual, and the rule that a thin fit is a
  constant rather than an interpolation.
- `replay.py` -- the walk, the pricing, and the comparison.
- `main.py` -- the command line behind `./modelos replay`.
- `tests/test_replay.py` -- beside the code; the last test uses a retained job
  when one is present and skips otherwise.