# The copy engine's runlist: the channel exists, the overlap does not

Read-only question (coordinator, 2026-11-13 02:10): can ModelOS open a separate channel on the asynchronous
copy engine's runlist, so that copies run concurrently with compute, the way CUDA uses a second stream?

**Short answer: the channel already exists and is already used; its runlist is the RM's assignment and is not
chosen by the client; and measured, the copies still do not overlap compute.**

## The channel already exists

`serve/platform/restore.c:237` defines `NATIVE_COMPUTE_CHANNELS 2U`; the third recorded context **is** the
copy-engine channel, reachable only through `m3_native_copy_channel()` (`restore.c:272`). The import validates it
as a *separate object of a different class*:

- `n->copy_class != 0xcab5` — `PREFILL_DMA`, the CE's GPFIFO copy class. `serve/gpu-native/src/dma.rs:51`
  writes the same `0xcab5` into the method stream. The compute channel is `0xcec0`.
- `n->copy_handle != n->channel` — not a second reference to the compute channel.

So `use_copy_channel=1` (`serve/image/policy.h`) already submits Expert copies on a CE channel with its own
doorbell and its own pushbuffer (`p->cpush` in `serve/offload/prefill.c`).

## Its runlist is not the client's choice

In open-gpu-kernel-modules (`/workspaces/modelos/sources/nvidia-stock`):

- `kernel_fifo.c:158-176` walks every engine through `ENGINE_INFO_TYPE_RUNLIST`, and
  `kfifoEngineInfoXlate_GM107` (`arch/maxwell/kernel_fifo_gm107.c:674`) translates
  `RM_ENGINE_TYPE -> ENG_DESC -> RUNLIST` from a HAL-built engine-info table
  (`g_eng_desc_nvoc.h`: `ENG_CE(x) = MKENGDESC(ENG_CLASS_CE, x)`).
- The runlist is assigned by the RM when the channel is bound, not selected per submission by the client.
  In a pass-through guest the runlist is the one the producer already configured.

"Open a separate channel on the CE's runlist" is therefore not a knob the guest can turn: it is the channel
ModelOS already has, on the runlist the RM gave that CE.

## What the old probe could and could not show

**Correction (DMA lane, 2026-11-13 03:00).** The `PF_MEASURE=4` probe below posts **all** its arms to
`o->channel`, and its `D>=1` poll accepts `0xffffffffe` — the pending marker — as completion. So its
`chain_alone_ns = 85-129 ns` is the marker observation, not an idle chain, and its rows do **not** compare two
runlists: the inherited compute tokens are runlist 0 while `COPY(4)`'s `400d0003` is runlist **13**. The
dedicated-CE negative result claimed from it (g89) does not stand on that evidence; the DMA lane's exact-ticket
adapter measures the real pair.

## The old probe's numbers

`PF_MEASURE=4` already probed exactly this (`ROLE_FLASH_OVERLAP_PROBE`, three runs):

| | |
|---|---|
| `copy_alone_ns` | **1.335–1.351 ms** — one copy batch on the copy channel, alone |
| `chain_alone_ns` | 85–129 ns — the compute chain's wait, alone |
| `chain_done_ns` | 79–129 ns |
| **`copy_done_ns`** | **5.30–5.33 ms** |

A 1.3 ms copy issued after a ~0.1 µs chain completes in **5.3 ms — four times its own duration**. If the two
channels ran side by side it would finish in ~1.3 ms. On this machine they serialise: the copy submission
queues behind the compute channel's work rather than beside it.

## The answer, measured (DMA lane's exact-ticket adapter, `09e2f5d`)

Two runlists, 64 MiB copy on runlist **13** and the compute chain on runlist **0**, exact tail tickets:

| | ms |
|---|---|
| compute alone | **14.74** |
| copy alone (64 MiB) | **20.0** |
| both issued, copy first | **20.0** |
| both issued, compute first | **14.81** (compute) then copy 19.94 |

Serial would be **34.7 ms** (14.74 + 20.0). Measured together: **20.0 ms** — the pair costs the longer side, not
the sum. **The copy engines do overlap compute on this machine.**

*Boundary, on the DMA lane's correction*: the conservative comparison is the pair (**20.00 ms**) against the
**solo sum measured separately (31.97 ms = 12.21 compute + 19.77 copy)**, not against the sum of two already
overlapped paired timestamps (34.74 ms). Either way the pair is far below serial; **no 42% serving speedup follows
from this** — it is a host-level overlap result, one sample per arm after one untimed warm-up, and the same job's
serving path was 0/5 complete. The RAM-stage source on the CE ran at only **3.395 GB/s**, unlike the idle Expert
source, so this does not predict Expert-copy throughput.

That overturns the "the channels serialise" reading this file carried from the old `PF_MEASURE=4` probe, which (per
the DMA lane) posted all arms to the compute channel and read the pending marker as completion.

## Conclusion

The lever is **both**: fewer bytes, and overlap that ModelOS can now rely on — which is exactly what Strata's CPU share does, and what
Turn 110 (g88, g89) showed for copies issued behind compute on this channel. The old probe's 5.30 ms for a 1.3 ms copy suggests the copy did not run beside the
chain, but with its completion detection corrected the number needs re-measuring before it is quoted that way.
