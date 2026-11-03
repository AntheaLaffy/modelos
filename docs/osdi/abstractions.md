# Model objects as the OS boundary

**Testable contribution:** one resource owner from model admission through
fenced execution and reclamation. The Rust core replaces the GPU TCP harness's
domain scheduler. The transport gets session-bound `(slot, generation)` handles;
only the Instance-private Engine touches arenas and device queues. Existing
AlpinDale B1 graphs and 64-token prefill quanta are unchanged.

| Object | OS decision | What a process-based system cannot reproduce / evidence |
| --- | --- | --- |
| Model Image | Bind immutable weight/code/layout/platform/adapter identity and shape/resource bounds. | No exclusive capability established: Linux can validate the same manifest. Wrong identity is rejected in CPU tests; performance **unmeasured**. |
| Instance | Own the Engine and reservations; quiesce, drain, retire; quarantine uncertain device users. | No exclusive lifecycle capability established. Four GPU smoke guests each reclaim **7/7 Requests**; retain/restore and unique physical accounting remain **unmeasured**. |
| Request | Reserve its full envelope; choose prefill/decode by deadline; retain KV until completion and transport retirement; reject stale or foreign-session handles. | Linux runs the same core. Deadline scheduling improves this cohort on **both** systems; it is not an OS-exclusive result. |
| Job | Spend inference slack on checked training state and optimizer progress. | **Not implemented/measured**: this binding has no training engine. |
| Task | Bound CPU/GPU/I/O work with owner, buffer generations, fence and device epoch. | Current inference phases fence synchronously. A reusable asynchronous Task/reset interface is **not implemented/measured**; Linux also supports fences. |

## Identical-engine result: negative for C1 in this cohort

Qwen3-0.6B, same weights/cubins/geometry, four vCPUs, 8 GiB, eight arena
reservations, one execution owner. Fresh TCP connections are established before
scheduled sends; observed five-request arrival skew is **0.07–0.28 ms**.
SLO: TTFT <=1 s and every ITL <=50 ms. Each guest checks **576/576 tokens**:
one excluded 128/128 warmup, one timed 128/128, five simultaneous 64-output
streams. All reach peak ownership five, release seven and drain successfully.

| System / policy | 128/128 tok/s | Mixed SLO goodput tok/s | SLO pass | Max TTFT / ITL ms |
| --- | ---: | ---: | ---: | ---: |
| ModelOS / deadline | 765.7 | 917.0 | 5/5 | 285.9 / 1.33 |
| ModelOS / round-robin | 766.1 | 853.3 | 5/5 | 36.7 / 29.89 |
| Linux / deadline | 763.0 | 926.1 | 5/5 | 283.7 / 1.45 |
| Linux / round-robin | 764.5 | 860.6 | 5/5 | 36.5 / 30.07 |

Deadline policy trades later first tokens for tighter inter-token gaps:
**+7.5% ModelOS / +7.6% Linux** goodput. ModelOS is **1.0% below** same-policy
Linux. No C1 advantage is demonstrated. One cohort per cell, sequential boots,
unlocked clocks and these short shapes do not certify P99 capacity or the paper
target. Earlier Linux boot failures and a handshake-skewed cohort are excluded,
retained outside Git. Five CPU contract tests and final-ELF user-entry checks pass;
the Rust object alone is 4,995 text + 856 data bytes, not a performance benefit.

**Next interfaces:** checked KV extents for prefix sharing; immutable expert/tier
extents plus copy fences for Flash-Next; a real training engine for Job/Task.
The current Engine exposes none, so their gains are **unmeasured**. The reported
Flash copy-only **2.996/8.605 s** motivates placement, not a core result
([scene](../perf/resident-experts.md)). No C2 or C3 acceptance is claimed.
Existing L1 bootstrap preallocates the fixed GPU bundle, short of design §4.1's
rejection *before acquiring live device resources*. Move image-specific loading
into `Engine::load`, or have Claude decide the design exception. Standard-builder
pin/Makefile integration belongs to the service lane. Pins, commands, comparison
boundaries and handoffs: [core](../../serve/core/README.md).
