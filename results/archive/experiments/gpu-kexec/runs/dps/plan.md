# C2: retain the qualified DPS execution engine through kexec

Research question (design C2): "Validated instance/request/job data survive
controlled reinitialization and planned kernel handoff; measure total pause and
resumed correctness." This supporting experiment tests Model Instance continuity
with the selected DPS framework, preserving whole-request fusion. It does not
pause an active Request or establish RM lifecycle adoption.

Admission: prior one-CTA FP32 continuity is functional, whereas native DPS loses
about 30% on the emulated-copy compatibility path. A kernel-only instance retaining
the original TMA helper/code/mappings could remove that loader restriction. The
reviewer objection is that the demonstrated handoff cannot run the selected fast
engine or preserve multi-CTA synchronization/TMA dependencies. This has not been
answered by the older simple kernel or the native loader qualification. The best
alternative (new RM reclamation) does not resolve this performance prerequisite.

Reuse upstream DPS 5bb05f54c1339a8d1ccc8968ca2278772f38b120 and the already checked
FP16 model image. Add only a persistent whole-request queue wrapper around the
unchanged math/task scheduler. Use atomic scheduling in both copy variants:
upstream TMA/mbarrier versus its upstream emulated-copy path. CLC's one-CTA-per-tile
launch is not interchangeable with a reused fixed resident grid. This is an
explicit configuration difference from the 511 tok/s original CLC baseline.

One integrated matrix: TMA and emulated copy, three independent guests each,
interleaved TMA/emu, emu/TMA, TMA/emu. Every guest runs the identical resident cubin
in full Linux before kexec and ModelOS afterward. Each side checks all five full
64-token cases plus 128/128, four rounds (1792 tokens/24 requests), with the first
128/128 round as warmup. Compare full-request completion and GPU globaltimer
duration; use medians across independent guests, report individual values/ranges.
No network, tokenization, cold loading or initial Linux boot belongs to these
warm request rates. Record full pause to first *completed new request*, not
mid-request token continuation or a streaming TTFT measurement.

The source masks MSI/MSI-X and validates a repeated full 128/128 request before
and after device_shutdown. NVIDIA shutdown and generic GPU master clear are
skipped with the previously tested guest-only options. The receiver keeps all
non-scratch RAM unavailable to allocation, validates the parked queue, and sends
new whole requests. Resources remain quarantined until VM exit. Reject failed
source probes rather than overwrite pending commands. No new RM or libcuda runs
in ModelOS. TMA device-helper resolution is performed only by the source libcuda.

Real preflight is one actual TMA guest with the complete numerical suite on both
sides. If valid, it is the first of the three samples; any repairs rerun affected
comparisons, and all failures remain recorded. Raw files: /workspaces/kexec/dps/.
Run `python3 serve/gpu-kexec/dps/run.py tma --output <fresh-directory>`; every GPU
guest re-execs under flock /workspaces/gpu.lock, 16 GiB/4 CPUs, stop on vendor
0xffff. No host changes. Positive: selected TMA DPS continues with correct outputs,
and a matched copy-path comparison quantifies the compatibility cost. Mixed or
negative: retain exact failure and bound this engine/configuration; do not infer
that general kexec is impossible. OS throughput matching is a valid result, not
an OS speedup. No cross-engine advantage over SGLang is predeclared.

No paper-level idea/evaluation files exist in this checkout. Lane ownership limits
edits to the kexec report/artifacts; global design/evaluation routing belongs to
coordinator. Plan/result review is self-review only because the user forbids other
agents. Preflight and completed-run analysis are required before interpretation.
