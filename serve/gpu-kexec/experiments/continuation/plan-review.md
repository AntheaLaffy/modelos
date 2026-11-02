# Pre-execution self-review

This tests request rather than only instance survival on the selected backend.
Mathematics, precision and numerical oracle stay pinned. Native start_pos makes
KV continuation possible: after d outputs the next fed token is output[d-1]
at position n_prompt+d-1. The old KV covers positions through n_prompt+d-2.
Six slots avoid overwriting one request with another. Probes must be genuine GPU
queue acknowledgments with no math/KV mutation, rather than the previous full
request probes that would destroy parked state. Source and receiver must verify
request metadata, checksum, position, slot and remaining budget before submission.

Recompute is an explicitly labelled mechanism ablation. Its per-command work
cannot be compared to a full reboot or used as a C1 lead. Total pause includes
source publication, shutdown and boot; report kexec-only separately. Initial
preparation and preloading are outside the timed recovery interval. N=3 bounds
functional reproducibility, not tails/reliability. No extra weak baseline, numerical
kernel rewrite, global evaluation edit, or independent agent is introduced.
