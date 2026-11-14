# Kexec: bounded continuity, incomplete lifecycle

This tried stock RAM handoff, reconstructed GPU/request state, retained selected
DPS execution, buddy-free memory reuse and client-visible TCP continuation.
The original RM adoption failed at WPR2; later live data-plane experiments
retained old mappings/in-use memory. Neither establishes reusable arbitrary-fault
recovery. Plan v2 drops kernel replacement from further work.

See the [owner report](../../docs/gpu-serve/kexec.md) and
[archived runs](../../results/archive/experiments/gpu-kexec/runs/).
Its scripts use `experiments/gpu-kexec` directly; the old `serve/gpu-kexec`
symlink is gone.
The two queue-poll cubins are preserved cited artifacts; their provenance and
redistribution status are reported to the coordinator, not silently relabeled.
