# Native tensor activation

`Upload::new` consumes one original inherited Channel, borrowing the already
fenced Body's original RAM Objects. `poll` uses the same private Space/MMU,
CAB5 builder, GpuDevice and whole Step to initialize weights/rotary in VRAM.
Source/destination PTE fences precede CE submission. Final SYS release and
whole-Step identity precede `tensor_parts` or channel hand-back. Partial and
unknown ownership is retained; no Drop frees or resets resources.

Depends on Body, the original ObjectMemory/VA broker, original MMU and GPU
transport. This is not module upload, KV/input initialization or Instance
Binding. Use canonical kernel-feature checks, the existing DMA/Step subset,
and the changed-source actual GPU boot; CPU mocks do not qualify hardware.
