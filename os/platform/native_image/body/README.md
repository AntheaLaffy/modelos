# Original Native payload loading

`Body::new` consumes `NativeImage::take_parts` once. The same original reader,
source pin, DiskDevice and Move/Step load the header's weights, rotary table
and full original module payload into canonical pinned RAM. `poll` performs
one bounded owner action. `part` and `program_payload` become available only
after all exact Steps and original module-bound/ELF parsing succeed.

Depends on original Image ActivationPlan, Move/Step and the retained selected
virtio namespace. No queue, allocator, transport, data codec or owner loop is
duplicated. No Drop retires accepted/unknown I/O. Logical data excludes transfer
and page padding; data does not become GPU-initialized merely by being mapped.

Run the kernel-feature check in the canonical target and the selected physical
GPU boot continuation. Existing DiskDevice/extent CPU fixtures exercise that
mechanism with simulated DMA. GPU mappings, uploads, KV/inputs and the final
Instance Binding remain separate activation fences.
