# Native channel ownership

`Channels::new` retains the original context set after its
actual whole bootstrap Step. `Channels::take` transfers an owner-assigned queue
ID and its exact compute/copy Channel once; `take_compute_for` checks the actual compute
runlist. Every pending table is sized from that FIFO's capacity and pinned in the
same canonical ObjectMemory. Shared views derive pending depth from the
retained FIFO aliases. Their depth uses the geometry checked when the
bootstrap Context was parsed. Failed construction
retains all partial owners.

Context::inherit takes the original pending pin and initialized slice directly,
and reuses ports::Bar for the strongly-uncached PCI doorbell mapping. Both stay
borrowed through the Channel lifetime alongside the original RAM pins and Restore. Shared tokenized doorbells use interior
mutable MMIO cells under the one serialized device owner, with no overlapping
exclusive BAR slices or second transport. No Drop frees or resets resources.

Run the touched gpu_native_handoff CPU cases and kernel-feature check using
the canonical Cargo target; they do not establish physical handoff. The public
GPU bootstrap diagnostic checks actual entry and channel readiness. Model
weights/code/KV initialization and native Binding remain separate fences.
