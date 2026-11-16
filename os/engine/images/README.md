# Image lifecycle owner

The Engine root exports `Completed`, `Retained` and `bind_image`. The existing
owner pass retains the original Image stage resources, handles one requested
park/reactivation transition and publishes only the exact completed binding.
The Image side owns disk/MMU/copy preparation, not registry lifecycle state.

Dependencies are the public Image activation resources, the sole registry,
Memory Objects and GPU Space. There is no second registry, cache, transport,
model factory or polling loop. A refused Binding returns to its original owner.

Run the existing Core Step, registry, actual model factory and GPU handoff CPU
tests via the canonical Cargo target. Real activation/park/reactivation requires
the existing `modelos test boot --mode native-placement` guest receipt.

Park retires the GPU mappings and mutable runtime resources, keeping the
already-charged immutable Body Objects pinned in RAM. Reactivation validates
those same Object generations and resumes the next upload/code/binding Steps;
it issues no body disk reads. A failed payload RAM admission can ask this
owner to retire one already-parked body. Retirement releases one backing per
pass and returns the original reader to its Image; an activation queued during
that retirement waits, then reads from the disk. Ready models and accepted DMA
are never eviction candidates. No second cache or allocator owns these bytes.

Physical RAM retention and the pressure branch each need their own guest
receipt; a normal park/reload does not qualify pressure-driven eviction.

The Image retirement owner retains each allocation's caller-built Unmap Step,
including its exact completion and VA capability. GPU Space only borrows the
unmap Device. A park acknowledgement still needs the final real retirement
Step; moving that owner does not manufacture a completed activation.

When retained wires exceed the initialized state capacity, this same owner
queries the model layout and reserves larger backing from actually free VRAM.
NoSpace keeps the original pool serving. A successful reservation quiesces only
that Instance, waits for Request/output release, and uses the existing park and
reactivation Steps to rebuild it. Buffered wire/text IDs survive. The selected
capacity survives later park/reactivation too. This policy uses free allocator
budget and the Image ceiling; it never evicts another owner's backing.
