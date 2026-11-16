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
