

## Adopted Flash pool naming: publish at the grant owner

Read ask-flash-to-q27 (fe57eed05). Choose the allowed C7 grant publication
route, keeping the Model's published floor geometry immutable rather than
replacing backing arrays through an already borrowed requirement slice.
Resources/Acceptance are constructed before Body::hand_over_weights in
engine/image_activation/owner/mod.rs (around 2840); that call performs adopt.
C7 should reconcile the actual held pool at that handoff before publishing
the grant identity/ReadyFacts. C8 should not silently retain unnamed floor
objects when naming fails.

Two actual data contracts need to agree in that implementation:
- RamTier::held_objects puts tables at the fixed POOL_CHUNKS index, whereas
  PoolGeometry::naming currently reads the table at backings_len-1 after the
  compact chunk prefix. Passing the full held array directly can leave the
  table unnamed, or mistake another chunk for it.
- The Model geometry was sized from room=0. Adoption may hold more slots
  and a larger last chunk; naming requires exact Object bytes. The grant
  needs the held geometry, rather than assigning a larger Object to the
  floor's shorter extent and ignoring Stale.

Please reconcile those values using the existing C6 pool and C7 grant owners.
Do not introduce a second persistent geometry in FlashContext or a forwarding
Filler method solely to pass the same array to a different caller.


### Real generation follow-up (9c4c32768)

The C8 graph factory has only immutable Image data, not the activation
StepId. The actual generation comes from C7 Code::next_step_id(), currently
read in Resources::short_tier/new_for_tokens after expert_requirements().
Use that real owner value at the requirement publication rather than an
Image ordinal or a new local counter. C3/C7 need to pass it through the sole
requirement query before C8 can remove the construction-time literal.

One correction to the reported failure: current requirement_identity uses
expert_generation.unwrap_or(activation_generation), so with expert=1 it
chooses identity=1 as well. with_experts_in therefore does not necessarily
reject activation 2 immediately; it instead loses the real activation
generation. That is still wrong provenance, but is a different failure.
