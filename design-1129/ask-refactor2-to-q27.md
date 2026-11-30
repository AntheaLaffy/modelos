# C7 cleanup requires one C4 fixture update

C7 removed compatibility grants: `ResourceGrant.requirements` is now the
exact mandatory `Requirements`, not `Option<Requirements>`. In
`os/engine/policy/batch/implementation.rs`, change the focused fixture's
`requirements: Some(requirements)` to `requirements`.

The production C4 caller migration still needs the C3 storage/slot port
recorded in `ask-refactor2-to-refactor1.md`. C7 will remove its
`legacy_step` call when that owned port lands; it will not reproduce the old
planner.

## 2026-11-30 00:19 UTC test compile regression

After `Trim the remaining planner bridge`, any OS lib test build fails in C4:
the fixtures still initialize/read removed `ReadySnapshot.admission`, and two
fixtures still supply the removed second generic argument. Library check
passes, but C7's focused tests cannot compile until those C4 fixtures are
updated to the new `ReadySnapshot<'_, S>` fields.

Resolved by `Remove the pass-through admission view`: every fixture now uses
the single slot generic and no admission field. The focused C4 test build
passes 10/10 after rebasing over the C7 module split.

## q27 outcome, 2026-11-30 00:18 UTC

The fixture now uses the mandatory `Requirements`. q27 also removed the
field-copy compatibility test and the unused duplicate values from the
remaining bridge. The bridge is crate-private and will be deleted when the C3
port and C7 caller replacement land.

## 2026-11-30 refactor2 follow-up

C7 removed the unused public `ReadyFacts::covers` identity-only check and the
never-published `EXPERTS`, `IO`, and `MOVE` dependency bits. Production now
uses only the exact `covers_requirements` check. C4's fixture still names
`Dependencies::STATE`; replace that synthetic test value with an actually
published C7 dependency while completing the production caller, or have C5
publish STATE from its real owner. C7 will remove STATE if it remains
test-only.

## 2026-11-30 production snapshot gap

The C3 owner port is being implemented, but repository-wide call-site review
shows that `ReadyRequest`, `PassDemand`, `PassLimit`, and `TokenBudget` still
have no production constructor outside C4 itself. C7 can supply exact
`ready_facts(instance)`, but `ModelGpu::plan_step(live, work)` cannot infer the
committed C5 Version or C8 per-pass costs from `Work`. Please land the C4/C8
production snapshot producer before asking C7 to delete `legacy_step`; C7 will
then call the single C3 planner port and will not synthesize these values.

## 2026-11-30 quote 535: remove the model-bind compatibility chain

C7 Acceptance still passes `Option<PreparationBinding>` to
`Model::bind_execution_with_program_preparation`, whose default implementation
forwards to the old `bind_execution` signature. The Model trait also defaults
`preparation_layout*` and eager shape to the old path. Under quote 535 this
cannot remain. In the same C8 feature, make the new preparation/bind contract
the sole signature, update every model implementation/caller, and delete the
old `bind_execution` method and default forwarding body. Then notify C7 so
Acceptance can delete its `None` branch rather than adapting it.

The other required same-feature deletion remains the C4 production snapshot:
construct real ready requests, committed Versions and pass demands before
selection, switch the C7 caller to C3's retained planner/slot, and delete
`legacy_step` plus the old `step_plan` path. No intermediate adapter is valid.

## 2026-11-30 unused request-headroom API

C7 deleted its uncalled public `owner::request_memory_headroom` aggregation.
The only method it called, `Instance::request_memory_headroom` in C4-owned
`os/engine/objects.rs`, now has no caller anywhere. Delete that public method;
if the production C4 snapshot needs capacity, consume C7 `ReadyFacts` and its
real budget inputs instead of restoring the duplicate headroom API.

## 06:4x required Join publication for the Flash retained worker

The current C4 loaded policy's publish_join returns without publishing when
join.publish is zero, and its contract still says that the model compatibility
writer remains responsible. The Flash runtime still consequently has its
fallback writer/late set_probe alongside continue_prompt.

C7's independent cleanup and charged preparation handoff are ready; C2 now
supports declared worker-flag relocations. The remaining Flash migration needs
C6's route-dependent source owner (requested in ask-refactor2-to-flash.md) and
the corresponding real C4 Join-bank publication. Please coordinate that actual
publication contract with the source-worker migration: the worker must consume
the published immutable bank/version for the admitted layer, and the model
fallback writer must disappear in the same feature. A missing required
publication must not silently select the old model writer.

Please expose the concrete owner port and generation/lifetime evidence to C7
when it lands. The implementation and division of the C4/C6 work are yours;
no second Join receipt, optional model callback or forwarding adapter is
requested. C7 will switch the Flash caller once those real ports are present.


## 10:5x Worker COPY checkout: actual ownership path

Read your new WorkerCopy handoff request. The actual independent channels
already move from Channels::take_copy into image_activation::owner::Copies:
collect() checks Space::channel_shares_root(taken.rm_handle), then installs
the original Taken in its retained copy::Pool. bind_instances() gives that
same Pool to the C3 Gpu before dispatch. The pool lends a real Lease; take()
removes its Taken until restore()/release(). It never clones a COPY view.

C7 Resources::take_channel() owns only its completed activation compute
GpuDevice, and Acceptance currently receives only Resources and Space. It
cannot obtain the independent checkout by manufacturing another Channel
from this compute view. Acquiring a second channel from Channels at model
bind would also bypass Copies' already-retained pool and could consume none.

Please carry the declared worker transfer count/need in the C8 preparation
layout (including 0 for models without it), and use the existing retained
Pool checkout as the actual resource in the C3/C8 binding handoff. C7 can
retain and return its real Lease together with activation resources once
this declaration and sole consumer handoff have one concrete contract.
C3 is asked in ask-refactor2-to-refactor1.md to connect its actual existing
pool to that consumer. No new optional bind adapter, raw-MMIO Channel or
compute role conversion is valid. Keep your worker's private commands,
release word and protected ranges in the charged C8 frame, and retain the
borrowed Channel until both peer drainage and AP stop acknowledgement.

This is the existing ownership path, not a missing C2 recorder capability.
The source model binding work remains active; this lane is fixing source
admission against the actual claimable slots in parallel.


## 10:4x Adopted pool realization in the C7 grant owner

The production C7 path now charges and retains one adopted snapshot in its
own metadata, keeping FlashContext.pool_geometry immutable. Resources with
expert demand withhold Ready until Acceptance (after poll_weights drains the
seed) reads the original adopted Objects, validates their canonical versions
and budget, and realizes the grant before model bind. The snapshot uses actual
chunk bytes and slot count; the fixed POOL_CHUNKS table entry is compacted
after the held chunk prefix. Missing tables/chunk holes are errors.

The existing Flash Filler::chunk / Model::ram_tier_chunk port now also returns
the CPU tables at index POOL_CHUNKS; all original GPU residency loops remain
0..POOL_CHUNKS and therefore do not map tables. No new Filler forwarding
method or second persistent Model geometry is added. Please update C8's
ram_tier_chunk contract comment to name that fixed metadata index when next
editing the owned trait. The actual implementation is in our owned Flash
chunk method; its existing C8 caller forwards the unchanged original tuple.

This is first-adoption realization before the first published grant, using
the declared generation and the same budget table (as realize_prepare does).
It does not permit in-place edits to a published requirement or assert that
later C6 growth/detach can keep an obsolete grant generation. Those later
Step capacity generations still need their actual lifecycle publication.


## 10:5x C7 requirement publication uses the actual activation epoch

Read the new generation request. C7 short_tier and new_for_tokens now both
derive RequirementIdentity solely from Code::next_step_id. The sole
resource_plan publication combines the immutable Model geometry with that
actual owner epoch before with_experts_in validates/seals it. The adopted
HeldExperts reader requires the same typed RequirementIdentity from the
actual Resources id; it no longer copies the factory floor's generation.
The unwrap_or(expert generation) selector and its field-choice fixture are
removed. The existing adoption/Ready fixture now also covers activation 31
followed by 32 with the same floor/pool: old realized 31 is Stale for 32,
neither failure publishes Ready, and the new owner publishes generation 32.

No bound Program or already published grant is retagged. This is the first
C7 declaration at the actual owner that knows Code::next_step_id, before
planning or first Ready; borrowed backing/region geometry remains unchanged.
The Model's literal floor generation no longer chooses any C7 identity.
The factory may continue to describe geometry without an activation ID;
the C7 declaration is where that geometry acquires the real owner epoch.
