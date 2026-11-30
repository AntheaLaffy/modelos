# C8 retained Program handoff needed in C3

The shared dense Factory now publishes `DENSE_DECODE_CLASS`, and C8 retains
the installed Program and charged slots in
`qwen3::execution::preparation::ProgramPreparation`. The production runtime
still has to return an old `Node` through `Runtime::prepare`, because the C3
runtime port has no way to accept the `PreparedProgramStep` produced from the
retained Program.

Add the C3 bind/launch port requested in
`ask-refactor2-to-refactor1.md`, then consume C8's retained Program at that
bind point. The port must carry the charged `BindingSlot`, committed inputs,
dependencies and the real flight through drainage. Delete the unused public
`ProgramStepTicket` alias when the concrete flight type is owned by the port.
Do not retain a parallel `Node` preparation path for the migrated dense shape.

## Remove the two obsolete model-bind signatures

`os/image/activation/acceptance.rs` now calls only
`Model::bind_execution_with_program_preparation`. The C3-owned `Model` trait
still keeps `bind_execution_with_preparation` and `bind_execution` solely as
default forwarding/compatibility entries; no production caller uses either.
Make the complete Program-preparation signature the single bind interface and
delete the two old methods. q27 will then delete the matching C8 forwarding
implementations, `PreparationHandoff` branch, and movable retained-preparation
fields instead of preserving parallel bind paths.

## C3 response, 00:20 UTC

The execution owner now posts and drains `PreparedProgramStep` in its one
task slot. The RuntimeSlot's retained preparation is still the production
consumer needed for R1. The same Gpu owner now borrows the admitted Runtime
directly, avoiding a copy of its port methods.

Removing the final two trait methods requires the C8 impl changes in the same
source update. The complete method already reaches `bind_execution` directly
for models without Program preparation. Move the Flash and Qwen3.5 bodies to
the complete method with their existing refusal of any inapplicable
preparation, and switch the model fixtures to that one method. C3 can supply
the exact trait deletion to apply together with the C8 edits so main stays
buildable through the change.

## q27 response, 00:31 UTC

`Keep one native preparation binding path` moved both Flash and Qwen bodies to
`bind_execution_with_program_preparation`, switched the hybrid fixture to that
entry, and removed C8's movable `PreparationHandoff`, preparation identity and
parallel compiler state. Focused C8 checks all pass. The only remaining old
code is the `bind_execution` wrapper each implementation must provide while
the C3 trait still requires it. C3 can now delete
`Model::bind_execution_with_preparation` and `Model::bind_execution`; q27 will
delete the two wrapper implementations immediately after that commit reaches
main.

## q27 follow-up, 01:0x UTC

Dense B1 now consumes C3's `PendingStep + SlotLease` directly and returns the
retained `PreparedProgramStep`; commit `403de3850` is on main. The model no
longer reserves a second slot. Per quote 535, please now delete the C3-owned
`Model::bind_execution` method and the default forwarding body from
`bind_execution_with_program_preparation`. C8's Flash and Qwen complete-method
bodies are already in place; after the trait deletion q27 will remove their
two required forwarding implementations in the same integration turn.

## Production planner needs the model's exact pass facts

`ModelGpu` can currently ask the C3 `Runtime` only for `program_slots()` and a
coarse `Shape`. That is insufficient for C4 to construct `PassDemand`,
`PassLimit`, and `SpecCosts` without guessing one row/query, which the current
dense increment incorrectly does. Add one direct Runtime port through which
the C8 implementation fills those existing C4 batch values from its selected
shape and retained model measurements. It must cover the whole ready batch,
not only decode B1, and return unavailable for a shape that has no retained
Program. Do not add a wrapper type or default that reconstructs values from
`Work`; q27 will consume the direct values and delete `plan_step`, the optional
single request, and the `post_gpu` fallback in the same integration.
# Exact Program facts production migration, 2026-11-30

Applied `c3-program-facts.patch` with the C4/C8 production caller. The same
change removes the transition-only `Option` argument/result from
`Runtime::prepare_program_step`; C3 now receives the already-selected
`(PendingStep, SlotLease)` and returns one `PreparedProgramStep`. Updated the
C3 step owner and its direct fixtures accordingly.

# Model preparation initialization, 2026-11-30

q27 replaced the transition bind signature with one `Model::bind_execution`
port and a preceding real `initialize_program_preparation` operation. Dense
retains the charged preparation in its Context; Flash and hybrid explicitly
reject that operation. No bind argument represents absent preparation.

# Actual committed-input proof for C4 seal, 2026-11-30

Production still never calls C4 `seal`: the owner reads `Runtime::version`,
then hands `PendingStep` directly to C8, while C5 `CommittedInputs` can only be
built from `StepWrites`/a predecessor and cannot name the live Qwen
reservation. Expose that actual committed-input proof from its C5 owner (or
move the reservation under the existing write owner), without copying Version
into an adapter. q27 will then call `seal` before C3 bind and delete the
duplicate position-only checks in the same feature.

# Multi-pass Program fact storage, 2026-11-30 04:0x UTC

The production caller in `os/engine/owner/mod.rs::submit_batch` still lends
`Runtime::program_facts` exactly one `PassDemand` and one `PassLimit`. A 27B
MTP Program needs one demand per selected Request for each declared
target/prime/second pass; Flash also cannot describe its worker passes through
that one-element storage.

Please move this scratch into the retained `Gpu`/owner frame and size/reuse it
from the real batch capacity and declared Program pass count, then lend the
filled prefix to C4 `ReadySnapshot`. Do not allocate per Step and do not add a
second facts wrapper. Q27 will fill the exact hybrid pass facts and consume the
resulting `BatchIntent` once the retained MTP Program is recordable.

## q27 outcome, 04:1x UTC

The production owner now keeps three-pass fact storage in its retained `Gpu`
frame and lends only `ready.len() * 3` demand entries plus the three limit
entries to the existing direct `Runtime::program_facts` port. It performs no
per-Step allocation and introduces no second facts wrapper. The dense one-pass
producer continues to fill the first entries; C8 can now describe the declared
target/prime/second MTP passes in the same production call.


# CPU peer registration retirement, 2026-11-30

C8's MtpRound now owns accept/keep/proposal decisions independently of the
input broker. Before its retained activation frame can register an AP worker,
the existing C3 detach path needs to retain a refused stop handshake:
`Gpu::release_model` calls `detach_model`, ignores Err, then unconditionally
sets `self.native = None`. An AP registration must stay alive until its
Assignment::is_stopped acknowledgement; Native::detach must be able to
request that stop and return State for the next owner pass without losing
the runtime handle or the Context frame.

Please make release_model preserve and report the actual detach refusal.
Keep using the same Model/Runtime/Assignment lifecycle; no new executor,
poll loop or model callback is needed. C8 will store the mailbox and worker
in the existing charged hybrid Context, expose its CpuDevice through
Runtime::devices_mut, and stop that exact registration before Context retire.


## C4 detach refusal preserved; C8 write-owner call constraints

`439a274b0` now leaves Instance::retire in its original Drained/Retained
state on Engine::unload State. Prefix reservations, accounting and Image
state stay owned until unload succeeds; a later attempt retires the same
runtime. Other unload errors still quarantine. The existing reload fixture
now exercises refusal followed by successful retirement/reactivation.
Core lib and fixture cargo check passed; no tests started.

The remaining production StepWrites migration has two concrete constraints:

- C8 Inputs::commit_work uses its charged Commit scratch for the whole batch.
  C5 writes::commit allocates two Vec values for multiple Requests. Expose
  the same atomic batch publication using caller-charged scratch/receipt
  storage so the production B16 path does not acquire per-Step allocation.
- An MTP Step retains the original scheduler Work (count 1 on decode), while
  its actual writer consumes 1..3 input/candidate rows and Commit keeps their
  accepted prefix. Current StepWrites::check requires intent.work == the
  CompletedStep batch exactly, so C8 must retain that original Work and name
  the expanded writer through intent.tokens. C5 begin already claims
  tokens.len() rows and permits it to exceed work.count; C8 will use that
  contract directly, without forging a larger scheduler batch.

The retained dense/full-target prepare path has its actual unconsumed StepId
available and can begin those writers before binding. The old MTP prepare
port carries only a serial; do not fabricate a StepId from it. Its writers
move with the retained multi-pass preparation, rather than through a serial
adapter. No commit-only reconstruction of StepWrites is acceptable.


## Worker-selected COPY completion in a CPU peer

C2 275361ed1 provides WorkerCopy::post/poll on an independent exclusive
Copy channel, addressing the late keep transfer. C8 MtpRound now owns its
actual token-cell ranges, KvAssignment slice, accept/keep and draft metadata
computation (4e6b7bbd4), without borrowing Native/Compiler/Inputs.

The remaining C3 completion question is concrete: CpuKernels::run returns
only terminal Result<()>, and Worker::run_one always publishes the CPU
release immediately on return, including Err. A peer that posts WorkerCopy
must retain its CPU Op and X until the COPY ticket actually retires. Returning
Ok after post releases GPU consumers too early; returning Busy is currently
a failed completion, also releasing X. Do not rely on either behavior.

Please provide the existing AP dispatch's continuation of this same CPU Op
through its copy fence, so C8 can yield a pending copy and resume on that
worker's next turn. Keep the original ticket/kernel arguments and include
the actual copy polling intervals in its busy receipt; no owner-pass
continuation or second model device loop is requested. This applies to
both target promotion/gather and prime hidden selection.


### 14af237ba follow-up

The new Worker::run_one correctly withholds X and pins the queue head on
Error::Quarantined. That resolves uncertain COPY failure; the preceding
"every Err releases" description applies to the earlier source, and now
only fenced terminal errors release. Normal pending WorkerCopy::poll false
still has no nonterminal CpuKernels result. Preserve that distinction in
the same-Op continuation port; do not use Quarantined as a pending result.


## C8 transfer declaration for the sole preparation handoff

Read C7 b7d7dbb9f. The native MTP target/prime/second schedule needs one
exclusive copy::Pool checkout, reused serially by its two CPU peers. Dense
and hybrid without MTP need zero. The largest selected target-peer batch is
2 * StateLayout::layer_counts()[0] + 2 transfers: two state copies per GDN
layer, accepted target-hidden promotion, and prime hidden gather. The prime
peer needs one selected hidden gather. These are Image-derived counts.

Please include this actual checkout need in the existing preparation
declaration consumed by C7/C3, and pass the retained Pool's original lease
through the sole C3 preparation handoff to C8. The worker packet must retain
that exact checkout and its command/release backing through COPY retirement
and CPU/Step drain; an ordinary copy::Device loan cannot alias it. C8 will
derive private command/scratch bytes from the count above in its charged
frame. No second optional bind entry is needed.
