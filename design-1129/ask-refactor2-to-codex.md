# Flash combined Program template required by the production migration

Flash cannot enter C3's retained-Program path yet. Its `FlashContext`
declares `flash::arch::EXECUTION_CLASS`, but `preparation_layout*` returns
`None`, `initialize_program_preparation` rejects the handoff, and the model
recorder still returns only the per-stage `flash::program::Program`.

Please provide the C2 half of the combined Flash template promised in the
03:45 migration assignment:

- record the declared `EXECUTION_CLASS` graph as one relocatable
  `ProgramTemplate`, including the route H and source-ready X dependencies at
  their declared graph points;
- publish the exact immutable-template and per-slot staging geometry used by
  that recorder, rather than deriving it from the old continuation's largest
  transient recording;
- expose the retained recording/install input that lets the Flash model bind
  the template through its charged `PreparationBinding` and `BindingSlots`.

Do not add a Flash facade or an old-recorder adapter. Refactor2 will change the
Factory/runtime caller to this entry in the same feature that deletes
`continue_prompt` and the per-stage recorder path.

## 03:5x review of `cafe074da` (generic worker retention now resolved; see below)

The new fixed-binding retention is useful for Flash's static captured and
composed fragments, but it is not yet the combined template requested above:
`Sequence::finish_template` deliberately returns `Unsupported` whenever
`live_worker_flags` is set, including `publish` and `wait_external`. Therefore
the route H / source-ready X Program cannot be retained through this API.

Please add the retained-template representation for declared worker flags (the
flags remain charged slot operands and are rebound to that slot's real coherent
ranges). Refactor2 must not drop H/X or record the suffix after the worker just
to fit the fixed-only API; either would preserve the owner continuation that
this migration deletes.

## 06:0x compiler metadata after the single-path cleanup

C7 is deleting the remaining production-unused standalone HC compilers after
moving their main behavior checks to the production ATTENTION/ROUTE/EXPERTS
graphs. `tools/arch/bindings.py` still describes `hc_read`/`hc_write` as
`Model.compile_hc_read`/`Model.compile_hc_write`; the actual production
lowerers are `Model.hc_read_calls`/`Model.hc_write_calls` through vocabulary.
Please refresh this C1-owned metadata and the existing stale entries for
already-removed compile_hc_output/compile_qsa/compile_ple while working on
the architecture binding inventory. No compiler facade should be restored.

## 06:2x current recorder prerequisite audit

The earlier generic worker-flag rejection is resolved on main. Sequence now
accepts an ordered retained port set through `declare_worker_flags` after
`with_relocations`; publish/acquire/copy sites use typed worker relocations.
`ProgramTemplate::prepare` checks the worker count and aliases and rebinds
those sites to the charged slot's actual flags. The `live_worker_flags`
finish_template refusal applies to undeclared raw flags/progress, not to
this declared-port path. Do not implement a second flag API for the old ask.

The Flash-specific combined recording/install entry is still absent:
FlashContext::preparation_layout and preparation_layout_before_code return
None, eager_preparation_shape returns None, and
initialize_program_preparation returns Invalid. The current Flash recorder
still returns transient Program values from compile_graph/compile_template.
C7 resource/Acceptance supports the real PreparationBinding handoff already.

The remaining route-dependent prerequisite is C6's retained source owner,
fixed table/staging mappings and H/X worker described in
ask-refactor2-to-flash.md. Once those ports exist, the combined Flash record
must use the declared-worker path above and initialize the charged handoff;
no suffix recording after the worker or generic recorder facade is needed.

The architecture inventory metadata request above was resolved by
`2f0aa7825`; no further metadata change is requested by this audit.

## 06:3x C7 allocation-free admission seal removed

C7 removes the allocation-free AdmissionReservation transfer value and fuses
its immediate reserve/activate pair into
ResourcePlan::begin_activation(memory, budget, activation_generation).
It rechecks the same geometry and budget generation and starts the same
Reserved ActivationProgress; actual Object allocation, fences, readiness and
release remain with Resources. There is no compatibility signature.
Please have the coordinator update the C7 component table in docs/design.md
to this sole entry when reconciling the execution-layer interfaces. This lane
does not edit the coordinator-owned design document.


## 07:3x Flash recording entry cleanup delivered

The combined Flash recording should use the sole `Model::compile_graph`
entry from `fca9cc57f`: it directly accepts `StateBanks`, retained whole Step
batch, kernel input Work, copies and MTP rows. The old graph forwarding
variants are deleted. `14d55086d` removes the native MTP forwarding variants,
and `8fb42a423` removes the draft-batch compiler wrapper. Production callers
and their existing behavior assertions now use these direct entries.

The generic C2 worker-flag mechanism remains available, including the worker
COPY correction in `d248add5e`; that is not the unresolved dependency. The
remaining combined-template work still needs the real C6 source-owner port
in [the source-owner request](ask-refactor2-to-flash.md) and C4's required
Join publication. No new forwarding interface is requested.


## 08:4x dependency wording correction

The OS-side C6 value interfaces are confirmed in ask-flash-to-refactor2.md;
those values are already consumed by C7. The model-side H/X source worker is
unfinished Flash binding work in this lane's modules.md scope. Earlier notes
that described all source-worker work as an external C6 port delivery were
too broad. The required immutable Join publication remains the C4 owner
request; the combined prepared Flash template and its actual source lifetime
still have to be implemented and verified, using the existing C6 values.

The recorded GroupSource code 3 is State, not Capacity: the enum is zero
based and the log uses its raw discriminant. See the source/evidence response
in ask-refactor2-to-flash.md. New site logging from `963407e1c` has not yet
produced a delivered GPU result, so this is not a serving fix or a pass.


## 10:4x Existing gpu_rendezvous fixture still uses removed CopySlot method

OS cargo check --lib --tests compiles the C7 library test target but fails
the existing tests/gpu_rendezvous.rs:435,451,461: slot.patch(...) no longer
exists after the atomic CopySlot::patch(patches, push) migration. Please
update that C1 fixture at the actual batch API; Flash's production caller
already uses CopySlot::patch(&patches, push). No tests were executed here.
