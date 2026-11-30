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

## 03:5x review of `cafe074da`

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
