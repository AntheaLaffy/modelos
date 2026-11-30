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
