# C6 source worker required by the Flash production migration

The remaining Flash continuation is route-dependent source ownership, not
graph composition. After ROUTE fences, `continue_prompt` currently reads the
routed ids, chooses Join targets, calls `Filler::prepare_prompt_source`, waits
for the source, claims it, and records the next group Program. That violates
standard A because the owner returns after every group to acquire sources and
record again.

Please provide the C6 OS-side `prepare_sources` worker described in
`docs/design.md`:

- it is declared before submission with the existing route producer H and
  source-ready release X;
- after H, it reads this layer's routed ids plus the already-published Join
  bank, assigns the admitted staging/pool slots, retains every source lease,
  prepares/copies the selected sources, and writes the group order, bounds,
  counts and fixed staging destinations consumed by the recorded Program;
- it publishes X only after those tables and sources are visible, and keeps
  assignments, I/O, victim and release ownership through whole-Step drainage,
  including error/cancel/quarantine;
- it returns the worker `Op`, `ReadyDependency`, retained source-owner value
  and the fixed table/staging mappings needed by the Flash recorder.

Use the existing `model::experts::{ExpertRequirements, ReadyDependency}` and
real Producer/Release protocol. Do not add a second receipt, owner callback,
legacy entry or transition-only `Option`.
