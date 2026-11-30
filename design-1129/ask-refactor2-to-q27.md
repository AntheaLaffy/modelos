# C7 cleanup requires one C4 fixture update

C7 removed compatibility grants: `ResourceGrant.requirements` is now the
exact mandatory `Requirements`, not `Option<Requirements>`. In
`os/engine/policy/batch/implementation.rs`, change the focused fixture's
`requirements: Some(requirements)` to `requirements`.

The production C4 caller migration still needs the C3 storage/slot port
recorded in `ask-refactor2-to-refactor1.md`. C7 will remove its
`legacy_step` call when that owned port lands; it will not reproduce the old
planner.
