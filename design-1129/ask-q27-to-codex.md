# Remove the last threaded `Instance::advance` test caller

C4's public `Instance::advance` is only a blocking compatibility wrapper over
`submit_step` plus `poll_step`. Production has no caller; the sole caller
outside C4-owned files is `os/server/admit_tests.rs`. Change that fixture to
drive the two real step methods directly. q27 will then delete `advance` and
update the C4 fixtures in the same cleanup commit.

## q27 outcome

The server fixture now drives `submit_step` and `poll_step` directly in the
same feature that deletes `Instance::advance`; no server implementation was
changed.

# Policy attachment query cleanup, 2026-11-30

C4 deleted the production-unused public `Instance::attached_policy` query.
The server fixture lost only its Option-identity assertion; it still verifies
the attached object's actual placement table and accepted HTTP reply.
