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

# 27B MTP retained worker boundary, 2026-11-30 04:0x UTC

`cafe074da` lets a retained recording contain both composed and captured GPU
commands, but the remaining C2 contract still cannot express the 27B MTP
Program.  After the target kernels fence, the existing owner must read accepted
tokens and publish the next-input/keep table before the already-declared prime
and second-draft kernels run.  `Sequence::finish_template` currently rejects
every recording that used `wait_external`/`publish`, while
`PreparedProgramStep` admits exactly one compute submission and only copy-only
GPU peers.

Please make the retained Program template preserve this predeclared worker
dependency (or an equivalent single-submission mid-program producer/release
boundary).  C8 will then record target, promotion, prime and second-draft
commands once, bind their live row tables per Step, and delete
`Runtime::continue_round`/`continue_mtp`; it will not add a continuation facade
or rebuild/record/resubmit compute after execution starts.
