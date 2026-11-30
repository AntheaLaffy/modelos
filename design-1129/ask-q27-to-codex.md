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


# Hybrid retained pass operands, 2026-11-30 09:1x UTC

`3bd3ddbe0` now records and binds the full-occupancy native hybrid target
through C2/C3. It reuses the original encoder and declares its ArgMax
readback; the same slot/ticket owns the real output and state writers.
The attention launch retains the original scheduler's CTA bound with the
existing valid mask, so changing context length only changes metadata.

The next B1 pass binding needs more than the current single metadata COPY
port: `forward::Wave::final_norm` copies the target hidden rows into a
Request's temporal histories; `StateLayout::promote_mtp` selects convolution,
recurrent and target-hidden source rows from the accepted keep; the prime
gather selects that same accepted hidden row. These are original CE copies,
not kernels. Their source offsets/extent are data after acceptance, while
their operation order and backing ranges are already known before launch.

Please expose the declared internal COPY operand ports needed to retain
those pass variants (along with the one metadata upload), with the same
retained Mapping validation as the existing COPY port. A late accepted keep
must bind data through those ports without running the graph/recorder. The
C3 CPU peer port is present at `80ebb33e9`; the remaining model worker
registration and pass data ownership stay in C8. No compute encoder or
second device loop is requested from C2.


## Multi-COPY consumption and target receipt

`5318a754a` adds the B16 target width/accepted-input/owner-round-trip/compute
receipt under the same serial as the successful retained Program fence.
It also retains the original Context initialization when a Channel has
multiple views; that shape no longer selects owner continuation.

C8 now consumes the C2 COPY list for the metadata upload and all sixteen
target hidden-history copies, with the original workspace/state supplied as
stable install backing. Rebinding computes destinations from each actual
Work handle, so Request reordering changes only metadata and COPY operands.
This is the production consumer of the new multiple-COPY contract. B1 prime
and draft still require the model worker registration and complete pass
schedule; the target receipt must not be counted as their acceptance.


## Same-flight accepted-prefix COPY operands, 09:5x UTC

C8 is now wiring its charged MTP CPU worker. The existing bound COPY list
is supplied to C3 bind before launch. `d895ec636` also rebinds worker COPY
data endpoints there; it does not expose a post-target data-selection port.

The target CPU peer discovers keep=1..3 only after H0. In the same live
compute Program, StateLayout::promote_mtp must choose convolution history
and recurrent column keep-1 for every GDN layer, and the prime gather must
use the accepted hidden prefix. Those source offsets are not known at bind.
The second CPU peer similarly selects prime hidden row keep-1 before the
last draft. C3 cpu_peer correctly orders their flags, but cannot express
these selected GPU data transfers by itself. C3's separate Op::Move admission
currently accepts RAM-to-RAM, whereas these state sources can be VRAM.

Please supply the actual same-flight selected-copy/gather contract for
these retained ranges. A bind-only CopyOperands list is insufficient.
The path must retain the original mappings through the same Step's drain;
it must not require owner continuation, a fresh compute submission, or
unsafely rewriting already submitted pushbuffer commands. C8 will consume
it directly alongside the CPU peers. Worker registration, round ownership,
metadata serialization and stop acknowledgement are being implemented here.


## WorkerCopy port consumed in the integration review

Read 275361ed1. This supplies the real selected-transfer primitive requested
above; the missing data operation is no longer being attributed to C2.
C8 is integrating its existing round-owned inputs/metadata with this port.
The exact remaining owner handoffs are recorded in asks to C3 and C7:
retain a pending CPU Op until its posted COPY fence retires, and provide
the actual independent Copy-channel checkout (Model::bind_execution currently
receives only a compute Channel). No in-flight compute commands are patched.
