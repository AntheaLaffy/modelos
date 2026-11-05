# C2 request-state handoff: plan and admission

Question (design sections9.2/12): validated request data survive a planned
kernel handoff with reconstructed execution; measure complete pause and
resumed correctness. Hypothesis: preserving a GPU-generated flat KV arena and
request cursor avoids replaying the same prefix after K1, while a fresh GPU
context/VA returns the exact continuation. Immutable weights alone did not
provide this property in the previous experiment.

Role: supporting C2 state-lifetime evidence and a decisive mechanism ablation,
not a tuned-Linux/C1 superiority result. It adds actual mutable request state
beyond retained weights/cubin and the cache-state repair. The best alternative,
further boot-only timing, cannot establish request continuity; mature-backend
performance optimization is owned by other lanes. No published number can
validate this artifact's cross-kernel state ABI or continuation.

Use the existing frozen Qwen persistent cubin and golden CPU/FP32 reference.
The full Linux producer computes the prefix on GPU, stops the persistent
kernel, synchronizes, exports the actual pointer-free q_state to host RAM,
and closes the CUDA context normally. The guest module publishes that state
and cursor in a second named64MiB KHO region. Immutable model/code and the
successor image and kexec_file_load are prepared before the old GPU request
starts, using the already registered named regions. Their preparation is
outside the planned pause metric; mutable request publication is inside it.
ModelOS initializes fresh RM resources, zeroes its new arena, and either:

- restore: copies retained state and runs the next token at the saved position;
- replay control: ignores retained KV, recomputes the exact saved input history,
  then runs the same continuation. Both validate the same checkpoint and pay
  the same preparation cost. This is a mechanism control, not an external SOTA.

Matrix: emitted8 and emitted32 from case0, restore versus replay, three
alternating blocks per cell (12 separate guests). Position is33 or57 because
26 prompt tokens plus emitted-1 tokens have been consumed. Validate8 more
outputs, reference indices8..15 or32..39. Expected successor GPU step counts
are8 for restore and41/65 for replay; observed acknowledgements must match.
The first valid restore8 is preflight and counts as repetition1 if source and
evaluation remain unchanged. A corrupted-state checkpoint case is a separate
integrity control and must reject before a ModelOS request launch.

Primary metric: host-monotonic quiesce-begin to first correct successor token,
including GPU drain, export, context teardown, KHO publication and kexec.
Secondary: pre-kexec marker to token, target-relative timing, snapshot/export
and restore intervals, all samples/median/min/max, producer/consumer GPU VAs,
state byte counts and observed step counts. Host polling resolution100ms;
ktime_get_ns defines guest intervals. No P99/production goodput claim withN=3.
The5s planned-handoff target is evaluated honestly at the complete pause
boundary; fast prefix avoidance alone need not meet it.

Correctness is fixed: all producer prefix and8 successor tokens match the
pinned reference; model/cubin, header and full state checksums match; layout,
capacity, position and lengths agree; is_kho_boot=1; CPU CPL0/mm=none and no
init/initramfs remain; persistent work drains and RM free succeeds. Restore
uses a freshly zeroed allocation at a rebound VA, not leftover VRAM contents.
A pointer-free tensor arena is retained; RM objects/context and live GPU
transport are rebuilt, so this remains K1, not K2 adoption.

Every GPU guest uses flock /workspaces/gpu.lock,16GiB/4vCPU and releases the
lock after cleanup/vendor inspection. Stop on0xffff, no host recovery. Builds
use4jobs. Raw runs: /workspaces/kexec/request-state/. Large model/disk/binaries
stay outside Git; bounded evidence and owner report are committed. All failed
preflights remain explicit; do not turn rejected state into a resumed pass.

Plan review: reusing the actual inference cubin and kernel handoff avoids a
synthetic checkpoint test. The replay control can win and the5s target can
fail; both change the C2 interpretation. Cross-context numerical portability
and KHO registration-before-publication are the main preflight risks. Self
review only, because the lane brief forbids additional agents. No independent
review or global design/evaluation edit is claimed.

Resource preflight: the shared125GiB PVC reached99% after packaging the new
input disk. Only this lane's completed, rebuildable PAT disk clones were
removed; measured kernels/configs/raw logs/hashes remain, and the old evidence
index records retirement. This experiment reuses one read-only artifact disk
for all checkpoint depths/modes; mutable snapshots are created in guest RAM.
