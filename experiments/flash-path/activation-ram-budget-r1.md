# Reserve RAM for materialization, not streamed disk length

The direct-gemm-r2 build linked successfully, but its guest failed during
Flash warmup with no measured request outputs. Raw job:
`/workspaces/modelos/jobs/bench-flash-direct-gemm-r2`. The prior r1 link
failure and all logs are retained separately. No GEMM latency result exists.

The guest reported:

- Free aligned RAM27,229,421,568B; request headroom32,768B.
- Other-model activation reservation17,834,627,072B, exactly the sum of the
  external0.6B1,381,466,112B and8B16,453,160,960B disks.
- Both native sources parked on disk with `ram_reserved=0`.
- Flash Expert RAM only9,375,257,600B. Its walk loaded1,961 disk Experts,
  then encountered route-cache `-EBUSY`, repeated partial prompt retries
  and ultimately a fatal Step error. No complete request measurement.

`role_image_activation_ram_bytes` counted unloaded kind6 external banks as
whole-Image RAM materializations. Actual native activation streams those
banks through bounded staging; the logical disk lengths do not describe
RAM that must hold the entire Image. The same accounting was already
incorrect for the singular external0.6B input, but two disks made the error
large enough to expose the Flash disk-cache capacity path.

The fix uses the existing validated `mos_model_disk_external` ABI to exclude
external native bank lengths from whole-Image reservation. Pending captured
kind3 and embedded legacy kind6 materializations retain their aligned RAM
reservation and existing location/target checks. Live and transient native
allocations still consume the normal allocator; there is no new arbitrary
per-model reserve, capacity guarantee or claim that native cold readers can
run beside Flash's permanent pack-port lease. Actual disk-backed Expert
streaming under a genuine route-cache shortage remains a separate limitation.

This narrow shared correction changes only the platform budget function and
its offload caller's explanation; it was announced to native and Flash lanes
in COORDINATION. No native engine/provider/text/reader code is changed. The
CPU fixture executes the actual function with both exact disk sizes, legacy
captured/native materializations and resident/target states. The same
ordinary PF0 Flash scene will retry after this repair; a completed scene
must establish performance and output. Full c1/c4 remains later.


Fix d473709a is pushed. The actual budget CPU fixture passes, preserving
captured/embedded pending materialization and resident-state behavior while
excluding the two external disk lengths. Complete image TU syntax passes
in0.51s. No native engine/streaming code changed and no unrelated suite was
repeated. The failed guest's recorded QEMU is gone and cleanup is present;
no process was stopped manually. Retry driver AST and official scene
dry-run pass. The pending direct-gemm-r3 scene keeps the same two-disk
inputs and direct GEMM code; it verifies the resource-accounting repair
alongside the still-unmeasured direct-dispatch change.


Recovery r3 completed5/5 requests and640 tokens at02:09:06–02:10:48,
2026-11-14, after successful02:06:13–02:09:06 build. The two native disks
remain published. Guest other_models=0, Expert RAM24,580,556,800B,
free27,229,421,568B and request headroom32,768B. Every measured prompt
reported disk_experts=0. This confirms the phantom reservation repair on
the affected Flash scene, not arbitrary native/Flash coexistence capacity.
All raw failed jobs remain. Direct GEMM still needs its separate serving
interpretation below; successful resource recovery is not a latency gain.
