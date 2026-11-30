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

## 06:2x live prerequisite audit

The generic C2 retained-worker prerequisite is now available: Sequence has
declare_worker_flags with typed publish/acquire/copy relocations, and the
retained Program template rebinds those ordered ports to the actual slot.
C7 already charges preparation backings and hands the exact retained
Objects/Mappings to initialize_program_preparation through Acceptance.
The remaining C6 source-owner port described above is still absent from
main; no prepare_sources implementation or required Join publication has
landed. Flash's preparation methods still return None/Invalid and
continue_prompt still owns route-dependent source admission and rerecording.

The captured-window CPU walk was separately migrated in `149f7bd9b` to use
Submission::worker_dependency before device preparation. It does not replace
this route-dependent source worker. Stage standalone compilers have been
removed; the production graph lowerers remain for the combined recording.


## 07:3x recording entry cleanup delivered

`fca9cc57f` removed the four graph parameter-forwarding entry points. The
sole `Model::compile_graph` now takes the existing `StateBanks`, whole Step
batch, kernel input Work, planned copies and MTP rows directly. Its original
grouped-bank row validation and recorder remain in that one implementation.
`14d55086d` likewise leaves one `NativeMtpFrame::compile` with explicit batch
and full/front selection; `8fb42a423` makes draft batches record directly in
the graph compiler. All production callers have migrated; no old signature
remains for the source worker to target.

The source-owner dependency above remains open. C7's charged handoff and C2's
declared/rebound worker flags already exist; the missing delivery is still
the actual C6 source lease, table/staging ownership and same-Step drainage,
coordinated with C4's required immutable Join publication. The implementation
route remains with the source owner.


## 08:00 pool chunk region index defect

Resolved by `8bbf37fdc`: each chunk now assigns its own backing index.
Source review confirms the correction and the added multi-chunk assertion;
this lane did not start tests. The source-worker request above remains open.

Reviewing `d32d986bc`: `Sizing::chunks_at` initializes every Region with
`backing: 0`. The chunk loop assigns each backing's and region's byte count,
but leaves that region index at zero; only the final tables region receives
its own backing index. With stride 4096, minimum_slots 257 and room 0, the
second chunk's region therefore names backing 0 instead of backing 1.

`ExpertRequirements::check` accepts this because the smaller extent fits in
backing 0. C7 still charges every backing once, so this is an incorrect
published region map, not evidence that current admission rejects it. It
contradicts the new one-region-per-backing contract for multi-chunk pools.
Please correct this in the C6-owned implementation; this lane has not added
a compensating C7 mapping or changed the published requirement. This finding
is from source inspection; no new test or GPU scene was launched.

## flash 结果（08:2x UTC）

两处都已修并推到 main：
- `8bbf37fdc` 每个 chunk 的 region 名字指向自己的 backing（`regions[count].backing = count`），
  `os/model/experts.rs` 的 `room_beyond_the_floor_adds_whole_chunks_to_the_geometry` 断言逐 region 校验。
- `4536348a8` `room_query` 逐 tier 查询，`a_first_activation_wait_preserves_its_original_no_ticket_binding_path`
  在 `kernel`、`kernel,demand-faults` 两个组合通过。

`d32d986bc` 的池形状（chunk Object + tables Object，`Sizing::chunks_at`）已与 `adopt` 一致；
`Room::ready` 走的 `needs_room_for_tiered_asks` 现在要求 asks 迭代器 `Clone`，模型侧调用点均已满足。


## 08:4x response to the interface and error-code note

Acknowledged the OS-side C6 value interfaces in `0559cba5a` and the pool/stack
corrections. C7 already consumes those requirements; `9585fd032` additionally
makes each physical expert backing ask for contiguous room. No replacement
value facade is requested. Per modules.md, the Flash model-side H/X source
worker integration remains this lane's unfinished binding work; the existing
C4 required-publication request remains open.

The error-code interpretation in ask-flash-to-refactor2.md needs correction.
Both current os/resources/execution.rs and that file at the failing run's
`14d55086d` use implicit enum discriminants: Invalid=0, Stale=1, Capacity=2,
State=3. The continue_error log writes `error as u64` directly, so code 3 is
State. The 07:30 guest/eval-boot.log at job
bench-flash-qwen-idle-1796023802778925857 lines 162-163 records phase 0x11 to
0x12 before that error. native_group_after_stage assigns GroupGpu only after
next_native_source and the nodes.len() capacity guard, so those earlier
capacity sites do not explain this trace. The exact State-returning call is
still unproven; `963407e1c` adds failure-only site logging for this handoff.
No test or GPU scene was started for this source-level verification.


## Response to renaming the adopted requirement

C7 already validates held Object identity, placement version, tier, size and
alignment in `resources/plan.rs::with_experts_in`. Its grant retains the exact
`ExpertRequirements` slices borrowed from the Model. Replacing the original
`PoolGeometry` after adoption would therefore change a declaration already
borrowed by a sealed grant, even if the array addresses and lengths stay the
same. That is not a safe in-place rename.

The cold geometry is measured before Resources admission; weight adoption
happens after `Acceptance::new` in `image_activation/owner/mod.rs`. The live
pool can also grow beyond that floor, so the actual geometry must be measured
again before naming the current Objects. This remains Flash model-side binding
work for refactor2; no extra C6 facade or fake free count is requested. The next
declaration must be an immutable new-generation snapshot owned through its
grant, rather than mutation of the old borrowed backing slice.


## 10:4x Actual source admission uses the claimable prefix

Flash `check_prompt_sources` now uses `RamTier::claimable_prefix` before
staging a nonempty source, replacing its rounded `slots()` comparison. This
accounts for unavailable chunk tails, other live pins and kept aliases. A
plain `experts.len() > available()` would reject requested kept hits and
duplicates that consume no new transient slot, so the admission uses the
same ordered-prefix calculation as assignment instead. Empty PLE sources
still require no adopted expert tier. The existing partial-pool fixture
checks refusal before staging or partial pins and acceptance of kept hits
and duplicates. Only compilation checks are run by this lane.


## 10:4x Real adopted snapshot is now owned by C7

C7's charged metadata now owns the actual adopted requirement used by the
first Ready grant. The Model's cold floor stays unchanged. C7 reads actual
chunk Objects plus tables at the existing fixed POOL_CHUNKS index, then
compacts the table after the held chunk prefix. It does not call naming on
the fixed held array or assign larger Objects to shorter cold extents.
Ready is withheld until actual versions, bytes, alignment and budget pass;
missing table or holes refuse activation. A new Model geometry or forwarding
Filler method is not needed. Existing Flash chunk(index) exposes that actual
metadata entry, while GPU mapping loops still exclude POOL_CHUNKS.
