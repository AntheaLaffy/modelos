# core 接手（2026-11-07；Workspace trim 停止开发）
- Q139：后续最多三条本地 lane；本 Workspace Codex 停止。core 接关键路径3/6/9/11及内存准入。
- Q137：captured 与 native Step 必须在同一镜像同时支持；perfaudit 正恢复 captured，不再删除捕获路径。
- 前置1/2：ff9d4d09、5227f09b 记录原生完整 Step、KV/权重双向迁移精确门禁；性能更慢，均为诊断。
- M5 已有：2cff62e0/bc83a7c9/3e60bb98 的 mailbox CPU、共享 M4 Move、PLE组件；不是完整模型验收。
- 0f770717：原生 KV 预算原子准入；33×512/1 被拒绝且零模型 Step，随后16644 ID/文本回归通过。
- c5a8087c/84c24b9f：原始 Strata128/128 C1 源 oracle 已取得；gpu-1794007656033269172/done.json PASS。
- 同一作业还通过小模型16644 retained及243 uncaptured ID/文本；源 oracle 不是 ModelOS 完整 offload。
- d090822c：不可变大输入按 SHA 硬链接，禁止无 reflink 的大复制；正常终止清理拥有的快照。
- ca46e539/ddd7ecdb/5273258a：分片 extent、NVMe metadata adapter、独立磁盘来源命名空间；CPU/UEFI通过。
- 7f7862f9/c8a7d701/8c2eca89：typed source catalog、原 pack Move/CPU接线；unit/build/CPU通过。
- 最后上述 CPU证据：/workspaces/modelos/jobs/cpu-1794011057857148465/done.json；此前UEFI证据 cpu-1794008700711444217/done.json。
- 原 pack：/workspaces/models/strata-resident/iq3_s/pack-iq3_s-ed59f920.raw（100GiB，禁止改写/复制）。
- SHA834158a5939d5ad294b7aee8a334b03e273f405156071e39c30b2edf768d559a；catalog资产由 serve/image/inputs.json 固定。
- 主机只读验证：两个 layer47 expert 共5324800B与独立输入全同；/workspaces/trim/source-expert-pack-bytes-r1.json。
- 半成品接线在 serve/offload/{catalog.*,image-moves.rs,source-probe.c,prepare.py}、serve/gpu-native/gpu.py。
- source-probe 从真实pack取16个PLE行及两个expert，再跑原生产CPU dispatcher；尚未完成真实pack VM门禁。
- gpu-1794011144825832015 在00:31容器OOM后失去执行进程；native-cuda/done.json PASS，父done.json不存在，不能等待它。
- 该作业残留拥有的 /workspaces/modelos/snapshots/submission-_39q6eit；清理前核对引用、进程及 owner.json，不删原始inode。
- 重试配置 /workspaces/trim/m5-actual-pack-native-gpu-r1.json；沿用唯一GPU队列，不恢复旧 runner。
- 完整 IQ3_S offload GPU forward/128输出精确配对、负载驱动expert放置、第二模型激活均未完成。
- serve/engine/native-owner.c 仍为小模型singleton；serve/core/src/objects.rs 的 retained/restoring 状态不能算多模型验收。
- GPU程序离线资料 /workspaces/trim/m5-program-admission-r1/admission.json：68 cubin中51可重定位，17需vprintf；无GPU数值资格。
- 内存准入：270eb230/ad0497c8：已完成；48项框架测试、空目录构建及CPU26GiB完整验收通过。
- 实现在 serve/eval/memory.py、guest.py、job.py及serve/build.py；全生命周期持 /workspaces/modelos/host-memory.lock。
- CPU26GiB，GPU冻结32GiB；QEMU另计2GiB、主机留4GiB；构建-j4，按100ms进程树RSS实测峰值安排预算。
- /workspaces/modelos/build-memory.json 当前峰值1243529216B；/workspaces/trim/host-memory-build-r1.log 为完整空目录构建。
- 内存完整验收：/workspaces/trim/host-memory-prepush-r1.log；CPU终止标记 /workspaces/modelos/jobs/cpu-1794021800995284711/done.json。
- 本交接提交后 /workspaces/repository 无未提交文件；旧 autostash/relocation/extent stashes 已被提交替代，勿重放。
- 常规门禁：JSON_C_PREFIX=/workspaces/serve/loadgen-tools/root/usr ./modelos test unit。
- 构建：MODELOS_TEXT_CARGO_HOME=/workspaces/serve/cargo-home ./modelos build --out /workspaces/modelos/build。
- CPU：./modelos test cpu --build /workspaces/modelos/build --wait；设备适配器另用 cpu --uefi。
- GPU（仅core后续）：./modelos test gpu --build /workspaces/modelos/build --config /workspaces/trim/m5-actual-pack-native-gpu-r1.json。
- ??:??? /workspaces/repository ? main ??? commit/push;??? unit/build/CPU/GPU,?????
- 先核实本次发布 /workspaces/trim/core-handoff-prepush-r1.log，再记录OOM孤儿失败并清理其快照、重排真实pack门禁；停止Workspace开发。
- 保留 /workspaces/hw/eval-image 控制及重建源码；M5结束才跑完整配对，主机同session控制数可复用。
- Linux六条旧分支已fetch作审计，尚未tag/删；裸NIC/native已合入，DMA/MMIO/phase/watchdog独有旧RM补丁需判断后归档。
- 原生forward与train的ModelOp ABI未改；所有build提交均注明 ./modelos build 与 build-done.json 的disk路径。
- 显存/VA只用真实producer-owned handoff（当前4GiB/32GiB）；不得把未证明空闲显存当新池。
- 第6/9/11项尚未实现；先完成M5，不用组件门禁替代完整请求和多模型激活。

## Local core update, 2026-11-07

- Memory fix `2406ccdb`/`4baa289a` is on main: streaming SHA replaces the100GiB host `read_bytes`; supervision covers preparation and execution. Unit55 framework tests/build/fullCPU passed. CPU receipt: `/workspaces/modelos/jobs/cpu-1794027383813423956/done.json`.
- The container cannot enable the child memory controller (`EBUSY` with resident agent/lane processes). The available backend is explicitly an RSS watchdog plus per-worker address-space bound, not a kernel tree-memory limit. Delegation evidence: `/workspaces/core/job-cgroup-delegation.json`.
- Real-pack retry `core-m5-actual-pack-r3` terminated normally with FAIL, not OOM. Sampled whole-tree/host/QEMU peaks were34690105344/78508032/34656542720B across5052 samples. Native CUDA oracle and post-failure stock CUDA health PASS. Its owned snapshot cleanup released3153358848 allocated bytes; the original pack is retained.
- This gate stopped at M3 operation4, before real-pack source checks: kind11 expects captured GPU BDF0x18, but the additional NVMe metadata adapter was inserted ahead of the VFIO devices. Retain identity validation and append this optional adapter after the frozen devices. Failure evidence: `/workspaces/modelos/jobs/core-m5-actual-pack-r3/done.json`, `native-context/eval-boot.log`, `memory.json` and `process-rss.jsonl` under that job. No real-pack source or complete M5 acceptance follows from this failure.
- Six Linux branches are archived and removed; see `docs/maintenance/linux-branch-retirement.md`. Full IQ3S forward/128-output pairing, load-driven expert placement and second-model activation remain open.

### Actual-pack source gate qualified on the full Image

`core-m5-actual-pack-r4` PASS at source `98f9755ec7b9a98c78880bc4c704304ab70fbb36`.
The adapter uses the complete queued Image (`4afaeb75f4a09123efef2c3e16ae5b906414bcfb74736d8e2392d7d99a5ad044`)
and its one ESP, with the original immutable100GiB pack. The native source
corpus is explicitly forced to native; both providers remain present.

| Boundary | Qualified result |
|---|---|
| PLE source Move/CPU | 16 rows;1440 original bytes and10240 decoded bytes exact |
| Retained layer47 experts | 5324800 source bytes and102400 production CPU output bytes exact |
| Native Qwen source corpus | 16644 retained plus243 uncaptured-shape tokens and final texts exact |
| Same-image canonical Qwen regression | Captured16644 and native16644 tokens/final texts exact |
| Memory supervision | RSS-watchdog fallback;7388 samples;34679234560B whole-tree peak and80015360B host peak; host cores20–23 |
| Cleanup | Owned snapshot4331417600 allocated bytes removed; original pack retained |

Raw evidence is `/workspaces/modelos/jobs/core-m5-actual-pack-r4/done.json`,
`native-context/done.json`, `memory.json` and `process-rss.jsonl` in that job.
The record is indexed under conformance, not final Q4 performance.
Full IQ3S forward, live expert placement and second-model activation are
still open M5 work. The source gate does not substitute for those Requests.

Current capacity evidence: the dual-path producer owns4GiB for native objects
and12752781312 captured-device bytes. All expert tensors total50292326400B.
The actual source singleton also spans Rust `SERVICE: Instance<Gpu>` in
`serve/core/kernel.rs`; changing the C provider alone cannot qualify many models.
The next implementation must cover genuine ownership, Instance lifetime and
complete forward/activation on the same engine while retaining both GPU paths.


### Routed-demand expert work, before full M5

`aefedeaa` passed unit/build and full CPU acceptance
(`/workspaces/modelos/jobs/cpu-1794031590548985223/done.json`) and is on main.
The original-pack component now loads a RAM expert on the production routing
lookup, publishes only after its three Move/CPU fences, and reuses that object
in a second routed round. The adapter requires two activations and resident hits.
`core-m5-demand-experts-r1` failed in preparation before any guest because the
local submit environment omitted the prepared FAT tools; it is indexed as failed
and its owned snapshot was cleaned. Retry r2 includes the prepared tool PATH.
This remains a bounded two-expert component, not full IQ3S forward or many models.

Large model-object work adds2MiB VER3 PDE0 PTEs for aligned whole objects,
while preserving retired4KiB directories and every mapping/relocation fence.
The host metadata test admits/moves a12GiB Expert bank with64 directory slots;
its copy proof is simulated. Native weights will report the actual fenced
mapping granule and their padded owned bytes, which the relocation gate checks.
Unit and strict memory-crate Clippy pass; numerical GPU qualification is pending.
No new VRAM is inferred or added by this driver change. The full-model resource
ownership/parking work and the Rust/C model singletons remain open.


### Routed-demand gate qualified; large mapping GPU gate next

`core-m5-demand-experts-r2` PASS at `aefedeaa`: production routing caused two
expert activations, followed by two resident hits in the second round. Both
rounds matched102400 independent output bytes after six source Move/CPU copies
(total5324800 bytes). PLE bytes also match. Native retained16644 plus243
uncaptured tokens/final texts passed; canonical captured/native regressions
passed16644 each. Raw evidence is that job's `done.json`, `native-context/done.json`,
`memory.json` and `process-rss.jsonl`; indexed under conformance. RSS-watchdog
sampled7606 times: whole-tree34677628928B, host78225408B. Kernel cgroup enforcement
remains unavailable. Cleanup removed4503838720 exclusive allocated bytes and
retained the original pack. This does not qualify full offload or many models.

The large-object change is now main `1485dd8a`, preserving perfaudit's cached
VRAM program staging and profiling and uefi's frozen-control changes after rebase.
Full unit/build/CPU acceptance passed; CPU receipt:
`/workspaces/modelos/jobs/cpu-1794032862580490945/done.json`.
Strict GPU-memory Clippy also passes. The new12GiB mapping/move test uses simulated
copy completion; no physical VRAM capacity or GPU numerical result follows from it.
The next queued real-pack gate must require the actual2MiB weight-mapping receipt,
padded owned size, both relocation directions and the existing exact token/text gates.


### Large weight mapping qualified on GPU

`core-m5-large-objects-r1` PASS at source `b02c5f59`. Actual2097152-byte
weight granules and1214251008 owned weight bytes passed seven serving
relocations, including RAM and VRAM directions. Each move had actual CAB5
and MMU fences,8192 sampled bytes and4096 guard bytes. This configuration
shares captured KV between paths; it does not add a large-KV move result.
Native retained16644 plus243 uncaptured tokens/final texts passed, as did
canonical captured/native16644 each. Original-pack routed experts still
show two activations/two resident hits with exact production output.
Evidence: that job's `done.json`, `native-context/done.json`, `memory.json`
and `process-rss.jsonl`. Indexed under conformance.6637 watchdog samples:
host78761984B, whole-tree34678226944B. No kernel cgroup memory limit is claimed.
Cleanup released4503838720 exclusive allocated snapshot bytes and retained
original pack. The12GiB bank check remains metadata simulation; no larger
physical arena has been admitted. Full IQ3S forward and multiple models remain open.


### Native Image restore and input RAM release qualified

`core-m5-native-image-r1` PASS at source `ed1e0809`. Dedicated native
input stays on Disk until activation; one actual Move followed by a CPU
CRC Op restores1296367616 bytes. After upload and all user/MMU fences,
ObjectMemory releases exactly1296367616 guest RAM bytes. Captured reset
payload stays resident. This does not reduce the pinned32GiB VFIO guest.
Native16644 retained+243 uncaptured IDs/final texts, canonical captured
and native16644 each, seven2MiB-granule weight relocations and original-pack
demand expert/PLE components all pass. Evidence: job `done.json`,
`native-context/done.json`, `memory.json` and `process-rss.jsonl`.
7418 RSS-watchdog samples: host78393344B, tree34676129792B; cgroup memory
controller delegation remains unavailable (EBUSY), so no kernel limit is
claimed. Snapshot cleanup reclaimed4503838720 exclusive allocated bytes,
retaining the original100GiB pack. Full IQ3S forward, hot GPU experts and
actual second-model activation remain open. Native owner and Rust SERVICE
are still singletons; Image post/poll is groundwork, not a multi-model gate.


### Explicit native Instance state qualified; quote140 cleanup next

`100380b8` passed full unit/build/CPU (cpu-1794035991231813403)
and `core-m5-native-context-r1` GPU. Native16644+243 and canonical
captured/native16644 each remain exact in IDs and final texts. Seven large
weight moves and native Image restore/release pass. Watchdog8296 samples:
host78925824B/tree34679410688B; no delegated kernel memory limit. Cleanup
released4503838720 exclusive snapshot bytes. Evidence is under that fixed
job path, including `native-context/done.json`, `memory.json` and
`process-rss.jsonl`; it is indexed without a digest. Two independent states
are qualified by the host ownership test only. Production still has one
Image and Rust SERVICE; full IQ3S and actual second model remain open.

On wake, quote140 bans computing/checking/recording SHA. Core removes it
from offload/image/core first; all other active paths belong to perfaudit
and uefi per wake.md. Do not run old SHA preparation/tests during migration.
Offload catalogs use sequential object numbers and reserved header bytes;
Image assembly keeps its existing CRC and structural checks.


### M5: Step-owned batch metadata, local acceptance

The GPU adapter no longer uses the mutable `GPU_STEP_BATCH` global. Its task
owns a bounded descriptor copy via `Step<N,B>::new_owned`; the existing
borrowed-batch Step API keeps B=0. Op object leases and all completion fences
remain unchanged. Host tests cover two independent rounds, source admission
buffer mutation, task movement, queue contention, foreign tickets, cancellation
and quarantine. A new core integration test compiles the actual GPU adapter
against a copied-descriptor C boundary and alternates two adapter states.
Full core/role-block tests and strict all-target Clippy pass in
`/workspaces/core/unit-owned-step-r3.log`; this is not GPU arithmetic or a
second-model activation result. Unified unit/build/CPU/GPU still await the
coordinated quote140 interface migration. No new GPU job was submitted.

Quote141 now requires immediate publication at each step. The ordinary
pre-push hook still runs SHA through unconverted framework/test paths, which
quote140 forbids. Own no-SHA changes remove imports/return values used by
those paths; the three lane migrations need a jointly testable integration
before the required hook can run. No forbidden test or bypassed push was used.


### Single-tree Image binding and preparation retry

All core work now uses `/workspaces/repository` on main. Quote140 cleanup
and Step-owned descriptors are integrated; no SHA calls remain in core's
three assigned areas. Image descriptor binding pushed `6895a301`: native
program/tensor tables, byte bounds and numerical device settings are held
by each Instance. Same-Image rebinding is idempotent; switching a retained
or partially loaded state to another descriptor is rejected. Two host states
resolve the same tensor name through different tables. No actual second
model activation follows from this metadata check.

Post-push full unit, canonical build and CPU passed. CPU receipt:
`/workspaces/modelos/jobs/core-image-binding-cpu-r1/done.json` (source e2be4f26).
`core-m5-image-binding-r1` failed during preparation, before any guest:
SHA-free immutable inputs are referenced at their fixed paths, but the
source-pack helper still required `storage/image.raw`. Cleanup removed
4503801856 exclusive allocated snapshot bytes. The next framework change
passes the actual canonical Image and owned firmware paths in `owner.json`;
its host test references an external immutable Image and checks owned cleanup.
The original source pack remains intact. Retry exactly one core GPU job.

Own/trim-inherited finished cargo caches were checked for main references and
active process use before removal:2082091008+17123676160 bytes reclaimed;
receipts `/workspaces/core/reclaimed-shared-results-caches.json` and
`/workspaces/core/reclaimed-inherited-trim-caches.json`. Test result envelopes
and cited experiment files remain. Next actual multi-Instance blocker is
independent VA reservation within the producer's declared interval; use the
existing range allocator, preserve hardware/MMU fences and never infer VRAM.


### Image binding retry r2: legacy oracle receipt boundary

Unit/build/full CPU passed at source `6e531dd8`; CPU receipt is
`/workspaces/modelos/jobs/core-image-binding-cpu-r2/done.json`. GPU job
`core-m5-image-binding-r2` failed during preparation before any guest.
The numerical policy and original command match exactly; only the legacy
oracle retained obsolete numerical metadata. The oracle freezer now drops
retired fields through the framework path-metadata reader before freezing
and comparing, while keeping the pinned command and all numerical checks.
Its host regression covers the real freeze/verify path and leaves the
original input unchanged. The failed raw receipt is indexed. Snapshot
cleanup released4503834624 allocated bytes; host RSS peaked26607616 bytes.
This result does not qualify model arithmetic, movement or full M5.


### Native Instance VA lease validation and shared recovery marker

VA leases `40afaae9`/`ec71e1fc` passed full unit, including stale address
reuse and actual C Instance map bounds (`/workspaces/core/unit-va-r2/result.json`).
Canonical build then failed to link the two new C ABI symbols: the existing
Rust partial link garbage-collects every unlisted export. Both VA exports are
now retained in `kernel/role/build-runtime.sh`; revalidate after this push.
The failed build log is `/workspaces/core/post-va-r3.log`.

Previous Image-binding CPU passed at9da2749e, receipt
`/workspaces/modelos/jobs/core-image-binding-cpu-r3/done.json`. GPU submission
`core-m5-image-binding-r3` was blocked by the shared GPU recovery marker,
before guest/snapshot creation; indexed as failed, not arithmetic evidence.
The current vendor is10de. The marker's preceding CUDA health receipt is
zero bytes and its controller reported JSONDecodeError, so there is no
complete failed CUDA arithmetic witness yet. The health publication/read
boundary must be repaired before deciding whether host recovery is required.
Preserve that raw health path and never clear the marker without a new
stock CUDA health pass. Full IQ3S and second-model activation remain open.


### Native weight/KV parking through an empty-batch Step

Main16e44f8c posts actual parking/activation through the production GPU
adapter's empty-batch Step. The Step's generation crosses the C boundary;
weights/private KV use the same relocation, copy guards and MMU writer.
The Instance stays Parking/Restoring until all fences finish, and retains
uncertain work on failure. The shared control supports POST /park and
POST /load for retained activation. Hot serving weights remain in VRAM;
programs/scratch/captured banks remain allocated. This is partial object
parking, not full eviction, full IQ3S or an actual second model.

Full unit passed at16e44f8c, `/workspaces/core/unit-parking-r1/result.json`.
Tests exercise the real adapter/Instance state machine against a simulated
C device and the actual C Move state machine against delayed host fences,
including old-generation rejection and full8192-byte host copy comparisons.
No GPU arithmetic is qualified by these tests.

The next GPU gate requires HTTP park/load, observed tensor RAM/VRAM changes,
exact model requests before/after restore, and fenced lifecycle markers.
Hot weight demotion is allowed only inside a drained placement Step; serving
work during that Step, stale completion and missing copy are rejected.
The build advertises this capability so older frozen Images are not asked
to execute an unavailable endpoint. Both native-context and canonical GPU
suites exercise the new boundary when supported.

Disk fell below80GB due concurrent snapshots and repeated generated Images.
Own parking-r1 build was stopped after unit success, before kernel build;
its unreferenced4.36GB Image was removed. Own/inherited obsolete compiled
intermediates were reclaimed while final kernels, sources and experiment
raw data remain. Receipts: `/workspaces/core/reclaimed-old-core-intermediates-r1.json`,
`reclaimed-aborted-parking-image-r1.json`, `reclaimed-obsolete-image-r3.json`.
Do not resume a new build until disk headroom covers its Image and snapshot.


### Parking qualification checkpoint, 2026-11-07 10:05 UTC

The address-lease export fix passed canonical build and full CPU, receipt
`/workspaces/modelos/jobs/core-va-cpu-r4/done.json` at sourcea9def1c5.
This is CPU/boot acceptance, not GPU VA isolation or model arithmetic.
Parking code16e44f8c and the stronger placement gate0c1a3d06 both passed
full unit (`/workspaces/core/unit-parking-r{1,2}/result.json`).
Post-push chain `/workspaces/core/post-parking-r2.sh` is rebuilding the
canonical Image, then CPU core-parking-cpu-r2 and one real-pack GPU job
core-m5-parking-r1. Exact marker `/workspaces/core/post-parking-r2.exit`.
The chain waits for disk headroom before every large-output phase; no
additional own GPU job is queued. Original source pack/assets remain.
Programs/scratch/captured banks and the singleton SERVICE still prevent
claiming full eviction or many models. Full IQ3S forward remains open.


### Disk-resource stop after successful parking build

Canonical parking build completed with gpu_placement_steps=True; receipt
`/workspaces/core/build/build-done.json`. Full unit at0c1a3d06 passed.
Concurrent outputs then lowered workspace free to75.82GB. The core controller
interrupted ONLY its own CPU guest admission for core-parking-cpu-r2, which
recorded KeyboardInterrupt and removed4497956864 owned snapshot bytes.
No core GPU submission followed. This is an external resource stop, not an
observed code assertion. Failed raw receipt is indexed; diagnostic intent is
`/workspaces/core/parking-r2-external-disk-stop.json`.

Free recovered to80.31GB, leaving insufficient headroom for another4.5GB
snapshot and original-worker diagnostics. Core has reclaimed every confirmed
own superseded/failed Image plus obsolete compiled intermediates; other lanes
must reclaim their own old Images/outputs before core resumes. Preserve the
current successful build and immutable model inputs; if runtime code has not
changed, resume at CPU with a fresh job name, then one GPU, without generating
another identical4.36GB Image. Complete CPU/GPU parking qualification remains
required. Do not mark M5 complete.


### Parking GPU subgates observed; terminal framework guard corrected

Disk block cleared by coordinator; core reused the successful0e27d600 build.
CPU core-parking-cpu-r3 PASS (runtime0e27d600, separately named frozen framework).
GPU core-m5-parking-r1 FAILED overall at its unconditional source-pack end
check, not a numerical assertion. It is indexed as failed. Canonical both-path
GPU stage did not run; do not claim whole-job or M5 acceptance.

Its native-context receipt records actual1214251008B weight RAM/VRAM parking
and restoration at Step802/803,2MiB stable mappings, actual CE/MMU fences,
8192 sampled bytes and4096 guard bytes on each movement. Independent128-output
requests before/after activation match IDs/text. Native retained16644 plus
243 uncaptured tokens/text pass; two real CPU expert demand activations/hits
and PLE pass. These remain bounded source/native subgates, not fullIQ3S.
Raw evidence: `/workspaces/modelos/jobs/core-m5-parking-r1/{done.json,native-context/done.json,memory.json}`.
Owned snapshot4503838720B cleaned; original source pack retained.

Main6bc70b85 fixes the unconditional end error with fixed-path/file-geometry
checks (no content digest). be75c6c8 fixes the owner's quiet predicate so
park_requested/model_placing keep its polled Move/MMU state machine active.
New GPU gate waits for a console completion BEFORE any control GET; no client
traffic may drive the Step. Full unit passed,68 framework cases plus Rust/C
contracts: `/workspaces/core/unit-parking-progress-r1/result.json`.
Fresh canonical build/CPU/GPU follows in `/workspaces/core/post-parking-progress-r1.sh`,
exact marker `/workspaces/core/post-parking-progress-r1.exit`. GPU job will be
core-m5-parking-progress-r1 only after the preceding own job completed.
Programs/scratch/captured banks and singleton engine remain M5 constraints.


### Correct native archive export and current validation chain

The first autonomous-progress rebuild failed linking mos_native_chain_qmd,
an incoming native interface. The prior integration retained it through the
core-only archive, which does not own that implementation. Main4f8bc533
retains it in kernel/role/build-runtime.sh instead and removes the misplaced
core root. The corrected partial object defines that exact C ABI, and the
canonical kernel build now passes. Preserve the incoming completion-linked
QMD implementation; never remove it to silence the linker.

Full unit `/workspaces/core/unit-parking-progress-r2/result.json` PASS.
Current successful build: `/workspaces/core/build/build-done.json`, with
gpu_placement_steps=True and gpu_placement_progress=True. The sequential
chain `/workspaces/core/post-parking-progress-r2.sh` now runs CPU
core-parking-progress-cpu-r2, then exactly one GPU core-m5-parking-progress-r2.
Exact end marker `/workspaces/core/post-parking-progress-r2.exit`.
Read actual results on wake; do not duplicate either GPU or build. The source
end-check and no-client-polling gates are not yet qualified by the old failed
parent job. Programs/scratch/captured banks and actual second model remain open.


### Autonomous parking qualified on the combined Image

`core-m5-parking-progress-r2` PASS overall: runtime source1f864c93,
frozen framework530555dd. Unit/build and full CPU fixture passed separately
(`/workspaces/core/unit-parking-progress-r2/result.json` and
`/workspaces/modelos/jobs/core-parking-progress-cpu-r2/done.json`).
The native source gate passes16644 retained plus243 uncaptured tokens/text,
actual1214251008B weight parking and restoration, and exact128-output Requests
before and after. Console completion is observed before ANY status GET:
placement is advanced by the owner, without control-client polling.
The same Image subsequently passes canonical captured16644 and native16644
exact tokens/final texts. Original-pack16 PLE rows and two CPU expert
activations/hits remain exact; these are component gates, not full offload.

Raw evidence: `/workspaces/modelos/jobs/core-m5-parking-progress-r2/done.json`,
`native-context/done.json`, `memory.json` and `process-rss.jsonl` beneath it.
Sampled host peak81276928B, whole tree34680381440B; watchdog fallback,
not kernel child-cgroup isolation. Owned snapshot4503838720B cleaned;
original immutable100GiB input retained. Runtime private scratch/programs
and captured banks still consume VRAM while retained. Next M5 work must
release private object residency and remove singleton activation ownership;
full IQ3S forward/load-driven expert GPU placement/many models are not done.


### Private GPU residency parking implemented; fresh hardware gate pending

082218d2 extends drained placement Steps to private scratch, GPU launch frames,
local storage and all29 program objects as well as owned KV/weights. CPU
command/signal, metadata and guards remain RAM; captured borrowed banks and
page-table storage remain owned/resident. Program bindings retain stable VAs.
Each Step publishes an owned inventory; e307309f requires every changed object
in that inventory to have the actual copy/MMU/sample fences before completion.
A4KiB executable reports4096 distinct sampled bytes rather than double-counting
its overlapping boundary samples. Whole objects are copied; only samples are
host-guard checked. No second-model/full-IQ3S acceptance follows from this code.

c78d39e9 separates a2MiB small-object copy alias after the existing2GiB tensor
alias. The page-table writer retains retired small-leaf directories, so sharing
one alias would prevent later2MiB weight mappings. The additional space is
included in the Instance's existing VA admission. Program counter equality is
not imposed on retained page-table allocations; the fenced object inventory
checks actual program restoration, while tensor/KV counters still match.

Unit r1 failed on a mock use-after-free, fixed in e307309f. Full unit r2/r3 PASS;
latest `/workspaces/core/unit-private-parking-r3/result.json` is at c78d39e9,
70 framework tests plus Rust/C contracts. Canonical pre-alias build PASS at1dd7c8c,
but its CPU job `core-private-parking-cpu-r1` was cancelled before QEMU to reclaim
its4503838720B snapshot when other lanes' outputs drove space below80GB. This is
indexed failed/cancelled, not CPU acceptance. No private-parking GPU job started.
The old wrapper exit0 is NOT a GPU pass. No own wrapper remains running.

Own completed unit caches reclaimed1600819200B plus old178028544B cache; the
obsolete pre-alias Image4363694080B was retired after main/active snapshot/
process/build-reference checks. Historical build/image metadata is retained as
`/workspaces/core/superseded-prealias-{build-done,image}.json`; current build
locator is deliberately absent until rebuilt. Original packs/assets untouched.
Next: canonical build into `/workspaces/core/build`, fresh CPU/GPU private
parking gate with existing `/workspaces/core/m5-image-binding-gpu-r1.json`.
Use fresh job IDs core-private-parking-cpu-r2 and core-m5-private-parking-r2.
Source clean/pushed. Do not rerun stopped r1/r2/r3 wrapper scripts unchanged:
r3 still references the now retired previous Image in its cleanup stage.


### Parking regression consumed; actual mapping granule selects the alias

The coordinator's uefi-bringup-default-gpu-r1 failure at c78d39e9 is consumed.
Its console includes weight ticket195 AND scratch ticket196 completion, then
stalls before frame completion; initial33288 exact IDs/text and three reloads
passed, but the parent failed. Stock health passed with vendor10de.
Root cause was this lane's size-based alias selection: a2MiB frame object can
retain4KiB producer mapping leaves. A small-leaf alias must accommodate the
whole object, not just a2MiB-size-based exception.

Perfaudit already corrected this in5a0756fd on shared main: query the live
mapping granule and admit two separate2GiB VA alias intervals (no extra backing
memory). Keep that correction. Its canonical full GPU receipt
`/workspaces/modelos/jobs/perfaudit-scope-gpu-20261107-r2/done.json` is PASS:
captured16644/native16644 exact IDs/text, reloads, and actual33/33 owned private
objects fenced in BOTH placement Steps7073/7074. This qualifies the bounded
private round trip, not fullIQ3S/many models. Evidence is already indexed by
perfaudit; no duplicate timing credit or repeated fix is added here.

Disk block cleared by coordinator clean-retired3. Core now runs the current
main through fresh unit/build/CPU/fullGPU, including the original-pack native
source context and canonical both-path suite. Wrapper
`/workspaces/core/post-private-granule-r1.sh`, all-outcome marker same basename
`.exit`; jobs core-private-granule-cpu-r1 and core-private-granule-gpu-r1.
This rebuild also includes later main integration; do not attribute its result
only to the alias correction. Continue M5 actual second model/offload after
that qualification. No stale wrapper or previous-image cleanup is resumed.


### Core full private-object qualification PASS

`core-private-granule-gpu-r1` PASS overall, runtime6b25b64e and separately
frozen framework2de88252. Unit/build/fullCPU PASS at6b25b64e; raw CPU
`/workspaces/modelos/jobs/core-private-granule-cpu-r1/done.json`, unit
`/workspaces/core/unit-private-granule-r1/result.json`. GPU raw
`/workspaces/modelos/jobs/core-private-granule-gpu-r1/done.json` plus its
`native-context/done.json`, `memory.json` and `process-rss.jsonl`.

Both native-context Steps802/803 and canonical Steps7073/7074 fence all33
owned GPU objects in each direction:1934503936B total including1818230784B
tensors and116273152B programs/frames. These are actual RAM/VRAM Moves;
copy/MMU fences and bounded independent samples/guards pass. No control GET
drives progression. Independent exact128-output Requests before/after pass.
Native source16644 retained+243 uncaptured IDs/text, and canonical
captured16644/native16644 IDs/text all pass. Original-pack PLE1440/10240B
and two CPU experts5324800 source/102400 outputB remain component-exact;
full_offload_forward=False. FullIQ3S and second actual model remain open.

Sampled host86454272B /whole tree34679685120B peak; watchdog fallback,
not child-cgroup isolation. Owned snapshot4503838720B cleaned. Captured
borrowed KV and GPU page-table objects remain resident. Granule-based alias
fix5a0756fd is qualified in the core full-source/canonical integration.
Next multi-model work must give noncaptured Images private KV, rather than
borrowing the same captured Request banks in every Instance.


### Per-Image KV ownership, before public many-model activation

681b2795 moves KV selection from a compile-wide captured/native decision to
an immutable source Image binding. The default qualified captured Image keeps
its original Request banks and exact per-Step path switching. Other native
Image descriptors reserve/admit/map their own KV object, use its own layer
VAs and private slot domain even when compiled beside the captured provider.
The fixed captured bank set now has one Instance lease: a second borrower is
Busy; unsupported descriptors cannot claim the first Image's capture. Partial
load/unload or a failed unmap retains the lease until every retirement fence.
This is resource ownership, not a second mutable model singleton.

Full unit `/workspaces/core/unit-image-kv-r1/result.json` PASS at681b2795.
The existing ASan/UBSan C host contract now compiles/runs BOTH with and without
the captured provider. It checks all28 private KV layer bindings for two
independent states, rejects undersized extents, rejects shared-bank overlap,
and holds/reacquires the captured lease across pending/failed/complete unload.
These are host contracts, not actual private-model GPU arithmetic.

Canonical validation pipeline `/workspaces/core/post-image-kv-r1.sh` is active;
all-outcome marker `/workspaces/core/post-image-kv-r1.exit`, log same basename.
CPU job core-image-kv-cpu-r1 then ONE GPU core-image-kv-gpu-r1, existing full
source+canonical config. It qualifies the default combined Image after this
change; private Image loading/activation and fullIQ3S remain unfinished. The
public Rust SERVICE/C engine state/platform reader still require per-Instance
and per-Image integration. Do not call this step many-model acceptance.

Offload README input-integrity prose now follows the named immutable path /
producer commit protocol; model-native PLE hashing and oracle CRC remain.


### Per-Image KV default regression gates PASS

Full unit, canonical build, CPU core-image-kv-cpu-r1 and GPU
core-image-kv-gpu-r1 PASS; runtime/framework7b6c6388. Raw receipts are
`/workspaces/modelos/jobs/core-image-kv-{cpu,gpu}-r1/done.json` and GPU
`native-context/done.json`. Native retained16644+243 uncaptured IDs/text,
canonical captured16644/native16644 IDs/text and all33 private-object moves
in each parking direction pass. This proves default combined-Image behavior
is preserved after681b2795. Private Image GPU activation and fullIQ3S remain
unqualified. Next: carry the native C state with each Rust Gpu Instance, then
connect per-Image acquisition and actual distinct model activation.


### Native engine storage now follows each Rust Gpu Instance

c980bc2a removes the C static source_model/fixture/path state: an engine_instance
RAM Program object now holds it. Rust Gpu retains the context pointer and every
reserve/release/batch/post/poll/placement call carries that explicit context.
Only legacy service controls/admission keep a compatibility pointer to the one
public SERVICE. Captured/native providers stay in the same Image. Context RAM
is released only after model, Request, Step, copy/MMU and VA retirement fences;
failed retirement retains it. a8b4ff09 declares the typed C ABI. An unsupported
Image identity is rejected before allocation, rather than loading default
weights for an arbitrary Image. Public registry/Image reader remain pending.

The actual Rust adapter also treats channel Busy as an unposted retained Step;
its poll retries that SAME Instance before consuming a completion. The host
contract blocks B behind A, then confirms each exact context and copied batch.
The actual C ABI host test allocates two independent contexts, uses the same
Request slot in each CPU fixture, checks cross-instance pending/slot isolation,
and refuses to free a live/pending owner. This is fixture/ownership evidence,
not two different GPU models. Runtime allocator remains ObjectMemory, no heap,
process or thread abstraction was introduced.

45e96484 releases clean context RAM when load is rejected and retains uncertain
partial GPU work. Old sequential wrapper r1 was stopped BEFORE GPU submission
to batch this failure-path correction into the requested GPU check; its healthy
CPU worker was left running. Any wrapper exit0 is NOT a GPU pass. Core's r1
GPU directory was absent at stop; the replacement checks for a submission race
and waits for a terminal receipt if one exists, never duplicates the queue.

Full unit r1/header/r2 PASS; latest
`/workspaces/core/unit-instance-engine-r2/result.json` at45e96484,71 framework
cases plus Rust/C. Initial canonical build PASS ata8b4ff09. CURRENT pipeline
`/workspaces/core/post-instance-engine-r2.sh`, log same basename.log, all-outcome
marker `.exit`; it waits for old CPU accounting then rebuilds latest and runs
CPU core-instance-engine-cpu-r2 and ONE GPU core-instance-engine-gpu-r2 using
existing full original-pack/native+canonical config. Old r1 wrapper is stopped.
The r1 CPU result and r2 CPU/GPU need actual terminal receipts before claiming
qualification. FullIQ3S/many models/public per-Image loading remain unfinished.


Context qualification update: core-instance-engine-cpu-r1 PASS (runtimea8b4ff09);
all normal CPU/adapter/negative gates completed, no worker cancelled. Replacement
r2 unit PASS but its conservative91GB disk preflight failed before a build or
GPU was created. Free space subsequently recovered to93GB; this is admission,
not a runtime regression. Reuse the successful45e96484 unit receipt; continue
with `/workspaces/core/post-instance-engine-r3.sh`, `.log` and `.exit` marker,
CPU core-instance-engine-cpu-r3 then ONE GPU core-instance-engine-gpu-r3. r1/r2
wrappers are terminal and must not be rerun or treated as GPU receipts.


Latest owned-context canonical build PASS (producer ff6f18fe6f41bf6c9a6bf8848f8cccf14ac600fd) and
core-instance-engine-cpu-r3 PASS. ONE core-instance-engine-gpu-r3 is now
submitted by post-instance-engine-r3.sh. Read its real parent/native-context
receipts on wake; marker /workspaces/core/post-instance-engine-r3.exit.
No GPU acceptance yet for the owned C context step. All own code pushed and
working tree clean; current free space remains above80GB.


### Owned native context full GPU PASS

`core-instance-engine-gpu-r3` PASS overall, runtimeff6f18fe and separately frozen
frameworkf17414d3. Full CPU-r3 and unit71 already passed. Raw receipt:
`/workspaces/modelos/jobs/core-instance-engine-gpu-r3/done.json`, native-context
receipt and memory/process logs alongside it. Canonical captured16644 and
native16644 tokens/text, source retained16644+243 uncaptured, reloads, and all33
private objects in both autonomous parking directions pass. This qualifies
the default combined Image after per-Gpu owned C state; fullIQ3S/multiple
model arithmetic remain open. Continue with per-Instance core entrypoints
and registration while preserving the existing default-service API.


### Core Instance registry and per-Image input ownership

`2c19d2c5` replaces the Rust SERVICE singleton with ObjectMemory-owned registry
entries and explicit Instance IDs. New IDs scope admission, events, ACK, Steps,
parking, activation, reload and retirement; existing default-service calls remain.
Failed engine or metadata frees stay discoverable and retryable (`8e17b921`).
The factory still admits only Image key1: this does not load a second model.
`affff3da` and `33d5cb56` retain all18 public entrypoints through BOTH partial
and final link; `/workspaces/core/registry-exports-r1.json` checks actual ELF symbols.
Full unit72 and core-registry-cpu-r5 PASS at runtime7d8ab5fe. ONE full original-pack
GPU job core-registry-gpu-r5 is submitted; its terminal receipt is still pending.
The r4 build lacked16 final exports and was never submitted for CPU/GPU; its
owned superseded input was retired with metadata retained, not qualified.

`1eefa568` binds acquire/put/release to the immutable native Image descriptor.
Load and uncertain cleanup use that same reader; successful put plus failed
release retains a separate pending state, so retry never consumes the borrow
twice. Default combined captured/native payload keeps its existing reader.
Full unit72 PASS in unit-image-reader-r1, including two distinct small host
inputs and rejected/failed retirement. This is host ownership evidence, not
multiple model GPU arithmetic. Build/CPU/GPU qualification follows r5 in the
single queue; no duplicate core job. FullIQ3S graph, load-driven expert placement,
actual distinct-model activation and public per-model routing remain unfinished.


### Instance registry full GPU qualification PASS

`core-registry-gpu-r5` PASS, runtime7d8ab5fe, frozen framework1e3f0530.
Canonical captured16644/native16644 exact IDs and final texts; source native
16644 retained plus243 uncaptured; reloads and all33 private objects each
parking direction pass. Full CPU-r5 and unit72 passed before it. Actual18
public per-Instance exports remain in the final ELF. Host81956864B and whole
34678509568B sampled RSS peaks; RSS watchdog fallback, no kernel cgroup limit.
Owned4503838720B snapshot removed on normal completion; original inputs retained.
This qualifies the default combined Image after registry integration; the
factory remains key1 only, so it is not a distinct-model or complete M5 gate.

Image reader ownership1eefa568 passed unit72.25510f19 preserves small generated
input mtimes for real code-only disk reuse. Successor post-image-reader-r2.sh
requires r5 PASS, runs latest unit and actual --code-only build, checks fixed
input disk reuse/final18 exports, then full CPU/GPU in the same queue. Its
all-outcome marker is /workspaces/core/post-image-reader-r2.exit; no duplicate
GPU is queued by core. Current shared disk recovered above80GB on r5 cleanup.


Image reader r2 qualification stopped in code-only disk preparation, before
any CPU/GPU submission. Unit72 passed. The named bring-up generator rewrote
identical173327369B program bytes and changed segment4 mtime; other five
segment sizes/mtimes matched.25510f19 preserved the two small generated files
but did not cover this streamed named program. Failure is indexed with its
unfrozen build-source boundary. fc3f13e4 compares only changed-mtime segments
against the existing immutable disk in4MiB chunks, allowing exact bytes to
reuse while rejecting any changed byte. New full unit73 PASS, including a
mismatch after the first complete chunk. No SHA or whole-pack host read.
Replacement post-image-reader-r3.sh is active, .log/.exit alongside it; it
checks actual fixed disk reuse plus final18 public ELF symbols, then full
CPU/GPU-r3 in the single queue. Previous r1/r2 wrappers are terminal and must
not be restarted. Original r5 fullGPU result remains recordedd0f29348; the
per-Image callbacks still require their own actual combined-Image gates.


### Per-Image reader full qualification PASS

core-image-reader-cpu-r3 and core-image-reader-gpu-r3 PASS. Runtime4b80aada,
GPU frozen frameworkcbc0a0c8. Unit73, actual --code-only fixed input disk reuse
(producer7d8ab5fe), final18 public Instance exports, fullCPU and fullGPU all pass.
Canonical captured16644/native16644 exact IDs/text, native source16644+243,
reloads and33 private objects each way (1934503936B) pass. Host81469440B and
whole34677284864B sampled peaks; watchdog fallback, no kernel cgroup limit.
Owned4503838720B snapshot cleaned. Raw receipts in the two named job dirs;
code-only-reuse-r3.json records the actual same input path and producers.

Image descriptor reader ownership is now qualified for the default combined
Image, with host two-input ownership/failure-retry contracts. Platform input
selection still has native_slot/default factory key1; native graph is Qwen28
layers. Next is actual per-Image platform sources and distinct-model graph/
activation, plus fullIQ3S offload and load-driven expert placement. These
remain M5 work; no second model is inferred from duplicate default payloads.


### Explicit model-input slot port, qualification pending

34895c26 replaces single native_planned state with per-input reservations;
all kind6 descriptors may park independently. native_slot remains only the
legacy default selector. caaa1590 names the new APIs role_image_source_*,
preserving existing no-argument role_model_image_* management. Selected source
slot follows restore post/poll, acquire, put and release; a foreign poll never
consumes the active port. A failed terminal unbind retains its result and
context, so retry never polls the same Op twice. Captured bootstrap lifetime
and both providers remain intact. This is still the same shared Move/CPU port.

The first build FAILED on malformed new log literals and an existing management
name collision; no CPU/GPU-r1 was submitted. Host test had discarded log macro
arguments; fix now compiles actual logging with-Werror. New full unit74 PASS
atcaaa1590. Actual reader methods/state are extracted from production image.c;
its two-input storage/CRC completions are mocked, not GPU/model evidence.
post-model-slots-r2.sh is running code-only build, then full CPU-r2 and ONE
GPU-r2 through the existing original-pack/dual-path suite. All-outcome marker
/workspaces/core/post-model-slots-r2.exit. Read actual receipts before claiming
qualification. Factory key1 and Qwen28-layer graph still remain; no second
model is inferred from this slot API. FullIQ3S graph/placement and distinct
model activation remain unfinished M5 work.


### Explicit source-slot reader default full gate PASS

core-model-slots-cpu-r2 and GPU-r2 PASS at runtime/frameworkba9dd7df. Unit74
and code-only build/final18 exports passed. Canonical captured16644/native
16644 IDs/text, source16644+243, reloads and33 objects each parking direction
pass. Host86368256B/tree34678149120B sampled peaks, watchdog fallback rather
than a kernel cgroup limit. Owned snapshot cleanup is recorded by the job.
This qualifies default Image integration; two different source-slot contracts
remain host-tested only, and actual distinct-model activation is still open.
FullIQ3S needs its48-layer GPU/CPU handshake composed on the same Step engine,
not the old kthread coordinator. The production row dispatcher and shared
mailbox are already present; owner-driven coordinator CPU Ops and full graph/
Image binding remain critical-path work. Factory remains key1/Qwen28 today.


### Owner-posted coordinator CPU Steps, full latest gates pending

d906c463 adds mos_offload_coordinator_post/poll with unique tickets. Standalone
CPU Ops and disk Move->CPU share ACTIVE, the exact same coordinator slot/core1,
role port, and Step implementation; a CPU Op needs no synthetic disk Move.
Wrong tickets cannot consume completion. Successful/fenced-failed callbacks
retire their roles before release. Uncertain post/poll/role errors retain the
port/context. Callbacks use already pinned input/workspace and do not reenter
the owner-only disk/ObjectMemory bridge. f059a7c6 roots these two entrypoints
in the owning role-runtime archive; service retains them at final link.

b9795f83 also preserves callback return-117: a finished parent can still have
uncertain child ownership. Mailbox keeps its parent ticket/roles instead of
turning this into ordinary callback failure(-5). Unit74 plus Rust contracts
PASS in unit-coordinator-r2; a dedicated mailbox test and actual bridge both
exercise this state. This is host contract evidence, not fullIQ3S arithmetic.

Base version canonical build PASS at60b56f2b; role-runtime.o and final vmlinux
both contain2 coordinator APIs, final Image retains18 Instance APIs. CPU
core-coordinator-cpu-r1 PASS; GPU core-coordinator-gpu-r1 is still pending.
The first wrapper's generated Python verifier had a literal-newline syntax
error AFTER its successful build. post-coordinator-r2.sh continues only that
known wrapper failure, verifies the real same build/exports and runs itsCPU/GPU
without rebuilding/duplicate submission. Latest post-coordinator-r3.sh runs
unit-coordinator-r2, requires predecessor r2/GPU-r1 PASS, then fresh code-only
build/export proof and CPU/GPU core-coordinator-*-r2. Its all-outcome marker is
/workspaces/core/post-coordinator-r3.exit. If predecessor fails, latest wrapper
stops before further heavy work; inspect the actual failure first.

Next fullIQ3S wiring must drive the48-layer ready/CPU-finished handshake on the
owner: routed cold expert inputs are resolved/moved before posting CPU work;
production dispatcher runs from pinned views, and PLE/CPU publication follows
its actual dependency fences. Existing old kthread loop is reference only.
Actual graph/Image binding, load-driven expert GPU placement and distinct model
activation remain unfinished; compiled factory is still key1/Qwen28 today.


### Coordinator CPU port and child quarantine full gate PASS

core-coordinator-cpu-r2 and GPU-r2 PASS. Runtime2525b0d4; frozen framework
e4031736. Unit74 plus Rust contracts passed atb9795f83. Bare build retains
18 Instance and2 coordinator APIs in finalELF; both coordinator APIs also
present in role-runtime.o. Canonical captured16644/native16644 IDs/text,
source16644+243, reloads and33 objects each parking direction pass. Host
81321984B/tree34681184256B sampled peaks; watchdog fallback, no kernel
cgroup memory.max. Owned4503838720B snapshot cleaned. Base CPU/GPU-r1
also passed; latest results supersede their pre-child-quarantine coverage.

These are default combined-Image regressions plus host coordinator ownership
contracts. They do not run the new standalone CPU callback for fullIQ3S
arithmetic. Next is the owner-polled48-layer handshake using this actual
coordinator port, production dispatcher and owner-side cold-input/PLE Steps.
Full graph/Image binding and different-model activation remain open.


### Source-backed coordinator arithmetic and owner layer window, gates pending

443190d3 moves the actual source-backed layer47 dispatcher to a ticketed core1
CPU parent with production row children. The existing boot oracle was already
on a Move->CPU callback, so it keeps that path and does not nest coordinators.
For the original timing pack, the owner resolves only routed RAM experts and
fences their six source Moves/copies BEFORE posting the CPU parent. Its resolver
is then pinned: a missed input returns an error instead of AP disk/ObjectMemory
reentry. Both resident-reuse rounds compare102400B with the retained production
output after the matching parent fence; new coordinator PASS markers include
their distinct tickets. CPU failure/quarantine never frees a borrowed arena.

5117dcd1 adds serve/offload/window.c/.h, the actual process-free replacement
of the old48-layer host-loop protocol. An Instance owns binding/plan/ticket and
owner-polled stages: GPU-ready, owner input Steps, coordinator CPU, layer0 PLE,
CPU-finished publication. Production dispatcher publishes A/B; the owner waits
its CPU/row fence and PLE before releasing the GPU completion flag. The same
shared coordinator/Move port is used, never a new thread or queue. A foreign
CPU ticket or uncertain child/input/PLE cannot retire the window. CPU completion
is explicitly not a GPU graph fence; caller retains all views through that fence.
The one canonical build links/retains its3 APIs, not a second runtime profile.

Host unit75 plus Rust contracts PASS at67a773d8; the actual window source runs
48 layers against controlled completions, pending CPU/PLE states, fenced failure,
missing A/B publication, ambiguous post/poll and retained quarantine. This is
contract evidence, not GPU arithmetic. Source-coordinator-only unit74 alsoPASS.
post-window-r1.sh is running build then core-window-cpu-r1 and ONE GPU-r1 with
the original immutable pack and both GPU paths. It checks final18 Instance+5
offload APIs and requires TWO distinct source-coordinator exact-output markers
after the full GPU suite. Exact all-outcome marker /workspaces/core/post-window-r1.exit.

FullIQ3S graph/Image binding remains next: the window protocol now exists, but
the compiled factory is still key1/Qwen28, not a different admitted model.
Read-only retained metadata found native-plan.json has570 allocations,
554 mappings,149 shared host banks,whose static
host_bank_bytes=26673098752 and gpu_allocation_bytes=32803651584. Restoring that
old placement alongside the current Image is not the plan: use typed source
objects and routed working sets, with real Move fences. Retained strata-stream
metadata is only968487B (1 production publication+11 setups); native-plan6.1MB.
No need to rescan/read the5.26GB raw journal whole or copy the100GiB source pack.
51/68 unmodified cubins previously admitted to relocation;17 still need proper
device-symbol support (vprintf). That old host admission is not launch evidence.
Never run generic_build.py: it mutates legacy Linux worktrees under current
one-tree rules. Full graph, load-driven expert GPU placement and distinct model
activation remain unfinished M5 work. CPU/GPU suites pending are regressions
plus the real layer47 parent arithmetic gate, not a fullIQ3S forward claim.


### Source-backed coordinator arithmetic and owner window full gate PASS

core-window-cpu-r1 and GPU-r1 PASS at runtime/frameworkc27c19bf. Unit75
plus Rust contracts passed. Actual finalELF contains18 Instance+5 offload
APIs. Canonical captured16644/native16644 IDs/text; native source16644+243;
reloads and33 private objects each way1934503936B passed. Source coordinator
proof records TWO distinct tickets44/45, each102400B of production layer47
expert output EXACT, owner input Moves then CPU parent and row children, two
resident-reuse rounds from5324800B original IQ3_S expert data. No AP disk
reentry. Proof /workspaces/modelos/jobs/core-window-gpu-r1/coordinator-source-gate.json.
Host81498112B/tree34677194752B sampled peaks; watchdog fallback, no kernel
child-cgroup isolation claim. Snapshot cleanup recorded in raw done.json.

The owner48-layer window protocol has host controlled-completion evidence and
actual bare-image link/dual-path regression evidence; its fullIQ3S graph binding
is NOT yet exercised. Next replace the component's blocking expert source-read
loop with nonblocking owned Expert restoration usable by window input post/poll.
Then full graph/Image binding, actual load-driven expert GPU placement, and
different-model activation remain M5 work. Never count layer47 as full forward.


### Nonblocking Expert input restore, first ELF export gate FAILED

4c0749e6 adds expert-input.c/.h: owner-polled typed gate/up/down Move->CPU
restoration into a caller-pinned Expert object. Only the complete three-part
restore publishes ready; scratch retirement retries never repoll an Op. The
actual source-backed two-expert component now uses input post/poll hooks then
the already qualified coordinator parent. Its CPU resolver performs no I/O.
Unit76 plus Rust passed. Canonical build succeeded, but final ELF retained the
three APIs only as LOCAL t symbols after ThinLTO, despite the service pointer
table. The explicit public-ABI gate stopped before CPU/GPU submissions. Raw
proof /workspaces/core/expert-input-local-symbols-r1.json and wrapper log.
Fix marks the three function definitions used/retain, preserving their ABI
names through ThinLTO. A fresh final-ELF proof and full CPU/GPU gates are required.
Prepared PLE async dependency scripts are local only and MUST NOT be applied
until this regression is fixed. FullIQ3S graph/model activation remain open.


### Nonblocking Expert and PLE input dependencies, latest unit PASS

ffdb219e fixes the ThinLTO public-name regression with used/retain on Expert
input definitions. A real clang19 ThinLTO/GC host link now retains all3 names
as globalT. bdbf6596 adds ple-input.c/.h with the same attributes: production
history/hash CPU parent -> typed90B cold row Moves -> production IQ4_NL CPU
decode. Up to8 token/128 rows, all metadata in the owning Instance. No new
process, queue, disk reader, workspace or full-pack copy. Persistent history
commits only after every decoded row and scratch retirement; partial failure
does not advance history. Unknown CPU/disk ownership retains operands/context.
Its3 public names also remain globalT under the actual clang19 ThinLTO link.
Proof /workspaces/core/input-public-thinlto-r1.json. This verifies the mechanism;
the current final bare ELF still requires its own canonical proof.

The original timing-pack component now uses this PLE post/poll path before
the nonblocking typed Expert restores and coordinator row arithmetic. Existing
retained10240B PLE and102400B expert oracles remain the gates. New marker
ROLE_OFFLOAD_PLE_INPUTS_PASS records this actual path; the other input marker
requires6 typed Expert parts. CPU boot fixture retains its bounded boot reader.
Unit77 plus Rust contracts PASS atbdbf6596. Actual state-machine host tests
cover pending/hash/data fences,8-token token snapshot,128 output rows/guards,
terminal-release retry without double-poll, partial failure leaving history
unchanged, invalid source/rows and quarantined CPU ownership.

Latest wrapper PID1055422 /workspaces/core/post-ple-input-r1.sh, log/.exit.
It runs canonical code-only build, same fixed input disk, final18 Instance+11
offload APIs, core-ple-input-cpu-r1 then ONE core-ple-input-gpu-r1. It additionally
requires actual Expert/Ple async-input markers and TWO distinct coordinator
exact-output tickets in native-context/eval-boot.log. Final explicit proof is
job/ple-expert-input-source-gate.json. Read all receipts before claiming success.
Previous post-expert-input-r1.exit=1 is the known LOCAL-symbol gate failure;
no CPU/GPU job was submitted there and it must not be restarted. Latest wrapper
includes its ABI fix and both dependency ports in one full check. Cargo caches
reclaimed only after unit completion/ref/process checks; raw receipts retained.

FullIQ3S graph/Image binding remains next. Current generated source keys select
only layer47, whereas captured strata_image_formats already has48 production
layer formats (mixed quant types, not one guessed IQ layout). The typed catalog
has all model source objects. Bind per-layer gate/up/down keys from that admitted
catalog and validate full geometry before planning live routed Expert inputs;
never populate every expert or blindly restore static26.67GB host/32.80GB GPU
banks. The owner window input/PLE callback signatures now have actual usable
nonblocking dependencies; its full graph must still supply live GPU route words,
admitted plan pointers, channels/programs and real completion fences. Factory
is still key1/Qwen28, different-model activation and hot-expert GPU placement
remain open. A component or host48-layer handshake never counts as full forward.


### Input API final visibility regression, fixed before new feature work

post-ple-input-r1 exited1 at the bare public-ABI check; no CPU/GPU submitted.
Unit77 and canonical build succeeded. All6 Expert/PLE functions are GLOBAL
HIDDEN in vmlinux.o, then LOCAL HIDDEN in finalELF: kernel C's hidden-default
visibility, unlike the previous host ThinLTO test. used/retain correctly kept
them global through ThinLTO but did not override that visibility. Raw paired
symbol proof /workspaces/core/input-hidden-symbols-r1.json. Fix explicitly
marks all6 function definitions visibility(default), alongside used/retain.
Both existing host contract drivers now compile with hidden visibility and
section GC, and verify all3 function names are FUNC GLOBAL DEFAULT via readelf.
Fresh canonical final-ELF and full CPU/GPU gates are still required. Do not
restart old r1 wrappers or infer runtime arithmetic acceptance from host links.


### Public input ABI final gate fixed; all48 layer source bindings pushed

8d31f5bd's actual canonical build now passes final18 Instance+11 offload API
symbols, /workspaces/core/ple-input-exports-r2.json. Unit77 (now with hidden
visibility/GC and explicit DEFAULT-symbol checks) and core-ple-input-cpu-r2
PASS. core-ple-input-gpu-r2 is queued/running; its new Expert/PLE source arithmetic
markers still need actual acceptance. No fullGPU success is inferred from CPU.
post-ple-input-r2.sh PID1062996 remains the predecessor; read its .exit, full
GPU done.json and ple-expert-input-source-gate.json before declaring inputs done.

f3d8503f emits gate/up/down source keys for ALL48 retained production layers,
not just layer47. Runtime original-pack admission resolves144 typed objects,
uses actual mixed-quant strata_image_formats to validate expert0 and511 in
each layer before any source Move/RAM reservation. No expert data becomes
resident during metadata admission. The layer47 component selects its own
row of this same table. Future live GPU routes can select each admitted layer.
New marker ROLE_OFFLOAD_LAYER_SOURCES_PASS layers=48 experts_each=512
typed_objects=144 model_forward=0 is mandatory in the next real-pack gate.
This is full source geometry admission, not full48-layer arithmetic/graph replay.

Latest unit77+Rust PASS atf3d8503f. Wrapper PID1070476
/workspaces/core/post-layer-sources-r1.sh runs that unit, waits for predecessor
post-ple-input-r2.exit and explicit GPU source proof PASS, then canonical fresh
code-only build/29 public APIs, core-layer-sources-cpu-r1 and ONE GPU-r1. It
requires all-layer typed-source, async Expert/PLE and2 coordinator exact-output
markers; final proof job/layer-input-source-gate.json. All-outcome wait marker
/workspaces/core/post-layer-sources-r1.exit. If predecessor fails, latest stops
before heavy work: inspect/fix the actual failure first. Never requeue oldr1
failed visibility wrappers or enqueue a second ownGPU concurrently.

Next full graph/Image binding still must provide live routing and plan pointers,
GPU programs/channels and actual graph fences to window.c; source input and PLE
providers are now usable for that composition. Factory remains key1/Qwen28.
Actual fullIQ3S forward, load-driven expert GPU placement and a different model
activation remain unfinished M5 work. Do not restore all static banks/experts.


### Nonblocking inputs and all48 typed source admission full gate PASS

core-layer-sources-cpu-r1 and GPU-r1 PASS runtime/framework0af555e7. Unit77
plus Rust contracts passed atf3d8503f. Canonical code-only build retains final
18 Instance+11 offload APIs after explicit default visibility. Original-pack
log confirms all48 mixed-quant expert layers,144 typed objects,512 experts per
layer admitted before source Moves. Production PLE nonblocking hash/16 cold
rows/decode10240B EXACT; two source-backed expert coordinator tickets45/46
each102400B EXACT after6 typed part Moves,5324800B source input, resident reuse.
Canonical captured16644/native16644 IDs/text and source16644+243, reloads
and private parking passed. Measured bytes/RSS are in the index and raw receipts.
Host81383424B/tree34683658240B sampled peak, watchdog fallback; no kernel child
cgroup memory.max claim. Final proof job/layer-input-source-gate.json.

Predecessor core-ple-input-gpu-r2 alsoPASS, runtime8d31f5bd/framework283bbbd7,
its ple-expert-input-source-gate.json confirms actual new inputs before the
all-layer change. No remaining pending old wrapper; failedr1 export wrappers
are superseded and must never be restarted.

These gates qualify all-layer source geometry and actual PLE/layer47 component
arithmetic through the one image. They are NOT full48-layer model forward.
Next connect live per-layer route words to an Instance-owned working set, using
these typed source objects and input Steps, then full graph/Image binding with
real GPU programs and completion fences. Actual hot-expert GPU placement and
different-model activation remain open; factory still key1/Qwen28.


### Instance-owned routed Expert working sets, unit PASS/full gates pending

1a851ff9 adds expert-set.c/.h atop the already qualified typed Expert restore.
Each Instance owns caller-admitted entry storage, immutable Image layer bindings,
route snapshot, restoring state and actual ObjectMemory Expert IDs. Post dedupes
its selected route IDs and admits capacity before allocating. Poll lazily creates
only the needed RAM Expert objects and restores gate/up/down via the same port;
warm entries are reused. No fixed global model table or extra queue/process.
There is no implicit eviction through an unproven GPU read fence.

Owner acquire/get/put keeps the ready set borrowed through a CPU parent/readers;
get is read-only on APs. Post/clear refuse a borrowed set. Clear retires at most
one object per call after a caller-proven work fence, preserves the exact ID on
failed free, and keeps allocation metadata after failed location/restore. Unknown
input ownership quarantines set/context; a fenced failed input can retire safely.
GPU mapping leases independently prevent freeing their physical backing.

The actual original-pack layer47 component now uses two independently owned
Expert objects, rather than one fixture-specific combined buffer/cache. Its
source resolver reads borrowed entries, two production coordinator rounds still
compare102400B each; each restored blob also matches the retained source bytes.
Warm second round and exact memory recovery are mandatory. It retains the PLE,
all48 typed source admission and both default GPU paths. New required marker
ROLE_OFFLOAD_WORKING_SET_PASS objects=2 loads=2 resident_reuse=1 borrowed=1
free_exact=1 model_forward=0. This remains layer47 arithmetic, not full forward.

Unit78 plus Rust contracts PASS at1a851ff9. Actual source host driver interleaves
two Image-bound sets through one scratch/CPU port, verifies distinct IDs/data for
same expert number, snapshot/dedup, warm reuse, capacity failure without eviction,
borrow refusal, retryable exact-ID free, location failure metadata, fenced I/O
failure and retained quarantine. Hidden-visibility/GC proof checks7 public APIs.
This is host ownership evidence; actual distinct-model activation is NOT claimed.

Full wrapper PID1107981 /workspaces/core/post-expert-set-r1.sh, log/.exit. It
runs unit78, canonical code-only build (same fixed input), final18 Instance+18
offload APIs, core-expert-set-cpu-r1 then ONE core-expert-set-gpu-r1. Explicit
proof job/expert-set-source-gate.json requires all prior source markers plus
working-set memory recovery/reuse and2 unique exact coordinator tickets. Read
actual receipts before accepting; marker /workspaces/core/post-expert-set-r1.exit.
Old post-layer-sources-r1 and post-ple-input-r2 completed PASS, indexed7abe74a9;
no old pending GPU. Failed visibilityr1 wrappers remain superseded, do not restart.

Next is full Strata graph/Image binding: live route words select these entries,
production dispatcher gets their ready views, layer0 PLE releases its window
dependency only after real fences, GPU programs/plan buffers/channel completions
must be bound. Current source component still bridges old capture RAM allocation
keys to expert numbers; the full Image can generate logical layer/expert bindings
directly. Cache currently owns RAM placement; actual hot Expert GPU placement and
different-model activation remain open, factory still key1/Qwen28. No fake
full-model claim from component or host geometry tests.


### Instance-owned Expert set first full gate PASS

core-expert-set-cpu-r1 and GPU-r1 PASS runtime9755fba2/frameworkd4636ee2.
Unit78 passed. Actual final18 Instance+18 offload APIs; all48 typed source
layers, PLE10240B and two expert coordinator outputs102400B each EXACT.
New working-set marker confirms2 real Expert objects,2 loads, warm reuse,
borrowed CPU views and exact memory recovery. Both captured/native canonical
paths and source retained/uncaptured/reload/parking regressions passed.
Measured bytes/RSS in index; raw proof job/expert-set-source-gate.json.

After that build, d4636ee2 fixes boot stack ownership on unknown input CPU
fences: source Expert/PLE probes halt in their owning frame instead of unwinding
a still-borrowed context. Generic Instance-owned APIs already retain it. Latest
post-expert-set-r2.sh runs fresh unit/build/CPU/GPU; do not infer actual fault
injection coverage from the normal-path full gate. Its runtime gates are pending.

Operator146 updates goal: after item3, Q3 many-model and Q4 offload ModelOS
scenes come before6/9/11. Actual different-model activation and fullIQ3S remain
item3's immediate target, not more component-only completion claims.


### Operator150 correction: only the required models

The Base stand-in input is withdrawn and deleted. No Base inference or runtime
activation job was submitted. Its results-index row is withdrawn, with no raw
input references. The position-bound extension added only for Base was removed.
The existing core-base-input-cpu-r1/GPU-r1 names refer to DEFAULT Qwen3-0.6B
regressions only: neither loads Base. Keep their default-image evidence distinct.

The second model MUST be Qwen3.8-Flash-Next with the existing IQ3_S/IQ4_NL pack.
Next is its full48-layer graph, the128/128 C1 exact HTTP pair and live activation
beside Qwen3-0.6B, then Q3/Q4 scenes. No SmolLM2 or Base substitute. The existing
Expert/PLE/window component gates do not qualify full-model inference.

### Boot-context lifetime fix normal full gate PASS

core-expert-set-cpu-r2/GPU-r2 PASS runtime12c6220e, GPU framework0ecd0f2c.
Unit78, final36 APIs, all48 typed source geometry, actual PLE and2 Expert
working-set/coordinator exact outputs, canonical captured/native and source
regressions allPASS; raw expert-set-source-gate.json retained. This closes
the normal regression after stack-context -117 halt fix; no actual unknown
fence injection claim. Latest post-base-input-r1.sh has now started its fresh
build after predecessor success. It remains DEFAULT IMAGE regression only,
not Base inference/activation. Base input is withdrawn under operator150; the next runtime Image is
Qwen3.8-Flash-Next, including full IQ3_S forward and exact HTTP gates.


### Operator150 correction completed; real Flash-Next graph next

320b2666 removed Base-only admission and withdrew the input row. Deleted all
3792078286B of Base inputs plus272437561B retired SmolLM2 input. No active
process used either input; no Base inference/activation job had been submitted.
Core's historical base-input-named jobs are DEFAULT Qwen3-0.6B regressions:
CPU/GPU PASS, captured16644/native16644, source16644+243. Keep their receipts;
these are neither Base nor full Flash-Next gates.

e5f01eb1 fixes the shared many-model trace: all1331 arrival times/budgets/case
identities retained,32 source function labels map to TWO real model identities.
677 prompts use Qwen3-0.6B and654 use Flash-Next; all round-trip to128 tokens
under their selected existing production tokenizer. Output budget128 and empty
references remain explicit. Unit78+Rust PASS; no model inference claimed.

Next full graph uses the existing real IQ3_S/IQ4_NL pack. Inventory at
/workspaces/core/flash-next-graph-binding-current.json records570 allocations,
554 mappings and the actual25.1GB GPU expert-cache/25.6GB host expert banks.
Do NOT restore those whole banks. Use lazy Instance-owned routed Expert objects
and actual GPU-fenced bindings. Original graph VAs/channel ownership must be
admitted under the canonical producer: current32GiB owner VA is a different
interval, and guessed old VAs/free BAR space grant no ownership. The existing
4GiB physical pool is not a full recorded32GB graph reservation. Actual full
graph execution,128/128 C1 exact HTTP pair and live second-model activation
remain OPEN. No alternate model substitute; do not claim component gates close it.

Post-correction default code-only build completed; CPU/oneGPU checks continue
under /workspaces/core/post-required-model-r1.{log,exit}. No second ownGPU queued.


### Corrected model admission normal full gate PASS

core-required-model-cpu-r1/GPU-r1 bothPASS; default captured/native each16644
exact tokens, source16644+243, reload and private parking gates passed. Actual
bytes/RSS/runtime commits are in the index rows and raw job receipts. Unit78
passed. This qualifies the default model after removing Base-only input
admission, not full Flash-Next inference or actual second-model activation.

Next d477a506 adds the missing input CPU-borrow put phase to the actual owner
window: after matching parent/child completion, before PLE/CPU-finished flag,
with retry/error retention and no early GPU mapping release. Host sanitizer
checks pass; fresh canonical unit/build/CPU/oneGPU wrapper
/workspaces/core/post-window-input-put-r1.sh is running. Full graph Op port
work is being prepared while those checks proceed.


### Full graph owner port compiled in the canonical pipeline; model binding open

d477a506 adds CPU-input put after the matching parent/child fence (retry and
quarantine preserve borrows; GPU maps live through the separate graph fence).
16282e43 adds graph.c/.h: one owner polls the EXISTING mos_native_post/poll and
the48-layer CPU window. Immutable actual pushbuffers/release/channel descriptors
are caller-held; no GPU arithmetic, thread, RM runtime or alternate queue is
introduced. Retirement requires both completion domains. Ambiguous native/CPU
ownership retains the whole context and never fabricates GPU release words.
4ce26100 fixes the real native ABI's busy errno-11 (in addition to-16) and checks
40-bit GP_ENTRY address/21-bit word geometry before any setup/work publication.

Unit79+Rust PASS, including sanitizer tests for both completion orders, delayed
GPU release, ordinary pre-work rejection and uncertain GPU/CPU retention. Raw
/workspaces/core/unit-graph-native-credit-r1/result.json, log same stem.log.
These are CONTROLLED HOST checks, not1948 real QMD launches or a model forward.
Canonical public Image table/build now retain3 graph APIs: expected18 Instance
+21 offload=39 total. Final ELF/CPU/GPU checks are PENDING in
/workspaces/core/post-graph-port-r1.sh; it waits post-window-input-put-r1.exit
and actual GPU proof before rebuilding the shared output and queueing one job.
The latest native-credit unit receipt supersedes the wrapper's earlier unit
receipt for that small busy/bounds fix; one hardware gate will cover the batch.

NEXT remains ACTUAL Flash-Next Image/VA/channel/data binding, followed by the
128/128 C1 exact HTTP pair and activation beside Qwen3-0.6B. graph.c is the
orchestrator only; no full-model descriptor has been admitted/served yet.
Existing production token/position/commit staging functions are already in
strata-ple-build.py; reuse them when constructing each actual round. Preserve
both default GPU paths. Old8-channel captured layouts need an actual producer
context/reservation; default's32GiB VA interval does not own any of their554
original mappings. Do not infer ownership, copy expert banks wholesale, run
legacy worktree/Linux-copy builders, or substitute another model.


### Independent MODEL tails are part of the graph fence

6e1cefc4 joins independently observed model completion words after publication
fences and all48 CPU windows. Source graph counters are distinct from the
driver's queue-completion words: the native port resets its own release word,
so graph admission rejects any overlap with model counters. Stale pre-completed
model words are rejected before GPU work. One counter is sampled per owner
poll; actual borrowed mappings remain held until every32/64-bit contract matches.
Unit79+Rust and sanitizer checks PASS at
/workspaces/core/unit-graph-model-tail-r1/result.json. These are controlled host
signals, not real source graph launches. Same pending post-graph-port-r1 full
hardware batch will cover graph/busy/model-tail changes; no duplicateGPU.


### Full default graph-port regression PASS; real Flash-Next control relocation

core-window-input-put-cpu/GPU-r1 and core-graph-port-cpu/GPU-r1 bothPASS.
Canonical captured/native16644 tokens each, source16644+243. Window-input-put
parked33 private objects/direction (1933717504B); graph-port parked32/direction
(1933709312B) after concurrent native preparation reuse. Raw receipts/index carry runtime commits,
bytes and sampled RSS. Final graph-port ELF retains18 Instance+21 offload=39
public APIs. This is default regression and linking, NOT actual full Flash-Next.

286c011e lets the retained bounded ImageReader use an EXPLICIT immutable pack
path: old extent metadata points at evicted /var/tmp, actual data now fixed at
/workspaces/models/strata-resident/iq3_s/pack-iq3_s-ed59f920.raw. Extent bounds
are checked; no silent alternate-pack fallback and no whole-bank host reads.

Actual decode QMD dependency audit /workspaces/core/flash-next-qmd-dependencies-r1.json
finds1948 QMD versions/52 program entries. Program-entry/CB reference spans do
not overlap default;425 QMD spans do. All16 whole program-bank mappings (32MiB)
also avoid default's mappings. This is control references, not a complete
transitive data/device-function closure or proof of source VA ownership.

84783ef0 implements graph-relocate.c on the canonical build/public table:
only enabled dependent pointers and FRAMED compute PCAS/inline-QMD references
move into caller-leased staging. Shader code, CB/data parameters, release words
and all other descriptor words remain exact. Malformed/missing/ambiguous control
targets reject before changing output. No arbitrary pointer byte scanning.
Source decode1948 QMDs/2185 edges and prefill2093/2329,12/13 publications,
passed the COMPILED C relocator on actual source inputs; non-control words
unchanged, graph topology exact. /workspaces/core/real-qmd-relocation-r1.json.
Its address is a HOST format-test value only, NOT a hardware reservation.

New post-qmd-control-r1.sh runs unit80/build/final41 APIs/CPU/ONEGPU default
regression; logs/exit under /workspaces/core. It includes both graph_qmds/push
roots. M5/full128/128C1 HTTP and activation remain OPEN. Next is actual
Image VA/data binding, preserving default captured/native paths.

Useful next address-space evidence: the accepted private VAS allocation in the
current paired bootstrap tape is client3251634188/vas3404726274,index0,flags0,
requested vaSize140737488351232,vaBase4096 (params at RPC packet64 /record88).
NV_VASPACE params are documented in the pinned NVIDIA nvos.h; on output vaSize
means VA_LIMIT+1. Do NOT confuse this entire private root scope with the4GiB
physical pool/32GiB owner subarena or treat requested values as returned bounds.
Consider pairing/validating private-root scope to let ModelOS reserve additional
Image VA spans while preserving all existing mappings. This is implementation
work, not an operator block; actual PTE/source bindings and callee/data closure
still need proof. Do not restore25.1GB GPU/25.6GB CPU expert banks wholesale.


QMD relocation post-push unit80+Rust PASS, canonical build and CPU suite PASS.
Final ELF retains18 Instance+23 offload=41 APIs; proof
/workspaces/core/qmd-control-exports-r1.json. Default GPU suite still running
under post-qmd-control-r1; no real full Flash-Next graph launch claimed.
Only own queuedGPU is core-qmd-control-gpu-r1; wrapper will write .exit on
all outcomes. Keep current model-data/VA binding task active after it finishes.


### QMD control post-push full default regression PASS

core-qmd-control-cpu/gpu-r1 both PASS. Canonical captured/native exact tokens
16644 each; source retained16644 +uncaptured243. Private parking counts/bytes
and RSS are recorded in results/index.jsonl from the actual job receipt. Unit80
+Rust/build/final41 API checks also PASS. This qualifies default regression
and linking only: full Flash-Next GPU data/VA binding and Model2 remain OPEN.
Next work owns exact Image VA spans under the actual private root; no invented
physical arena or restoration of whole expert banks.


### Actual private-root Image domain and real Flash-Next program objects

0fafff56 indexed core-qmd-control-cpu/GPU-r1 PASS: canonical captured/native
16644 tokens each, source16644+243,32 private objects1933709312B each direction.
HostRSS82022400B/tree34678751232B; RSSwatchdog, not kernel memory.max.

f4a085b0/945f49ef derive the scope of the actual selected PRIVATE VAS from
paired successful typed constructor/PDB RPCs. This is NOT a claim that request
vaSize is a returned parameter: pinned vaspace_api.c and gpu_vaspace.c retain
the explicit nonzero base and base+size-1 for the exact index0/flags0 constructor;
unsupported/shared/ATS/resized/replaced cases reject. Both live success replies
and the selected PDB must match. Scope4096..2^47, protected server PDE interval
4GiB+512MiB; root262144,VID. No extra physical VRAM is inferred or added.

8b0447b2 adds exact Image VA leases to the EXISTING owner/ObjectMemory/PTE
writer. Primary first-fit24GiB and its full original32GiB reservation remain
separate; generic local/shared windows and server PDE range cannot be leased.
Outside-primary maps/move aliases require a live Image lease. Existing PTEs
reject before publication, and pending/aliased/uncertain mappings hold leases.
Actual role C ABI tests cover high source VA0x7fa527600000, forbidden intervals,
unleased mapping, PTE collision without writes, and fenced/stale retirement.

6d4fab1e observes actual submitted RPCs and LIVE successful firmware replies
in boot.c, then adopts the domain only for the selected PDB. Old named programs
already preserve these complete fields, so no 4GiB input disk copy is needed.
Optional typed op31 from future compile_boot output must equal that live proof.
The original default captured/native inputs stay intact. The unused derived
named asset bringup-dual-image-domain-r1 is a host roundtrip proof, not active.
Compiled C decoder agrees with offline derivation on BOTH actual retained
bootstrap sequences:253 requests/269 replies each. These are host receipts;
new LIVE hardware domain adoption is still pending in the full regression.

Unit81+Rust PASS. First canonical build completed but final ELF check found
unused mos_role_gpu_va_acquire_at discarded. cdb36c4e retains it in service.c's
public table; r1 log/failure is indexed, no GPU was submitted for r1. New
post-private-domain-r2 wrapper runs unit/build/CPU/oneGPU, preserving the fixed
numerical inputs while perfaudit's newer native Image remains main's default.
Its final log collector used a root-only boot glob; private-domain-finish-r2.sh
collects existing nested guest receipts without rerunning any suite. Wait for
/workspaces/core/private-domain-finish-r2.exit, then inspect ALL raw results.

52d932e1/2314f663 materialize real linked program banks from the actual full
decode/prefill graphs, preserving WHOLE banks and every GPU alias. Final
/workspaces/modelos/assets/qwen38-iq3s-program-banks-r2/image.json +programs.bin:
20 objects,73 entries,41943040B. Every bank is byte-equal before/after BOTH
templates, including banks referenced only by one; host reads bounded64KiB.
No expert bank shadows, shader stubs, or inferred device-callee/data closure.
r1 was an intermediate reference-only template check; use r2 as the input.

NEXT: bind these ACTUAL program objects and the full source data/parameters to
Image-owned VA leases, then instantiate the actual48-layer graph on the same
engine (kernel registry still key1 only), 128/128 C1 exact HTTP pair and Model2
activation. M5 NOT DONE. Source program entries alone do not prove every
device-call target or tensor/CB binding. Do not restore25.1GB GPU expert cache
or25.6GB CPU cold bank. Existing CPU inputs_put/graph MODEL-tail fences and
bounded source catalog remain the production route. A small additional model
program disk may avoid copying the existing OS input disk: strata-storage.c
currently has ONE serialized disk handle and only boot/vda selection; actual
multi-Image source binding needs intentional device selection, not a second
runtime/standalone runner. Both default GPU paths must remain supported.


### Private-domain hardware/default gates PASS, actual receipt paths corrected

The r2 wrapper submitted core-private-domain-cpu-r1 and gpu-r1 (not r2): its
string substitution did not rename suffixed job paths. BOTH suites PASS, and
BOTH canonical/source guests log M3_IMAGE_DOMAIN active=1 with the exact
selected root/scope/protected interval. Raw live proof is job/private-domain-live-gate.json.
The finisher failed on a nonexistent cpu-r2 path; root-only log glob was also
wrong. These collection errors did NOT indicate hardware failure; no rerun.
Canonical captured/native16644 each, source16644+243; exact bytes/counts/RSS
are indexed from real receipts. Runtime2314f663. M5 remains OPEN.
The disk floor in wake.md is now40GB (21:45); sufficient headroom allows an
actual program segment in the same canonical Image without another disk API.
Next: load/map the20 actual program objects through existing Image Moves and
exact VA leases, then complete data/parameters and real48-layer graph/HTTP.


### Canonical actual program activation and fresh Flash-Next data sources

ab225b79/af426dd8 add the ACTUAL20 program banks to the one canonical Image as
cold kind7/physical0. Existing kind6 default native input remains independent.
Image slot lookup, restore/poll/acquire/put/release reuse the SAME Move/CPU port;
no additional disk driver, VM profile or standalone runner. Per-Instance
mos_program_image_start/poll/retire copies at most64KiB per owner poll into
Program RAM objects, acquires real original-VA leases, and fences every MMU
mapping. Source RAM releases only after all copies. Ordinary failure can retire
known leases; unknown publication retains everything. Caller must fence GPU
users before retiring. Sanitizer tests exercise delayed source/MMU fences,
exact copies, rejection cleanup, and uncertain publication retention.

The canonical boot gate invokes that production activation on the real input,
checks live first/last-page translations for every alias, retires through real
MMU fences and requires exactly41943040 program RAM bytes freed. This is only
program-object binding; no shader/full-model arithmetic or Model2 acceptance.

R1 unit82+Rust passed but C build lacked m3_gpu_root/translate declarations;
d74c1a2d fixed the include. R2 build completed but public ELF check found3 APIs
localized;06b2ed4a adds the same used/retain/default-visibility attributes as
existing graph APIs. Neither submitted CPU/GPU. R3 unit82+Rust PASS; current
/workspaces/core/post-program-image-r3.sh does build/final ABI/CPU/ONE GPU.
Actual jobs are core-program-image-cpu-r3/gpu-r3. Wait for
/workspaces/core/post-program-image-r3.exit. Proof after GPU: program-image-gate.json.
Frozen program-image-inputs-r1.json preserves the already produced plan-image-r1
numerical input for this ABI fix; main defaults are not reverted.

12143385 prepares FRESH initial model data, rather than retained activations.
/workspaces/core/flash-initial-objects-r1/{image.json,raw.bin} covers exact
engine-owned initial CUDA/VMM ranges:389 allocations,7520911780B total,
543482912B raw,4932698112B immutable pack references,2044730756B recorded zeros.
Expert bank identities derive from the actual tier_map, not size/address
guesses:311/312 excluded (25105408000+25648844800B). ALL7.52GB independently
resolved through ImageReader and byte-compared in64KiB chunks PASS, proof
/workspaces/core/fresh-data-source-proof-r1.json (2073 physical source spans).
No weight-bank host shadow or duplicate pack. Initial-only range coverage,
original host_bank/bank_offset and every alias are preserved. Unspecified
driver/padding bytes are NOT initialized, and late scratch needs its actual
producer/initialization contract; do not invent zeros or seed live snapshots.

d0b7d5b3 inverts the ADMITTED source catalog to attach exact logical positions
for the existing source1 Move view. /workspaces/core/fresh-data-logical-r1.json
has2092 spans, exact physical roundtrips and the same raw.bin by fixed reference;
no additional payload copied. It retains physical provenance and records the
catalog identity. This lets a future initializer use the existing serialized
source1 scratch Move/CPU copy mechanism, rather than invent another reader.
Source0 OS Image slots and source1 expert scratch slots are distinct bindings.

NEXT: finish actual runtime data/parameter initialization and aliases using
these prepared initial sources; program source kind7 is present, kind8 for
the raw initializer and a per-Instance data Step still need implementation.
Current8-segment capacity permits kind8 but image.c currently accepts up to7;
make any extension deliberate. GPU mapping metadata is still128 entries vs
389 source allocation identities: first coalesce host-bank aliases and count
actual GPU views, then size metadata appropriately (not a VRAM/placement claim).
Preserve typed driver/CB/source data closure and live flag/counter reset rules.
The graph's actual CPU/GPU routing/placement and key2 Instance+tokenizer/HTTP
are still OPEN. Programs can start RAM-resident for functional binding; no
actual SYS instruction-fetch/full forward is claimed by a PTE-only check.
Then full48-layer128/128C1 pair and activation besideQwen3-0.6B, Q3/Q4,6/9/11.
Six old Linux branches were already archived/removed earlier; see maintenance
report, do not repeat. Both GPU paths stay. wake.md21:45 now sets40GB floor.


Program-image R3 canonical build/final exported ABI and CPU suite PASS. GPU
core-program-image-gpu-r3 is the only submitted core GPU job. Disk briefly
fell below40GB during overlapping submission snapshots: source freeze's
native-context.raw plusUEFI artifacts need about8.2GiB, not the older4.5GiB
assumption. Future admission should wait at least51e9B (40GB+snapshot+margin),
not46.5e9. Current job already owns its snapshots; do not launch a duplicate.
Eight old indexed-PASS core native-cuda/data directories were audited against
main, lane state,12 recent job manifests/receipts and active processes, then
retired:5236747823 logical bytes, observed free41956401152->47193923584B.
Gate JSON/logs/source inputs remain. Audit lists exact paths in
/workspaces/core/old-cuda-cache-cleanup-r1.json. No foreign outputs removed.

Program Image R3: CPU passed; GPU suite failed in native_image_summary before
canonical serving guest: it paired the native parked slot5 with the earlier
Flash program slot6 restore/release. The actual native-context boot logged
20 objects/20 aliases/41943040B,40 endpoint translations and41943040B retired
PASS, and restored/released the actual1296367616B native model afterward.
Parser now follows the parked slot and its following release interval; unit
case includes an intervening program source. Raw failed receipt is retained
at /workspaces/modelos/jobs/core-program-image-gpu-r3/done.json. This is not
a complete GPU-suite pass or full Flash forward.

Fresh Tensor initialization now has a production per-Instance data-input
state machine: exact nonoverlapping initialized spans, source1 logical pack
Moves plus dependent CPU copies, raw/recorded-zero coordinator CPU Ops, at
most64KiB per Op, gaps untouched. No whole expert cache/host-pack copy. Caller
pins raw/descriptor/backing and existing source1 binding through fences;
unknown publication retains operands/scratch. Allocation/VA visibility and
kind8 raw-source canonical binding remain the next integration step. This
new source is not yet included in the canonical Image or a full Flash graph.

Fresh data-input Step host qualification PASS, actual production C, not a
reimplemented copier:389 banks,7520911780 initialized bytes independently
compared with source pack/raw/zero.249896540 unspecified/padding bytes kept
at the sentinel.116027 CPU Ops and75606 source1 Moves,64KiB maximum, delayed
completion polls. PeakRSS1896103936B under a4GiB address-space cap. Proof
/workspaces/core/fresh-data-step-proof-r1.json, unit83+Rust PASS at
/workspaces/core/unit-data-input-r1/result.json. No GPU data binding or full
Flash forward claim. R4 full program-image suite wrapper is still active;
waits51e9B before each snapshot. Never duplicate it.

Fresh data canonical integration: kind8 raw input, immutable source1 catalog,
per-Instance Tensor allocation/initialization/VA mapping after CPU fences and
complete retirement. Actual389 backings/389 whole aliases need metadata512
(was128), not more VRAM. Source-pack boot probe checks778 endpoint translations
and exact7770808320B retired; raw543482912B uses existing Image Move/CRC borrow.
Default Qwen guest skips this probe when it has no Flash source-pack adapter.
Post-push qualification pending; still NO full Flash graph/model2 activation.

Data Image production loader + canonical kind8 integration pushed9a876768.
Its first sanitizer compile found a C tag conflict (enum/struct shared name),
fixedda96e525; unit84+Rust PASS in /workspaces/core/unit-data-image-r2/result.json.
New wrapper /workspaces/core/post-data-image-r1.sh waits for successful R4
program-image GPU marker, then full build with data-image-inputs-r1.json,
CPU/GPU jobs core-data-image-{cpu,gpu}-r1. Final end-marker .exit. At mostone
core GPU job; canonical disk4.406GB+new raw543MB, full build admission46.5GB;
CPU/GPU frozen snapshot admission51GB. No actual data GPU result yet.

Independent reachable CB audit found the NEXT closure requirement explicitly:
1948 decode QMDs and2093 prefill QMDs have all enabled constant buffers in
nonmodel driver allocations3,15,550,551 (2+2+4+4MiB). They are not covered
by the389 fresh model Tensor sources or20 program banks. Decode uses all4;
prefill uses3,15,550. Actual descriptors/offsets/bytes are in
/workspaces/core/reachable-cb-audit-r1.json; this is geometry, not proof of
initialization/immutability or transitive device-call closure. Admit immutable
CB regions and replay real setup/parameter writes as owner Steps, preserving
token/position staging and live routing; never import captured activations.
Full48-layer128/128C1 and Flash tokenizer/key2/HTTP activation remain OPEN.

Program-image R4 complete CPU/GPU suite PASS. Parser fix49647fee accepts
the actual native source lifecycle while Flash program source precedes it.
BOTH canonical serving and source-context guests passed20 objects/20 aliases,
41943040B,40 live endpoint translations, all source Move/CRC/MMU fences and
41943040B retirement. Proof core-program-image-gpu-r4/program-image-gate.json
and done.json. No full Flash forward or model2 claim. R4 wrapperexit0 let
post-data-image-r1.sh start the next canonical full build, currently running.

CB version comparison /workspaces/core/cb-bank-versions-r1.json: bank15 is
identical at fresh initial/decode/prefill before/after. Bank3 differs by3635B
between fresh/prefill anddecode; bank550 differs1126B, and prefill writes
change exactly1126B. Bank551 decode differs1624B from initial. NONE of these
CB-bank updates are in stream writes (RM-managed GPU/driver updates), so do
not assume the existing host journal fully constructs their live parameters.
Only bank15 currently has a common observed version. Need typed per-template
CB initialization and actual dynamic parameter rules before launching Flash.

Data Image R1 canonical build/final ABI PASS, CPU FAIL before GPU submission:
boot's eighth source occupied resident slot7, and offload_ple_probe still
reserved scratch7. ROLE_GPU_IMAGE_ERROR -5 followed the successful expert
probe. The source0/source1 bindings do NOT namespace the global resident
slot array; my earlier handoff saying slot7 could safely be shared was wrong.
Consume main's f147a7bb independent scratch8 (9 slots), bfb309f5 lifetime
fixture cleanup and89ea3460 invalid-slot fixture update. No duplicate fix.
R2 will reuse the same immutable kind8 disk with code-only build, then CPU
and ONE GPU core-data-image-{cpu,gpu}-r2. Do not call R1 a GPU failure.

Driver control producer520a5409 derives4 backings from everyenabled CB of
1948 decode/2093 prefill QMDs. It excludes ALL recorded engine CUDA/VMM model
ownership (including late buffers), not just the initial389 data objects.
Per-template before-versions occupy24MiB in
/workspaces/core/flash-driver-controls-r1/{image.json,controls.bin}; no claim
that they are immutable or that subsequent GPU parameter writes are solved.
Refined word audit cb-deltas-r1.json: bank3/551 version changes are OUTSIDE all
currently enabled CB regions; bank550 changes1126B within CB0/CB5. Do not infer
their semantics from numeric values. GPU writes and live input staging remain.

Admission62074e30 appends control sources to the same canonical kind8 raw
bundle (568648736B), separate fresh-model and driver-template descriptors.
No ninth disk segment/alternate reader. New control boot qualification uses
the production per-Instance Tensor activation/retirement for decode/prefill,
compares every enabled CB region and both live PTE endpoints in both guests.
Not shader consumption or full Flash forward. Post-push gates pending.

Cold Flash kind7/8 source descriptors now retain geometry only at boot;
RAM is reserved by the actual activation Move, rather than eagerly holding
40MiB program +568MB initializer while only Qwen0.6B serves. Existing kind6
native input contract is preserved. Parking logs expose ram_reserved=0 for
these sources; new control Image gate covers their restore/release cycles.
This fixes guest RAM accounting for eventual Q3, not a measured Q3 row.

Data Image R2 CPU PASS and actual source-context389-object activation PASS:
7520911780 initialized,7770808320 backing+retirement,778 endpoints,116027CPU
Ops/75606Moves. But the COMPLETE GPU suite FAILed during subsequent default
Qwen source loading after weights mapped; error masked as ROLE_GPU_OWNER_ERROR
-5, stock healthPASS. No Flash forward claim and no full-suite PASS.

Data initializer had requested only4KiB physical alignment, despite257 whole
objects/6826229760B and all aliases qualifying for2MiB leaves. The page-table
writer retains empty directories: all-small geometry needs3801 leaf regions
plus default native input/serving directories vs4096 capacity. Now request
matching2MiB physical alignment only when size and ALL aliases permit it,
without rounding/enlarging the object;132 objects/944578560B still need small
leaves (546 regions). Sanitizer covers aligned and misaligned-alias cases.
Log retained PTE byte delta (VRAM Program index9) at actual data retirement
and original mapping/allocation errno/object counts on native-owner failure.
Capacity pressure is a diagnosis to verify with the next complete gate; no
blind metadata enlargement. Control R1 wrapper correctly ended before build
when predecessor R2 failed. Next gate batches this fix and control templates.

Control retry R3 is /workspaces/core/post-control-image-r3.sh/.log/.exit,
PID1556546. Unit85+Rust PASS at unit-driver-control-r4/result.json; preceding
unitr3 failed solely because native-owner diagnostic introduced object_stats
and its host fixture lacked a mock (fixed10fa0f89). R3 batches94dbf8f5 large
alignment, control templates, and lazy kind7/8 RAM reservation. Builds complete
new initialization source568648736B, then CPU/GPU core-control-image-{cpu,gpu}-r3.
No other core GPU queued. Report actual retained_pte_bytes and any original
native map/alloc errno; do not promote R2 component PASS to full suite PASS.

Graph inputs now prepared at /workspaces/core/flash-graph-inputs-r2 (00ba2d24):
98437800B actual QMD/PB/driver journal bytes,1948/2093 QMDs,12/13 publications,
1/2 independent model fences. Original channel/token/put/native completion
bindings retained; QMD arrays8-byte aligned. Preparation rejects every driver
write intersecting exact current engine model-owned intervals. Independent
graph-write-ownership-r2.json findszerooverlap; prefill's3544B of recorded writes in allocation
289 target ADJACENT driver padding, so reuse its existing fresh Tensor backing,
not a second allocation. Exact recorded total is3544B across writes, not a
new model initializer. Other journal/completion backings4,5,6,7 are full-view
2+40+2+2MiB (source GPU VAs around8GiB); late553..568 are CPU-only4KiB views
sharing host banks148/147/146. See graph-driver-views-r1.json. Do not blindly
map/overwrite driver-low VAs: canonical existing PTEs/channels must be checked
and required semaphore/copy/control fields bound through typed native ports.
Source commands may already carry these updates; inspect actual methods before
assuming every original driver write still needs a map. Full graph provider,
GPU parameters/copy closure, live CPU routing/inputstaging, Flash tokenizer/key2
and128/128C1 HTTP activation besideQwen0.6B remain OPEN. Source owner is already
per-Instance; its captured-owner pointer is a fixed-device KV lease, not a
second global model. No old branch/worktree/duplicate runner should be revived.

Control R3 canonical build/final ABI and CPU PASS, raw
/workspaces/core/control-image-build-r3.json and
/workspaces/modelos/jobs/core-control-image-cpu-r3/done.json. Full GPU
core-control-image-gpu-r3 submitted, only core GPU. Expected proof includes
actual fresh data389objects plus both control templates4objects each and
all3766/4080 CB bindings in BOTH guests, coldsource ram_reserved=0 and full
fenced retirement. Read original native map/alloc errno and retained_pte_bytes
if failing; full Flash graph is still NOT launched. Exact endmarker is
/workspaces/core/post-control-image-r3.exit.

Control Image R3 COMPLETE CPU/GPU suite PASS. Data7.52GB init/7.77GB backing,
389 mappings/778 endpoints and exact retirement passed; retained PTE bytes
2330624 (569 pages) after2MiB-aligned allocation. Subsequent Qwen native input
loads and complete serving gates pass. This removes the prior practical load
failure; baseline detailed errno was not recorded, so page-table pressure was
a geometry-supported diagnosis, not a measured baseline counter. Both guests
also passed decode/prefill4control objects each,3766/4080 full CB region
comparisons and7532/8160 PTE translations;12MiB retirement each. Cold Flash
sources hold no reserved RAM before activation. Raw proofs under
/workspaces/modelos/jobs/core-control-image-gpu-r3/. No rerun for session pairing.
Still NO Flash shader consumption, full48-layer forward, key2 or HTTPModel2.
Next: typed graph native bindings/required driver pointers and CPU live input
routing, rather than another source restoration gate.

Graph Frame R1 COMPLETE CPU/GPU suite PASS: core-graph-frame-{cpu,gpu}-r1.
Both modelos/native-context prepared actual1948decode/2093prefill QMDs and
1/2 work publications, then posted ONLY explicit native tails:6actual tails
total. Original FLUSH_DISABLE preserved, four-word timestamp+guard checks,
exclusive channel handback and1011712/1093632B retirement each passed.
Data/control components and subsequent default Qwen serving pass too.
Proof job/graph-frame-gate.json. This does NOT publish full Flash graphs,
execute model shaders, or qualify Model2 HTTP/128-token output.

Private MODEL binding6bd67181/440f7236 now rewrites enabled QMD releases and
their matching inline GPU clear addresses together, preserving opaque words,
payloads and controls; handles4/8/16B physical extents. Real-source C host
audit private-model-counters-r1.json PASS on all4041QMDs and3counter clears,
including prefill inline-QMD release. No GPU model release execution proof.
Unit-private-counters-r1 failed from omitted JSON_C_PREFIX only; corrected
environmentr2 PASS85+Rust. Phasehook68c6d52e unit-graph-phases-r1 PASS85+Rust:
publication_prepare nonblocking owner hook gates dependent prefill commit
staging, caches readiness across native backpressure and quarantines errors.
The provider still must bind real MODEL fence/CPU commit callbacks.

Fresh data view5a4a1408 resolves READY admitted GPU roles to the Instance's
same Tensor RAM ObjectId/CPU pointer, no extra allocations/copies. Unit-data-
views-r1 PASS85+Rust. Live role admission7e5fe1a0 derives18 named Verifier
roles from original source metadata, all in freshbank232/allocation289, and
rejects missing/ambiguous views. It imports addresses/sizes, NO captured
tokens/positions/routes/outputs. Runtime input/commit CPU staging, actual
GPU residency policy and native source-context binding remain next, before
full graph publication, registry/tokenizer/key2 and exact Flash HTTP gate.

Live binding batch is pushed through4b556e5f. Canonical wrapper
/workspaces/core/post-live-bindings-r3.sh/.log/.exit (PID1674254), jobs
core-live-bindings-{cpu,gpu}-r3; only core GPU after prior gate finished.
Unit85+Rust PASS at unit-live-bindings-r3/result.json. Build/CPU/GPU pending.
The first two wrappers stopped before build/CPU/GPU: r1 exposed generic data
admission wrongly reading source capture metadata;9ebb802b scopes live-role
admission to actual offload_graphs in the build. Concurrent uefi fixture
e0f8f4bc preserved:4b556e5f calls live_roles directly, retains18-role geometry
coverage and adds missing-view rejection; r2's report.live_roles assertion is
superseded. Do not rerun hardware for those fixture failures.

0dcfc248 stages real production token/position and commit helpers as2CPU Ops
on actual fresh data views, with8fresh diagnostic tokens atpositions29..36,
18 role ObjectId/pointer bindings and36 PTE endpoints. NO captured values.
8d744987 admits enabled MODEL release sizes+observed expected payloads from
actual QMDs/fence manifest; private frame binding now used in the boot probe.
It additionally clears each private4-byte counter through native compute
inline writes (1decode/2prefill per guest), checks guard bytes and retires.
No MODEL-releasing QMD or full Flash graph is queued. Expected newproof
job/live-binding-gate.json joins ROLE_STRATA_LIVE_INPUT_PASS (source-context)
and ROLE_STRATA_MODEL_COUNTER_PASS (both modelos/native-context). Build also
checks final public view/counter/staging exports. Full forward remains OPEN.

Next source-context gap: actual work uses sourcechannel0x5c000023 (canonical
placement's captured channel is different). Source setup has shared generic
window0x7fb900000000; VALID_SPAN_OVERFLOW at0x200000000 withsize0x3fc000,
local NON_THROTTLED_C0x55, texture pools1TB and39MME instruction words. Actual
work methods/required context bindings must be scoped to the exclusive native
lease with safe handback. Do not blindly replay all8source channel setups or
map original low driver banks over canonical mappings. All4041 QMDs report
local_bytes0; source work PBs contain no CE or FIFO acquires. MODEL counters
and native tails are separate; keep FLUSH_DISABLE and join CPU+MODEL fences.
Prefill's2 work publications bracket production commit staging: bind the
publication_prepare callback to the real first MODEL fence and CPU completion.
GPU residency table must reflect actual CPU/disk expert policy before full
graph publication: source doorbell_publish_res reads d_res[id] and copies
activation only on a miss (elementwise.cu341). Identify its typed kernel
argument/view, never patch arbitrary matching integers or import50GB caches.
Demand expert-set inputs/CPU parent+children and eviction after CPU borrow
fence are already available. Registry/tokenizer/key2/HTTP still absent.

Live binding R3 FAILED at final kernel link: production C++ token/commit
staging symbols were discarded by the partial archive GC despite their
final C references. Unit85+Rust PASS, no CPU/GPU jobs started. Consumed log
/workspaces/core/post-live-bindings-r3.log, result index core-live-bindings-
build-r3. Shared main7ff22a97 already adds both partial-link roots; preserve
that fix. RetryR4 uses same frozen inputs and existing canonical build path,
not another codebase/image. First diagnose any new failure before proceeding.

Live binding R4 COMPLETE CPU/GPU suite PASS after7ff22a97 partial-link roots.
Raw core-live-bindings-{cpu,gpu}-r4, final live-binding-gate.json: both guests
1decode+2prefill private MODEL storage GPU inline clears and guards (6total),
plus original native tails/full retirement. Native-context actual18fresh role
views/36PTE endpoints and production token-position/commit2CPU Ops pass on
8fresh tokens at29..36. Subsequent default Qwen serving passes. Peak host
81686528B; kernel cgroup limit unavailable, RSS fallback. No MODEL-releasing
QMD/full Flash graph, model output or key2HTTP was executed by this gate.

Independent typed residency discovery/producer36d6a937 now complete at
/workspaces/core/flash-live-bindings-r1/image.json, produced from the original
elementwise.cu.o CUDA ELF parameter layout. Both templates have48 complete
nine-argument matches:512experts,2560/20480x,10/80ids, exact h_x/h_ids/h_seq,
and every512-slot row equals the independently recorded tier_map for its
unique layer. Both use program140346628455680 and parameterbase896. Entire
tableVA140374613850112,98304B, allocation73offset1996800, freshbank16. This
proves typed argument/table closure, not SASS identity (whole code differs
from this source ELF) or consumption. No bytes were patched by the audit.
Consumerbd941c1a/cef5fa06 validates every reference against actual source
QMD/CB0 and the same fresh Tensor. Actual4041QMD admission and7false/ambiguous
metadata cases PASS without replacing an existing header. Prepared
live-residency-inputs-r1.json selects this metadata; previous R4 did not.
6b447000 adds mos_strata_tier_slots: CPU Op helper snapshots current Instance
placement atomically (RAM/disk=-1, real GPU slot otherwise). Unit86+Rust PASS,
including two independent Instances, GPU->RAM change, late invalid metadata,
capacity and source/output overlap. Not yet a GPU table write/use proof.

Context audit native-context-contract-r1.json: actual work invokes NO MME,
CE or FIFO acquire. Only compute inline stores, PCAS, reports, plus prefill
0x1698 invalidation. Canonical captured setup and Flash share validspan
0x200000000,size0x3fc000/QMD5/SPA and texture-pool settings; shared generic
window differs (canonical0x7f9400000000, Flash0x7fb900000000) and tail addresses.
mos_gpu_resume already replays register-only captured setups, but per-Instance
last_captured alone cannot detect another native Instance's context changes.
Track the device channel epoch and restore on cross-Instance handback; fresh
native imported context differs from captured bootstrap (no model setup).
All five late model ranges are inside already mapped fresh bank89/232; no
new allocation/captured late activation copy is needed (4x65536B+928B).
CPU-only initial experts can keep ram_gpu_va=0: production MosImageSource
pcie_layer then returnsfalse and the unmodified dispatcher sends no PCIe share,
even with original pcie_num141. Demand-load only selected CPU experts before
dispatch, hold through parent+children, clear after CPU borrow fence; no50GB
cache restoration. Joint context/provider/full48layer forward remains next.

82896257 fixes cross-Instance captured context provenance. Device native
channel epoch advances only after a successful lease return; each Instance
remembers the epoch of its captured register restore. A last_captured=true
Instance must restore after another native user returns the device; stable
captured-only rounds retain the existing fast path. Failure leaves its old
epoch; saturation always restores. Host tests exercise two cached Instances,
foreign native lease handback, retry and saturation. Unit-context-handback-
r1/r2 PASS86+Rust. Full new canonical gate still pending (not GPU interleaving
or Flash forward proof). db68bcb2 selects admitted live routing metadata in
serve/image/inputs.json and retains tier_slots in final service exports.

ACTIVE /workspaces/core/post-context-handback-r1.sh/.log/.exit PID1730772.
Frozen context-handback-inputs-r1.json matches current default descriptors;
jobs core-context-handback-{cpu,gpu}-r1, ONLY core GPU (predecessorR4 finished).
Unit86+Rust PASS; build/CPU/GPU pending. Check final tier_slots export and
strata_graphs.live_bindings.bank16. Inherited live-binding-gate.json continues
to check18roles/36translations/2stagers and6private GPU inline counter clears.
This gate does NOT use the new residency table or execute model QMDs. Avoid
adding another standalone source-restore/component-only hardware run: joint
runtime provider/full Flash graph and exact model result is the remaining
acceptance boundary. Follow actual failures first.

Provider wiring facts for next step: engine.c currently embeds source_instance
and only Qwen is registered; kernel.rs rejects image_key!=1 and Gpu::load
rejects other IMAGE_ID. Keep rejection until a real Flash descriptor/provider
exists; no alias key2. Native-owner already per-Instance; source_captured_owner
is the shared captured KV resource lease. It is not a model singleton.
graph/window ports, data/program loaders, actual CPU dispatch/PLE, expert-set
and private frames are ready. Token stager copies production token/QSA/position
logic but does NOT reset h_seq/h_flag/A/B: provider must reset those in its CPU
staging Op only after previous model+CPU fences, matching Verifier::stage_inputs.
Prefill must stage commit between its two work publications after forward
MODEL release +48CPU windows. Do not use native FLUSH_DISABLE tails for this.
The fresh initializer already maps all5late ranges; leave uninitialized scratch
for real writers, rather than importing warm contents. source1 expert input
adapter is serialized with Image Move/CPU port; own/rebind it at real fences.

Source-context work: source shared window requires original4GiB VA lease
(0x7fb900000000) while CB/opaque kernels remain unchanged. Captured bootstrap's
validspan is already same8GiB address and0x3fc000 size, but the paired idle
native-context input has no captured model setup; prove/allocate any required
device-owned control backing there, not a blind mapping of source driver bank0.
Captured restore now notices native lease epochs, and mos_gpu_resume replays
register-only setup. Every Qwen native launch binds its own local/shared windows.
No Flash work MME calls were observed. Check actual active-root ownership and
context handback before full joint publication. No extra model cache copies.

Context handback R1 COMPLETE canonical build+CPU+GPU PASS. Raw jobs
core-context-handback-{cpu,gpu}-r1; host peak81477632B, RSS fallback. Final
tier_slots export and typed live_bindings.bank16 build admission passed.
Existing live18roles/36translations/2CPUstagers, both guests6private counter
clears and following Qwen serving pass. This is compatibility after epoch
tracking; actual cross-Instance stale-context regression remains host-tested.
No Flash QMD/forward or Model2 HTTP. Continue JOINT provider and full forward,
not another standalone backing restoration gate. Current main perfaudit uses
unsplit-image-r1; preserve its descriptor changes when preparing new inputs.

Joint full-forward provider now on main (172c3648/60ce7121/04101dea/2f3561ed/
cfe46ff1). instance.c joins actual production CPU routing, selected-expert
Moves/borrow/clear, PLE and graph MODEL fences; prefill stages commit only
after its explicitly selected forward MODEL counter and48CPU windows. No
new device queue. Live CPU plan arrays are admitted against real role bounds.

Correction to earlier context audit: QMD local LOW=0 does NOT mean no local
storage. HIGH=114 across4041QMDs; final context-share maintenance changes
backing after initial work-channel setup. Final source backing480247808B,
perunit0x560000/count85, local generic window0x7fb8a9000000 (not4GiB-aligned),
shared0x7fb900000000. Native provider allocates fresh device execution storage,
zeros it using real fenced CE copies and programs typed final context fields.
Validspan4MiB and texture pools2MiB each are all zero at initial, both decode
endpoints and prefill endpoint: bounded ImageReader audit at
/workspaces/core/texture-pools-cold-zero-r1.json. No warm model state imported.
Full source audit /workspaces/core/final-context-share-r1.json. Device scratch
is retained through following contexts, not claimed as a parked model cost.

cfe46ff1 adds canonical source-context one-BOS-token actual Flash decode with
all1948MODEL QMDs and48CPU windows. It holds program/data/control objects
jointly; loads only routed CPU experts; retains all ownership on ambiguity.
Runs only the existing explicit source-pack timing adapter guest, not default
Qwen serving. Expected markers JOINT_FORWARD_PASS + JOINT_RETIRE_PASS. Output
token is observed only, NO exact oracle/HTTP/key2/128-128 acceptance yet.

Postpush unit-joint-forward-r1 PASS87+Rust. First wrapper stopped before GPU:
code-only disk reuse correctly refused newer perfaudit unsplit model inputs.
R2 performs full bounded disk build with current frozen joint-forward-inputs-
r1.json, preserving the shared main descriptors. ACTIVE wrapper
/workspaces/core/post-joint-forward-r2.sh/.log/.exit. Jobs planned
core-joint-forward-{cpu,gpu}-r1, at most one own GPU. No reason to repeat
prior metadata-only gates. Next consume actual full-forward failure/result,
then real Flash descriptor/tokenizer/registry and128/128 HTTP besideQwen.

c3d174a0 adds actual Instance+graph+window host regression with controlled
ports. Postpush unit-joint-instance-r3 PASS88+Rust. Covers two independent
owners, repeated decode, prefill forward counter at sortedindex1, CPU commit
after MODEL+48CPU fences, expert borrow/clear ordering, PLE sequencing and
unknown CPU completion retaining ownership. R2 unit attempt stopped because
JSON_C_PREFIX was missing; no code failure, r3 restores prepared dependency
prefix. No GPU arithmetic claim. Source grep in offload/image/core found no
SHA implementation remnants. Joint-forward full build#44 now completed and
core-joint-forward-cpu-r1 is running; GPU follows in same wrapper.

Joint-forward CPU r1 PASS. GPU r1 FAIL native-context outer90s readiness
timeout, zero completed CPU layers. Last log after input post shows graph0;
that line is printed only when served changes, so it cannot locate the final
stall. Actual device480247808B local+4MiBvalid+4MiBtexture storage initialized
with116fencedCEcopies. Host peak81760256B, no OOM. Vendor10de and stockhealth
PASS, framework cleaned its owned snapshot. New retry logs Instance/graph/
window transitions and1s heartbeat, native/MODEL counters, CPU/GPU tickets,
live handshake and channel error notifier. Source-pack framework readiness
allows preparation before its full Step's independent90s deadline (180s);
recognizes actual loader/joint errors immediately instead of timeout masking.
Next actual retry remains full graph, no separate backing-only probe.

Diagnostic build retry R3 stopped before CPU/GPU: local variable current
collided with Linux current macro. Renamed phase_state, then immediate push
and postpush gates. Unit-joint-progress-r1 PASS88+Rust before that compile.
R3 compile log /workspaces/core/post-joint-forward-r3.log; no hardware ran.
Active retry R4 uses same frozen inputs and jobs core-joint-forward-{cpu,gpu}-r2.

Joint-forward CPU r2 PASS, canonical build#45 PASS, GPU r2 FAIL own90s Step
deadline. CPU input Op fenced at1.8ms; full graph posted at3.2ms, ticket2.
Native tail remained complement(~233), MODEL0, seq/flag/A/B0, served0;
CPUticket0, no expert read, notifier allzero throughout90s. Thus actual stall
is after GPU publication, not CPU staging. Host peak81801216B, stockhealth
PASS/vendor10de. Raw core-joint-forward-gpu-r2. Snapshot framework cleaned.

Next full graph retry adds a real SYS release after the context prefix, still
before model work; observes QMD hardware fields and the same5MMU BAR fault
registers boot already reads. New m3_gpu_fault_snapshot is read-only: no
acknowledge/reset. This distinguishes blocked context setup, descriptor
fetch/scheduling and memory fault without altering opaque kernels/params.
Source allmaintenance state contains no CWD_SLOT_COUNT write, so do not
invent it. PCAS2 source action7=decrementdependence (native simple roots use9);
source graph dependence counters0/2/3, allgroup63, snapshot hardware counter
equals dependency baseline. Cold scheduling remains a hypothesis, not fixed.

Joint-forward CPU r3 PASS/build#46 PASS; GPU r3 FAIL90s. New context prefix
release remained0, QMD hardware-mutated count0. MMU5words unchanged from
prepublication (00200000:0:e9bc0000:7:00100800; validbit31unset), notifier0.
Host81727488B, stockhealthPASS/vendor10de. No proof any prefix/model command
executed. Raw core-joint-forward-gpu-r3, framework removed owned snapshot.

Found real command address reuse:116CEops occupy7888B atframe.qb; model body
startsqb+4096 and contextprefix justbefore, overlapping the already fetched
CE span. Fenced CE ownership permits retirement but is not GPU command-cache
invalidation. Fix reserves final16KiB of existing64KiB command area for CE,
model+context first48KiB; no new object, source QMD/shader bytes unchanged.
Cache cause remains unconfirmed. Eight disjoint16B SYS context markers now
locate prefix groups without ambiguous reuse: maskbit1class/versions,
2genericwindows,3localbase,4nonthrottled,5validspan,6textures,7CWDrefs,
0finalcacheinvalidate. Full prefix maskff, finalvalue4a434f4e. Next retry
same full graph; no separate backing-only hardware run.

Independent M5 prerequisite completed while full GPU retries run: real Flash
tokenizer input /workspaces/core/flash-tokenizer-r1/image.json. Main producer
serve/image/strata_tokenizer.py (bf01114e/68f38ff3) streams only10,946,733B
GGUF metadata through existing immutable extent reader; no full GGUF or
weight copy. Source actual qwen4exp/gpt2/qwen35, vocab248320/merges247587,
27control+6user tokens, bos248044/endoftext/eos248046/im_end, addBOSfalse.
Correction: diagnostic input248045 is im_start, not BOS. No kernel input
changed. HF tokenizers implements BPE/byte decode, split expression is the
pinned production llama.cpp QWEN35 expression. All source token IDs preserved.

flash-tokenizer-gate-r1.json PASS:12 retained original-worker rendered prompt
IDs exact (including Chinese); actual production C/AOT-Wasm encode and
incremental decode match all12 plus8Unicode/ABI cases. Peak452452352B host,
8GiB per-process virtual limit; no GPU. Reference generation-quality.json is
BF16 and serves ONLY tokenizer IDs, never an IQ3_S numerical oracle. Unit-
flash-tokenizer-r1 PASS89+Rust. Python delimiter enum initialcase fixed in
68f38ff3; real producer and all qualification then pass. Do not select this
input in default single-Qwen image or alias modelkey2. HTTP runtime still
has one owner/encoder pair and needs actual per-model tokenizer ownership.

0e65f241 command-region fix fullbuild#47 completed andCPU r4 PASS; GPU r4
running in post-joint-forward-r6 wrapper. Consume prefix_mask (bit1versions,
2windows,3localbase,4nonthrottle,5validspan,6textures,7CWD,0complete) before
editing. New model/control commands first48KiB and zeroCE last16KiB are
disjoint in same Frame, no opaque shader changes. Wait marker R6.exit.

Joint-forward CPU r4 PASS/build#47 PASS, GPU r4 FAIL. Command regions now
disjoint. Prefix mask7e: actualSYS markers prove class/versions, generic
windows, localbase/nonthrottled, validspan andtextures ALL executed. No7/0,
so FE stalls in64CWD_REF_COUNTER writes, before model graph. QMD HWchange0,
sameMMU info validbitunset; notifier0. Host81702912B, stockhealthPASS/vendor10de.
Raw core-joint-forward-gpu-r4, snapshotcleaned. This replaces earlier broad
GPU/QMD/cache hypotheses with a specific context initialization stall.

Fix preserves inherited device CWD counters during Flash model binding.
Native fixture QMDs already use group63 (launch.rs149:144=63), so source
CUDA context's counter initialization is not mutable model state to replay
after those real Steps. Keep original source metadata for provenance, emit
no0x248 in model prefix. Marker7 now witnesses inherited accounting preserved,
other model storage/context bindings unchanged. Full native/captured paths
remain. Warning for later cross-path work: generic mos_gpu_resume still
replays register-only setups, whose allowlist includes CWD_REF_COUNTER;
its device-counter semantics should be considered if a real handback stalls.
Do not change perfaudit code blindly; current fix addresses observed core
prefix only. NEXT full graph gate post-joint-forward-r7, jobs r5CPU/GPU.

M5 text ownership component DONE (ffeb5cbd/cdc47bdc). New explicit model
API in cpu-text/bridge.h takes caller-owned64B-aligned model metadata; kernel
initialization binds model-owned linear/table RAM regions, no model-count
table. Per-model owner+encoder modules, heaps/tables/guards, vocabulary,
HTTPIDs and decoder state; default wrappers remain compatible. Rust live
Request count prevents close after terminal publication until explicit drop.
Caller must first fence CPU/network users; then module destruction permits
RAM-object retirement. Kernel initialization binding is serialized; later
grow uses the module's descriptor, not global allocation counters.

Current-source standard component build /workspaces/core/text-models-r1 PASS
(host control +kernel text-aot.o); unit-text-models-r1 PASS89+Rust. Existing
http-lifetime.py now qualifies optional real second vocab. ActualQwen0.6B +
twoFlash owners +legacydefault PASS five distinct-vocab cases, scoped sameID1,
terminal close rejection, independent retirement, reinit caller metadata to
the other real vocab, default stillusable. Peak1311551488B host,8GiBVA cap.
Receipt text-models-gate-r1.json. This is HOST C/AOT-Wasm component evidence;
kernel custom-region path and actual GPU/HTTP-network model registration
are not yet qualified. Canonical build/CPU/GPU next include these sources.

Correction to prior GPU inference: inherited-CWD retry build#48/CPU r5 PASS,
GPU r5 FAIL90s, prefix_mask3e (previous7e), no QMD HWchange. Removing CWD
replay did NOT resolve the stop; moving observed stop means a specific CWD
register stall was too strong an attribution. Device-owned counter policy
still stands; command visibility/pipeline ordering needs evidence. Same MMU
snapshot/no validbit, notifier0; host81522688B, stockhealthPASS/vendor10de.
Raw core-joint-forward-gpu-r5, framework snapshotcleaned. Next separate
context configuration into its own actual native Op/fence before any model
publication, page-aligned private command span, final SYS flush enabled.
Keep source model PB/tailflags unchanged and all owning objects through both.

Context binding now posts a separate native GPU Op from the first private
command page, waits its actual final SYS-flushing report release, THEN posts
the original model pushbuffer from the next page. Earlier versions prepended
configuration and model work into one publication. Intermediate markers are
progress only, final context marker now FLUSH_DISABLE=0; original model tail
FLUSH_DISABLE remains untouched.10s context fence,90s actual model deadline.
This makes configuration->model dependency explicit rather than inferring
register completion from partial non-WFI writes within a busy publication.
New canonical gate includes model-owned text APIs; require their final kernel
exports, then CPU/GPU. Kernel custom text-region activation remains later.

Additional real kernel text allocator qualification PASS (test29b425bc):
tests/text-model-memory.c links actual current-source text-aot.o, not host
WABT malloc runtime. Caller-owned linear/table regions for defaultQwen,
explicitQwen andFlash; oldmodule grows in its own region after globalinit
binding changes to another model, invalid overlap rejected, capacitybound
enforced. Realmodel scopedID1, terminal retention, independentclose+caller
free, reinit same metadata toFlash, defaultstillusable. HF IDs independent
compare hello-world:Qwen[14990,1879],Flash[14556,1814]. Receipt
/workspaces/core/kernel-text-regions-r1.json. This upgrades custom-region
adapter evidence to actual kernel-object HOST execution, still NOT ring0
ObjectMemory integration or public HTTPModel2. Source C/AOT algorithm stays
shared; no second runtime implementation or modelcount table.

Post-context-step unit PASS89+Rust; canonical build#49 includes new text
model APIs and required final exports. CPU/GPU r6 pending in
post-joint-forward-r8 wrapper. Original model command bytes/flags unchanged;
configuration alone in its own page-aligned Op with final SYSflush/fence.
Consume CONTEXT_PASS/ERROR and prefixmask, then real forward progress.

Operational cleanup reclaimed~2.87GB of only own terminal PASS unit Cargo
caches after exact origin/main reference and activeprocess checks. All
unit result/log receipts retained. Audit reclaimed-terminal-unit-caches-r1.json.
Disk was53.0GB aftercleanup; keepfloor40GB/root>20%. No modelpack/build
input or foreign output removed.


Independent context Op retry (build49, CPU/GPU r6): unit89+Rust/build/CPU
PASS; GPU fails10s in context before ANY model publication. Prefix3e,
unchanged MMU/no valid fault, notifier0, host81448960B; stockhealthPASS.
Framework removed its owned snapshot. Thus separating configuration alone
did not resolve the failure. Invalid cache command encoding found:
NVCEC0_INVALIDATE_SHADER_CACHES_NO_WFI(0x1698) CONSTANT is bit12=0x1000;
our4 sets reserved bit2. Retained original prefill also emits0x1000.
Correct only this encoding; retain model/source flags, independent context
fence and all operands. Partial non-WFI progress markers do not establish a
specific last failing register. Post-fix full GPU required; no root-cause or
Flash forward/HTTP claim until actual hardware result.


Cache encoding repair b45cc847 advances actual GPU r7: context Op completes
503962ns, prefixff, native tail233, privateMODELcounter5 of expected6.
No first CPU doorbell/layer; forward still times out90s. Build50/unit89/CPU
PASS, stockhealthPASS; memory.json retains sampled hostpeak. Context failure
is resolved, remaining graph progress is separate. No completed Flash request.

Apply quotes157/158: legacy Strata HTTP clients now require completion/count,
report reference request mismatch rate and resident expert reads without
failing; removed positiveTTFT and per-frame magic/ID check. Prompt reference
mismatch is reported. Existing archived exact results retain their boundaries.


Post-policy unit-report-only-r2 fails6 legacy strict-stream expectations in
FrameworkReview.test_native_protocol: parser now accepts streams the old tests
expect to throw. Syntax passes for all6 edited Python scripts. These tests
belong to uefi's policy migration; no new stream check was added. First unit
attempt lacked JSON_C_PREFIX; r2 used prepared tools and reached actual tests.

Next actual Flash retry drops SKED cached QMD state after binding freshly
relocated descriptors (NVCEC0_INVALIDATE_SKED_CACHES0x298 value0) and uses the
same WFI instruction/data/constant invalidation as canonical native launches
(0x21c,0x1011). Prior context used only NO_WFI constant invalidation. Source
work PB/QMD arithmetic/parameters remain unchanged. Scheduler-cache retention
is a hypothesis, not a proven diagnosis. Bounded audit graph-dependency-audit-
r1.json shows empty root decrements first real node withdep2; graph-scheduler-
maintenance-r1.json shows40decode/45prefill roots use PCASdecrement7 and no
scheduler cache initialization within the retained maintenance window.
No extra acceptance/proof assertions in next wrapper: only ordinary unit,
build/CPU/GPU, output count under new policy; disk15GB+job/root20% retained.


Continuing quotes157/158 in actual same-image startup fixtures: expert and
PLE arithmetic/reference CRC differences now print counts/booleans instead
of aborting boot. PLE row-source differences and memory-accounting deltas
are observations; actual in-flight device operations still retain ownership.
Image preparation records all5 fixture CRC matches in build receipt without
rejecting mismatches. No token-stream checks or new gate added. Typed buffer
extents remain required to execute the existing decoder safely.


Policy cleanup through62daa5d0 pushed, canonical build51 PASS. Runtime source
expert/PLE comparisons now observations too; final aggregate source log no
longer prints unconditional source_exact=1. Latest ordinary unit90 has the
same6 legacy test_native_protocol strict-rejection expectations; continue
runtime suites without making those stream checks a run gate. Active wrapper
post-joint-forward-r10, CPU/GPU core-joint-forward-{cpu,gpu}-r8. Disk floor15GB
plus job needs now applies, not earlier40/50GB. root20%/memory admission remain.


R10 stopped beforeGPU: CPU r8 fails old reject-expert-crc negative-boot
expectation, because the new policy correctly reports CRC mismatch and boots
toSERVE_READY. RealPLE mismatch0, samefreebytes. Jobdone retained asFAIL;
ordinaryCPU fixture runs before this negative stage retained. No GPU r8
submitted yet. Tests/image.py old corruption-rejection assertions are uefi's
policy area; do not restore startup fingerprint failures to satisfythem.
Proceed actualGPU r8 with existingbuild51, no redundant CPU/measurement run.
New wrapper post-joint-forward-r11 writes its own exit marker. Lastbadd877c
is source log-only labeling; build51 already compiles functionalreport-only
fixtures. Required legacy test results remain honestFAILuntilmigration.


GPU r8 consumed: build51 context487985ns completes/prefixff, native tail233,
MODEL5/6 and CPUseq0 persist90s. StockhealthPASS/host86515712B. Explicit SKED
and WFI instruction/data/constant invalidation did not advance this stop;
no cache-cause claim. No complete Flash request. Previous CPU r8 legacy
corrupt-CRC rejection failure remains honestFAIL; actual GPU run independent.

Next investigation found capture extraction chooses pre-window setups only
when they contain configuration methods. Earlier standalone PCAS graph
initialization can therefore be absent from the retained setup list. Audit
all source publications before the window, bounded host page references,
without restoring old work or reading expert weights into a host shadow.
Diagnostic full-scheduler-history-r1 output under core, no GPU queued.


Full source history audit r1/r3/r4 completes6715 pre-window publications:
129PCASPREFETCH8,458DECREMENT7,1121INVALIDATE_COPY_SCHEDULE3. These earlier
QMD addresses are NOT the selected window's40 explicit roots; do not claim
its initialization was captured, and do not replay old work. r2 hit an
auxiliary command address outside the selected checkpoint; r3/r4 exclude
unavailable entries, so absence is not proof of absent source initialization.
Bounded outputs full-scheduler-history-r4.json/graph-dependency-audit-r1.json.

Next binding explicitly PREFETCHes only the40 actual PCAS root pointers from
our already relocated work frame. PREFETCH8 loads SKED state without running
kernels/decrementing dependencies; original work still uses7. Context prefix
is250words within its existing256word buffer/page, no new Op/channel/object,
no arithmetic/params/sourcegraph ordering changes. This removes reliance on
source SKED residency; actual full model progress remains to be observed.


While first-forward retry runs, load-driven placement path traced in retained
production source: src/core/expert_cache.cpp ExpertCache::fill_slot675..693
copies the existing packed host expert blob with cudaMemcpyAsync; no separate
CPU->GPU quantization is required on that path. Actual source GPU cache is
allocation311,25107103744bytes,12317 resident expert identities across48layers;
this cache and CPU complement312 are intentionally excluded from the fresh
7.77GB initializer. Thus later placement must own actual cache backing and
its slot offsets, not mark GPU bits against an absent source arena. Slots
are variable-sized (slot4372 offset8958028800 vs1260 offset2613760000), so
never infer offset=slot*one global blobsize. Reuse production per-slot geometry,
copy selected cold expert blobs as Moves, then publish slot table after fences.
This is source-path investigation only; no load-driven GPU placement claimed.

Latest unit-graph-prefetch-r1 PASS on current sharedtree; uefi's00cfa15c removes
obsolete CPU-corruption negative-fixture blocking. R12build/CPU/GPU pending;
no extra oracle/proof gates. Earlier6strictstream/CRC failures remain their
historical receipts, not current unresolved unit failures.


Counter evidence clarification: bounded parse of actual decode work PB finds
inline DATA write to MODELsource8701342396 with value5. Therefore seeing5
proves only this initialization, NOT an executed model QMD or a completed
intermediate graph node. Final expected6 remains absent. Raw small receipt
/workspaces/core/model-counter-initializer-r1.json. First-kernel execution is
still unproven. Rootprefetch candidate build52 and unit bothPASS; CPU/GPU r9
continue in post-joint-forward-r12 with ordinary output-count policy.


GPU r9 consumed:40actualrootprefetch/context3622270ns/prefixff completes;
MODEL5(initializer)/6final andseq0 persist90s. Unit/currentCPU PASS, healthPASS,
memory.json hostpeak recorded. Source ALL1948decodeQMD CWDincr/decr flags0;
no reason to replay sourceCWDcredits. Prefetch didnot advance firstkernel.

Next diagnostic instruments first up-to64dependent-chain QMDs beginning at
actual inline root. Uses otherwise disabled release2, one-word SYS private
reports atsignal+2048+n*4; preserves existingMODELreleases/dependencies/
arithmetic/parameters. Both private descriptor and inline copy patched.
No report becomes an acceptance condition or retirement fence; onlylogsmask.
This distinguishes unexecuted emptyroot from later stalled chains. Fullmodel
suite still the only GPU job; no backing-only/standalone graph test.


R13exit1 consumed: unit-graph-trace-r1 PASS, build fails before CPU/GPU.
Incoming source_emit_legacy_qkv uses __attribute__((noinline)); Linux macro
noinline expands inside the attribute to nested __attribute__, causing
undeclared __noinline__ token. Replace with __attribute__((__noinline__))
only, preserving perfaudit helper behavior. No GPU r10 submitted; restart
same trace candidate after build repair. Actual last hardware result stillr9.


GPU r10 CONSUMED (build53/CPU PASS): trace0xf proves inlineemptyroot plus
threeGPUinputcopies complete; chain4/QMDindex20 notcomplete, no firstCPUlayer.
HealthPASS, host83046400B. ABI/geometry matches IQ4_XS embedding: grid10x1,
block32, regs48, C0size944, args ty23/table140346770063360/row1360/
tokens140395031822336/width2560/output140395031906048. SourceCUDAELF via
retained cuobjdump extraction iq-elf-r1:6args offsets0,8,16,24,32,40;
STACK0/LOCAL0, so no evidence for changing localmemory layout. This is ABI
matching, not binaryidentity. first-chain-programs-r1.json retains details.

Definite missing linked programdata: QMD CB4 table at140347296945920 names
13lookup arrays in sourceallocation26 (2MiB), absent from program, Tensor
andcontrolbackings. C0[0] is a different context pointer: first producer
attempt5536ccf1 incorrectly required equality and selectedNOglobals; artifact
flash-program-globals-r1 is NOTselected. Fixed2b0efb03 derivesCB4targetstorage
independently. Selected flash-program-globals-r2/image.json +programs.bin:
22objects/22aliases46137344bytes (44MiB), globals17+26,283references;
bothglobalbanks2MiB, reported before/after/template byte differences0.
No sourceweight/expert shadow, bounded64KiB copies. Same ProgramObject
loader owns both code and linked data, original fixedGPUaliases retained.

Maininputs ONLYoffload_programs changed, preserving perfaudit fusion default.
Privatejoint-forward-inputs-r2.json keeps original unsplitModel and swaps
programinput only. Rebuildcanonicalcore/build normally once (newsegment7),
then ordinaryunit/CPU/GPU r11. Keeptrace toobservewhethermissinglookup map
actually resolves stop; no completed forward or root-cause successclaim yet.

GPU r11 CONSUMED: first actual Flash FULL48-layer forward PASS and retirement
PASS. Input248045 atposition0, output846,1948actualGPUQMDs,480expertloads,
982272000expertbytes. Lastprogress elapsed6957053996ns, MODEL6, seq48/flag48.
All64private diagnostic chainreports complete. Linkedglobal banks17+26
resolve previous embedding stop; actualfirstGPUkernel nowproven. Build54,
CPU and unit PASS; stockhealthPASS; hostpeak81731584B. This is ONEdecode
Step, not HTTPModel2 or numerical/performance acceptance. OverallGPU suite
FAILED after forward on stale exact component log fingerprint: producer now
prints ple_source_exact but consumer required source_exact. Converted source
andexpert component receipts, inheritedchannel/chain/DMA reference checks
to observations under quotes157/158; no new gate. Suite repair reruns once
against existing canonical build. Next implement reusable Flash provider,
retained per-Instance objects/controls, fullrequest token flow/realtext owner.

Next reusable-forward step: rebuild private QMD dependencies/native tails only
after prior MODEL+native+CPU fences; keep actual Instance/Tensors/KV/programs/
PLEhistory across two consecutive autoregressive positions. Existing same-image
probe now feeds first actual output as next input, no cold model reset/standin.
Frame reconstruction factored for later HTTPprovider use. Hardware continuation
pending; firsttoken r11 proof remains independent. Suite r12 was preparationFAIL
before anyGPU: wrapper omitted existing toolsPATH; its unit omitted JSON_C_PREFIX.
R17 restores both existing env values and runs unit-r2/GPU-r13. No host failure.

Factored actual Flash Step into owner post/poll/retire functions in existing
forward-probe.c, same code exercised by consecutive generation. Context bind
and SKED/cache invalidation now precede EVERY reconstructed descriptor set,
not only first Step; GPU mutates dependency state. Post handles native busy
without dropping ownership; context completion, CPU input, graph publication,
MODEL/native/48CPU fences advance on later polls. No new blocking loop or
acceptance gate. This is the implementation port for the next HTTPprovider,
not yet exported model key2. Both existing GPU paths preserved.

R17 GPU-r13: actualfirstFlashdecode+retirePASS again (248045->846,
48layers/1948QMDs/480expertloads/982272000B); stockhealthPASS, host81776640B.
Suite failed AFTERforward due our result dict duplicate boundary keyword.
R18 build55+CPU-r12PASS at0655c51c; GPU-r14 PREPARATIONfailure beforeGPU:
legacycontextdisk was retired by cleanup. Sourcepack actually boots queued
canonicalImage+ESP and never consumes that olddisk/plan. freeze_context now
takes sourcepack directly from actualqueue owner, omits unused legacydisk
andproducer dependency. Result dict now positionalmapping so observation
boundary overrides packboundary safely. CompletedStep count reported.
R19 uses existing canonicalbuild55 for actualtwoStep validation and fullsuite;
no duplicated kernel build or input copies, no new gate.

Next model-owned text integration: actual Flashtokenizer appended in bounded
chunks to existing kind8 source, no newsegment/Image/profile. Program/control
data extents unchanged, rawsource bytecounts include appended vocabulary.
Selected tokenizer_directory=/workspaces/core/flash-tokenizer-r1 inmain and
privatejoint-forward-inputs-r3 (preservesmain nativecosine Image and private
unsplitImage). Needs normal rebuild once because kind8 changes.
Existing jointprobe now allocates own metadata,1GiBlinear+8MiBtable RAMobjects,
initializes realtext owner/encoder inCPUOp, opens production text Request
hello-world/outputbudget2, takes its actualpromptIDs, forwards prompt then
generated continuation, emits production text events, terminal+drop, closes
and frees alltextregions afterCPUfence. No token/reference/streamformat gate.
This is ring0component/tokenflow, NOT networkHTTPmodel2. New fixedprompt
just drives actual provider buildingblocks; actual128/128HTTP stillpending.
Hardware qualification awaits build/CPU/GPU with inputsr3.

R19 GPU-r15 FULLSUITE PASS dc1e42e4: sameFlashInstance248045->846->198,
two actual1948QMD/48CPUlayer Steps andretirement. Host81465344B.
R20 build56 +CPU-r13PASS dfccbedd; GPU-r16 FULLSUITE PASS cc92510e:
actualmodel-ownedtokenizer19997320B vocab248320, metadata+linear/table
1082130752B RAMobjects, hello-worldprompt[14556,1814], outputs[271,9419]
after3actual48layerforwards. Generated2tokens and371productiontexteventbytes,
terminal/drop/CPUfencedtextretirement andallmodelobjectretirementPASS.
Host81870848B. OneleadingpromptStep predicted11, discardedwhileconsuming
remainingprompt. No numericaloracle used, noFlashnetworkHTTP/performanceclaim.
Allfirstforward/reusableowner/model-ownedtext prerequisites nowhardwarePASS.
Next move exactsameconstructor/Step/retirement into provider callableby
core engineInstance and actualregistrykey2/sharedHTTPperModeltext. Exclusive
devicechannel must be returned betweenSteps, reacquired/rebound beforeeach.

Extracted real Flash provider port serve/offload/model.h: open(dataactivation,
rawborrow), post(token,position), poll(output), text(owner), close. SameImage
bootprobe now calls those exactpublicfunctions, not a second implementation.
Removed global joint_qualification; constructor returns caller-owned context,
including a failed/uncertain partialowner. Caller retains READYdataImage and
rawborrow throughclose; provider owns programs/controls/CPU/text/frame. Text
initialization no longer creates fixedprobeRequest; probeopens its ownRequest
separately. Every completedStep joins MODEL/native/CPU thenreturns exclusive
devicechannel; nextStep reacquires+initializes nativechannel and rebinds
context. This is needed before Rustregistry/HTTP can interleave dense+Flash.
Actualhardware validation pending; previousr15/r16 PASS remainbaseline.

Provider port ordering correction: Imageprogram restore and expertpack share
one diskMove port. Therefore create(programs+metadata) MUST precede binding
expertpack/data activation. Replaced convenienceopen with explicitcreate
andbind READYdata; bootprobe constructs localcallerhandle before raw/data
activation and passes it into sameproviderbind. No singleton restored.
Without this correction a coldprogramrestore whileexpertportbound could
waitforever; previous017 extraction had moved it too late. R21mayhave
compiled earlierport; latestsourceordering must be included in validation.

Imageactivation is now an owned RAMobject with per-Model bank/map arrays,
rawsource borrow, expert-disk binding and dataImage. Publicpost/poll/view/
retire inmodel.h advances existing diskrestore, CPUinitialization, map/MMU
Ops onepoll atatime. Modelcaller createsPrograms first, activation thenREADY,
providerbind next; provider mustclose before Imageactivationretirement.
Bootdriver uses this exactpublicpath; removedstaticdata bank/map arrays.
Acceptedrawrestore cannotretire beforeitsfence; uncertaindataimage retains
metadata/source/port, retirementretries preserveindividualborrow ownership.
No newprofile/segment/runner or referencegate. Next registry context can
own thisactivation+providerpair ratherthan reachinto boot locals. Hardware
qualification pending inR22 withsameprogram/data/tokenizer inputsr3.

R21 GPU-r17 FULLSUITEPASS32705794; R22 build58+CPU-r15PASS70521bc2,
GPU-r18 FULLSUITEPASS1b7a6159. ActualpublicproviderAPI/channelreturned perStep/
same3forwards prompt[14556,1814],generated[271,9419],textretire+allobjectretire.
r18 uses owned Imageactivationmetadata/rawborrows; host83464192B. NoHTTP2.

Next asyncactivationrefactor: Modelcreate startsProgramImage Op, prepare_poll
advances programcopy/maps; bind starts state, bind_poll advancescontrols,
views/frame/device setup, CPUdispatch andtextinitializer. GPUchannelreturned
beforeCPU/textinitialization, so anothermodel canserve whileparse runs.
Bulkprogram/controlcopy andCPU/textwait loops removed fromprovidercalls;
bootdriverdrivessamepost/pollfunctions. Boundedmap/device firstbringup and
close still useexistingfencehelpers. This enables ownerloop activation into
actualengineInstance next, ratherthanblocking loadwhileQwenserves.

R23 build59+CPU-r16PASS c9c72989, GPU-r19 FULLSUITEPASS d86ccb40;
asyncProgram/control/CPUtextactivation andsame3forwards+retirementPASS,
host81764352B. NotHTTPModel2.

New public engineInstance bridge for actualFlash image_key2: imagepost/poll
owns provider+Imageactivation, context-scopedtextaccessor, privatepromptRAM/
handle/request/position,actualT1prefillquantum1/decodepostpoll andretirement.
WeakoffloadImage ports onlyallowexistingabsent-devicecomponent controls to
omitthatImage; serving linksactualprovider. Registry/HTTP adoption stillnext;
existingkey2rejectionunchanged untilactualdescriptor/readycontextwired.
NewRequest resets ownedfreshZEROspans asCPUOp afterpriorfences, neverweights/
rawconstants/expertpack; restoresGPUslotstable fromlivetierafterzeroing.
InitialandresetPLEhistory now[-1,-1], matchingproduction session_zero.
ResetOpacceptedbeforefirstmodelpost, explicitcontextphase retainsWork/prompt
throughCPU+GPU completion. Sourceactual8192contextbounds, singleFlashKVslot
(no pretendB1loopisbatch). Parking notyetimplemented returnsunsupported.
Loadfailures/uncertain partialobjects remainowned bycallercontext; unload
requiresREADY/noRequest andretiesImageunmaps withoutdoubleclosingprovider.
Next wirethisactualCengine into Rustregistry+sharedHTTPperModeltext/namespaces.

Existing bootdriver lifted to public engineInstance ABI: imagepost/poll,
percontexttext/privatepromptreserve, prefill/decode submit/poll, Requestrelease,
modelunload. It now exercises realimage2factory+Requestreset, not direct
privateprovider. Requesttextwire/output lives in ownRAMobject. Oldstatic
translation/live-inputprobe sequencing superseded by actualEngine execution,
not a newrunner/profile/image. Providerstats supplies actualcompletedlayers/
QMD/expert counts; textRequest budget/completion logged. Oldprivateprogress
helpers remainunusedfornow; no newgates orID/textchecks.
SourcePLEhistoryinitial/reset[-1,-1] now active, so outputs maychange;
counts/completionremainacceptance andnumericalreference mismatchesreportonly.
Next RustregistryadoptREADYcontext +publicHTTPperModeltext/Requestnamespace.

Rustregistry can nowadopt aREADY actualFlash enginecontext via
mos_instance_adopt(image2,context,...). Transfer onlyonsuccess; callerkeeps
failedcontext, no globalhandoff. Cfactoryimage_key2/READY mustmatch, then
separateFLASH_ID andactualruntimeownedRAM/VRAM/Requestexpertcapacity form
Imagebounds. Descriptorvocab248320, context8192, actualT1batch1/quantum1;
no Qwenpayloadalias, no digest. Resourcequeries report actualImage/model
ownedbytes plusconservative80entryexpertcapacity+promptRAM. GenericGpu Step
andRequestcore retained, perInstance textaccessor exported. Reload accepts
thatFlashdescriptor onlywithits existingpreparedcontext. Outeradmission
no longerimposes Qwen's promptlimit on anotherImage (coreusesownbounds).
Adoption doesnot switchdefaultservice orregisterunfinishedImage. HTTPowner
stillmust driveactivation/adopt andscopeRequests/text/polling; notwiredyet.

R24/R25 buildfailure beforeCPU/GPU: consolidation removedoldmuslpath,
but retainedcpu-production/musl config.mak skippedconfigure andMakefile
symlink stillnamedretireddependencies. Concurrentfix7e358458 already changed
builderto reconfigurewhenMakefilemissing. Our6ae05409 commit wasDOCS-ONLY:
its scriptedreplace didnotmatchtheirnewcondition, no sourcechange or cache
clean happened. Keeptheirfix; current source centralmusl andfallback configure.
R24unit91PASS; R25unit91PASS atregistrycandidate. Bothbuildfailuresretained.
R26 unit/build/CPU/GPU pipeline evaluatescurrentintegrated fix. Only ifactual
generateddependencies stillfail shouldanyadditionalcache repairbe considered.

R26 completed: unit91 PASS, build60 and CPU-r19 PASS at96341b75,
GPU-r22 fullsuite PASS at67603637, host81440768B. First actual public
engineInstance/reset/privateRequest path executes hello-world prompt2 plus
2generated tokens:3x48layers/1948QMD, generated[271,9419], text and Model
retirement PASS. Registry adoption is compiled but this bootdriver doesnot
call it; HTTP Model2 is still unqualified. Consolidatedmusl rebuild passed.

Owner text worker now carries selected Model through prepare CPUfence and
adopt; event/drop have Model-scoped wrappers. Null retains existing default
ABI. Next sharedHTTP scopes Request IDs/engine calls and drives Flash load.

SharedHTTP prerequisites: atomic batch admission/capacity and ready/budget
now have Instance-scoped ABI, default wrappers retained. Textencoder parses
model/model_id with production serde parser and selects actualModel before
tokenization; missing/unknown Model returns existing error, no payloadalias.
ExplicitIDs use selected tokenizer vocab bound. HTTP routing/scheduler next.
unit-http-scoped-text-r1 PASS91 after82c8fd3c.

HTTP owner now routes production model/model_id to selectedtext/Instance,
uses free globalRequestslots independent of Model-local decoderIDs, scoped
batch/ack/cancel/event/drop, and fair deviceStep serialization at fullfences.
POST /modelos/control/load/Qwen3.8-Flash-Next drives asyncfactory+READYadopt
while defaultQwenserves; matchingunload quiesces/drains/retiresregistryentry.
Loadfailure retainspartialcontext andreportsfailed. /v1/models listsactual
readyFlash; controlstats exposesactivationstate/Instance. Header/bodyread
timeout remains, activegeneration no longerexpiresat30s. BothGPU paths kept.
Hardware/sharedHTTP requests unqualified untilpostpush run.

The existing compiled generator now sends ModelOS model selectors and keys
same-URL ModelOS routes by modelname (stockSGLang route rule unchanged).
Optionalsourcepack http_scene in sameGPUjob runs Qwen128/128 whileFlash
activates, bothmodels128/128, secondwarmFlashRequest2/2 thenFlashunload.
No newVMlauncher/client or profile. ActualFlashtraceprompt retained, missing
IQ3_S reference explicitlynull/mismatchunavailable; completioncounts decide.
This scene is diagnostic, notyetQ3 samples/quietmeasurement orfullQ4.

Sharedclient rawrows now retainexisting firsttoken monotonic timestamp.
Activation-to-first-token uses that absolutehosttime minusloadpost time,
including anywaitbetweenREADYandrequestdispatch; never sumunrelatedTTFT.
Unit-http-two-model-r1 PASS91; buildR27 stillwaitingserializedadmission.

HTTP followup: resetfairnesscursor when itsFlashInstanceis destroyed, so
nextQwenStep neverlooks upretiredID. Finalproductiondetokenization replaces
textwithcomplete decode withoutprefixmismatchfailure. Scene waitsforactual
Qwenadmissionbeforeload, reportsQwenliveatload (observation, nogate).
NoSHA operations remainin core/offload/image search.

Compatibility: existing ModelOS perf manifests use served_model=perf as
transportlabel. Compiledclient leavesselectorabsent for thatlegacydefault;
explicitQwen/Flash selectors stillsent. No inventedthirdModel/perf payload.
R27build nowadmitted andAOTcompiling latestowner/text; R28 waitsitsCPUthen
soleGPU-r23 withsharedHTTPscene. R28unit91PASS beforethissmallclientfix.

Current sharedHTTP validation: build61 PASS and final unit91 PASS at518b3989
(includesallownfunctionalchanges through e470b3cb). Freshunitreceipt:
/workspaces/core/unit-http-scene-r2/result.json. An attempted rerun into
existingunit-http-scene-r1 failed at protocol directory creation (not code);
thatresult.json wasoverwrittenfailed, so citeR2 forfinalunit evidence.
R27wrapper /workspaces/core/post-joint-forward-r27.{log,exit} nowwaitsCPU-r20.
R28wrapper /workspaces/core/post-joint-forward-r28.{log,exit}, PID2369743,
then submitssoleGPU-r23 using /workspaces/core/http-two-model-gpu-r1.json.
Scene staysinsideexisting sourcepackVM andsharedcompiledgenerator. Wait
R28exit; inspect many_model_http andnative-context/many-model/* plusparent
done. Notyetclaim128/128FlashHTTP, warmreset, activationoverlap orM5done.

Next afterthisactualresult: diagnosefirstfailureorrecordcounts/mismatchdata;
then load-drivenexpertplacement andretained/restoringFlashparkingSteps,
Q3/Q4 and6/9/11. Defaultdrain/unload stillusesglobaladmitted/done totals
(textanddefaultcontrolcompatibility), so scopeitbeforeclaimingindependent
perModelmanagement whileanotherModel hasliveRequests. SixLinuxbranches
alreadyarchived/removed, donotrepeat. NoadditionalGPUjobqueued.

R28 consumed: CPU-r20 PASS518b3989, GPU-r23 FAIL08a1ac92 beforeFlash
HTTPheaders, notGPUarithmetic. Flashactualactivation+Rustregistryadopt
completed in35464340172ns whileQwenlive=1. Qwen128/128 completed during
activation andagainalongsideFlash; latterreference mismatch0. Flashstream
0tokens/curl56/HTTP0. Host81526784B, stockCUDAhealthPASS. WarmFlashRequest
andunloadsceneneverreached. Raw native-context/many-model/{done,both-models-128,
qwen-during-activation} plusobservedJSONL underjobcore-joint-forward-gpu-r23.

Hostactualcurrent C/AOT-Wasm repro ofsamefailedFlashbody provesimage=2,
prepare540B/128tokens succeeds, owneradopt returns-7. Rootcause: adoption
stillhardcodeddefaultQwen151936 bound despiteModel-scopedtokenizer. Use
selectedtokenizer vocabsize there, matchingearlierpreparefix. Reproreceipt
/workspaces/core/http-r23-text-repro.json. Errorlog onfailedtextadoption
nowrecordsInstance/status ratherthansilentconnectiondrop. Notyetqualified
postfix; rerunactualbodywithrebuiltAOT, thenoneGPUscene.

Defaultmodel drain/park/unload completion nowusesdefaultInstance live
accounting (whichretainsRequests throughterminalnetworkrelease), rather
thanglobal allModeladmitted/done totals. AnotherModel cancontinueserving
whiledefaultdrains; serializedtexthelper stillfencedbeforeImage teardown.
No additionalcontrolgate ortransport. Includednextpostpush CPU/GPUrun.

Flashcontrolstats nowincludes actualregistry liveRequest andcompletedStep
counters; existing sceneclient samples them every5s whilecompiledclient
runs, undernative-context/many-model/progress.jsonl. This distinguishes a
workinglongcoldexpertprefill (nooutputuntil128T1Steps) fromstalledOps, with
no newdeadline/gate orper-tokenstreamvalidation. IncludedR29 build/run.

R29 validation running PID2392953: unit-http-vocab-r1 PASS91; samecore/build
code-only inputsjoint-forward-inputs-r3 currentlyAOTcompiling. Thenactual
failedbodyhostrepro writeshttp-r24-text-repro.json, CPU-r21, soleGPU-r24
withsamehttp-two-model-gpu-r1 config. Wrappermarker
/workspaces/core/post-joint-forward-r29.exit. NootherownGPU queued.

Placement investigationfornextstep (noimplementationclaim): production
ProgramImage banks areRAM-mapped, notVRAM. CurrentFlashdevicefootprintis
mostlyshared execution scratch, retainedafterModelclose. Do not invent44MiB
VRAMprogramsavings. Dispatcher alreadyderivesvariable slot_offsets from
liveresidency gpu_va-cache_base, allowingrealpartialexpertcache; current
metadata marksallCPU/disk andGPUslots-1. Newhotexpertbacking mustuse
mos_role_vram_alloc fromexplicitreservedpool, copyactualpackedblob through
Move/MMUfences andonlythenpublishslot. Neverassumeoriginal25.1GiBcache
spanisphysicalfreeVRAM orrestorewholepacktohostRAM. Postfencepromotionmust
retainitsownExpertObjects beyondper-layer expert_set_clear.
Flashparking currentlyEOPNOTSUPP. A futurecoldparkcanretainregistryidentity/
enginecontext whileunmappingimmutabledata andretireprovider, thenactual
factoryloadthrough existingemptybatchplacementStep onactivate. This needs
polledretirement (joint_close stillblockingboundedfencehelpers) andactual
footprintreporting; do not relabelunloadasprovenRAMparking.

R29 consumed: unit91/build62/CPU-r21 PASS462b93fa. Hostfailedbodyrepro
nowprepare540/adopt540, selectedFlash128-token wire accepted. GPU-r24 FAIL
ebb75b3b: Flash HTTP200 andactualregistrycompletedSteps0->1->2->3->4, then
curl56 at30.009879903s beforefirstoutput (128T1prefill stillinprogress).
Qwen128completed duringactivation andagainalongsideFlash, mismatch0;
activation34.573945127s withQwenlive1; host82993152B, stockhealthPASS.
No GPUfault/panic; warmFlash/unloadnotreached. Progress7samples/30s in
jobnative-context/many-model/progress.jsonl provesforwardprogress.
Rootcause remainingnetworkidle timeout: serve/net/src/lib.rs socket
set_timeout(Some30s). Removeit; existingownerHEAD/BODY30s bound stays,
activeRequest lifetime followsStep/transportfences. No newtimeout/gate.

AddedactualFlashprovider close_poll, no newruntimeharness: ownerretainsCPU
textdestructorticket, free textregions afterfence, dispatchdestructorCPUOp,
frameunmap/MMUfence, polledcontrol/programretire andfinalarena/ownermetadata
free. Oneboundedphaseperpoll; uncertainfailure retainsowner/tickets. Caller
keepshandle until1 (freed), errorsstayowned. Oldblockingclose wrapper drives
samepollABI, preservingexistingboot/unloadcallers. This isneededforparking
Step integration; noFlashparkingclaimyet. Hardwareclosequalificationpending.

Polledclose followup: closingblocksnewStep/reset/textborrow andstatscannot
readalreadyretiredviews. Workerstop nowitsownphase, neverrepeatedwhenframe
unmaptemporarilybusy. Supersededblockingtext-retire helpersremoved; old
publicblockingclose onlydrivesnewpollstate. No claimedasyncparkingyet.

CengineFlashplacement nowusesexistingemptybatch Step ABI: drainedcoldpark
pollsproviderCPU/MMUretirement anddataImageunmap, freesimmutableRAMbacking/
rawsource/diskbinding, retainsenginecontext+RustInstance/Imageidentity. Load
phase5isparked; actualactivationpostcreatesProgramsfirst thenexisting
imagepoll restoresData/CPU/text, placementfence returnsREADY. Step ticket
scoped/stalechecked; allpending/uncertainownersretained. Fullyparkedcontext
canunloadwithoutfakeproviderclose. Deviceexecution scratch stillretained
globally. This iscolddiskparking, NOT RAM-preservingparking orVRAMsavings
claim. HTTPcontrolsnotwiredyet; postpushvalidationpending.

SharedHTTP /park/Flash quiesces/drainsactualRequests thenexistingRustpark
Step; ownerpollsplacementtoRetained. /load/Flash activatesexistingInstance
fromRetained throughRestoring/READY; statsreportsactualregistrystate,
noadmissionwhileparked/restoring. SamecoldparkStep emptiesRAMmodelobjects,
GPUdeviceexecution scratch staysshared. Optionalcold_park inexistingscene
recordsobjectbytesbefore/retained/restored, Qwen128duringrestore andactual
Flash2/2afterrestore, thenunload. No extraVMprofile/client/gate. Pending
postpush unit/build/CPU/GPU; R30basicHTTPjob remainsfirstnetworkfixrun.

Currentpostpush validation: unit-flash-cold-park-r1 PASS91 after9795b397.
R30 PID2419149 unit-http-prefill-idle-r1 PASS91; buildsamecore/build waiting
serializedmemoryadmission behindotherlaneGPUguest, so itwillreadcurrent
source afteradmission (includespolledclose/coldplacement/HTTPcontrols).
ThenCPU-r22 andsoleGPU-r25 basic128/128sharedHTTPscene. Waitmarker
/workspaces/core/post-joint-forward-r30.exit; donotstartsecondownGPU.

AfterR25result: ifbasic128completes, optionalcold_park=true insameexisting
http_scene configexercisesnewcoldpark/restore. Samecompiledgenerator; can
useFlash2/2 forthisnewlifecyclequalification (initial128pairalreadymeasured),
Qwen128duringactivation/restore, warmFlash2/2thenactualunload. Recordraw
case shapes, realInstanceID before/after, RAM/VRAMobjectcounts andsource
readcounters; no impliedRAM-preservingpark orGPUcacheplacement. Reuse
currentbuildifitalreadycontains9795b397; otherwiseupdateonecore/build.
No coldfactoryreloadfromfullydestroyedInstance implemented, onlyretained
coldpark/activate; load-drivenexpertGPUplacement stillnext.

R30 consumed: build63/CPU-r22 PASS721991e5. GPU-r25 at5864059a interrupted
bySIGTERM, notcompleted. Logsrecordno sender/reason, memorywatchdog no
over-budgeterror (host85258240B). ActualsharedHTTPFlashprogress136Steps
over840s atlastsample, requeststilllive; no finalFlashoutputcountreceipt.
Qwen128duringactivationcompleted/mismatch0. No healthreceiptlocatedat
job/health/health.json, donotclaimcurrentGPUhealthfromthisinterruption.
Originalsnapshot cleanedbyframework. Rawjob/many-model/progress preserved.

Readengineering.md/quote162. Firstcleanup removescorpus-shaped1024prompt/
128output limits andduplicatevocabrefusal fromtrustedtokenizerwire. JSON
inputIDs mustfitwireu32; bufferlength/capacitychecks stay. ActualImage
embedding/context bounds remaininInstance admission (singlemodel/device
capacity boundary). No numericreferencegate. Modelnames/factsinserverand
engine stillmigratingintoImage; no claimengineeringcleanupcomplete.

Engineering/firstImagefactsstep: immutable modeldescription(name/context/
vocab) nowemittedinbuildoutput fromactualtokenizerImage+captureconfig,
returnedbyprovider andownedbyengineInstance. Reserve/submit/descriptorbounds
andRequestmemorybudget readit; removedengine8192/248320 literals. Single
Work portstillT1physicaladapterarity. Tensor/graphsourcegenerators no longer
refusebyModelname orcaptureinitiallabel; nativeImage no hardcodedrotary40960
or arbitraryweight/programbyteceilings, retainingactualextentbounds.
HTTP/Rustmodelnames/IDs andotherlayerfactsstilltorefactor, no complete
engineeringmigrationclaim. No newlygeneratedsourcefile committed.

HTTPunload nowcomposesdrainedplacementStep beforefinalmetadataretire.
This avoids treatingpolledImageunmap pending asfatalEngine::unload error:
actualModelRAM/CPU/MMUclosure finishes throughparkStep, thenalreadyRetained
enginecontextretires synchronously. SameSteps/tickets, no busy-errorignore
or newlifecycleflag. Failurereportsstage/Instance/status. Hardwarepending.

Engineering: movedsharedModel lifecycle scene outofruntime offload into
tests/model_lifecycle.py; existingGPUjob hook/frozen-source list updated.
This isthesamecompiledclient/VMframework, no copiedimplementation or new
runner. Productionprovider/probesseparation andgenericcatalogrouting still
remain; keepcurrentfactsboundarypartial.

Clarification:8523acd1 onlyaddedmetadatafailurelog/documentation; spacing
preventedtheplacementbranchreplace. Followupactualsourcechange nowposts
parkStep atDrainedbeforefinalretire. Bothalreadyonmain; no unpushedwork.

Engineering: removedunusedQwen-shapedportableFPengine serve/qwen.h and
qwen_fp.c, plusitsonlylegacyhostdriver/check_host script. No canonical
build/CLI/test callerusedthem; productionnative/captured andoffloadCPU
kernelsunchanged. TheirhistoricalimplementationremainsinGit, no duplicate
archivecopy. Unit-image-description-r1 PASS93 after4d8c4dd2 changes.
R31build/CPU-r23/GPU-r26 pipeline running; includescold_park inexisting
scene and fullinitial128pair. No hardwareacceptanceclaimyet.

Engineeringerrorreporting: fencedtextprepare/adopt failure nowreturns
HTTP400 JSONwithstage/status/Instance andlogswhatfailed. Dropsonlyits
unadmittedModel-localdecoderIDs afterCPUfence, nolongerresetsconnection
silently. Addsno newrefusal; actualexistingerror getsaresponse. Other
admission/deviceerrorpaths stillneedgeneralperInstance reporting/recovery.

Deleteduncalled joint_progress device/QMDdebugsnapshot helper fromprovider;
oldGPUcontextinvestigationisanswered. No launch/Modelcountersemanticschanged.
Remainingper-QMDdebugwrites andbootprobe stillneedremoval/separation after
currentfullHTTPqualification; do not mistake themforproductionModellogic.

R31 buildfailedbeforeCPU/GPU: ImageRequest-memory migration concatenated
#endifreturn0 inprovider. Correctedpreprocessornewline. Unit93passedbut
didnotcompilethisImageTU; noCPU-r23/GPU-r26 submitted. Recordedfailure
/workspaces/core/post-joint-forward-r31.log. R32willrebuildsamecore/build
andrunCPU-r24/GPU-r27 withactual128pair+coldpark, notclaimR31hardware.

ImagefactsAPI namedmos_offload_image_describe: metadata belongs toImage,
notliveModel, so no unusedModelargument orhistoricalenginename innewAPI.
Generateddescriptor symboloffload_image_description; olddescribeentry
removed, no compatibilitycopy. Contextownsitscopythroughlifecycle.

Finalcurrentvalidation chain R33 PID2522322: unit-image-api-r1 PASS93
afterImageAPInamingchange, thenfreshsamecore/build, CPU-r25, soleGPU-r28
withhttp-cold-park-gpu-r1 (full128pair+warm/coldpark/restore/unload).
Wait /workspaces/core/post-joint-forward-r33.exit. R32ownedbuildwasstopped
beforeCPU/GPU becausegeneratedheaderpredatedAPIrename, nohandpatch of
generatedoutput; reasonpost-joint-forward-r32-cancel.txt. Thisisnotan
externalGPUfailure. R31failedsyntaxbeforeCPU/GPU; R32noGPUsubmitted.
Do notmistakeunusedGPU-r26/r27 numbersfororphanedjobs.

Engineeringremaining: server/textselectorstillhaveModelnamesandtwoModel
controlglobals; kerneladapter/identitydispatch notcatalogdriven; provider
48/512 geometry andbootprobe mixedwithruntime stillneedImage/architecture
separation. Removeadhocchecks inobjects/kernel/expert-set withactual
physicalownershipbounds preserved. Do notreplaceidentitydispatch witha
catchallnativepayload (wouldaliasdifferentmodels). NeedgenericImagecatalog/
providerOps routing, no newModel-special-cases. Readengineering.md every
resumeuntilmigrationdone. M5load-drivenGPUexpertplacement stillopen.

R33 consumed: unit93PASS, buildfailed on old production dispatch-builder path
during tool migration; no CPU-r25/GPU-r28 submitted. Current main has
ca9d2db3/78014ca0 migrated callers/cache fix. R34 rebuilds currenttree
then CPU-r26 and soleGPU-r29, fullinitial128pair+coldpark scene.

Expert-set removesfixed80IDroutearray/refusal. PlansdistinctIDs inactual
caller-admittedentries, preservingorderedloads, duplicatehits, fullroute
validationbeforemutation andfencedretirement. Plannedmetadata ownsnoObject;
failedallocationcanretireitwithoutfreeingafakeID. Provider/Instance other
geometryliteralsstillremain. Hostregressionuses96routeIDs/twoExperts and
lateinvalidID toexercisecapacity/atomicplan, notanewacceptancegate.

OffloadInstance nowreads layer/expertcounts fromitsboundtierImage for
allocationIDs, residencybytes/slotcapacity, CPUwindowlayers andexpertIDs.
Deleted48/512shape-refusal; realmetadata/slotstorage andu32allocationABI
boundsremain. Existingtwoownerhosttest nowusesdifferent48x512and3x7
Images ratherthantwoidenticalshapes. Providerstorage/CPUtop-kstillpending,
so thisisnotgenericarchitectureacceptance.

Imagegeometryunit-r1 exposed graph_start stillrefusingnon48layerImages.
Removedthatmodel-shaperefusal andduplicaterowchecks; window_start already
validatesitsactualoperands/ABI. Unit-r1failedonehosttest, nohardwareclaim.
Expert-route-storageunit-r1 precedingit PASS94. Freshcombinedunit-r2next.

Removeduncalledimplicit-budget engineReserveAPI/native-offload128budget
branches. Onlybudget-bearingRequestadmission remainsforactualModels; CPU
suiteoperandhelperprivate, slotboundfromitsactualstorage. NopublicABI
callerusedremovedentry. No additionaltest/gate introduced.

Providerstorage nowcomesfromactualImageinitial/residency/formatarrays;
Expertrouteentrycapacity emittedfromactualmappedIDTensorbytes. Removed
provider48/512/80storagefacts; bindingreadsImageexperts. SourceLayerbinding
readsexpertaxisfromTensorcatalog andusesactualfirst/lastentryvalidation;
u32descriptorwidth/typedsourceextentchecksremain. Legacybootprobesother
literalsanddispatchtop-k/tokenaritystilltoseparate/migrate.

R34 build64/CPU-r26 PASS at8d61988a. SoleGPU-r29 snapshotisfixed and
queued; fullFlash/Qwen128pair+coldpark/restore/unload. Itsbinary predates
42d6/17ce/5307/1374/f9bb Imagecapacitycleanup; donotattributeGPUresultto
thosechanges. Three cleanupunits PASS94; providerfollowupunit/buildnext.
Freshsamecore/build build-only pipeline proceedswhileGPUqueued/running;
CPU/GPUfornewcleanupwillbesubmittedonlyafterconsumingR29result.

R29 consumedFAIL: activation31.651875991s besideQwenlive1; Qwen128complete/
mismatch0. Then ownerGPUsteperrorbeforeFlashcompletedStep; statsHTTPtimeout.
NoFlash128receipt/coldpark/restore. Hostpeak82583552B, noOOMwatchdogerror;
frameworksnapshotcleaned. Healthguest failedunusedtools.pathsimport before
CUDAexecuted, vendor10de: unavailablehealthverdict, notprovenGPUfailure.
Deletedunusedguestimport (hostmodulepathconfigurationunchanged). Provider
storageunit-r1 PASS94, build65 PASS, stillrequiresnewCPU/GPUchecks.

ActualStepfailures nowreport originalCengine status/image/post-or-poll,
plusownerInstance/status/stage beforeexistingquarantine. No addedrefusal,
retry ordiagnosticmode; successfulpost/pollunchanged. PriorR29lostthis
information; freshbuild/singleGPUretryneededtoidentifythefailingport.

CurrentR35 PID2585683 unit-step-errors-r1 PASS95; rebuilding samecore/build
thenCPU-r27 andsoleGPU-r30 full128pair+coldpark config. Endmarker
/workspaces/core/post-joint-forward-r35.exit. R29healthscriptunusedimport
wasfixedcd488da0: its ModuleNotFoundError happenedbeforeCUDA, noactualCUDA
healthverdict;10devendor. No hostrecoveryactiontakenorclaimed. Current
Cengine/ownererrorlogs37c059e8 willpreservewhichInstance/port failed.
Top-k10/sourcegeometrygenerator andoneprovider-memoryloop48 remainknown
engineeringwork; doafterfreshbuild/snapshot, no mixed-generationbinary.

R35 consumed: unit95/build66/CPU-r27 PASS; GPU-r30 BLOCKED beforeguest/
snapshot by /workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT. Thatmarker
explicitlycitesr29/native-context stockhealth; retainedhealth/eval-boot.log
showsunusedtools.pathsimportfailedbeforeCUDA, fixedcd488da0. Currentvendor
10de; nofreshCUDAhealthverdict. Didnotremove/bypassmarker orreboothost.
Coordinator musthealth-requalify andresolve marker; core.blocked namesit.
Then reuseCPU-qualifiedbuild66 forsoleGPU-r31 (not submitted),samefull
128pair+coldpark scene. Runtimefunctional37c059e8; CPUframeworkceefce15.

CoordinatorstockCUDAhealth-r1 PASS/vendor10de, oldr29setup markerremoved.
SoleGPU-r31 queued fromCPU-qualifiedbuild66, nootherownGPU.
Image roleID Tensor geometry nowprovides routeTopK toInstance/window/CPU
dispatch, replacingtop10refusal andfixed80selected-IDstack. Caller-owned
selectionstorage hasactualcapacity; Instance validates realrow*topKbounds.
Providerstorage/memoryestimate useactualImage arrays. Buildproducerlayer
coverage derivesfromcapturebindings, not48. RemainingCPU/PLEarity/facts
stillpending; no genericarchitectureacceptanceclaim. R31binarypredates
thisroutingmetadatachange; newunit/build/CPU/GPUchecksrequiredafterpush.

RoutinghosttesttwoImages nowdifferinwidth10vs2 aswellas48x512vs3x7,
assertingactualInstancewidth arrivesatCPUdispatch/inputplanning. Producer
noarbitrarycomparisonbetweenplanallocatedcapacity andIDTensorcapacity;
actualplanarrayviewextents stillvalidated andruntimechecksroutecount fits
planstorage. Positive tokenextentvalidatedbeforetopKdivision.

Current: soleGPU-r31 RUNNING fromCPU-qualifiedbuild66 aftercoordinator
stockhealth-r1PASS/vendor10de/markerremoved. Unit-image-routing-r2 PASS95
after7f16caa6 (r1failedunnecessaryplan/IDcapacitycomparison, nowremoved).
Independent post-image-routing-build-r1 PID2610990 runsunitthenfreshsame
core/build, waitinghostadmission asneeded; NO secondGPU/CPUqueuedthere.
WaitGPUjob/done.json, consumeoriginalStepstatusfrom37c059e8 errorlogs.
Image-routing change requireslaterCPU/GPUonnewbuild, notcoveredbyr31.

R31FAIL consumed: Image2poll-117, ownerInstance2poll-5 beforefirstFlash
completedStep; activation32.063038752s, Qwen128complete/mismatch0; stock
CUDAhealthPASS, hostpeak87588864B. No fullFlash/coldpark/restore result.
Rootownershipdefect intext.c: independentrole_acquire_worker canlease
CPU1 retainedwhileoffloadCPUportassumesCPU1exclusive. Textprepare nowposts
existingmos_offload_coordinator CPUOp; busy returnswithoutownership, same
fencedticketpollbeforeadopt/drop. Removesbespokehelperrole/idlepath and
unusedworkerdeclaration. Logicaltextfailures remainresults afterCPUfence;
unknowncoordinatorfence retainscontext andreportsstatus/ticket. No new
queue/core orfallback. TopKunit95/build67 PASS separately; freshcombined
unit/build/CPU/GPUqualificationnext. No hardwarefixclaimuntilactualrun.

R36 currentPID2645702: unit-shared-text-port-r1 PASS97, samecore/build
rebuild thenCPU-r28 andsoleGPU-r32. Wrapperwritesallordinaryexits to
/workspaces/core/post-joint-forward-r36.exit. No secondownGPU. Newshared
textCPUport fixesconfirmedresourceleasecollision insource; R31specific
failurecause remains hardwarehypothesisuntilthisretry. BothGPUpathskeep.

R36 COMPLETE: unit97/build68/CPU-r28/FULLGPU-r32 PASS binarycf961130,
framework26f69682. ActualsharedHTTP Flash128/128 AND Qwen128/128 finish;
warmFlash2/2, coldpark/restore sameInstance2, Qwen128duringrestore, Flash2/2
afterrestore andunloadfinish. ActivationReady32.279343121s; activationto
firstFlashHTTPtoken744.858756868s (T1prefill/competition included). Flash
requestTTFT712.361842105s/completion1417.974792506s; Qwencohostcompletion
706.860131853s, so nointeractiveSLO/performanceclaim. Flashnumericreference
absent, mismatchunknown; Qwenreferenceexact. Coldparkreturns9569691416RAM
Objectbytes/423objects, VRAMdelta0; restoresactualcounts/bytes.
Shareddevicescratch/systemobjectsretained; noabsoluteparkedModelcost or
RAM-preservingparkclaim. Hostpeak82870272B. Q3/Q4diagnosticrowsrecorded;
M5load-drivenexpertplacement remainsopen, thencanonicalQ3/Q4/6/9/11.

Nextplacementstep: InstanceExpertObjects retainedacrosslayers/Steps; routed
hitsreuseRAM, missesreplacecoldunborrowedLRUentries. Wholeincomingroute
validatedandallhitsprotectedbeforevictimchoice; replacementkeepsoldObject
ID/bytesuntilfencedfreeinpoll. ModelclosefirstpolledcacheObjectretirement,
thenCPUdispatchdestructor. CapacityfromactualtopK*ImageLayers forcurrent
single-tokenport; worstbackingchargedtoModelbudget, notephemeralRequest.
Thisisload-driven disk/RAMplacementfoundation, NOT GPUexpertplacement
completion. Existingtests exerciseLRUacrosslayers, latehitprotection,
unique-capacityfailureunchanged andretirement; hardwarepending.

Expert-residencyunit-r1 PASS97 after5825a0ce. ActualhosttestLRUloads4/
hits3/evictions2 acrosslayers, fullincoming-routehitsprotected, another
Instanceisolated. StartsR37 freshsamecore/build thenCPU-r29/GPU-r33 with
full128pair+coldpark; no newgate/runner. Existing16wordModelstats lacks
publiccachehitfield; do notclaimhardwarecachehit/readreductionbefore
evidence. FutureGPUpromotionmustrespectrealVRAM/Objectmetadata capacity
andmove/MMUfences. CurrentkernelObjectslots4096, mappedobjects512;
RAMcache480slots (actualtopK10*48layers), not3840. Cacheworstbacking
chargedtoModel, selectedinputbufferremainsactual80IDTensorextent.

R37FULLPASS: build69/CPU-r29/GPU-r33 after5825a0ce. Both128/128 andall
warm/coldpark/restore/unload complete. SameInstance2; 10551987992RAMbytes/
903Objects retired onpark (480moreExpertObjects thanr32), restoredcounts.
ActivationReady35.595323312s, tofirstFlashHTTPtoken573.228520952s; Flash
TTFT537.427425964s/completion1069.316465878s. Differentdiagnosticruns,
noisolatedcache-speedup ratio. Flashnumericreferenceabsent/Qwenexact.
GPUExpertplacementstillopen. Nextbudgetdependency exposesallocatorfree
RAM/VRAM through SAMEcontrolstats/free_bytes, actualreservedphysicalpools
only (notBAR/VAspan), no newchecks/gates/secondcounter implementation.

Sharedlifecycleclient nowpreservesprovidedFlashreferences instead of
unconditionallydiscardingthem. Samecompiledclient mismatch-only behavior,
noadditionalgate. Currentshortcapacityscene usesactualr33warm2/2 output
as explicitlylabelled priorModelOSCPU-pathreference (notindependentStrata
oracle); sourcefixedpath/5825a0ce. Sourceattributioncarriedinreceipt.
ThispreparesGPUplacement comparisonusingexistingreferencecontract.

Reference scope: warm/afterrestorechangeinputshape/text to2/2, so they
doNOTinheritinitialFlashcase references/source. Initialcase callerreferences
arepreserved; shortwarmcases withouttheir ownoracle remainunknown.
