# ModelOS todo

The coordinator acts as the lanes' advisor. It sets each lane's goal and ordered todo here, and it is the only one who edits this file. The operator's words (quote 244): "尽可能不需要向你申请和协调, 你要给他们准备好 todo … 你作为 advisor, 去 steer 和管理他们, 给他们设置目标和 todo … 多个的话让他们自己想办法协商".

- Lanes work down their list without asking the coordinator.
- When a lane finishes an item, it takes the next one and says so in its `cont.md`.
- The rules are only the operator's own: `AGENTS.md`, `docs/user-instruction.md`, and the shared Workspace rules. The shared rules sit in `/workspaces/.agent-state/codex/AGENTS.md`, which links to `workspace-rules.md`.
- Among the shared rules, "Batch, then confirm once" (quote 243) means:
  - finish every piece, checking each one only on what it touches;
  - run the full measurement once at the end;
  - dry-run every job before you submit it.

## Quote 377: all ten steps, done by the coordinator (17:49 UTC 11-21)
The goal: one activation path as a Step; the small duplicates (clock, puts, `MAX_CACHE_CHUNKS`); every policy channel a table; the owner choosing prefill or window per Step; park through `Move` and `Commit` with the tiers in one place; one disk read path; diagnostics in their place; dependency direction; page faults and access counters restored and wired; `training.rs` and `cpu_layer.rs` wired. Done so far: the clock and `puts` (`cb458af5`), every policy channel (`644bd73c`, `fb514586`, `3691ca30`). Order of the rest, small to large: `MAX_CACHE_CHUNKS`; the disk read paths; prefill or window per Step; `training.rs` and `cpu_layer.rs`; faults and access counters; diagnostics; dependency direction; park and the tiers; the activation path. Host tests at each commit; boots stay held (quote 370) and the verification run of `docs/design-status.md` part 12 checks the whole.

State at 21:00 UTC: done `e1c398bf` (`MAX_CACHE_CHUNKS`), `37504a8e` (one source disk), `e93193f7` (prefill or window per Step), `e8fd8cdf` (`training.rs`, `cpu_layer.rs`), `bf6c5631` (faults, access counters), `eb77aa8b` (diagnostics), `c274951e` (dependency direction), `082be663` (park as `Move`s, prefix medium in one file), `de96bf11` (resident Experts a tier), `a9d80ff5` (the body's loads one Step). Step 10's remainder, in order: (i) the GPU stages join the activation Step: one channel device for the whole activation (the `Mover`, which also forwards a stage's prepared `Op::Gpu`), Upload's piece copies as `Op::Move` nodes each after its load's node, then Code, Resources and Acceptance as nodes after Upload's, the Step sealed after Acceptance; (ii) one pipeline for first activation and wake: `lifecycle.rs`'s second copy of Upload, Code, Resources and Acceptance goes, and a parked or evicted Image wakes through the same stages, which also removes its eight `is_native` branches; (iii) the 27B prompt checkpoints as `Commit` into a VRAM shadow and one batched `Move` on a copy engine (part 5).
Done since: `a9d80ff5` (the body's loads one Step), `efc1c872` (a native Upload's piece copies as `Move`s in that Step, the channel's copy engine `gpu/device/mover.rs` the device after the disks), `a197eb3b` (a native body with no Upload seals its own Step). Code joined in `ffa12709`. How it joined (Resources and Acceptance follow the same way): `image/modules/upload.rs` `Prepared::node` is already "one upload Op for the SAME owner-built activation Step", and `Prepared::finish` accepts any Step whose id equals the key's `bindings` once that whole Step is `Complete`; so Code's key takes the body Step's id, its node is the last before the Step seals, the `Mover` forwards a stage's prepared `Op::Gpu` (hold the `Submission`, `prepare` it on the inner `GpuDevice` when the node posts), Upload stops releasing the channel and Code releases it after `finish` (the body hands its Step to `finish` before dropping it), Code reads queue, handle, compute and depth from Upload instead of a `Taken`, and `Code::poll` takes the body for a joined native Code (both callers: the owner's `native_code` and `lifecycle.rs`'s wake). Resources and Acceptance follow the same way (their copies as `Move`s, their command Program as a forwarded `Op::Gpu`).
Refined at 22:00 UTC: Resources starts only after Code finished (it needs `Code::model` and `uploaded`), and `Prepared::finish` waits for the whole Step, so Resources and Acceptance can join only once `finish` checks Code's own node: fenced (`Step::completed_node`) and the Step not failed or quarantined. Then Resources' initial copy and Acceptance's command Program append after Code's node, the Step seals after Acceptance, and the Instance's activation proof (`PreparedBinding::step`, the `&dyn ActivationStep` the engine binds with) is that one Step, retired after the bind. A graph Image follows: its cache fill reads as body-style `Move` nodes and its cache upload as copy-engine `Move`s.

State at 23:40 UTC: step 10 done. `bb247ba5` Resources' initial copy is a node of the activation Step and the Step is the activation's proof; Acceptance posts no Step. `d11c4b90` a graph Image's cache fill reads, chunk and bank copies, Code and Resources join the same Step. `64f14495` a wake runs the owner's stages over what the park retained, joined to one Step; `lifecycle.rs` keeps park and retirement. Step 9's remainder: `4075c918` a prompt checkpoint commits into a VRAM shadow and the copy engine moves it to RAM. Since: `6321753f` one park for both Image kinds; `abc93ca6` a shadowed checkpoint's commands in the Store's mapped arena, its RAM frame mapped off the Request's path. Then: `198aa951` the shadows a ring mapped once, and every policy lets the owner pick the prefill round; `2a131bb7` the copy probe at GPU attach decides whether the checkpoints move on the copy context. Left: the facts only the GPU gives (part 12: G2's prefill fence, the probe's answer), and no scene measured (quote 370).

## Quote 376: the key scenes against their hardware ceilings (16:27 UTC 11-21)
"要确保几个要顶着硬件上限来做." The ceilings, the baselines and what keeps each key scene off its ceiling are part 11 of `docs/design-status.md`. The coordinator's order after the design steps already listed: (1) step 4, the prefill Program per Step's shape, which needs its round to fence; (2) the RAM tier's chunks GPU-mapped again so the `probe` Join reads them; (3) the activation's stages after the disk read overlapped (first part, `f0babd42`: every stage each pass, one call a map); (4) the 27B's per-step overhead and its time to the first token at B16 (first part, `19ae4fd5`: a Step answers at its compute fence); (5) the 27B's prompt checkpoints as one batched Move. Each is checked in the one verification run that follows the design work (quote 370).

## Dispatch after quote 336 (10:35 UTC on 11-17)
The operator: "你让 codex / omp 也看看在里面能不能干啥. 给他们持续性几天的大任务, 免得你用完了停下来了. 让 omp 统筹 codex 或者自己做. 恢复omp集群定时任务".

- The STOP files of `flash` (omp) and `codex` are moved aside (`STOP-quote333-20261116`), so the cluster keeper (`agent-duties/modelos-lane-keeper`, every 10 minutes) starts both loops again.
- Both lanes start fresh sessions with tasks that last days: `ws/flash/brief.md` and `ws/codex/brief.md`. Their briefs and notes before this are kept as `brief-until-20261117.md` and `cont-until-20261117.md`. Neither writes STOP because a list is done.
- The omp lane leads. It steers `codex` through `ws/codex/resume-msg.md`, or it does the work itself, and it may move an item between the two with one line of reason in COORDINATION.md.
- The coordinator keeps developing. When it has written nothing in `ws/coordinator/` and in this file for three hours, its open items pass to the omp lane (its brief says how), and they come back when it writes again.

The open design gaps (quote 335: the function complete and matching `docs/design.md`):

| | Gap | Who |
|---|---|---|
| G1 | Several Requests in one Program (design piece B): a slot window runs one row of each Request, each in its own state slot | coordinator, done (item 13) |
| G2 | Prompts through Strata's prefill Program in chunks: the Image has no prefill Program; capture it (with `STRATA_VERIFY_DEVICE_PLAN=1`, for G4), add it as a template kind | omp, first (since 10:46) |
| G3 | The Expert bank across VRAM and RAM: the cache in VRAM after Code has a channel; a RAM tier keeps missed blobs | omp (from quotes 341 and 342; its open part: parking moves the VRAM chunks down) |
| G4 | Device-side planning for layers whose routed Experts are all resident (Strata's `device_plan_`, E-6). Its kernels exist only in a window captured with `STRATA_VERIFY_DEVICE_PLAN=1`, so it comes with G2's recapture | omp, with G2 capture (quotes 341 and 342) |
| G5 | M5 and M6: one `Body` reads every declared part; the native builder emits banks; `graph_body.rs`, `graph_loads.rs`, the `flash_body` stage and the second `ImageFormat` kind go | omp, second |
| G6 | Qwen3.8-27B NVFP4 as a native model: number 5 against SGLang and vLLM on the same checkpoint | codex |
| G7 | Flash numbers 6 and 7 against Strata, and Strata with vLLM | after G1 to G4 |
| G8 | **Done at 14:05 UTC on 11-18 (`3ecbfaa2`, `35c5e2a0`).** Device semaphores in place of the window's spin-wait kernels at every CPU rendezvous (design: "Device semaphores replace spin kernels at every rendezvous"; review 06 UTC item 12) A window's launch whose first argument is the Live `flag`, `flag_a` or `flag_b` (Strata's `wait_flag_ge_kernel(flag, value)`, 144 a window-8 round) is a `Sequence::wait_external` on that flag and value: the run closes, the pushbuffer acquires its completion and then the flag, and a new root starts. The launch right before a host rendezvous stays one (the meet publishes through it). `co28`: 1,981 launches and 3,213 push words a round instead of 2,125 and 45, the GPU window 16 to 18 ms, the first token 1.887 s after a park and 6.57 s cold, every pick equal to `co24`'s | coordinator, after G4 |
| G9 | **Part one done, its cause corrected (14:17 UTC on 11-18).** The window's cost was not its scheduling words (SKED invalidates, membar scope and task chasing measured within 3% in `co5` to `co7`) but its code: the program banks were mapped in place from RAM, GPU-uncached, so every launch fetched its code across PCIe; in VRAM since `20bd6a0c` the window is 16 ms a round instead of 150 ("G9: the window's code in VRAM"). The stray `ymiss` writes were the CPU share's board race (`8a1ce4ce`), not the GPU. Part two, the captured dependencies instead of one serial chain: the capture's critical path is 1,559 of `window-8`'s 2,093 QMDs, G8's device waits cut the window into runs of about 13 launches, and Strata's prefill is itself a serial stream (no root in `prefill-505`), so it waits behind G2 | omp, only if measured worthwhile after G2 (quotes 341 and 342) |

## After the 03 and 09 UTC audits and the 00 and 06 UTC reviews on 11-17 (11:35 UTC)
Audits `detour-2026-11-17T03.md` and `detour-2026-11-17T09.md`, reviews `review-2026-11-17T00.md` and `review-2026-11-17T06.md`. The coordinator checked each finding against the jobs, commits and tree (quote 320).

- **03 F1, the Expert tiers not begun and "end to end" without MoE: verified at 03:38; done since.** The RAM cache (03:49), the CPU share of misses (04:26), the PLE gather (04:51), the first plausible token (05:25), the cache in VRAM and the RAM tier (item 14).
- **03 F2, the C reference unread: verified.** No commit since 23:00 on 11-16 cites `/workspaces/tmp/c-reference-2026-11-14/serve/offload/` (`git log --format=%B | grep -c` gives 0). From now on each remaining Flash piece starts by reading its C counterpart, as reference only (quote 292): `prefill.c` for G2, `model.c` 917 to 942 for G9, `cpu-runtime.c` for the CPU share.
- **03 F3: verified, all three.** One AP: the CPU share on every worker core is in the tree, uncommitted. `r103`: the 128-token prompt's first token in 13.9 s cold (single core `r101` 22.1 s) and 11.9 s after a park (12.0 s), but its cold run's picks differ from the single core's in 4 of 16 rounds while its warm run's agree, so it stays uncommitted until that is explained (`r104` repeats it). The serial chain and the progress write after every launch: G9.
- **09 F1, Flash two orders of magnitude slower: verified, with one correction.** `r83`'s 94.9 s from `ROLE_NATIVE_CATALOGUE exhausted` to `ROLE_IMAGE park_begin` covers one run of the 128-token prompt, not two: the park begins after round 16 (`serial=0x10`). So the first token was about 95 s, not 47 s. `r100` (the same three-model boot) recorded 97.1 s. With the cache in VRAM and the RAM tier on 0.6B and Flash: 22.1 s cold and 12.0 s after a park (`r101`; Strata 186.47 ms). Its four remedies: the draft decode is committed (`7acb874f`); the walk on every AP is item 15; the VRAM cache is item 14; one `t=` a round is the coordinator's next small step. Batched Expert reads with a deeper queue stay open: `WeightReader` has one read in flight (G5's `graph_body.rs`).
- **09 F2, no boot gave Flash a cache: verified; done.** `kernels/capture/image/inputs-qwen3-0.6b-and-flash.json` (item 14). The 20-vCPU guest of `plan.md` for Flash-alone boots is the coordinator's next small step, so the CPU share is measured on the plan's cores.
- **09 F3, one person working and 27B idle for 8.7 h: verified; done by quote 336** (Codex on G6 since 10:40).
- **Review 06 UTC:** its counts checked on the tree (`graph_body.rs` 1,796 lines, `ImageFormat::{Native, Graph}` at `image/mod.rs` 656). The G3 placement of item 14 lives in the graph-only residency stage, against this file's rule "No graph-only part is added"; it moves with G5. Its cleanup steps:
  - Step 1, Flash's composition path (about 4,877 lines, no runtime caller): recorded as kept under quote 137 "两种路径应该都要支持" (design.md:60, engineering.md:89), then deleted on 11-18 by `ca28cb4a` and `6acae745` after the coordinator's 14:31 order loosened it to "wired or deleted" (the coordinator's error, 01 UTC on 11-19 below). Flash's composition producer is a function the design names. Quote 346 (01:25 UTC on 11-19): "可以 recover 代码, 从 git 里面": the code returns from Git now, as a new commit that restores the files from `ca28cb4a^` and `6acae745^` and builds at HEAD; wiring it as `FlashSlot`'s second producer follows.
  - Steps 2 and 4, the merge and one tier and one disk reader: the omp lane's G5. The Expert cache (`graph_body.rs` 150 to 170 and its fill), its VRAM placement (item 14) and `WeightReader` move into `os/memory`'s tiers and `os/disk`, and the reader gets more than one read in flight.
  - Steps 3, 5, 7, 8, the `eval`/`tools`/`bench`/`tests` part of 11, and 12's `busy_ns`, `observe` and preemption: the omp lane after G5.
  - Step 6's `models/` side and step 9's Flash constants (`ple.rs`, `walk.rs` `MAX_MISSES`/`MAX_ROWS` from `plan.cap`): coordinator. Step 10 and the `image`/`models`/`kernels` part of 11: Codex after G6, or omp if it moves them.
  - Step 12's rendezvous: G8.
- **Operator's words (kind 1: 0; kind 2: 1; kind 3: 2; kind 4: 0):**
  - Kind 2, quotes 301, 303 and 323 (one omp and one Codex): kept, a fourth time. Quote 336, "让 omp 统筹 codex 或者自己做", speaks of one omp and its Codex.
  - Kind 3, `user-instruction.md` 652 locked the design whole, where `AGENTS.md` 18 and 19 lock its thesis and claims and leave details to Claude (191, 37): 652 now says the same as `AGENTS.md`.
  - Kind 3, quote 179 is only "建这张表"; "reviewed hourly, report-only" are not his words. The proposal he answered is not on record (`search_session_transcripts` finds no session with "建这张表"), so the line stays and says which words are the coordinator's. The table had not been updated since 23:41 on 11-16; rows 6 and 7 are now.

## After the 03 UTC audit on 11-18 (04:57 UTC)
Audit `detour-2026-11-18T03.md`; the 15 and 21 UTC audits and the 18 and 00 UTC reviews on 11-17 did not run: the Claude account's weekly limit (`You've hit your weekly limit`, reset 01:00 UTC on 11-18), the same limit that stopped the coordinator from 12:44 UTC on 11-17. Each finding checked against the jobs, commits and tree (quote 320).

- **F1, the coordinator stopped and the takeover clause was not used: verified.** The omp lane chose not to commit the coordinator's work in progress at 00:50 (`ws/flash/cont.md`), then did at 03:45 (`696f4b24`, `2465db27`), which is what the clause asks. The clause stands as written: three hours with nothing new in `ws/coordinator/` and in this file is a stopped coordinator, and its uncommitted Flash work is committed as it stood.
- **F2, G9 before G2's consumer: verified.** A warm 8-row round spends 155 to 164 ms in the GPU window (`gpu_us`, `r112` to `r135`) for 2,125 launches; `prefill-512` has 165,528 QMDs, so on the serial chain one chunk would cost seconds. G9 is first, and its first part also removes the stray writes above.
- **F3, Codex out of quota until 2026-11-21 18:17 UTC, its loop retrying every 20 s, and `qwen35-native-progress-r1` unread: verified.** `ws-agent-loop.sh` now treats a turn refused for an account limit as a failed turn and backs off 600 s (the codex loop was restarted between turns on the new script). Until Codex is back, G6's next step is the omp lane's: read `qwen35-native-progress-r1`'s release trace (which root and which QMD the first 27B request stops at) and write it into COORDINATION.md for Codex.
- **Kind 4, quote 336 "免得你用完了停下来了": verified for 00:50 to 03:45; resolved by the 03:45 commits.** Kind 3 (179) as before: the line says which words are the coordinator's; the table is updated now.
- **Disk, 03:42 UTC on 11-18:** g485's root reached 89% (kubelet evicts near 90%). A capture had re-prepared the Strata pack under `/workspaces/models` at 16:34 on 11-17 as another variant (Q4_0 PLE, no CJK draft; the shipped pack is `/local-nvme`'s, IQ4_NL PLE with the CJK draft), and G2's probe Image `cold-w8-prefill-r9` was built from it. The coordinator deleted that derived copy (`fstrim` returned 99 GiB; root 84%) and pointed the two activation experiments that named it at the local NVMe copy (`e47a0a49`). G2's capture is redone against the `/local-nvme` pack.

## F4: the weight reads on every queue (13:50 UTC on 11-18)
The omp lane found why Flash's weight reads were one at a time (COORDINATION.md, 13:45 and its 14:20 correction): the reader had one bounce and one pending read, its `DiskDevice` holds one Move until it drains, and the `ExtentQueue` under it holds one read. The weight source disk negotiates four virtio queues, so `f3c62213` brings up one device a queue (`LANES` = 4, each an `ExtentQueue` over the same extents; lane 0 serves the body's own loads), gives the reader a bounce, a plan and a Step a lane with a tag returned when a read lands, and has `serve` put an Expert's parts on every free lane (PLE rows and the probe one at a time, one raw row buffer). `DiskDevice` and `ExtentQueue` are unchanged.

- `co24`, `co25`: the first token **6.22 and 6.45 s cold** (10.64 to 10.74 in `co17`, `co18`; round 0's fills 1.57 to 1.61 s against 2.69, round 1's 0.47 against 1.15) and **1.87 to 1.89 s after a park** (2.09); every pick equal to `co17`'s, the first token 279.
- Open: the body's own load still runs on lane 0 (17.56 GB in 15.2 s at boot); its Steps can spread over the lanes the same way.

## The CPU share: an Expert's tokens together (13:24 UTC on 11-18)
A warm 8-row round was 120 to 140 ms: the CPU share 77 to 101 ms (`compute_us`), the GPU window 16, the fills 12 to 16, the plan 1.4, 6 between rounds (`co15`). Fifteen helpers on the 20-vCPU guest (`co16`, mode `graph-image-strata-offload`) left the CPU share where it was, so it was not short of cores: `compute` ran `Kernel::Expert` once a routed pair (`Rows { first: token, count: 1 }`), so an Expert serving k tokens read its 2.66 MB blob k times and the kernels' 8-token batch never ran. `e5d7acec` gathers an Expert's routed tokens into consecutive scratch rows and runs them in one call, as Strata's CPU worker gathers its tokens.

- `co17`, `co18`: the CPU share 52 to 65 ms a warm round, the round 86 to 100 ms; the first token **2.09 s** after a park and 10.64 to 10.74 s cold.
- The picks are the same in both boots and differ from `r101`'s at 6 of 256 positions (41, 67, 127, 169, 195, 255): with more than one token the gate projection runs the batched kernel (`iq_gate`) instead of `iq_gate_one`, as Strata's does. The first output token is now **279, Strata's own** (`eval/strata/reference-c1.json`; ours had been 321, 0.058 above 279 in `r51`'s logits). `co17` is the reference for the picks from here.
- **The share over PCIe, measured at 13:35 UTC (`91ba259a`, off since `5f54337d`).** The RAM tier's given chunks are the cache chunks' staging copies, which the GPU maps, so `give` keeps each chunk's GPU address, and with `GPU_SHARE` eighths the walk fills before it publishes the plan and hands that share of the misses whose slot the GPU maps to the GPU as groups like hits, at the slot's GPU address. Read in place, a blob costs the GPU far more than the CPU workers: 4 of 8 (`co19`, `co20`, about 723 misses a round on the GPU) made the GPU window 110 to 123 ms a round and the first token 3.70 s after a park; 1 of 8 (`co22`) 2.32 s, against 2.09 with none (`co17`, `co23`). That is about 19 GB/s for the GPU's in-place reads against about 53 GB/s for the CPU workers over the same RAM. The share pays once a copy engine moves its blobs to VRAM first (a Move of the design's memory item, not a kernel's in-place read); the mechanism stays, `GPU_SHARE` 0.
- Picks with the share on differ between the two requests of one boot (321, then 279): the GPU's and the CPU's Expert kernels round differently, and which misses the GPU takes depends on the tier's state.

## Number 6 and 7 at 20:15 UTC on 11-20 (verified from guest logs)
- **Number 6:** on one Request a Step the window path now finishes prefill and starts decoding: `…1795204201914451467` gives the first output tokens (13 and 1), 112 rounds fenced at 0.37 s a round, and the scene's 45 s ends it. Every prompt round runs 4 rows because `bounds.prefill_quantum` takes the Image header's `rows=4`. The 5 of 5 run (`4ca8f338`) ran its prompt rounds at `template=1 rows=8` and used no prefill template (templates 0, 1, 2: 117, 20, 427 rounds); omp's cont.md 19:56Z says it used the 505-row prefill round, which its own log contradicts. **Order (omp):** find when prompt rounds became capped at the header's 4 rows since `4ca8f338` (`git log -S prefill_quantum 4ca8f338..HEAD`), restore the 8-row prompt rounds the 5 of 5 run had, then number 6's one- and four-client runs; correct cont.md 19:56Z.
- **Number 7:** omp started it with `PREFILL_PROMPTS = true`, whose round does not fence yet; `flash-qwen-strata` ended on the scene client and `flash-qwen-lru` on `POST /modelos/control/policy/2/lru` answering 404. **Order (omp):** number 7 runs on the window path; the per-model policy switch (strata, lru) is function the scene needs: add the control endpoint, then both scenes once.

## Quote 375: no lanes; the coordinator does the work itself (15:38 UTC on 11-21)
"接下来不要 lane. 你自己做. 不要 codex". This replaces quote 372's arrangement. No lane runs: omp is off (`ws/flash/STOP`), the Codex lane is off (`ws/codex/STOP`; its local Codex process and waker stopped; no restart at the cluster login's return). The coordinator (Claude) makes the design match the operator's words and reorganizes the code itself, one commit a step, host unit tests only, every measurement stopped until this file says the design matches (quote 370). The order of work is the ten steps listed under quote 372 below.

## Quote 373: the 6-hourly audits paused (15:34 UTC on 11-21)
"暂停停掉所有 6小时的审计, 对所有工作都是, 去提醒其他 lane". The detour audit loop (`AUDIT/audit-loop.sh`) and the architecture review loop (`REVIEW/review-loop.sh`) carry STOP files and their processes are stopped; the coordinator's 6-hourly audit check is deleted. The Codex lane is told.

## Quote 372: one lane, Codex, working continuously (15:33 UTC on 11-21)
"不需要 omp 干活. 也不需要多个 lane? 是不是一个 workspace 里面 codex 一直做就好?". Taken as: one lane. The omp lane is off (`ws/flash/STOP`, after its current turn). The Codex lane does all the work continuously: the design made to match the operator's words and the code reorganized (quotes 370, 371), with every test still stopped until this file says the design matches. It runs on the local Windows Codex until the cluster login returns at 18:17 UTC today, then in the Workspace loop (`ws/codex`). The coordinator sets its order here and in `ws/codex/resume-msg.md`, checks its commits, and reports the full design and its gaps every hour.

## Quotes 370 and 371: stop every test; the coordinator makes the design match; mature kernels; clean code (15:30 UTC on 11-21)
"停掉所有测试, 你来做, codex 只负责一些和你无关的部分, 去确保设计完全符合我说的, 做好之前不要测量. 每小时定时任务都需要汇报完整的当前设计以及和设计的差异. 不要在功能正确上面花太多时间?" and "确保 kernel 是成熟的 kernel 吧? 除了 kernel 以外的推理引擎很复杂吗??? 你是不是代码太混乱, 需要整理?"
- **Done at 15:30:** every running test stopped (Codex's `bench-headline-azure6-sleep2-r3`, by exact pids); no lane starts a boot, bench, job or measurement until the coordinator writes in this section that the design matches.
- **Coordinator:** the design check and the code that makes the system match the operator's words (design.md, story.md, the quotes), with the code reorganized as it goes: the engine outside the kernels is small (the operator: "除了 kernel 以外的推理引擎很复杂吗"), and every GPU kernel is a mature production kernel (captured from SGLang, vLLM or Strata, or a vendor library), never one of ours (quote 205). The hourly report gives the full current design and every gap from it.
- **Codex, only parts apart from the coordinator's:** code with no run: 27B's MTP draft-step binding in `models/src/qwen3_5`, and number 1's baseline launchers in `eval/` (vLLM sleep, CRIU), each committed with no boot.
- **omp:** no code and no boots; reading work the coordinator names in COORDINATION.md.
- 06b9f0b4 (Flash scheduling back to `4ca8f338`'s rule) stays committed; it is unmeasured.

## Quote 366: the coordinator does the work (15:19 UTC on 11-21)
"那么你在干嘛????? 你来做???". From now the coordinator (Claude, this session) develops in the Workspace itself, as after quote 333: first Flash's decode defect (streams repeat while picks equal the reference, `2100fbf4` and earlier), then number 6 and 7 with text. Codex keeps its own code: the VRAM cache placement that changes round 6's picks (first), the number 1 baselines, 27B. The omp lane assists (quote 362's "omp 辅助"): it writes no Flash runtime code while the coordinator does, and takes reading and measurement work the coordinator names in COORDINATION.md. One writer a file.

## After the 09 UTC audit and the 12 UTC review on 11-21 (15:18 UTC)
Audit `detour-2026-11-21T09.md` and review `review-2026-11-21T12.md` (copied to modelos-control). The coordinator's laptop slept from about 09:45 to 15:11 UTC; the local Codex lane stopped with it. The gateway's `local-large` answers 500 ("Cannot connect to host glm53-flash.models.svc.cluster.local:8000", measured 15:20 UTC), so the omp lane's turns since 08:49 crawl and end at the hour with no commit (the kprog coordinator owns the gateway change and was told).
- **F1 (verified, picks read from the guest logs):** up to `2100fbf4` (`…1795244497913631680`, 07:04) every round's `picks`/`picks_hi` equals the reference `…1795132715328585839` (`4ca8f338`), and the streams still repeat: that is the decode defect (ids and frontier). From `d28e3383` (`bench-flash-cache-standard-r2`, 08:05) on, round 6 differs (`picks_hi=c8ee03ed121d418e` against `c8ee024f121d418e`), then rounds 7 and 8 (`79150a85…`, `010817b8…`), the same in r2 to r5: a second defect, numeric, that came with the VRAM expert cache commits (`61175859`, `d937f743`, `0d76a3f7`). The coordinator's 08:45 premise ("picks byte-identical round for round") holds for `2100fbf4` and earlier only, and the 08:13 "text partly back" is withdrawn. **Order (Codex), first:** the reference scene once with the cache placed at the fixed stride (or with no VRAM cache) at HEAD, rounds 1 to 0x14's picks against the reference; then fix the placement that changes them. **Order (omp):** the decode defect as before, judged at a build whose picks equal the reference's.
- **F2 (verified):** the decode defect is about 37 hours old and is chased one hypothesis a boot; only 9 of 36 Flash jobs since 03:40 reached a round. Each Flash run reads rounds 1 to 0x14's picks against the reference from its own log before anything else (a lane habit, no gate).
- **F3 (verified):** Codex's sleep baselines r1 and r2 failed at readiness; the waker stopped with the laptop at 09:03. Codex lane restarted at 15:2x; it moves to the Workspace loop when the cluster login returns at 18:17 UTC.
- **Review 12 UTC (verified at HEAD):** 0 of 18 cleanup steps fully landed, about 650 lines net added: a second multi-queue disk read path, a third clock function, two replay clients in `eval`, counters written into `memory/tier.rs`, expert cache code growing in `os/image`, `is_native()` 17 to 20. These follow the two Flash defects.

## Flash residency and text at 08:14 UTC on 11-21 (verified from `bench-flash-cache-standard-r2`, `d28e3383`)
- **Residency (Codex, `61175859`, `d937f743`, `0d76a3f7`):** the VRAM expert cache streams through one RAM stage and is sized after the boot's other residents: `ROLE_GRAPH_CACHE_VRAM chunks=0x21 of=0x25` (20.9 GiB, 33 of 37 chunks), all 12,317 resident slots loaded by blob size, 416 rounds fenced, no refusal; reads a round 157 (442 at `4ca8f338`). Fill a round is still 176.5 ms against 3.26 ms at `4ca8f338`: Codex times one replacement fill next.
- **Text (corrected 15:18 UTC on 11-21 after the 09 UTC audit: this reading is withdrawn; the streams changed because the numbers changed, below):** sg5-2 " a few ways to phrase these questions, depending o" and sg5-3 "0%\n\n| Topic | Subtopic | Status |" follow `4ca8f338`'s streams, with 15 and 71 distinct ids; sg5-1 "Based on on on on", sg5-4 "HereHereHere", sg5-0 "<think><think>". No number 6 or 7 count until every stream reads as text; omp's frontier work continues.

## After the 03 UTC audit and the 00 UTC review on 11-21 (06:47 UTC)
Audit `detour-2026-11-21T03.md` and review `review-2026-11-21T00.md` (copied to modelos-control). The coordinator's laptop slept from about 22:45 to 06:39 UTC; the local Codex lane stopped with it (its last turn ended on "Reconnecting... waiting for network").
- **F1 (verified): Flash has produced coherent text once in the Rust system, at `4ca8f338` (`…1795132715328585839`, 23:58 on 11-19: 4 of 5 streams with 41 to 96 distinct ids, "This is a common issue when connecting Hasura GraphQL Engine").** Since then every run is token 0 or a repeat: the best overnight run (`…1795226941680969811`) reads "This is is is is is is", " a few ways to phrase phrase phrase", "# Compleassistantassistantassistant" (2 to 5 distinct ids in 128). omp's cont.md 00:06Z ("the 5-of-5 run used a different mechanism entirely; the window path never made text") read job `…1794517242956435530`, which is commit `37669019` of 11-12 (the C system); the reference is `…1795132715328585839`, whose log has only `ROLE_GRAPH_*` lines. The first build after `4ca8f338` that touched Flash's runtime is `a94a6eaa` (00:09 on 11-20): the Image header's `rows` became `round_rows()` instead of `self.live.max_tokens` (8). The current symptom (first tokens right, then one token repeated) also points at decode's position or frontier not advancing (the 20:52 to 21:12 "Answer a decode row ... at the frontier" commits). **Order (omp), first and alone:** correct cont.md 00:06Z and the "real text" lines of 01:02Z to 02:35Z; `rows` back to `self.live.max_tokens` as a forward change and one run of `4ca8f338`'s scene (`inputs-flash-prefill.json`, one client), judged by its streams' text against `…1795132715328585839`; if text does not return, forward changes per suspect commit (the decode-row answer commits next), one run each. Numbers 6 and 7 report no completion counts and G2 waits until text is back.
- **F2 (verified):** the two `POOL_RESERVE` runs (`…1795224233808632297` 2 GiB, `…1795226941680969811` 1 GiB) have the same tier lines and the same fill (586 and 588 ms median), so "1 GiB cuts fill 3x" came from one log line; launches a round are equal to `4ca8f338`'s (about 2,400) while the fence interval is 3x and fill per read 17x, so "the round is launch overhead, G2 is the throughput fix" does not hold. **Order (omp), after F1:** time `victim()`, the disk wait and the copy inside fill once (26 µs a read at `4ca8f338`, about 440 µs now); correct cont.md 02:16Z and 02:44Z to 02:50Z. Each performance conclusion compares with `4ca8f338`'s run on launches, fence interval, fill per read and compute.
- **F3 (verified):** the local Codex lane and the coordinator were silent from about 22:00 to 06:39 (laptop asleep); Codex left 8 files open in the shared tree (`models/src/qwen3_5/{checkpoint,compile,metadata,state}.rs`, `tests/qwen35_*`, +212/-32). The cluster login (yusen356) returns at 18:17 UTC today; the Codex lane moves back to the Workspace loop then. **Now:** the local Codex lane restarts; its first item is its open files (finish and commit, or save to `ws/codex/wip-*.diff` and put them back to HEAD).
- **Other (verified):** every job directory's `bzImage` is one inode (28708080, 278 links, rewritten at 06:35), so `4ca8f338`'s recorded kernel is gone; ordered at 16:37 on 11-20, not done. **Order (omp), with F1:** the job records its own kernel (a copy or a new file renamed into place), never a link the next build rewrites. HEAD's os lib tests do not compile: `os/gpu/program/sequence.rs:919` passes `&packet` where `packet()` now takes `&mut [u32]` (omp's G2 change); omp fixes it.
- **Review 00 UTC (verified at HEAD):** 0 of 17 cleanup steps landed; the new `lru` path bypasses the policy table, and `os/gpu` gained a capture-address literal and three Flash names. These wait behind F1 for omp; Codex's steps 1 and 5 behind its residency item.

## After the 21 UTC audit on 11-20 (21:55 UTC)
Audit `detour-2026-11-20T21.md` (copied to modelos-control `audits/`), checked against the job records and code it cites.
- **Outputs (coordinator, verified):** number 7's "10 of 10" (`bench-flash-qwen-strata-1795209181726303529`) is degenerate too: Flash's five streams are token 0 at 108 to 128 of 128 positions, and the streams labelled Qwen3-0.6B are degenerate too. **Corrected at 07:42 UTC on 11-21 (Codex, `8670bce3`, verified in the client change):** ModelOS picks an Instance by the `/generate/<Instance>` path, and the JSON model name only labels a request, so every request of that run, the 0.6B-labelled ones included, went to the registry head (Flash); the run shows no corruption of the native model. The client now routes each logical model to its enumerated Instance; omp's `2c768a86` premise (the body's model field selects) is withdrawn. **omp leads, Codex checks the native side:** what the coexisting Flash rounds overwrite (shared buffers, state, KV) between `4ca8f338` and HEAD; no number 6 or 7 counts until outputs are text again.
- **F1 (verified in the guest logs, `ROLE_GRAPH_CACHE_VRAM chunks=0x17 of=0x17`; code path as the audit cites):** the VRAM expert cache is sized by RAM staging (`body.rs` fills each chunk in RAM first and stops at `free < bytes + CACHE_RESERVE`), so about 52% of the 24,576-expert bank is resident and fill takes 88% of a round; design.md:75 "The Expert bank is resident across VRAM and RAM from activation", quote 53 "专家放在内存和 gpu 里面". **Codex, first:** VRAM cache chunks filled through a reused RAM staging buffer (or DMA straight to VRAM) and placed by VRAM free minus reserve; then slots sized by each blob (1.51 to 2.66 MB) instead of a fixed 2.66 MB.
- **F2 (numbers verified by the audit, cause inferred):** per-read fill 26 µs at `4ca8f338` against 557 µs now at the same residency. **Codex:** time `victim()`, the disk wait and the copy inside fill once; if `victim()`'s three-pass random sampling over 6,912 slots is it, a free list or clock per class.
- **F3 (verified):** r14's one completing 0.6B copy ran at 4.4 to 5.0 s a token (alone 1.77 to 2.72 ms); Flash had no VRAM cache in number 1; the six-process resident baseline cannot start by arithmetic (r1 to r3 refused). **omp:** from r14's guest log, what 0.6B's native rounds wait on (Flash's graph rounds, activation, owner pass), no new boot. **Codex:** number 1's documented baselines on the same trace, vLLM sleep and CRIU (plan.md:64); the resident baseline stays as its refusal record.
- **Other (verified):** number 6's scene boots Qwen3-0.6B beside Flash (`inputs-flash-prefill.json` `native_models`) and takes its parts from a probe directory; **omp:** Flash alone means no native model, parts from the canonical model disk. 27B: B16 first token 577.8 against SGLang's 152.2 ms; **Codex** splits B16's first token once between MTP steps. `results/index.jsonl` held 129 uncommitted result lines (quote 288): committed by the coordinator now.

## Number 6's "5 of 5" on HEAD is degenerate output (21:53 UTC on 11-20, verified from `requests-observed.jsonl`)
`bench-flash-sharegpt-1client-1795211047533183114` (`985bd61e`) completes 5 of 5 with 640 tokens (TTFT 26.0 to 55.2 s, TPOT 100.7 to 346.6 ms), but four of its five streams are token id 0 at all 128 positions ("!!!!") and the fifth is 109 of 128 zeros. The 5 of 5 run at `4ca8f338` produced text on four of five (sg5-1 to sg5-4: "This is a common issue when connecting Hasura GraphQL Engine", ...), with only sg5-0 degenerate. omp's cont.md 21:46Z records "number 6, final on HEAD: 1 client 5 of 5". **Not a number 6 receipt:** the model's outputs are broken (quotes 343, 345: function first); the scene also has no reference (`mismatch_rate null`), while Strata's first tokens for these prompts exist. **Order (omp), first:** why the window path now emits token 0 (find the change since `4ca8f338` that zeroes the logits or the picks), back to text on at least the four prompts `4ca8f338` got right; the scene compares against Strata's reference so its mismatch rate is a number; then number 6's one- and four-client runs; correct cont.md 21:44Z and 21:46Z.

## Number 7's blocker at 20:46 UTC on 11-20 (verified from the job records)
omp's cont.md 20:20Z reads number 7 as blocked on an empty `/local-nvme/timing/snapshots/`. That directory holds each submission's own staging copy and is cleaned when the job ends (`done.json` "storage": `/local-nvme/timing/snapshots/submission-opqh28p0`), so it is empty between jobs by design. The failure is the client's: `requests-config.json` of `bench-flash-qwen-strata-1795205381038421908` maps two logical models (`qwen3.8-flash-next-iq3_s`, `qwen3-0.6b`) to one URL with `protocol: sglang`, and `route_models` (`eval/loadgen/client.py`) refuses distinct models on one worker. Number 7 is two models on one ModelOS, which serves both on one endpoint and picks the model by the request's model field. **Order (omp):** the client routes by the model field for an engine that serves several models on one endpoint (ModelOS), keeping the refusal for one-model servers; then strata and lru once each on the window path.

## After the 18 UTC review on 11-20 (19:15 UTC)
Review `review-2026-11-20T18.md` (copied to modelos-control `reviews/`), checked at HEAD. Its section 4 is the current cleanup list.
- **Verified:** no cleanup step landed this period (the lanes' time went to 27B, Flash number 6 and MTP baselines; omp's route was down most of it). Two new decisions sit outside the design: `prompt_batch()` on the `Runtime` trait (`982b8edb`) makes the per-Step batch decision in the model, where design.md:65 has the `batch` hook produce rows and chunks; and the compile-time `PREFILL_PROMPTS` picks window or prefill, flipped twice this period, where design.md:16 has the owner choose by the Step's shape (quote 137: "两种路径应该都要支持"). `docs/design.md:71` says every OS-only mechanism is supported while the page-fault and access-counter code is absent until Codex's item 6 restores it.
- **Order (omp), after number 6's number and G2's first fence:** the owner picks window or prefill per Step at run time, both paths kept; the one-Request-a-prompt-Step choice moves into the `batch` hook. **Order (Codex):** item 6 (page faults, access counters) stays on its list; until it lands this todo records them as absent.

## Checked at 17:27 UTC on 11-20
- **27B B16 (09 UTC audit F3, inference refuted by the record):** Codex read the B16 run's guest log: one Program serial 0x529 with phase Prefill, 16 requests, 1,024 logical rows, and a real fence of 134.3 ms GPU time. The prefill is batched; the 2,795 ms first token is spent elsewhere. **Codex:** find where the 2.66 s before the first token goes (admission, tokenization, waves) from that run's records, then fix it.
- **Number 6 (omp):** the tier gate is gone (`bddc2e86`); a round's reads fell from about 2,900 to 683 and its fill from 2.36 s to 0.42 s (cont.md 17:20Z), against 442 reads and 3.26 ms fill in the 5 of 5 run; runs still complete 0 of 5.
- **Number 6, 17:47 UTC (verified from guest logs):** with the gate gone the window path runs clean (no refusal, `given=0x1700`), and the one- and four-client runs complete 0 of 5 and 0 of 4 (`…1795193686229406109`, `…1795195571671929623`): 5 Requests share each 8-row window at one row each, a round's fence-to-fence interval is about 4x the 5 of 5 run's (median 504.6M against 128.0M ticks), and every prompt passes the scene's 45 s timeout. The 5 of 5 run (`4ca8f338`, same scene shape, five prompts at once) served one Request per 8-row window, which is why its first tokens came at 8.6 to 22.7 s. **Order (omp):** number 6's number first on the scheduling that completed 5 of 5 (a prompt round packs one Request into the window; the others wait their turn), then G2 (`PREFILL_PROMPTS = true`, `36a89886`).
- **Number 3:** the standard scene at HEAD measures unload then load (625.2 ms to ready); park to wake is the other path (76.1 ms). Activation toward its floor (quote 359) works on both.
- **Transport:** this laptop's Tailscale stayed in NoState after its sleep; `wsk.sh` now falls back to the Cloudflare tunnel as `ws.sh` does.

## After the 15 UTC audit and the 12 UTC review on 11-20 (16:37 UTC)
Audit `detour-2026-11-20T15.md` and review `review-2026-11-20T12.md` (copied to modelos-control), checked at HEAD `df8e1220`.
- **Audit F1 (verified):** the 5 of 5 run (`4ca8f338`) shows `given=0x1700` and 442 reads a round; the latest window run (`…1795187271072144916`) shows no `given`, and the audit counts 2,813 reads and 2.13 s of fill a round, so a 158-token prompt cannot finish inside the scene's 45 s. `models/src/flash/runtime.rs` hands the VRAM cache's RAM copies to the tier only when `PREFILL_PROMPTS` (false) holds, from `05128670` (09:04). **Order:** drop `PREFILL_PROMPTS &&` from that condition (a forward change), then one number 6 run: `given=0x1700`, a few hundred reads a round, 5 of 5. omp's route is down until about 19:25 UTC, so **Codex** makes it at its next turn and writes it in COORDINATION.md; whichever lane runs first does it, one writer.
- **Audit F2 (verified):** r13 completed 0 of 246 (row 1 now says so); omp's loop fails on `local-large` (Z.ai 5-hour limit); the local Codex turn from 10:46 is still running; the coordinator's laptop slept 11:00 to 16:30. The omp loop retries every 10 minutes and resumes by itself when the route answers; the kprog coordinator owns the gateway change (GLM on three Sparks) and was told at 10:47.
- **Audit F3 (verified):** omp's cont.md 15:05Z and 15:12Z call the window-path order "the operator's"; it was the coordinator's (06:13), the operator's word is quote 137 "两种路径应该都要支持". Path choices are the lane's (quote 206). Ladder level 0 took the GPU lock before number 6 had its number, and omp started `dockerd` and `containerd` in the Workspace, where containers have no GPU driver. **Order (omp):** correct the two cont.md lines; stop the daemons it started, by exact pid; level 0's SGLang cold start cites row 2's frozen numbers until its AgentSight timeline exists; the ladder waits for number 6.
- **Audit, other (verified):** each job directory's `bzImage` is a hard link to the one build output (inode 28708080, 177 links), so every build rewrites the kernel recorded in 177 job directories. **Order (omp):** the build writes a new file and renames it into place, one build output kept and old job records unchanged.
- **Review (verified at HEAD):** about 4,400 lines of dead code and diagnostics left in this period; Body has one advance loop; `os/image` reaches `os/engine` on 15 non-test lines (was 35) and `os/server` on none. `f90d61d1` deleted `os/gpu/fault.rs`, `fault_buffer.rs`, `access.rs`, `page_tables/demand.rs` and `memory/placement` as uncalled, while story.md section 3.4 says these mechanisms are all supported (quote 265 "这些都要支持"). **Order (Codex), after its current items:** GPU replayable faults (KV first touch) and access counters (KV hotness) wired into the runtime, the code recovered from git (`f90d61d1^`) as new commits (quote 346); until then the review counts them missing.

## After the 09 UTC audit on 11-20 (10:58 UTC)
Audit `detour-2026-11-20T09.md` (copied to modelos-control `audits/`), checked at HEAD.
- **F1 (verified):** since `4ca8f338` Flash's window rounds and the Azure6 scene complete nothing; the omp lane has 33 `window-r*` boots, most adding one refusal name. Each run fences two window rounds and the third is refused State in `poll_step`; the run prints `ROLE_PREFIX_PLAN skipped reason=no_layout`, as Azure6 r12 does. 18 commits in `4ca8f338..HEAD` touch `os/engine/objects.rs`, `os/engine/owner` or `os/memory`, most of them Codex's cold activation, state transfer and rotation (`951e7a7f` to `b1fad73a`). Codex's open files left the tree (clean at 10:13). **Decided:** the next step is reading `git diff 4ca8f338..HEAD -- os/engine/objects.rs os/engine/owner os/memory` against the refused State path, Codex first (author; omp's model route is down until the gateway answers), omp with it in COORDINATION.md; older commits stay unchecked-out in the shared tree while both lanes build.
- **F2 (verified):** the 0.593 s of row 3 predates `49a5b16c` and `7775d479`; the same wake now measures 76.1 ms (diagnostic, one run). The coordinator's answer to quote 356 used the old number. **Codex** reruns number 3's standard scene at HEAD, and 8B from disk, before activation work; row 3 takes the new numbers.
- **F3 (numbers verified, cause inferred):** 27B B16 first token 2,795 ms for 2,048 prompt tokens against 308.8 ms for one 2,048-token prompt (2,795 / 16 = 175 ms a prompt). **Codex**, before activation and MTP: whether B16's prefill runs as one 16-row Program; if serial, one prefill for the 16 prompts.
- **F4 (inference):** about 442 expert-block reads a round (2.66 MB each, about 1.18 GB) in the 5 of 5 run. Codex's floor (`d600444a`, 0.982 GB a token) splits these reads by source (VRAM, RAM tier, disk).
- **Other (verified):** number 1 has no baseline scene on the same trace (vLLM sleep, CRIU, resident processes): Codex writes those configurations while its boots run. One Azure6 replay per fix that a pressure probe already passes.
- **Deviations:** quote 356's stop line is now marked as the coordinator's answer. Old build outputs with no reference in `eval/bench`, `paths.toml`, `tools` or the Image inputs and none since 11-18 were removed (`/workspaces/core/producer3`, `/workspaces/build/core-parity`, `core-step`, `gpu-serve`, about 2 GB; quote 290); `/workspaces/build/perf` (26 references) and `core-strata` (the Strata baseline) stay. The two Flash parts disks hold different content and both are in use (`inputs.json`, `inputs-flash-prefill.json`).

## Quote 360: the overhead ladder for Antonio (10:55 UTC 11-20)
"这个你去通知 model os, 不需要你做", forwarding a plan for Antonio's request ("Could you create and end2end example? ... lower and lower any runtime overhead"): one model and one workload, overhead removed level by level on Linux, levels 0 to 6 with ModelOS on top, one table. The plan, the request and how it runs here are in `docs/osdi/overhead-ladder.md`; it is a separate example and the story stays frozen. **Owner: omp**, after number 6's window-round number; levels 0 to 2 first (numbers in a week), interleaved with G2 under the GPU lock, each level a committed configuration in `eval/bench/experiments/overhead-ladder/` through `./modelos bench run`.

## Quotes 358 and 359: Flash and 27B first; Codex carries activation and Flash's floor (09:44 UTC 11-20)
"重点是 flash 和 27b"; on activation (0.6B 0.593 s from RAM against about 19 ms of PCIe, 8B 3.4 s from disk against about 1.1 s of NVMe) "这个也要让 codex 继续做", and on Flash's hardware floor "这个也是".
- **Codex** (its lane runs on the local Windows Codex until the cluster login returns): (1) HEAD's tests compile and pass (its `ca8d025f` left `gpu::checkpoint` imports) and its open `os/memory/tier.rs`/`walk.rs` change is finished or put back (`ws/codex/wip-2026-11-20T0920.diff`); (2) number 1's cold activation under pressure (`bench-headline-azure6-modelos-r12`), then activation toward its floor, the first optimization item; (3) Flash's per-token hardware floor from the Image (IQ3_S experts, top-10 of 512 a layer, 48 layers, the RAM/VRAM expert split, DDR5 96 GB/s, PCIe Gen5 about 63 GB/s, GPU 1,704.9 GB/s) beside row 6, with Strata's 186.47 ms and 139 to 140 tok/s, and the largest gap it shows. Flash's code stays omp's; Codex's Flash work is analysis and its own directories, settled in COORDINATION.md.
- **Speculative decoding (quote 357, 09:48 UTC):** Flash's window path drafts with Strata's MTP head (Q2_0 MTP, CJK draft subset): in the 5 of 5 run (`…1795132715328585839`) 117 verify rounds accepted one draft and 20 accepted none. 27B's checkpoint carries one MTP layer (`mtp_num_hidden_layers` 1); ModelOS's 27B decodes one token a step, and the committed SGLang and vLLM 27B configurations set no speculative option, so the rows compare like with like. The strongest baseline (plan.md section 3) includes each engine's documented MTP setting for this checkpoint: **Codex**, after item 3, runs those two baselines once and gives ModelOS's 27B its MTP draft step.
- **omp:** Flash function: number 6 on the window rounds, then G2.
- **Accounts (verified 09:40 UTC):** the cluster login yunwei356 refuses until 2026-11-26 05:37 UTC, yusen356 until 2026-11-21 18:17 UTC; the shared file is now yusen356 (it returns first), yunwei356 is in `backups/`. The local Windows Codex answers. The Workspace Codex loop keeps its STOP until yusen356 returns.

## Quotes 355 and 356: formats, key scenes, what stops, hardware limits (09:32 UTC 11-20)
- **Formats in the runs:** Qwen3.8-27B in NVFP4 (`RadixArk/Qwen3.8-27B-NVFP4`, 21 GB on disk); Flash (Qwen3.8-Flash-Next) in IQ3_S mixed experts and dense, IQ4_NL PLE, Q2_0 MTP draft, INT8 KV, top-10 routing (`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`, 54.8 GB plus a 28.8 GB PLE file; 48 layers x 512 experts), because its NVFP4 repack (73.08 GB experts, 10.08 GB other, design.md:1343) exceeds 32 GiB RAM plus 32 GiB VRAM; Qwen3-0.6B and Qwen3-8B in BF16.
- **Key scenes:** number 1 (many models on one GPU under one VRAM budget, park and activation, Azure trace), 27B against SGLang and vLLM (number 5), Flash against Strata (numbers 6 and 7). Numbers 2, 3, 4, 8, 9, 10 each get their standard row.
- **Stopped (the coordinator's answer to quote 356, his question; his own words stop output comparison only, quote 349):** output comparison and localization (quote 349); further 0.6B and 8B single-model tuning and per-stage diagnostic boots (their standard rows stay: numbers 2, 3, 4, 8).
- **Hardware limits** (RTX 5090 read peak 1,704.9 GB/s measured, design.md:1359; PCIe Gen5 x16 about 63 GB/s a direction, DDR5-6000 dual channel 96 GB/s and Crucial T710 Gen5 about 14.5 GB/s by specification): 27B B1 decode reads about 21 GB a step, floor about 12.3 ms (SGLang 12.74 ms, ModelOS 14.38 ms); 8B BF16 16.4 GB, floor 9.6 ms (SGLang 9.84, ModelOS 11.1 to 12.0); 0.6B BF16 floor 0.64 to 0.67 ms (design.md:206; SGLang 1.27, ModelOS 1.77 to 2.72, overhead-bound); activation from RAM 0.6B about 19 ms of PCIe against 0.593 s measured, 8B from disk about 1.1 s of NVMe against 3.4 s measured. Flash's floor needs its active expert bytes a token: **omp** computes it from the Image (catalog, parts manifest, the RAM/VRAM expert split) and writes it beside row 6, as work while its boots run.

## Codex is out of quota until 2026-11-26 05:37 UTC (09:26 UTC 11-20)
Its turns since 09:10 end on "You've hit your usage limit ... try again at Nov 26th, 2026 5:37 AM" (`turn-1120T084442.log`, `turn-1120T092040.log`). The lane is off (`ws/codex/STOP`, quote 353) until then. It left two things:
- **HEAD's tests do not compile:** `ca8d025f` deleted `os/gpu/checkpoint.rs`, and `tests/qwen35_{forward,gate,metadata,norm,pointwise,state,tensor,transform}.rs` plus the os tests `gpu_rendezvous`, `gpu_execution` and the models tests `qwen_module_activation`, `flash_program`, `qwen_native_program` still import `modelos_core::gpu::checkpoint` (`MappedRange`, `CopyPlan`, `Direction`, now in `memory::state::transfer`).
- **Uncommitted in the tree:** `os/memory/tier.rs` (+51/-38) and `models/src/flash/walk.rs` (+1), Codex's medium-rotation step after `2ce0b7e4`; saved as `ws/codex/wip-2026-11-20T0920.diff`.
**Order (omp, which leads both lanes, quote 336):** (1) the tests compile and pass at HEAD; (2) finish and commit Codex's two files if they build and pass, otherwise put them back to HEAD (the diff is kept); (3) number 6 on the window rounds; (4) number 1 from Codex's last state: read `bench-headline-azure6-modelos-r12` when it ends and take the next failure in `docs/reports/qwen35-native.md`; (5) G2.

## Quotes 351 to 353: no lane waits (09:14 UTC 11-20)
"CORE 等待中? 禁止有 lane 在等待.", "明确记住,所有的工作流都禁止有 lane 等等" and "如果在等的就关掉 lane是不是" (said in the eBPFOS session, for every workflow; the last answered yes). Applied here: while a job or build runs, a lane goes on in the same turn with real work that needs none of it and reads the result when it gets there. When waiting is all that is left, it writes the job's end marker to `wait` and ends its turn: `ws-agent-loop.sh` then runs no turn until the marker exists (that is the lane turned off and started again when ready; after 15 minutes it resumes the lane once with `wait-timeout` so a stuck job is checked). No work is invented to avoid waiting. Both lanes' `wake.md` say so; the coordinator's report names each lane's real work or that it is off until a named marker.

## After the 06 UTC review on 11-20 (07:15 UTC)
Review `review-2026-11-20T06.md` (copied to modelos-control `reviews/`), checked at HEAD `82e42355`. Its section 4 is the current cleanup list and replaces the 11-16 list further down.
- **Verified:** step 2 of the 00 UTC list landed mostly (activation in `os/image`, one `ActivationStep`, `engine/boot.rs` 324 lines). New at HEAD: `os/image` reaches into `os/engine` on 41 non-test lines (`crate::engine::owner::registry`, `loading`, `objects`, `create_from_image`) and into `os/server` on 2 (`register_text`), against engineering.md's direction (engine uses image). The native/Graph fork moved with it: `is_native()` 21 times, `body.rs` 2,723 lines. `engine/training.rs` (497) has only the `lib.rs:22` re-export. `Policy::Strata` is still an engine name under `os/`. `os/gpu/program/sequence.rs:177-178` now commits `pub static PUSH_SITE`/`PUSH_LEFT`, read by `models/src/flash/runtime.rs` (mutable state across modules).
- **Decided (owner of step 2 and step 6):** Codex, since `os/image` is its directory and number 1's cold activation runs through exactly this code: the body's two loops and the activation stages become one path for native and Graph Images, and `os/image` returns its result to `os/engine` instead of writing the registry and the server itself; done as part of number 1's function, not after it.
- **Step 1 (Codex):** the observation tools of the closed output-comparison question (quote 349: GDN, logits and stage observation) are deleted; the two still in use (`observe_native_failure_gdb.py`, `gpu_observation.py`) stay.
- **omp:** the `PUSH_*` statics leave with the window-round fix (the numbers ride in the refusal); `training.rs` and the policy knobs (steps 5, 7) after number 6.

- **Landed by 08:16 UTC (verified):** Codex `a2a227c6` (native pieces and Graph arenas through one Body Step lifecycle) and `8916d10b` (registration facts returned to the Engine owner): `is_native()` 21 to 16, `os/image` lines into `crate::engine::` 41 to 35. `body-unified-pressure-r2` (`f0e014cf`, `pass_` true): Qwen3-0.6B, Qwen3-8B, idle Flash and two runtime 8B copies on one GPU, the original 8B, both copies and the original 8B after cold activation each complete 128 tokens; five pressure parks and five RAM evictions, Graph 3's Body drains and binds. Function evidence for number 1, not a number.
## After the 03 UTC audit on 11-20 (03:51 UTC)
Audit `detour-2026-11-20T03.md` (copied to modelos-control `audits/`), checked against the scene and job records.
- **F1 (verified):** `headline-azure6-modelos` (`ebc056ec`) runs six Instances (Qwen3-0.6B, Qwen3-8B and Flash, two copies each) on `inputs.json` and reports per-model SLO fractions; Flash's best Rust first token is 8.6 s, so Flash misses any of plan.md's SLOs. **Decided:** number 1 runs once as configured and records each model's fraction as it is (quote 345: numbers first, optimization after); no benchmark setting changes. Flash's speed is the first optimization item once every number has its row.
- **F2 (verified):** row 6 now holds the window path's 5 of 5 run. **Order (omp):** number 6's committed scene runs once now on the window path (Flash's own Image set), then G2 continues.
- **Number 6's first run (06:13 UTC, verified):** `bench-flash-sharegpt-1client-1795150251803508414` (`93233843`, `inputs-flash-prefill.json`) completed 0 of 5: every prompt went into the prefill template's round (`ROLE_GRAPH_ROUND waiting ... kernels=0x1422 flight=1 completed=0` after 16M passes), the G2 round that does not fence yet. The 5 of 5 run in row 6 (`…1795132715328585839`, `4ca8f338`) took the window rounds (`template=1 rows=8`, fenced). So this run is a G2 receipt, not a number 6 receipt. **Order (omp):** number 6 runs on the path that serves today, the window rounds, until the prefill round fences; both paths stay (quote 137).
- **Flash's window rounds regressed (06:45 UTC, verified from guest logs):** at `4ca8f338` the 5 of 5 run prepared templates 0, 1 and 2 (117, 20 and 427 rounds) and fenced 564; at `3b90bb1a` (Azure6 r10) and `d2ec24fd` (`bench-flash-prefill-1client-1795156788034540531`) template 2 is refused at compile (`ROLE_GRAPH_ROUND compile_refused template=2 qmds=0x82d pushes=2 rows=8 descriptors=0x102c800 push_words=0x3e3b`, then `prepare_error site=4 code=2`), with no round fenced. The G2 commits since (`a10c5388` to `f13dbef5`) changed the round compiler and its arenas. This blocks number 6 on the window rounds and every Flash request in number 1. **Order (omp), first:** the window rounds compile and fence again (the five-prompt boot completes 5 of 5 as at `4ca8f338`), with the prefill changes kept; then number 6; then G2.
- **F3 (verified):** 27B on the fixed outputs is 1.7x slower to the first token at B1 and its B16 first token 2,795 ms against SGLang's 152.2 ms. Its numbers exist (row 5); its speed is an optimization item after every number, owned by Codex then.

## Quotes 382 to 384: Flash and 27B only, one configuration and shape each, real agent traffic, every number, better than the best framework (03:25 UTC on 11-22)
The operator: "确保所有数字都有, 重点是 flash 和 27b? 性能应该是比最好的框架更好, 要在最好的框架的算法和 ppolicy 基础上改?" (382), "0.6B 和 8B 不需要继续做了. 每一个模型只需要做一种配置和形状, 要跑真实的 agent 流量, 不允许只做普通的input 测试." (383), "我们现在功能和代码混乱程度?" (384).

- **Models:** Flash and the 27B NVFP4 only. The 0.6B and 8B stop: no run, no tuning, no row of their own (the queued 0.6B park scene was stopped at 03:18).
- **One configuration and one shape a model, on real agent traffic:** each model runs its one shipped configuration (Flash IQ3_S on Strata's Image, the 27B NVFP4 with MTP) under recorded agent sessions (multi-turn, long shared prefixes, tool outputs), not synthetic fixed-length inputs. Every one of the ten numbers is measured that way on these two models, numbers 1 and 9 included.
- **Better than the best framework, built on its algorithms and policies:** Flash against Strata, starting from Strata's own prefill Program and device plan (G2, G4), its PCIe-or-CPU decision for missed Experts and its adaptive tiers; the 27B against the better of vLLM and SGLang on the same traffic, starting from their MTP speculative decoding (vLLM, 7.44 ms a token at B1) and their prefix cache for agent sessions (SGLang's radix tree with HiCache).
  ModelOS then adds what only it has (one VRAM budget across both models, copy engines beside compute, Commit-based checkpoints, fast park and wake).
- **Function now (384, from receipts):** the 27B is right (`bench-qwen38-27b-nvfp4-modelos-1795310631820095057`: 90 of 90 complete, 5 identical to SGLang's oracle, the median first 27 tokens identical, then NVFP4's numeric drift); Flash on the shipped Image is coherent (5 of 5) and not exact; Flash on the G2 Image is broken ("!!!!" text, a window round hung, the prefill round still never chosen with the owner's table installed: `bench-flash-prefill-1client-1795316725666178759`); park's Commit is not yet checked on the GPU; the agent-trace prefix path has its RAM tier only.

## Quotes 349 and 350: direction, and a direction review every 8 hours (rewritten 03:10 UTC on 11-22)
The operator: "输出对照这个能不能不要在继续搞了??? 我们主要的精力应该花在哪里? 是不是每隔  8小时需要思考一下我们的方向和 todo 和精力???", "我之前重点和你一直要求的东西咋样了", "重点是 flash 和 27b" (358), "去确保设计完全符合我说的, 做好之前不要测量" (370), "接下来不要 lane. 你自己做. 不要 codex" (375), "要确保几个要顶着硬件上限来做." (376), and "性能测试了多少? 离能发表还差多少? 接下来的最大的收益是什么?" (381).

- **Since the 00:25 review:** the one verification run of design-status part 12, by the coordinator, no lane. Eleven GPU jobs; the scenes passed on their second or third try after five defects were found and fixed: the cache staging extent (`240d730d`), the Step's node bound (`6e915b72`), the copy engine's flight records (`5a943415`), scenes that named no carrier inputs (`76a99ece`, `5bf83565`), and the owner never receiving its policy table, so the prefill round was never offered (`5bf83565`). On the GPU: the 0.6B and Flash activate as one Step; COPY4 sees the owner's Space; the fault ring and access counters come up (`ROLE_GPU_EVENTS access_counters_programmed`, `fault_ring_live`, no fault); 27B B1 70.1 tok/s, B16 first token 0.51 to 0.56 s and 747 tok/s; two models on one GPU, both ready, 10 of 10 complete; 0.6B wakes median 624 ms.
- **Against the operator's points:** the work stayed on the verification run 370 allowed once the design matched. Flash and 27B now have numbers on this design; the many-models result (number 1) still has none, and it is the paper's title result (225).
- **Main effort now, in this order (381):**
  1. The many-models result: first the 0.6B's degenerate text when it shares the GPU with Flash ("0000...", already "!!!!..." on 11-20), then number 1 at the same SLO, where ModelOS already leads (wake 624 ms against vLLM sleep's 1.57 s, one VRAM budget, park on the copy engine: 1.01 GB in 43.8 ms).
  2. Flash's first token through the prefill round (G2): the run with the owner's table installed is under way; then the window round that hung on the G2 Image (`serial=0x2cf`, 0x80 of 0x85a kernels, no fault).
  3. 27B's MTP draft round: B1 14.3 ms a token against vLLM MTP's 7.44.
  4. Park's Move and Commit on the GPU (`headline-qwen4-parkwake`, queued after the G2 run).
- **Stops:** 0.6B and 8B tuning for their own rows (the 0.6B matters only as the headline scene's tenant); Azure6 replays as a debug loop; a boot that only adds a refusal name; new mechanisms before these numbers; baseline settings beyond each engine's documentation.
- **Lanes:** none (375); omp and Codex stay stopped, their STOP files stay.
- **Direction review every 8 hours (decided on quote 349):** unchanged.

History of the 00:25 version (verification steps and receipts):

- **The design matches (00:25 UTC on 11-22), so quote 370's hold ends.** Every step of 377 is in the code and design-status part 0 names no design gap, only facts the GPU gives. Main effort now, in this order: the one verification run of design-status part 12, then the numbers.
  1. Flash function, `flash-prefill-1client`: first boot (`bench-flash-prefill-1client-1795305423424287712`, 00:01) answered the copy-context question, `ROLE_COPY_PROBE fenced same=1 elapsed_ns=0x9b73d7 lent_to_prefix=1` (10.2 ms, COPY4 sees the owner's Space), and stopped Flash at `ROLE_GRAPH_RESIDENCY_ERROR code=3`, a staging-extent bug from `de96bf11`, fixed in `240d730d`; second boot `bench-flash-prefill-1client-1795306916096388985` stopped Flash's fill at the Step's 16,384 nodes (fixed in `6e915b72`, 1 << 16 nodes, the proof kept as a `Fenced` record); third boot `bench-flash-prefill-1client-1795307555894952246` (`6e915b72`) passed: the 0.6B and Flash each activated as one Step on the GPU (0.6B: loads 160 ms for 1.38 GB with its piece copies inside them; Flash: loads 1.87 s for 5.55 GB, cache fill and upload 8.74 s, Code 0.29 s, Resources 1.6 s, bound 12.9 s after its first load), the copy probe again `same=1 lent_to_prefix=1`, and Flash answered 5 of 5 ShareGPT prompts (142 to 158 tokens, 128 out) with coherent text: first token 8.36 s for the first request (20 window rounds of 8 rows, the first filling Experts for 1.04 s) and 41.7 to 100.5 ms a token. No round was a prefill round: the shipped Image has no prefill template (G2's capture), so the owner picked the window every Step.
  2. Activation stage times (0.6B unload/load, Flash). Done: the first try (`bench-activation-modelos-qwen-1795308075523625889`) and the first 27B try failed their first prompt checkpoint's move to RAM with `Capacity` (one page of copy-engine flight records), fixed in `5a943415`; `bench-activation-modelos-qwen-1795310270608871040` passed: five wakes of the 0.6B, owner wall from prepare to ready 826, 615, 624, 729 and 609 ms (median 624 ms; the 11-17 receipt's activate-to-ready median was 593 ms), each wake's checkpoint moved to RAM on COPY4 (`ROLE_PREFIX_TRANSFER`, map 0.8 to 1.6 ms, copy 10 to 29 ms).
  3. 27B B1 and B16 at 128/128, the Image rebuilt from the 27B inputs: the shadowed checkpoints against B16's 577.8 ms first token. Done (`bench-qwen38-27b-nvfp4-modelos-1795310631820095057`, five repeats a shape, one run): B1 128/128 first token 0.06 s and 69.7 to 70.1 tok/s (14.3 ms a token; was 66.8 tok/s, 14.56 ms); B1 2048/128 first token 0.18 s (was 190 ms), 69.6 to 69.9 tok/s; B16 128/128 first token 0.51 to 0.56 s (was 577.8 ms) and 746 to 749 tok/s (was 611.0), 21.6 ms a token (SGLang 16.38). The checkpoint map left the Request's path (`ROLE_PREFIX_TRANSFER map_ns` 5 to 11 us against the record's 1.2 ms); the B16 batch's sixteen moves to RAM drain one after another about 6.7 ms apart on COPY4 beside compute.
  4. G2's prefill round now that the owner picks it per Step; the Flash fill's copy and lane depth.
  Two models on one GPU (`bench-flash-qwen-strata-1795312791326901934`, `76a99ece`, after `bench-flash-qwen-strata-1795311135045462104` ran on the 27B carrier because the two-model scenes named no inputs): both ready, 10 of 10 requests complete; Flash coherent, first token 7.8 to 20.0 s and 71 to 127 ms a token beside the 0.6B; the 0.6B's text is degenerate ("0000..."), as it already was on 11-20 (`bench-flash-qwen-strata-1795209181726303529`, "!!!!..."), so that is an open function defect older than today's work. No park ran in this scene, so the park and restore Move lines still wait for a scene that parks.
  5. The 377 mechanisms no host test reaches: fault ring and access counter lines, park and restore Move lines, the graph metadata reads through `SourceDisk`.
  Then numbers 6 and 7 (Flash), the 27B line against vLLM's MTP and SGLang, and number 1 (models per GPU), each against its hardware ceiling (376).
- **Stops:** 0.6B and 8B tuning; Azure6 replays as a debug loop; a boot that only adds a refusal name; any new mechanism before the verification run's facts are in; the 27B MTP draft round until B1 and B16 are measured on this design; baseline settings beyond each engine's documentation.
- **Lanes:** none (375). The omp and Codex lanes stay stopped (their STOP files stay); the coordinator runs the verification run and the numbers itself.
- **Direction review every 8 hours (decided on quote 349):** the coordinator rereads the story, the number table and the last 8 hours' commits, rewrites this section and the lanes' standing orders, and reports to the operator.

## After the 00 UTC review on 11-20 (00:48 UTC)
Review `review-2026-11-20T00.md` (copied to modelos-control `reviews/`). Function moved (park to wake 76.1 ms with outputs exact, the disk tier's first write and readback in the agent trace, 27B's single prompt equal to the reference); none of the cleanup steps landed, and new function went onto the old structure: park and wake logic in `os/engine/images.rs` reaching seven of `os/image`'s submodules, native-only branches 17 to 18, a fourth place that moves state between VRAM and RAM (`resources/retained.rs`), a fixed `MAX_PREFILL`, about 720 more lines of diagnostic scripts. **Order:** Codex, after the GDN item: the activation (with the park and wake it now holds) moved from `os/engine` into `os/image` (the review's step 2), the state moves joined into one place. The omp lane, after G2: the body's two loops into one (step 4), which lets Flash use the module reuse and State restore only native has now. Function stays first (quote 348).

## After the 21 UTC audit on 11-19 (21:49 UTC)
Audit `detour-2026-11-19T21.md` (copied to modelos-control `audits/`), each finding checked against the job records.
- **F1 (verified, high): no "Flash alone" boot has been Flash alone.** The last five Flash scene boots (`bench-flash-prefill-1client-1795124435273809902` with `inputs-flash-prefill.json`, and four `bench-flash-sharegpt-1client-*` with `inputs.json`) each register two native Instances (Qwen3-0.6B and Qwen3-8B) and give Flash `ROLE_GRAPH_CACHE_VRAM chunks=0`; co29 with Qwen3-0.6B and Flash had 0x17. The 158-token prompt's timeout was the 8B's residency (rounds read Experts from disk), and G2's validation boots ran on the same set. **Order (omp):** number 6's Flash scene boots Flash's own Image set with no native model resident (number 7's, Flash with Qwen3-0.6B as co29), the boot showing cache chunks in VRAM; G2's boot is read on that set; correct cont.md's attribution of the timeout.
- **F2 (verified from Codex's `54b10dfc`): park to wake is 603 ms on Qwen3-0.6B, 351 ms of it the Code stage relocating and re-uploading every GPU module.** The simulation's 1.47x at 100 ms rests on the C system's 36.7 ms; quote 308's scene asks for fast park and activation. **Order (Codex):** a wake reuses the modules the park left relocated (or keeps them resident), and park to wake is measured again per stage. Row 3 records 603 ms with its stages.
- **F3 (in part):** the half-hourly checks ran (modelos-control `supervise.md` 19:43 to 21:43) but missed F1 and F2; the audit read a copy synced at 16:53. The coordinator now syncs the control directory each half hour and reads each Flash boot's Image set and cache line.

## After the 18 UTC review on 11-19 (18:48 UTC)
Review `review-2026-11-19T18.md` (copied to modelos-control `reviews/`), checked at HEAD `33b7625e`.
- **Verified:** runtime `copies/post` and `loads` made three copies on hardware and 0.6B's grown state parked and woke (Codex, `9dd030df`, `c4a6ba25`, `qwen06-growth-reactivation-r1`); one owner loop (`284f63ec`); the prefix tier in `os/memory/tier` (`488638ef`). Two traits named `ActivationStep` (`os/engine/owner/mod.rs:154`, `os/engine/objects.rs:67`); `os/engine/boot.rs` is 1,986 lines and now holds startup, runtime activation and cache rotation; the body's two loops (`poll_native` :339, `poll_graph` :1467) stand for a fourth period.
- **Order:** Codex, in its activation work: one `ActivationStep`, and runtime activation out of `boot.rs` into `os/image` (the review's step 3). The omp lane: the body's two loops after G2 (quote 348 puts function first).

## After the 15 UTC audit on 11-19 (15:51 UTC)
Audit `detour-2026-11-19T15.md` (copied to modelos-control `audits/`).
- **F1 (verified in part):** number 1's one winning region in the simulation rests on the C system's 36.7 ms park to wake; the Rust system has not measured park to wake, and number 3's reactivation from retained RAM is 0.59 s to ready, 0.85 s to the first token; the audit reads 26 ms of weight DMA and 552 ms without a log line in it. Activation is one Step by design (story section 3.3: 0.30 s), so this is function: **Codex** (it owns the owner's activation Step now) logs each activation stage's time and measures park to wake on Qwen3-0.6B.
- **F2 (verified):** Flash's first Rust decode figure, TPOT 925.35 ms, came from a three-Image boot (row 6 now holds it with that boundary). **omp:** a Flash scene for number 6 boots Flash alone (Strata runs alone), number 7's boots Flash and Qwen3-0.6B; then decode on that Image is part of item 1.
- **F3 (verified):** supervision ran from a laptop that slept 13.6 of 22 hours. The session now holds the computer awake while it works (idle sleep only).

## Quote 348: function first (15:48 UTC on 11-19)
The operator: "你在干嘛????? 功能呢? 有用 codex 干吗". Function comes first; a number runs once the function it measures works. The omp lane: Flash's text path beside Strata, G2, several live prompts, park moving VRAM chunks down, pressure park, the composition path as the second producer. Codex: 27B's outputs against SGLang's reference, `copies/post` shown on hardware, the disk tier inside the agent-trace scene. Orders in `ws/flash/resume-msg.md` and `ws/codex/coordinator.md`.

## After the 09 UTC audit and the 12 UTC review on 11-19 (13:17 UTC)
The coordinator's laptop was in standby from about 09:50 to 13:06 UTC (Windows events 506/507); the checks of 09:43 to 12:43 did not run. Audit `detour-2026-11-19T09.md` and review `review-2026-11-19T12.md` are copied to modelos-control and checked here (quote 320).

- **Landed since 09:20 and verified:** number 3 through the standard scene (row 3); the 27B half of number 5 through the standard (row 5, Codex); the client comes from the tree (`04ea8fb8`: `client.py` installed by the build, the C-era ELF retired; `64c51474`: 29 scenes' provenance); the headline scene boots its own Image set (`e75efb7f`); the C disk tier serves a 27B and an 8B prefix after a physical NVMe spill and readback (Codex, `8c0f6d88` to `6209d4d3`).
- **Audit F1 (verified, high): Flash's text goes through Qwen3's tokenizer.** `tools/build.py:60` builds one tokenizer from `rows[0]`; in `bench-headline-qwen3-mixed-modelos-1795090060132140219` all three bindings load `bytes=0xae4bbe` (Qwen3-0.6B's 11,422,654-byte `tokenizer.json`), Flash's binding 2 included, while Flash's vocabulary is 248,320. Every HTTP text request to Flash has wrong input ids and wrong output text; the boot check (first token 279) sends `input_ids` and stays green. Flash's text-path receipts (the probe, the headline's 61.2 s) are void. **Order: first** (omp): each Image carries its own tokenizer; a host test that Flash's binding encodes the probe prompt to the Qwen3.5-family ids; one probe boot; correct `cont.md:2965`.
- **Number 4 (verified):** the connection table's 33 caps every open-loop trace (row 4). Admitting every arrival is function (several live prompts); then `q1-rates-modelos` once more. The baselines' recorded rows ran on the C-era ELF and `client.py` opens one connection a request: a ModelOS row is compared only with baseline rows run on the same client, so those baseline rows run once on `client.py`.
- **Audit F2 (G2 stalled behind number 3): overtaken**, number 3 passed at 10:05 and the lane's next item is G2. Adopted from it: the lane commits cont.md before each turn's hour ends.
- **Audit F3 (verified in part):** number 2 has not run on the Rust system; number 4's run is above. Of the ModelOS scenes, single-model ones boot their own model once they name its inputs file; `headline-qwen2-mixed-modelos` and `headline-qwen4-modelos` name inputs holding the models each scene already lists (the scene stays as written; its Image set follows it).
- **Review 12 (verified at HEAD):** no architecture step landed for two periods; the C disk tier adds tier code in `os/engine/prefix/` beside `os/memory/tier.rs`. **Order (Codex):** the disk tier's code joins the one tier in `os/memory` (review step 4), no second tier.

## The bench framework's state (06:59 UTC on 11-19, the operator asked "benchmark 框架整理好了吗? 有没有代码混乱")
Checked at HEAD `2b843c16` by the coordinator.

- **The client is not the repository's.** Every job copies `/workspaces/core/mtp-build/client/loadgen` (`eval/job.py:70`): a 202,344-byte ELF dated 11-14 23:14, built in the C era, its source only in `/workspaces/tmp/c-reference-2026-11-14/eval/loadgen/main.cc` (`bench-activation-modelos-qwen-1795067945685607506/loadgen` and `bench-headline-qwen3-mixed-modelos-1795051955580689598/loadgen` are that ELF). The repository says the opposite: `eval/loadgen/README.md:8` ("`client.py` is the generator, and it is the only implementation") and `tools/host_client.py`, which would copy `client.py` in its place and is not run by the build. The two clients differ in what the server sees (the ELF is libcurl and reuses connections). **Order (omp):** one client for ModelOS and every baseline, its source in the repository and built by `./modelos build`, the README true; if the baselines' recorded runs used the ELF, the ELF's source comes back into the repository rather than the client changing under them.
- **Configurations:** 76 files under `eval/bench/experiments/`, 75 manifest entries; 40 still name C-era jobs, oracles or paths; 19 name a policy the Rust owner lacks and 3 `copies` scenes cannot start (the gap table above). `eval/perf.py` cites C source lines in 7 places. 556 generated scene files sit untracked (ignored) in `eval/bench/scenes/`.
- **Entry points:** 16,763 lines of Python under `eval/`, 21 files with their own `__main__` beside the one entry point the standard names (`./modelos bench run`); `eval/bench/bench.py` 1,291, `eval/job.py` 1,262, `eval/native.py` 1,331, `eval/perf.py` 783, `eval/perf_client.py` 562, `eval/loadgen/client.py` 662, `eval/workers/{bench,residentbench,pathbench}.py`. Whether they overlap is not yet checked file by file; the next review covers `eval/` with the same questions as `os/` and `models/` (one implementation each, no runtime-callerless code). `results/` holds 6,574 tracked files, 296 MB.
- **In order since 11-18:** a scene names its Image set (`a13c5f59`); unserved control paths answer 404 (`9820c0e6`); keep-alive (`c3f93fdf`, `2b843c16`); the job framework freezes each job's environment.

## After the 03 UTC audit on 11-19 (04:16 UTC)
Audit `detour-2026-11-19T03.md` (copied to modelos-control `audits/`), checked at HEAD `302f3108` (quote 320). The coordinator's laptop was in standby from 02:29 to 04:14 UTC (Windows events 506/507), so the checks of 02:43 to 03:43 did not run; the 01:43, 01:48, 02:13 and 02:18 checks ran but were not yet synced when the audit read `supervise.md`.

- **Done since 01:25 and verified:** Flash's composition path is back from Git (`1ed9b2d1`, quote 346: the nine files from `ca28cb4a^` and `6acae745^`, four renames to HEAD; `flash_mmq` 2 pass at HEAD, the coordinator's run). The control plane's first pieces: unserved control paths answered 404 (`9820c0e6`), the gap table (`fd5a983c`), `park`/`load`/`unload` by id and name (`1e5256b6`), SGLang's `flush_cache` and `server_info` (`dc913164`).
- **F1 (verified in the code): a generate connection is never read again after its request, while its header says `Connection: keep-alive`.** `os/server/serve.rs:326` sets `Phase::Response`; only `:198` (nothing admitted) and `:561` (control reply written) call `restart()`; the retire path does not; `http.rs:344` and `:358` write keep-alive. The one keep-alive test calls `restart()` by hand. So the lane's 01:22 verdict on the three-model scene ("the Flash SYN never reached the guest NIC, a host/NIC path") is most likely wrong: a client reusing an idle generate connection sends bytes nobody reads. It would also hang number 4's open loop and number 1. **Order: first.**
- **F2 (verified):** the activation scene (number 3) fails after `unload` with "Model never registered: Qwen3-0.6B" (`bench-activation-modelos-qwen-1795058654287751688`): an Instance is made only by the boot's `create_from_image`, unreachable outside `Boot`, which number 1's `copies/post` needs too. The 01:25 order placed the review's refactors before G2; the operator's words put no order among function, code and numbers, so G2 moves before the refactors. **Not adopted:** G2 to Codex; Codex takes G6 at 05:36 UTC as set, the omp lane holds G2's probes. No time estimates (no operator word asks for them).
- **F3 (verified):** every bench scene boots the build's one `inputs.json` (0.6B, 8B and Flash); no configuration in `eval/bench/experiments/` names its Images. Single-model numbers (2 to 5) would run beside two resident models, unlike plan.md section 1 and the baselines run alone. **Order:** a configuration names its Image set; a single-model scene boots that model only. No benchmark setting changes.
- **Smaller (verified in part):** `eval/loadgen/README.md:8` calls `client.py` "the only implementation"; the audit found jobs running a libcurl `loadgen` ELF built in the C era (`/workspaces/core/mtp-build/client/loadgen`, source only in `/workspaces/tmp/c-reference-2026-11-14/eval/loadgen/main.cc`). The lane checks which client each scene runs and makes the repository build the one it uses (quote 232), correcting the README.

## After the 21 UTC audit and the 18 and 00 UTC reviews (01:18 UTC on 11-19)
The coordinator's laptop slept from about 18:00 to 01:11 UTC (Windows wake event 01:11 UTC), so the half-hourly checks of 18:13 to 00:43 did not run; the audit (`detour-2026-11-18T21.md`) and reviews (`review-2026-11-18T18.md`, `review-2026-11-19T00.md`) are copied to modelos-control and checked here (quote 320).

- **The pod was recreated at 17:35 UTC on 11-18** (the vfio device reported unhealthy at re-admission), from the Deployment's old spec without `/local-nvme`: os and models suites failed on missing assets. The coordinator bind-mounted the host directory back, then rebuilt the Workspace on the active `vfio-dev` version, whose spec carries the `/local-nvme` host path (spark-manage `docs/configuration-decisions/2026-11-16-modelos-local-nvme.md`). The rebuild bound `/workspaces` to a new empty claim; the 1000 GiB volume (Retain) was rebound by hand within four minutes and the lanes resumed at 18:05 with every file in place (HEAD, 2,272 jobs). Tools kept in `/tmp` were lost; the coordinator's now live in `ws/coordinator/`.
- **21 UTC audit, F2 (verified): the 15 UTC audit's 40x compared different scenes, and the coordinator ordered on it without checking.** `core-flash-mtp-g176` ran Flash and Qwen3-0.6B, no 8B (`results/index.jsonl:1311`), as do row 7's configurations. Row 7 now holds the two-model receipt; the three-model 52.75 to 54.04 s moves to row 1. The tier work since 17:17 (`5c4b05e9`, `a63f7f88`, `de973117`, `5fe02b22`, about eight boots) left `held` at most 511 and the reads unchanged (the coordinator's own count on `boot-1795022692333625774`: `held` 0, reads a Round equal to 52.75 s's); its cause is capacity: the parked 8B keeps its RAM (`images.rs:159`) and no path parks an idle Instance under pressure. That is number 1's function (one budget across models, quote 308) and comes after the control plane below.
- **21 UTC audit, F1 (verified): the Rust control plane is missing for the harness.** `http.rs` classifies every `POST /modelos/control/*` it has no handler for as `ControlPath::Other`, and `serve.rs` answers it `{"control_plane":true}`: `copies/post`, `loads/<op>`, `load`, `unload`, `policy/<i>/<name>` and its knobs are accepted and do nothing. Done overnight by the omp lane: `native-images` (`1eea392a`), `stats` (`7f234215`), readiness (`89747fff`), every classified route answered and `Unknown` 404 (`c8216707`); the headline scene still fails (`performance adapter failed`, four `bench-headline-qwen3-mixed-modelos-*`). **Order:** a control path without a handler answers 404, then the gap table (every committed configuration's control calls in `eval/perf.py` against `http.rs`), then the control plane as one block (copies and loads, load and unload, policy and knobs, the model state table), numbers 3 and 4 first (one model, no copies).
- **21 UTC audit, F3:** the gap was the laptop's sleep (above). **Not adopted:** a Codex lane for the control plane; the omp lane is in it (`os/server`), and Codex takes G6 at 05:36 UTC from `ws/codex/coordinator.md` as set.
- **Reviews 18 and 00 (checked at HEAD `c8216707`):** landed: the reader in `os/disk/weights.rs`, the RAM tier in `os/memory/tier.rs`, the stage machine in `os/engine/boot.rs` (image to engine reverse lines 41 to 0), models' submodule paths 100 to 74. Open, verified: two advance loops (`body.rs` `poll_native`/`advance_native` :339/:364 and `poll_graph`/`advance` :1467/:1513), 15 `STAGES` (`engine/boot.rs:78`), `engine/training.rs` with no runtime caller, `flash/cpu_layer.rs`, `GPU_SHARE = 0` (`walk.rs:71`), Flash's `MAX_KEYS = 64 * 512` and `MIN_SLOTS = 80` now in `os/memory/tier.rs:25`, `:31`. The omp lane works from `review-2026-11-19T00.md` section 4, steps 1 to 9 and 11, in its own order, interleaved with the control plane. Step 10 is closed: the 11 `strata` names left are `link_name`/`export_name` symbols the linked binary needs.
- **Quote 137 and the composition path:** see the corrected record of "Step 1" in the dispatch above. The coordinator's "wired or deleted" (14:31 and 14:50 on 11-18) loosened an operator word; Flash's composition producer is a design function again. **Quote 346 (01:25 UTC): "可以 recover 代码, 从 git 里面".** The omp lane recovers it next, after the control-plane commit it is in: `git checkout ca28cb4a^ -- models/src/flash/{expert,mmq,prelude,qsa}.rs tests/flash_mmq.rs` and `git checkout 6acae745^ -- models/src/flash/{decision.rs,decision/rows.rs,decision/tests.rs,gdn.rs,hc.rs}`, the module lines, `compile_route` and the `tests/flash_program.rs` and `tests/flash_validate.rs` blocks those commits removed taken back from `git show`, the `tests/flash_mmq.rs` target in `models/Cargo.toml`, adapted to HEAD's moved code (the reader in `os/disk`, the tier in `os/memory`), every suite green, one new commit.

### The control-plane gap table (omp, `9820c0e6`, at HEAD)

`9820c0e6`: a control path this build has no handler for now answers `404` with an empty body, and
`Route::served()` names what is served. `Route::Unknown` answers 404 too (before, nothing answered it,
so a client waited out its timeout). Below is the state of every control call the harness makes, measured
at that commit, in the order the scene runs them. "Answers 200" means real work; "200 no-op" means the
verb returned a receipt nothing acted on - the gap this table exists to close.

| Call | Where | At `9820c0e6` | What is missing |
|---|---|---|---|
| `GET /modelos/control/stats` | `perf.py:110`, `:422`, `:541`, `:607` | 200, real: the registry's Instance table (`id`, `instance`, `state`, `image`, `live`) | nothing for the table; rows carry no tier bytes and no per-Instance cost |
| `GET /modelos_stats` | `perf.py:141`, `:606`, `eval/boot.py:196` | 200, real: the engine counter frame; `boot.py` needs its `control_plane` field | nothing |
| `GET /modelos/control/native-images` | `perf.py:243` (`_source_copies`) | 200, real: `{source, slot, device, bytes}` per published source | nothing |
| `POST /modelos/control/park[ /<name or id>]` | `perf.py:158` | 200 **no-op** (`ControlPath::Other`) | route to `engine::manage(id, Park)`; the name form needs a name-to-instance lookup |
| `POST /modelos/control/load[ /<name or id>]` | `perf.py:166`, `:209`, `:452` | 200 **no-op** | route to `Management::Activate`; the name form needs the lookup |
| `POST /modelos/control/unload[ /<name or id>]` | `perf.py:173`, `:430`, `:436` | 200 **no-op** | `stop_for` + `instance_destroy`; the name form needs the lookup |
| `POST /modelos/control/copies/post[ /<source>]` | `perf.py:478`, `:501` | 200 **no-op** | create an Instance from a published source (the boot's own `create_from_image`, which is not reachable outside `Boot`), and return `{operation, ...}` |
| `GET /modelos/control/loads/<op>` | `perf.py:481`, `:504` | 200 **no-op** | the operation table: state `loading`/`ready`/`failed`, `instance`, `image`, `status` |
| `POST /modelos/control/policy/<i>/<name>` | `perf.py:528`, `:538` | 200 **no-op** | `strata`/`lru` do not exist as a Rust policy: `Policy` is `RoundRobin`/`Deadline` (`os/engine/objects.rs:112`) |
| `POST /modelos/control/policy/<i>/knob/<name>/<v>` | `perf.py:533` | 200 **no-op** | the five knob names the configurations use (`cpu_share`, `resident_prefix`, `swap_budget`, `interval_slots`, `device_wait_mode`) have no Rust field (0 hits under `os/` and `models/`) |
| `POST /modelos_profile/reset` | `perf.py:540` | 200 `{}` (acknowledged, not acted on) | nothing reads a profile counter back, so the acknowledgement is the whole contract |

Consequences measured on the tree, not inferred: `19` committed scenes name `policy`, so each one runs the
policy its Instance was created with and records the name it asked for (a `policy` reply the owner never
produced, since the path is a no-op). The `device_wait_mode` knob of `flash-qwen-strata-spin` was to A/B
the window's waits, so both arms ran the same system. `copies/post` is what `headline-qwen4-modelos`,
`agent-trace-qwen-0_6b` and `headline-qwen4-parkwake` use to make their three Instances, so none of them
can start today; the two `source_copies` scenes (`headline-qwen2-mixed-modelos`, its probe) take the same
path with one source each.

## After the 15 UTC audit on 11-18 (15:58 UTC)
Audit `detour-2026-11-18T15.md` (copied to modelos-control `audits/`), each finding checked against its records first (quote 320).

- **F2, Flash with 0.6B and 8B resident: a function defect, verified; the coordinator's 15:18 "nothing to chase" was wrong.** `boot-1795013799435075370`, all 34 fenced Rounds: `held` stays 0 with the tier at 0x200 slots (`ROLE_GRAPH_RAM_TIER given=0`, no VRAM chunk given), so every Round reads 5,594 to 6,989 parts from the disk again and the second request reads what the first read. Design G3: a RAM tier keeps missed blobs; quote 343 asks for function. One correction to the audit's arithmetic: of a Round's about 3.1 s, `gpu_us` is 2.04 s (co29: 16 ms) and `fill_us` 0.8 to 1.5 s; the GPU time is the three of seven weight groups that missed VRAM (`ROLE_GRAPH_VRAM groups=4 of 7`), mapped from uncached RAM and read across PCIe by every launch, the same class as G9's program banks. The C system's figure for this scene, 1.25 to 1.35 s to the first token (`core-flash-mtp-g176`, plan.md section 2), compares only roughly (its prompts were ShareGPT's). **Order for the omp lane:** after the Body commit it is in, (a) the RAM tier keeps its misses when no VRAM chunk is given, checked by one three-model boot (`held` above 0, the second request's reads a Round below the first's); (b) the placement the design gives this scene, the unified budget: the idle 8B cedes VRAM (park) while Flash serves, so Flash's groups and cache chunks reach VRAM (quote 343 step 3, "park moving VRAM chunks down", and numbers 7 and 1).
- **F1, the order: verified in part.** The operator's words set "before optimization" only (quote 286: "开始优化之前必须确保架构正确, 代码干净, 清理掉不用的"; 343; 345); the serial order "cleanup, then function, then numbers" was the coordinator's, corrected in quote 345's section above. Verified: the Rust system has never run through `./modelos bench run` (the last ModelOS `bench-*` job is the C system's, 11-14 07:26); `cold-start-modelos.json` still names the C loadgen. **Decided:** each number gets one run through `./modelos bench run` with its committed configuration as soon as its path runs, interleaved with the cleanup; plan.md's repeats and the quiet host once at the end, before optimization (operator 11-13, "这些记住": subset checks, one full run at the end). First pieces: the harness drives the Rust system, and number 1's headline configuration is written. Time estimates per step: no operator word asks for them, so none are added; plan.md's dates stand as written.
- **F3, the coordinator's code: the reading stays, its source named.** Quote 341/342 changed the role from quote 333's "能不能你来?" to "你来监督"; the sentence in "Quotes 341 and 342" now says it is the coordinator's reading.
- **F4: verified, nothing to undo.** `6cbf5899` (14:46) came from the omp turn that began 13:50, before quote 343's order reached the lane (14:51); it stays (no revert), and its fix `d6b14ccd` is confirmed on the boot path. omp's COORDINATION entry stamped `2026-11-18T17:05:00Z` joins the cont.md headers it is to correct (15:21).
- **Smaller, verified:** Flash's throughput half of number 6 has no Rust measurement (every boot asks one token; "decode near Strata's per token" was never measured), so it is a step 4 gap. `/workspaces/core/g2-probe` is 28 GB with six `cold*` builds and `banks*`/`family*`/`programs*` intermediates: under quote 290 ("不能有多个编译产物") the derived builds go, except the one G2's next step builds on; the `newcap*` captures are raw data and stay. To the omp lane, whose probe it is.

## Quote 345: the standard test plan, and every number before optimization (14:54 UTC on 11-18)
The operator: "怎样标准的测试方案? 功能弄好, 数字都得有, 再继续考虑优化." Function (quote 343's steps 1 and 3), code (step 2) and **step 4, every number measured to the standard**, all come before optimization; the operator's words (quotes 286, 343, 345) order nothing among the three, so they interleave (corrected after the 15 UTC audit, below).

**The standard** (`docs/osdi/plan.md` sections 1 to 3, and "What standard means" below): one entry point, `./modelos bench run <experiment or claim>`, with a committed configuration in `eval/bench/experiments/`; the frozen setup of plan.md section 1 (one launcher, tap networking, the local-NVMe timing disk, the quiet host for final runs: `kubectl cordon g485`, no other lane's job, load below 0.5); complete HTTP/SSE requests with tokenization on the server; repeats as plan.md section 2 sets them (closed loop 5 runs, median with min and max; open loop 3 traces; cold start 5 fresh guests; activation 5 to 10 samples; offload 3 runs); outputs against each engine's own reference as a mismatch rate, never a gate (quotes 156 to 158); the strongest baseline at its own best documented settings (quote 182); raw data kept; the table regenerated by `./modelos bench report`.

**The ten numbers and their experiments** (`./modelos bench list`; the ModelOS configurations were written for the C system and are rerun on the Rust one, the baselines' runs on the frozen setup stand):

| # | Number | ModelOS experiments | Baseline experiments | Missing before it can run |
|---|---|---|---|---|
| 1 | Models per GPU at the same SLO | `headline-qwen4-modelos`, `headline-qwen2-mixed-modelos`, `headline-qwen4-parkwake` | `qwen4-vllm-sleep1`, `qwen4-vllm-sleep1-parked`, `sglang-level1`, the cold-start and activation baselines | the real headline scene (0.6B, 8B and Flash with copies or fine-tunes, Azure Functions arrivals, Azure LLM lengths, the largest count at 99% SLO), as a committed configuration |
| 2 | Cold start to the first token | `cold-start-modelos` | `cold-start-criu`, `cold-start-sglang` | nothing |
| 3 | Activation to ready | `activation-modelos-qwen` | `activation-vllm-sleep1`, `activation-strata-fresh`, the lifecycle baselines | Flash's activation in the same configuration |
| 4 | Qwen3-0.6B SLO goodput | `q1-rates-modelos`, `q1-192-modelos`, `qwen3-06b-b128-modelos` | `q1-rates-sglang`, `q1-rates-vllm`, `q1-192-vllm`, `qwen3-06b-b128-sglang`, `qwen3-06b-b128-vllm` | nothing |
| 5 | 8B and 27B first token and time per token, B1 and B16 | `qwen3-8b-modelos` (and `-first`, `-frame-b1`), `qwen38-27b-nvfp4-modelos` | `qwen3-8b-sglang`, `qwen3-8b-vllm`, `qwen38-27b-nvfp4-sglang`, `qwen38-27b-nvfp4-vllm` | 27B's first token (G6, Codex) |
| 6 | Flash first token and throughput, 1 and 4 clients | `flash-sharegpt-1client`, `flash-sharegpt-4clients` | Strata 0.1.45.3 on the same prompts (`eval/strata`) | G2's prefill path as function (quote 343, step 3) Actual window r39 first round:1471 disk expert fetches (4422 part/PLE reads),2.646..3.350GB payload,idealNVMe182..231ms vs2.780s fill;46round source-count bounds in [report](reports/qwen35-native.md). Exact per-source bytes remain open. |
| 7 | Models together beyond VRAM | `flash-qwen-strata`, `flash-qwen-lru` | `result1-linux` | nothing beyond row 6 |
| 8 | Agent traces with a prefix cache and disk offload | `agent-trace-qwen-0_6b` | SGLang HiCache and Strata on the same traces | the disk tier (C), the baseline configurations |
| 9 | What the OS-only policies add | none | the same system with one policy removed | the ablation configurations over number 1's scene (E) |
| 10 | Memory left for the model | none (`ROLE_MEMORY before_models`, `c1bd48ad`) | vLLM and SGLang memory reports on the same GPU | a configuration for both sides: VRAM and RAM left for weights and KV, and plan.md's idle cost (host RSS, VRAM and CUDA context per parked model, how many fit) |

Besides the ten: `short-requests-modelos` (why an OS: short requests, against SGLang with `busy_poll`) and the copy-engine overlap of story section 3.5. Owner: the omp lane (quotes 341 to 343); final runs take the quiet host, so the lanes agree on the window in COORDINATION.md.

## Quote 343: performance stops; function and code first (14:48 UTC on 11-18)
The operator, after the list of the 12 UTC review's verified findings: "停掉 性能, 确保功能和代码合理". It supersedes the orders of 14:30 and 14:40 (quotes 341 and 342 stand: the omp lane does the work, the coordinator supervises every half hour).

- **Stopped:** the copy-engine share over PCIe, the body's lanes for speed, G9's second part, G4's device plan, and every tuning step or speed measurement as a goal. Numbers stay recorded where a function step produces them; none is chased.
- **Order for the omp lane** (COORDINATION.md, 14:50 UTC):
  1. Function at HEAD: `tests/qwen_native_program` passes again (`81c19cb4` caps the Step's prefill rows to `policy::plan`'s rows, 106 and 85 of 128), every suite green.
  2. Code: the 12 UTC review's steps 1 to 11 (the section below): one Body, the boot stages as the owner's activation Step in `os/engine`, one tier and one reader, one GDN, `engine/training.rs` wired or deleted, `os/model` on resources only and models on os's root interfaces, the `strata::` export names, `flash/ple.rs`'s facts from the Image, the `i32` errors, the `/local-nvme` paths; the Flash composition path (about 4,892 lines without a caller outside tests) wired as the second producer or deleted, one recorded decision.
  3. Function the design names that no boot has shown: a prompt through the prefill template in a boot (G2 as function: the right first token against the reference, speed not a goal); several live prompts each through its own rows; Flash parked and reactivated with its VRAM chunks moved down. G6, 27B's first token, stays Codex's after 05:36 UTC on 11-19.

## After the 12 UTC review on 11-18 (14:31 UTC)
Review `review-2026-11-18T12.md` (HEAD `c0c0bfde`, before the afternoon's commits). Each finding checked at HEAD `7d914d8e` (quote 320).

- **Still true:** the Body is not merged (`GraphBody` at `body.rs:658`, `enum Body` at :2483, the file now 2,568 lines); `image/boot_stages.rs` (1,772 lines) holds 41 non-comment lines into `crate::{engine,server,platform}` (39 in the review; the two more are the coordinator's `ROLE_MEMORY` line, `c1bd48ad`); `engine/training.rs` (428 lines) has no caller outside its test; models reach 98 os submodule paths (97); `flash/ple.rs` keeps the model's facts as constants (`HEADS` 16, `HEAD_DIM` 160, `ROW_BYTES` 90, `EOS` 248,044, the two tables); `flash/expert.rs` and `flash/qsa.rs` have no caller outside tests; no boot has run a prompt through a prefill template.
- **Overtaken since:** G8 (`3ecbfaa2`, `35c5e2a0`: the window's waits are device semaphores); the walk's weight reads are on four lanes (`f3c62213`); the DIAGNOSTIC counters are gone (0 in `models/` and `os/`); G9's order (above: part one done with its cause corrected, part two behind G2).
- **Order for the omp lane (quotes 341 and 342; quote 286: "开始优化之前必须确保架构正确, 代码干净, 清理掉不用的"):** the failing `qwen_native_program` cohort test, then G2, then G5 as the review's steps 1 to 3 (one Body; the boot stages as the owner's activation Step in `os/engine`, which removes the 41 reverse lines; one tier and one reader in `os/memory` and `os/disk`, the body's loads on the four lanes among them), then G4 with G2's recapture, then the rest of the 14:30 list, then the review's steps 4 to 11 (one GDN, `training.rs` wired or deleted, `os/model` on resources only and models on os's root interfaces, the `strata::` export names, the Flash constants from the Image, the `i32` errors, the `/local-nvme` paths from the paths file). The review's coordinator items (Flash constants, the models side of the dependencies, the GDN merge) are the omp lane's now.

## Quotes 341 and 342: the omp lane optimizes, the coordinator supervises every half hour (14:23 UTC on 11-18)
The operator: "你让 omp 继续优化? 你来监督" and "你让 omp 继续优化? 你来每半小时监督". From 14:30 UTC on 11-18 the omp lane carries all optimization and design work (its order is in COORDINATION.md at 14:30: the failing `qwen_native_program` cohort test first, then G2, G4, several live prompts, the share over PCIe by a copy engine, the body over four lanes, parking moving VRAM chunks down, G7 and number 10, G9's second part only if it pays). The coordinator's reading of the two quotes (the change from quote 333's "能不能你来?" to "你来监督"): the omp lane develops and the coordinator supervises; every 30 minutes it reads the omp lane's commits and cont.md, checks each claim against the job records, keeps this file current, and corrects the lane in COORDINATION.md and `ws/flash/resume-msg.md`.

## G9: the window's code in VRAM (13:02 UTC on 11-18)
**The GPU window is ten times faster.** A graph Image's program banks were mapped in place from the RAM program arena, and every RAM mapping is GPU-uncached (`page_tables::pte`, REGULAR_RW_ATOMIC_UNCACHED), so each launch fetched its code across PCIe; Qwen's code is uploaded and runs near SGLang. `20bd6a0c`: the activation places the program arena in VRAM (104 MB, 26 banks) before the cache's chunks, maps each program alias to it, maps the arena whole as staging, and the model copies each bank up with the cache's chunks (`cache_placed`) in its first round and the first after a park.

| boot | change | 8-row round, GPU | one-row round, GPU | first token cold / after a park | picks differing from `r101` (of 256) |
|---|---|---|---|---|---|
| `co1` to `co3` | before (SYSMEMBAR chain, `c47d2e57`) | 150 to 164 ms | 78 to 92 ms | 13.9 to 14.8 s / 5.22 to 5.29 s | 0 |
| `co5` | one INVALIDATE_SKED_CACHES a root, QMD_SCHEDULE chaining (`c0c0bfde`) | 148 to 161 ms | 79, 93 ms | 14.14 s / 5.19 s | 1 (255) |
| `co6` | captured membar type and task chasing (`a04f566e`) | 153 to 172 ms | 89, 105 ms | 13.69 s / 5.16 s | |
| `co7` | captured membar type, no task chasing (`c39e3f30`) | 147 to 162 ms | 81, 94 ms | | 1 (255) |
| `co9` | program banks in VRAM (`20bd6a0c`) | **16 ms** | **10 ms** | 11.25 s / **2.76 s** | 3 (81, 127, 255) |
| `co10` | the same | **16 ms** | **10 ms** | 11.50 s / **2.63 s** | 1 (170) |

Diagnostic, one boot each, 0.6B and Flash, 8 vCPUs, the Strata prompt twice. A one-row round is now about 5 us a launch. A warm round is about 155 ms, of it 16 ms the GPU window and about 85 ms the CPU share, so the CPU share and G2 are next; keeping the captured dependencies (G9's second part) can save at most a quarter of 16 ms (the capture's critical path is 1,559 of 2,093 QMDs) and waits behind them.

**Fixed at 13:14 UTC on 11-18: the CPU share's rows changed after they were written (`8a1ce4ce`).** The board's entry count sat in a field of its own, written by the walk before it moved the generation. A helper that found the last generation fully taken could read the next one's larger count in that gap, take one entry past the old end with a compare-exchange that still matched, compute it over a mix of the two steps, and count it as done for the new generation; the walk then raised `flag` while a legitimate helper was still writing `ymiss`. Counted: `late` 18 and 23 in `co11` and `co12` (helper computes during which the walk moved on), no two walks at once. This is the deviation chased since `r103` on 11-17 (rows changed mostly to zeros because the stray compute's rows were not routed in its mixed step). The count is now in the board word with the generation and the cursor. `co13` to `co15`: `late` 0, every pick equal to `r101`'s at all 256 positions in 3 of 3 boots, first token 321 in both requests; the first token 11.17 to 11.67 s cold and **2.61 to 2.65 s** after a park; a warm 8-row round's GPU window 16 ms and its CPU share 81 to 91 ms (`compute_us`).

## After the 09 UTC audit on 11-18 (12:24 UTC)
Audit `detour-2026-11-18T09.md`, review `review-2026-11-18T06.md`. The coordinator stopped again from about 07:10 to 12:15 UTC. Each finding checked (quote 320).

**Highest priority (quote 337, "现在最高优先级的是什么?"): G9's second part, the window as captured.** Every boot shows it: a one-row round runs 1,954 launches in 78 to 98 ms of GPU time, an 8-row round 2,125 in about 157 ms, so about 40 us a launch is fixed cost of the serial chain. `prefill-512` has 165,528 QMDs: on this chain G2's consumer would cost seconds. The capture keeps 238 forks a round (`DEPENDENT_QMD1` enabled), 179 joins with dependence counter 2 and 52 with 3, actions SCHEDULE (1) and DECREMENT_DEPENDENCE (4), and `CWD_MEMBAR_TASK_CHASING_ENABLE` on every QMD (word 10 bit 30); `launch::captured` zeroes words 0 to 8 and 10 and `encode_captured` chains every launch to the one before. The C system kept the captured dependencies (`model.c` 917 to 942). Measure: the one-row round's `gpu_us` in the same boot.

- **F1, the main number has not moved for 22 hours: verified.** `r155` (09:37, `691f1c30`): first token 13.66 s cold, 5.32 s after a park (`done.json`); `r109`: 13.9 s and 5.05 s. Row 6 below is updated.
- **F2, G9's dependency half not started: verified;** it is the coordinator's first item now (above). The one-position deviation stays recorded as a rate, off the critical path: `r142` to `r151`, 7 of 9 boots equal `r101` at all 256 positions.
- **F3, G2 held by the 85% gate: verified.** The gate was the coordinator's (03:49). It is now: a capture starts when `df -h /` shows below 87%; the derived probe builds in `/workspaces/core/g2-probe` (about 19 GB, builds of family inputs, no raw data) go first, except the one the next capture builds on. The C-era builds the audit named are 1.8 GB, not 10.
- **F4, Flash reads at an eighth of Qwen's: verified from the audit's lines;** `WeightReader` has one read in flight. To the omp lane after G2's capture: the Flash body and the miss fills through the native body's reader (several queues, many reads in flight, DMA to the destination), and the fill's bytes on the checks line.
- **F5, `./modelos build` without `--inputs` replaced the Flash Image (`r154`): verified.** Every Flash boot builds with `--inputs kernels/capture/image/inputs-qwen3-0.6b-and-flash.json`.
- **Codex's item 2 was already answered by the omp lane (05:10, COORDINATION.md: no QMD was ever posted): verified;** `ws/codex/coordinator.md` now starts from that answer.
- **Kind 2, quote 337 read as an order: verified;** the file now says the operator asked, and the coordinator decided. **Kind 4, quote 327 on the Flash path:** F4.
- The DIAGNOSTIC counters on the checks line (`30f9ae73`, `0ee52d78`, `7c24f841`) go after the `co1` to `co3` boots are read.

## The coordinator's own work (quote 333, from 23:49 UTC on 11-16)
The operator: "能不能你来? 为啥做了这么久这些东西还是没搞好? / 停下别的 lane." `flash` and `codex` are stopped, by STOP files and exact pids. The coordinator does the work itself in the Workspace and commits as it goes. AUDIT and REVIEW keep running.

**Flash's first Op on the native path:**
1. Done: `98da2b56`.
   - `image::Programs` is the program list an activation uploads. It is either a native directory, or the list a model binds for a graph Image.
   - The module loader, resolver and Code take it.
   - A module named by several entries is staged, uploaded and mapped once. Flash has 269 kernels in 24 modules.
2. Done (`fb944065`): `FlashContext::kernel_bindings` adds the three import providers as callable-only bindings. The prompt header names them: `vprintf` and `__assertfail` in `nv_module`, and `__cuda_syscall_asmFuncs` in `nv_asm`. The native resolver then binds the 9 modules that import them, which hold 196 of the 269 kernels.
3. Next: a bound-source path for Code, Resources and Acceptance.
   - It reads the program list from `kernel_bindings`, the bytes from `GraphBody::input`, the model from `GraphBody::model`, and a compute channel from the same pool.
   - After `flash_body`, the boot stages route the graph Image through Code, Resources and Acceptance, and through the model's own `bind_execution`.
   - Then the first Flash Op, then one Flash request against Strata.
3a. **Found at 00:15:** the graph body's arenas are pinned RAM buffers, and nothing maps them into the GPU address space. That code was in the deleted registry stage. In the native path, `Upload` copies a `Body`'s RAM parts into VRAM.
    - So the order becomes: make the one `Body` read the parts a graph Image declares (the merge in item 4), then run `Upload`, `Code`, `Resources` and `Acceptance` unchanged with `Programs::Bound`.
    - `FlashSlot` holds no registry and compiles no Programs yet. `flash::program` has its own `Entry` and `Function` beside `image::modules`. The first Flash Op needs `FlashSlot` to compile its Programs from the bound registry.
**Merge design (coordinator's decision, quotes 191 and 335).**

*What the Image declares.* A graph Image declares tensor banks; each has spans, a tier and alias VAs (`image/tensors.rs`).
- Flash's captured QMDs and pushbuffers carry absolute addresses, and `BankBinding` requires each mapping at its bank's selected VA. So placement at a declared VA is part of the format.
- Native Images patch their addresses at bind time and take allocator VAs.

*The one Image format is the bank model.* Native Images are emitted in it as banks with no alias. `ImageFormat` then keeps one kind.

Steps:
- **M1.** One loaded-parts view, implemented by both bodies. It exposes:
  - each part's RAM pieces, tier and optional alias VA;
  - the program list (`Programs`) and payload;
  - the instance and the next Step id;
  - a model the body already bound, if any.
- **M2.** `Upload` copies every VRAM-tier part to VRAM and maps every RAM-tier part in place, with no copy.
  - Checked at 00:30: `flash::program` builds launches from the registry's code mappings and the operand mappings it is handed, so Flash's tensors relocate, and allocator VAs suffice for now. Alias placement stays available through `Space::reserve_at` for captured templates that need it.
  - Native `Code` uploads Flash's 24 modules straight from the Image bytes (`GraphBody::input`), so the graph body's program arena is not needed.
  - For Flash, M2 is therefore: map the graph body's RAM class arenas for the GPU, and pass those mappings as the tensor parts.
  - The first Op runs from pinned RAM. Moving hot banks into VRAM is the placement policy's job later (design item 6).
- **M3.** `Code`, `Resources` and `Acceptance` take that view. A graph Image passes `Programs::Bound` and its pre-bound model.
- **M4.** One registry type: `flash::program`'s `Entry` and `Function` give way to `image::modules`'s.
  - Checked at 00:35: `FlashSlot::prepare` already emits a round's Ops (GPU program keys, CPU Expert walks), but no GPU Program is prepared on its `GpuDevice` for those keys. `build` still makes the zero walk (`models/src/flash/runtime.rs:150`).
  - M4 therefore compiles Flash's Programs (`flash::program` window, commit, draft and prefill) from the bound registry, prepares them on the slot's device under the keys `prepare` emits, and resolves the walks.
  - Then the first Flash Op runs.
- Also checked: `Resources` asks a model only for `state_layout` and its uploaded modules, so Flash goes through it unchanged. M3 is a graph constructor for `Code` plus the boot route.
- **Progress at 00:45 on 11-17:**
  - M2 and M3 are in (`ecf4e06c` Code's graph constructor and `residency`; `7cfb9d23` the boot route). The role check passes.
  - In `graph-native-route-r1` the Flash body loaded (2,106 loads, 5.17 GiB) and `ROLE_FLASH_RESIDENCY mapped parts=2`. Then Code found no compute channel.
- **Design item found (compute contexts).**
  - The captured GPU bring-up has two compute contexts, and every bound Instance holds one exclusively (`bind_execution` takes a `Channel`). So at most two models are active, and Flash, third after 0.6B and 8B, gets `Missing`.
  - The design has one owner posting every Instance's Steps, so Instances share a compute context through the owner's device list (`Step::post_ready` already takes the devices). A Step's activation then parks no one to find a channel.
  - Until that lands, the build inputs carry 0.6B and Flash only (`f87124a5`), and 8B returns with the fix.
  - **Done, 06:10 UTC on 11-17.** Instances share a compute context as views of one hardware channel. Each view keeps its own pending table and release words. A per-channel share record holds the Ops all views have in flight, which stay below the FIFO's depth. A view takes the producer index from USERD before it posts. When every compute channel is taken, `take_compute` lends the channel with the fewest views as one more view, so no Instance is parked to free one. While its channel is shared, a Qwen round re-establishes the context's local memory and windows, which another view's Program may have set. 8B is back in the build inputs.
    - `graph-native-route-r57`: 0.6B, 8B and Flash all bound (`exhausted loaded=3`, Flash as instance 3 on a shared channel). Flash returned `[4, 5, 6, 24218]`, the same tokens as alone. The 0.6B request that followed matched its reference on all 128 tokens.
    - With 8B resident, Flash's RAM Expert cache got no slots, and every Expert was read from disk; the tokens did not change.
- **Progress at 01:29 on 11-17 (UTC):**
  - `graph-native-route-r4` failed at Acceptance with `Invalid`: Flash reported only its captured templates' push count, and `Storage::validate` needs room for context setup, descriptor publication and the timer. The rule now lives with `Sequence`, and Qwen and Flash both call `StagingLayout::for_launches` (`7e52b245`).
  - `graph-native-route-r6` bound the Flash Instance through the same Code, Resources and Acceptance (`ROLE_FLASH_ACCEPTANCE bound instance=2`). Retaining it then failed, because `Completed` knew only a native Body and Upload. It now holds a graph body, residency and program list too (`4e1ae329`). Parking a graph Instance waits for M5.
  - `graph-native-route-r7` passes: Flash's Image is read, its Instance is registered, and its banks are loaded, mapped and bound. The catalogue walk ends with both Instances retained (`exhausted loaded=2`).
  - M4a is in (`78639906`): `flash::program` records through `image::modules` entries. A Flash kernel is the entry whose source is `Model::kernel_binding(index).program()`. Tests pass: flash_program, flash_binding, qwen_native_program (16), qwen_module_activation and the models lib (17).
- **Found at 01:28 (verified on the shipped Image): Flash's tensor banks overwrite each other in RAM.**
  - Every one of the 389 tensor banks and 7 control banks has span offsets that start at 0 inside its own bank.
  - `graph_loads` uses the span offset as the class arena offset (`destination_offset: span.offset`), so all banks of a class land on the same bytes.
  - The tensor arena is 0x5bc00000 bytes (the largest bank), while the banks hold 7.77 GB. `graph_body.rs`'s header reads the overlap as shared packed bytes; it is this bug. Program banks had the same bug and were fixed (`index * bank.bytes`).
  - The recorder also locates every weight by the VA the Image declares for it (`program::locate(operands, w.native, ..)`). So the M2 note above ("allocator VAs suffice") is wrong: each bank must be mapped at its own alias VA. The 396 alias VAs are not contiguous.
  - Fix, in this order:
    1. Each bank gets its own 2 MiB-aligned base in its class arena, with at least 1 KiB before the next one for the sector reads' leading and trailing bytes.
    2. The page tables map a part of an Object at a given VA.
    3. `Residency` maps each RAM-tier bank in place at its alias VA.
    4. Code and Resources pass those mappings as the model's operands.
  - Steps 1 to 4 are in (`fe243482`), with the os lib (407), models lib (17), flash_program, flash_binding, qwen_native_program (16) and qwen_module_activation tests passing. `graph-native-route-r8` checks them on the GPU.
  - `graph-native-route-r8` passes (01:38 UTC): `ROLE_FLASH_RESIDENCY mapped parts=0x18c`, so all 396 banks are mapped at their alias VAs (about 116 ms), and the Flash Instance is bound and retained.
- **M4b, checked at 01:41 UTC on the shipped Image:**
  - The Image's graph part holds 10 captured templates in 4 kinds: kind 0 (rows 1, 6, 8; 1,948 to 2,093 QMDs), kind 1 (rows 8; 2,393 QMDs), kind 2 (rows 1, 6, 8; 23 to 37 QMDs) and kind 3 (rows 1, 4, 6; 280 to 292 QMDs, 5 pushbuffers).
    - Correction at 01:50 UTC, from the capture tool (`kernels/capture/image/program_templates.py`, `KINDS`): kind 0 is `window`, 1 `window-slots`, 2 `draft-prompt` and 3 `draft`. The 01:41 line called them window, prefill, commit and draft, which was a guess and wrong.
    - From the same tool: a template's counters are the release semaphore addresses its QMDs enable (words 15, 24 and 28, control bits in words 9 and 10), and each fence is the value observed there at completion. Each pushbuffer ends in a four-word completion release. A QMD's `source` is its own captured address.
  - Each template carries its QMDs (a 256-aligned, increasing 384-byte record address `source` plus 96 words), its pushbuffers, counters, fences, waits and ranks (`os/image/graphs.rs`).
  - No code compiles a template into a Program yet: `graphs` is read only for `execution_layout`'s counts. `FlashSlot::prepare` emits stage keys from `prompt_step`, which no device has a Program for.
  - Live roles (shipped Image): `tok` 0x7ef18bc44800, `x` 0x7ef18bc59600, `out` 0x7ef18bc59200, `plan` 0x7ef18bd36400; plan staging 0x7ef6de166100, cap 80 rows, staging_cap 16.
  - **Addressing, decoded at 01:42 UTC from template 4 (kind 2 `draft-prompt`, rows 1):**
    - QMD program addresses fall inside program banks at their alias VAs (QMD 1 to 4: bank 14 + 0x104400; QMD 5: bank 11 + 0xc1e00). So a replayed template needs each module's bytes in place at its program bank's alias VA, not Code's relocated upload.
    - Constant bank 0 addresses fall inside control bank 0 (+0x153040 onward, 0x800 apart). Control banks are already mapped at their alias VAs (r8).
    - QMD 0 has no program address.
    - The pushbuffer's tail (0x206a0ffb0) and counter 0 (0x206a3eedc, 4 bytes, fence value 6) are in the capturing process's own memory, outside every bank. The replay supplies or patches them.
    - The captured driver windows are local 0x7eff41000000 and shared 0x7f0000000000. Resources leases its windows elsewhere (0x4_0000_0000 and 0x5_0000_0000 for Flash in r8).
  - So the template compiler needs, in order:
    1. program banks at 2 MiB-aligned bases (until `bf1b15fc` at `index * 2 MiB + 512`, which no page mapping can place), mapped in place at their alias VAs. In since `bf1b15fc`. `graph-native-route-r9` passes (01:45 UTC): `ROLE_FLASH_RESIDENCY mapped parts=0x1a6`, so 26 program aliases and 396 tensor and control banks are all mapped at the VAs the Image declares;
    2. the captured windows reserved at their own VAs for a graph Image;
    3. the QMDs placed so the pushbuffers' references hold, or the pushbuffers rebuilt from the QMD list through `Sequence`. `Sequence::kernel` encodes a QMD from an entry's `Prepared` and chains each run with its own release fields (`q[9]`, `q[17]`), so a captured QMD needs a `Sequence` entry that places its 96 words and overwrites those chaining and release fields with the Program's own;
    4. the counters and the tail given owned, mapped storage;
    - Done at 01:48 UTC (`cbbe20a4`): `launch::captured` and `Sequence::captured` replay one captured QMD through the one recorder. They keep its code, constants and geometry and give it the Program's chain and release; a unit test covers it, and the os lib passes (408).
    - **Checked at 01:48 UTC:** every captured QMD is version 5, and ranks are the QMD order (template 4: 0 to 22). Some QMDs have a zero grid (words 39 to 41): 2 in each `draft-prompt` template, 3 in `window-slots` and the rows 6 and 8 windows, 15 in the rows 1 window and in every `draft` template. Template 4's QMD 0 is one of them; its program address is set only in words 59 and 60 (0x7eeb9e104400, inside the program banks). These grids are the templates' patch points, which the counters, fences and waits fill at run time. That semantics is decoded next, before a template is posted.
    5. then template 4 (`draft-prompt`, rows 1, 23 QMDs, no waits) prepared on `FlashSlot`'s device and posted as the first Flash Op.
- **First Flash Op, 01:54 to 02:45 UTC on 11-17 (each step committed and checked on the GPU):**
  - `2be14f06` `compile_template`; `114070f2` `FlashSlot` compiles the window template for a round's rows and prepares it on its device; `da7a046b` the graph-image boot sends one Flash request (binary `/generate` body, 3 prompt tokens, 1 output token).
  - r12: the request was refused before `prepare`, because Flash's `normalize` read `position` as a Work's last token. Qwen reads it as the first. Fixed in `2cef74a1`.
  - r13: the first Flash Program was prepared and posted (`ROLE_FLASH_ROUND prepared template=1 rows=3 kernels=0x81a`) and never fenced. The fixes below came one per boot:
    - `fbf3d9e0`: the 144 window waits all have the original wait kernel as consumer (one block, spinning on a tensor bank 232 flag that the CPU Expert walk advances). They are left out until the walks run in the same Step.
    - `64c3a8a9`: every captured constant bank 0 holds the captured driver windows (local 0x7eff41000000, shared 0x7f0000000000), so a graph model names them (`Model::driver_windows`) and Resources reserves them in place.
    - `68371a18`: every captured QMD asks for 1,824 bytes a thread of local memory (`SHADER_LOCAL_MEMORY_HIGH_SIZE` 0x72, from NVIDIA's `clcec0qmd.h`). The pool was sized from entry metadata (96 bytes). `Model::local_bytes_per_thread`; Flash's pool is now 3.56 GiB.
    - `0eb2eddf`: captured QMDs carry a dependence counter (2 on a join) and REQUIRE_SCHEDULING_PCAS. Words 0 to 8 are now the OS encoder's.
    - `d07eb911`: each replayed launch reports its ordinal through release1, and a stuck round names the last that finished.
  - r18 (02:43 UTC): 171 of the 1,930 launches complete. Launch 172 never does. It is `strata::kernels::block_topk_cluster_kernel` (qsa_select.cu; grid 1x6x1, block 1024), right after `block_scores_multi_kernel`. The 171 before it are the first layers, from `gdn_conv_kernel` on, which shows the replay itself runs on the GPU.
  - Not done: the round writes none of its inputs. The Live ports (`tok`, `pos`, `step`, `seq`, `plan`, flags) still hold the Image's initial bytes, and no Expert walk runs: the window's `doorbell_publish_res_kernel` publishes routing to the `x`, `ids` and `seq` host ports for the CPU walk. A top-k selection over scores from unset inputs can fail to converge, which fits the stall; this is not yet verified.
  - Next, in order:
    1. Decode the host side of the Live ports from the capture tools (`kernels/capture/image/initializers.py` `live_roles`, `kernels/capture/offload/live_bindings.py`, `prefill_state.py`): what a round writes before its Program, and what it reads after.
    2. Give `FlashSlot` the CPU view of the RAM banks and write a round's inputs into the ports before the post.
    3. Run the Expert walks as CPU Ops in the same Step, releasing the wait flags, and put the wait kernels back.
    4. Read the `out` cells from the bank they live in, not the Resources readback Object at another VA.
- **First Flash request end to end, 03:09 UTC on 11-17 (`graph-native-route-r24`):** HTTP 200 with `output_ids [0]`, text "!", `finish_reason length`, then `[DONE]`. The path is the design's: request, OS owner, `FlashSlot` writes the round's inputs, the window template (1,930 captured launches) is compiled, prepared and posted, the GPU fences, the token is read from the `out` port, and the text component frames it.
  - The fixes on the way, one per boot:
    - `51b75bc8`: the round's inputs go into the Live ports as Strata's `Verifier::stage_inputs` writes them (token, QSA step, positions per head, flags cleared).
    - `24966ff6`: a replayed QMD keeps its QMD_TYPE. Launch 172, `block_topk_cluster_kernel`, is a thread block cluster launch (type 3 to 5); as type 2 its `barrier.cluster` never completed. With that, r20 fenced the whole window.
    - `9c2ca234`: `out` is one int32 a row (the Verifier maps T * 4 + 16 bytes), not one i64.
    - `c5de0108`: a graph Instance enables no dynamic prefix. Flash saves and restores none, and the Flight held its output for one.
    - `9cdf22f4`: the request is JSON, framed by the text component. The binary body's piece hook skips a token with no piece, so the stream stayed empty.
  - The token is not yet Strata's. Still missing from the round, each a piece of the original Verifier's window:
    1. the Expert walks: the window's `doorbell_publish_res_kernel` publishes routing to the `x`, `ids` and `seq` ports, and the CPU computes the missing Experts into `ymiss` and advances the wait flags. The wait kernels are left out until then (`fbf3d9e0`).
    2. the PLE rows: `gather_batch` writes them into `h_ple_` on the CPU.
    3. the commit after the window (`h_commit_`: n_keep, n_keep - 1, then positions) and the draft (MTP) path for later tokens.
  - Checked at 03:11 UTC, for (1):
    - The design's rendezvous already exists in the OS. `Op::Cpu` waits on a `producer` word and stores its `release` word, and a GPU consumer in the same Program acquires that word in the pushbuffer (`Sequence::wait_external`, `launch::acquire_external_pushbuffer`). This is what the capture tool's "every window wait must lower to a device semaphore" means.
    - Nothing creates or publishes a CPU `Assignment` (`os/engine/cpu/dispatch.rs`), so no AP runs a CPU Op. A model round's Step is posted with the GPU device alone (`post_gpu`: `post_ready(&mut [native.device_mut()])`).
  - Next, in order:
    1. At Flash activation, publish one CPU `Assignment` (queue plus `ProductionKernels`) on a dedicated AP. `Runtime` names its CPU device beside its GPU one, and `post_gpu` posts a round's Step to both.
    2. `compile_template` lowers each wait to `wait_external` on the wait's flag and value (tensor bank 232, mapped in place) instead of leaving the wait kernel out. `FlashSlot::prepare` emits one CPU node per wait, concurrent with the GPU node: producer `seq` at the layer's count, release the wait's flag. Its first kernel is the zero walk, which computes nothing.
    3. The walk computes the missing Experts (`flash::cpu_layer`, `ProductionKernels` with the RAM-tier Expert weights registered) into `ymiss`. The PLE rows are gathered from the 28.8 GB PLE object into `ple`.
    4. Compare the first token against Strata for the same prompt (`eval/strata/oracle.py` through a GPU job).
  - **The window's host protocol, read from Strata at 03:17 UTC** (`src/core/verify.cpp`, `src/core/expert_source.cpp`):
    - For each step k (one per MoE layer here: 48 steps, so 144 waits = 48 x flag, flagA, flagB), the host does the following:
      1. It waits until `seq` reaches k + 1 (the doorbell kernel published that layer's routing into `x`, `ids` and `w`).
      2. The Expert pool writes the layer's plan and raises flagA:
         - VRAM-resident Experts (residency table >= 0) go in groups: `ptr`, `start`, `dst`, `tok`.
         - PCIe Experts go in `ptr2`, `start2`, `dst2`. With `pcie_mode` the GPU reads the blob from pinned host RAM; otherwise the copy engine fills staging.
         - `counts` is groups, entries and fetches.
      3. It computes the CPU Experts into `ymiss` and raises flagB.
      4. At k = 0 it gathers the PLE rows.
      5. It raises `flag` to k + 1.
    - The eight Live `plan` arrays have exactly these sizes: counts, start, dst, tok, ptr, ptr2, start2 and staging.
    - Strata's zero-doorbell window (`all_resident_`) applies only when every Expert of every layer is in VRAM. Flash's Experts are about 48 x 512 x 2.66 MB = 65 GB, more than the 5090's 32 GB, so on this GPU the window is the per-layer one the Image captured. Design B's "the device decides hits" is Strata's `device_plan_` (E-6) for layers whose routed Experts are all resident.
    - Missed Experts' blobs live on the weight source disk (`Model::expert_parts`, logical ranges on device 11), which is larger than the guest's RAM. So the CPU walk needs them streamed from NVMe under a RAM limit, as item C says.
  - **The per-layer walks run, 03:38 UTC (`graph-native-route-r28`).** The window round is now one Step: the GPU Program (all 2,074 launches, the 144 original wait kernels included) and 48 CPU walk Ops on an AP, meeting at `seq`, `flag`, `flagA` and `flagB`. The request completes. Commits:
    - `e84784f2` CPU ring per Flash slot, `Runtime::devices_mut`, AP wake, and `flash::walk`.
    - `7027d0b0` CPU Op flags accept the guest's upper-half direct map.
    - `dae7e7d5` every Expert planned as a miss for now.
    - The token is still 0, because the Experts compute nothing yet.
  - **Found at 03:35 UTC (r27, then checked on the Image):** the residency table names 12,317 resident Experts (about 370 per layer, slots 0 to 12,316) in a VRAM cache at `plan.cache_base` 0x7ef7d6000000, 0x28a000 bytes per slot, 30.5 GiB in all. No bank carries it: Strata allocates and fills it from the weight source disk at load, sized for the capturing 5090 alone. Planning a resident group sent launch 33 to that unmapped cache.
  - So the next piece is design item C on this GPU:
    1. A VRAM Expert cache that fits what Flash has left, mapped at `cache_base`.
    2. The residency table rewritten to it (slots past the capacity become misses).
    3. The cache filled from the weight source disk at activation (`Model::expert_parts`).
    4. Then the walk's resident groups.
    5. Then the CPU share of misses (blobs streamed from NVMe under a RAM limit), the PLE gather, and the Strata comparison.
  - The port, in order, and where each stands (11-17, real UTC times):
    1. CPU device wiring: done (`e84784f2`, 03:38).
    2. The plan writer: done. Resident Experts in groups, every miss on the CPU, no PCIe share.
    3. The Expert cache: a RAM cache the GPU reads in place at `cache_base`, filled at activation from the weight source disk (`367f05d4`, 03:49). One 16 GB extent is more than the guest has contiguous, so it is 256-slot chunks (`0638efb3`, 03:54). The Object table went from 341 to 682 records, because the chunks and their page-table pages exhausted it (`92dc4471`, 04:02). `graph-native-route-r32`: 5,888 slots in 23 chunks, filled in 15.4 s. Design item C still wants this cache in VRAM; the guest's RAM holds it for now.
    4. The CPU share of misses: done (`7456adca`, 04:26). GraphBody hands the weight source disk to the model (`WeightReader`). The walk names its misses, the owner reads their blobs into an 80-slot pool from its own pass (`Runtime::service`), and the walk runs each pair through the production kernels into its `ymiss` row. A hit's row is zeroed. `r35`: all 48 walks fill and compute.
    5. The PLE gather: done (`ce47ea15`, 04:51). Row numbers hash each token with its two predecessors (Strata's oracle cases pass as unit tests). Each row is one IQ4_NL row of the 28.8 GB table. At adoption the owner reads the original's probe row 12,345, and `r36` decoded it to the oracle's values.
    6. One token a round: done (`ce47ea15`). A captured window runs exactly its rows, and only a one-token window advances the GDN and KV state in its own graph. `Runtime::round_rows` bounds the owner's prefill quantum. Item 10 replaced this for prompts.
    7. **The first finite, plausible token, 05:25 UTC (`4efc30d9`, `graph-native-route-r48`).** A graph body's sector-rounded reads overwrote up to 511 bytes of the neighbouring spans on each side. Layer 3's v projection lost the end of its last row to a payload read that starts 336 bytes into its sector. Its one non-finite output then spread over the head through the Hadamard rotation, and every logit after it was non-finite. The body now saves those bytes before a read and puts them back after it. With the fix, the prompt [1, 2, 3] (`"#$`) returns token 4, `%`.
       - Found by boots r38 to r47: the first non-finite MoE input is at step 3 (the first QSA layer). A bank scan between steps 2 and 3 named the buffers. A watch of the Program's progress cell between launches showed launch 141 (v projection) leave one non-finite value, which launch 144 (fwht256) spread over the head.
       - Ruled out, one boot each: extra template rows, unzeroed arena bytes, the QMD rewrite, the skipped zero-grid QMDs, and the weight bytes themselves (checked in the guest against the file and the Image payload).
    8. The comparison with Strata (`6332bea3`, `3e3c88ce`, 05:50 to 05:56). `graph-image-strata` sends the 128-token prompt the packaged Strata worker answered in `core-flash-strata-o1` (`eval/strata/reference-c1.json`).
       - The Image's batch, sequence and positions had come from the Live `max_tokens`, which is the window's 8 rows. That capped a prompt at 7 tokens, and the server retried the 128-token prompt until the client timed out (`r49`). They are now the Image's context, 8,192.
       - `r50`: 128 one-token rounds, every logit finite. Each prompt round's pick predicts the next prompt token, and 59 of 127 match it.
       - The first output token is 321; Strata's is 279. A one-off logits read (`r51`) shows our top two are 321 (20.588) and 279 (20.530), a margin of 0.058. Strata runs that prompt through its prefill Program and only the last token through the window; we run the prompt through the window (one token a round until item 10, 8 rows a round since).
    9. Decode rounds (`3e3c88ce`): a round's token joins the Request's sequence, and later rounds' PLE rows read it as a predecessor. `r52`: `"#$` continues as `%&'` and one more token.
    10. **Prompts 8 rows a round (08:06 UTC on 11-17).** The 6- and 8-row window templates end with Strata's commit: they copy the Live `commit` port and run the GDN convolution and state commits, the indexer appends and the PLE history copy for the kept rows.
       - A prompt round takes up to 8 of the prompt's tokens. The runtime stages the template's other rows as padding (the last token at the next positions) and writes the commit port `{n_keep, n_keep - 1, positions}` with the prompt's rows only. A decode round is one token, as Qwen's `round_rows`.
       - A Request's start now puts slot 0's state back to the Image's initial state instead of zeroing it. The slot ranges hold 2.4 MiB of captured tables (ranges 1 to 3; range 1 starts with a `[0, 1, 2, ...]` map), and `eadcae77` had zeroed them with the rest. The runtime keeps them from the first Request's start and writes them back after the zeroing.
       - How the zeroing showed: two runs of the 128-token prompt in one boot differed in 21 to 30 of 128 row picks (`r63` to `r72`). A per-layer trace of the MoE input put the first difference at layer 3, the first QSA layer, in every 8-row round, from round 1. One-token rounds stayed equal (`r67`).
       - Ruled out before that, one boot each: Expert misses all on the CPU (`r72`), PCI Express AtomicOp requests enabled through the GPU's config mirror (`r71`; reverted), and the window scratch outside the slot (`r62`, `r66`).
       - `r73`: the prompt twice in one boot, every row's pick and every layer's MoE input equal. `r75`, a second boot, has the same 128 picks. 59 of 127 prompt picks predict the next prompt token, as the one-token rounds did (`r50`); 121 of 128 picks are the one-token rounds' own. The first output token is still 321.
       - `r74` (`graph-image`): Flash `[4, 5, 6, 24218]` before and after a park, and the 0.6B request passes.
    11. **Flash's VRAM-tier banks in VRAM (08:39 UTC on 11-17).** Every bank declares a tier: tier 1 is a capture's device allocation (133 tensor banks are tier 0, 902 MiB, the host-mapped ones such as the Live ports; 256 are tier 1, 6.5 GiB). Until now the GPU read all of them from the body's RAM arena.
       - The activation packs the tier-1 banks into groups of at most 1 GiB and gives a group VRAM while VRAM keeps what this Instance asks for next (its Resources' local memory, sized from its own launches, plus 256 MiB). A group that does not fit stays in the arena, mapped in place. Both class arenas are also mapped whole, as staging: they hold the VRAM banks' initial content.
       - The model's first round copies every bank it finds in VRAM up from staging (234 copies), before the window's kernels. A Request's first round copies slot 0's ranges in VRAM back from staging; a range left in RAM is zeroed and gets its captured tables back from the copy the first round kept. CPU views of a VRAM bank (the walk's residency table) read its staging copy.
       - Flash's `state_layout` declared the Image's `State` schema over 8 tokens, 3.65 GiB of VRAM that nothing read (`bind_execution` takes no state range). With it, the tier-1 banks did not fit beside 0.6B and 8B (`r76`). It now declares 8 bytes.
       - `r82` (`graph-image`): 4 of 7 groups in VRAM (4.3 GiB) with 0.6B and 8B resident; Flash `[4, 5, 6, 24218]` before and after a park; the 0.6B request passes. Every pick equals `r74`'s, which ran from RAM.
       - `r83` (`graph-image-strata`): every pick of both runs of the 128-token prompt equals `r73`'s.
       - Still open: which banks earn the VRAM (the groups go in Image order, not by how often a round reads them), and the Expert cache, which stays in RAM.
    12. **Decode in draft-head windows (09:58 UTC on 11-17).** The design's "Decode runs in draft-head windows checked by one pass over all layers".
       - A round is one Program: the window's forward launches; a rendezvous; the window's commit; a draft-head template. The forward's last launch publishes a flag. The owner reads the picks, decides what the window keeps, writes the commit port and the draft head's ports, and raises the verdict flag the commit waits for.
       - The Image's draft head: draft-prompt templates (1, 6, 8 rows: the MTP head's prefill) and draft templates (1, 4, 6 rows: its round and four steps, five drafts). Neither waits on the CPU.
       - A prompt round runs draft-prompt over its rows; the prompt's last row takes the first output as its next token. The first decode round runs window-1 and draft-1. Every later one runs window-6 over the last token and five drafts and keeps the first token plus every draft its row before predicted (Strata's rule). Then draft-6 runs over the six rows from the last kept row (Strata's catch-up over the window's cells).
       - The kept tokens after the first are queued, and the engine's rounds at their positions emit them and run nothing (one no-op CPU Op). The engine's one token a round stays as it is.
       - `graph-image-decode` (new mode): the Strata reference prompt, then 64 decode tokens. `r87` and `r90` (two boots): the same 64 tokens, the same after a park; over both requests 52 six-row windows kept 2.5 tokens each. `r89`, the same request with drafting off (one-row windows), has the same first 16 tokens and then another pick at token 16 (369 against 682: six-row and one-row windows run different kernels), with shared runs of tokens after it. `r84` (`graph-image`): `[4, 5, 6, 24218]` before and after a park. `r86` (`graph-image-strata`): every prompt pick equals `r73`'s.
       - Still open: the prefill Program for prompts; eight-row decode windows (the Image has no eight-row draft template).
    13. **Several Requests in one window (design piece B, G1), 10:54 UTC on 11-17.** The design's "one Program runs a round of several Requests".
       - A Request holds a state slot (the Image has 4, `slots.count`), so Flash admits up to 4 Requests at once.
       - The runtime keeps each Request's sequence and its frontier, the position up to which its tokens are computed. The engine's Works are answered from that sequence: a Work gets the token after its rows.
       - One live Request runs as before: 8-row prompt windows and draft-head decode, its state in slot 0. A Request that started in another slot is moved there by copies of its slot's ranges.
       - Two or more live Requests run the window-slots template (kind 1, 2,393 QMDs). It runs one row a state slot, each row at its Request's frontier: the token, positions and step, the PLE rows from that Request's own history, and the slot's commit port. Its commit writes every slot's state. A free slot that a new Request takes is reset first: VRAM ranges from staging, RAM ranges in place with their captured tables.
       - While several Requests are live, the engine's prefill quantum is one prompt token a Request (`Runtime::prompt_rows`), and a round holds four rows (`round_rows`).
       - `graph-image-concurrent` (new mode): four clients send `[1, 2, 3]` for 8 tokens at once. In `graph-native-route-r93` all four get `[4, 5, 6, 24218, 10, 4838, 1665, 15]`.
       - `r92` showed that a slot round runs ahead of the engine's Works: the round in flight held rows of two Requests the engine had just finished, and its retire failed (State, so the batch was quarantined). `release` now drops such rows.
       - r93 (graph-image-concurrent) passes with the release fix. Regressions after the change: r91 (graph-image) Flash [4, 5, 6, 24218] before and after a park; r94 (graph-image-strata) every one of the 256 row picks of both prompt runs equals r73's; r95 (graph-image-decode) waits for the GPU behind another lane's job.
       - Still open: a prompt of several live Requests goes one token a round; the window-slots template's rows beyond one a slot stay unused.
    14. **The Expert bank across VRAM and RAM (G3), 11:11 UTC on 11-17.** The design's "The Expert bank is resident across VRAM and RAM from activation".
       - VRAM: after the VRAM-tier banks, the activation places the cache's chunks (256 slots, about 650 MiB each) in VRAM, in slot order, while VRAM still holds the Instance's reserve (`ROLE_FLASH_CACHE_VRAM`). A chunk in VRAM keeps its filled RAM chunk, mapped as staging, and the model copies it up in its first round with the banks (`Model::cache_placed`, `FlashSlot::cache_uploads`). A chunk that does not fit stays RAM the GPU reads in place, as before.
       - RAM: the missed-Expert pool is the bank's RAM tier. It holds as many blobs as the RAM beside a 2 GiB reserve allows (at least 80, at most 4,096, in 256-slot chunks; `ROLE_FLASH_RAM_TIER`), kept between rounds by (layer, Expert). The owner reads only the blobs it does not hold; a slot a request needs is pinned until the walk has computed, and the others are taken back in clock order (`ROLE_FLASH_FILLS ... held=`).
       - The build inputs `kernels/capture/image/inputs-qwen3-0.6b-and-flash.json` carry 0.6B and Flash without 8B, so Flash has VRAM for its cache; the standard inputs leave it none while 8B is resident.
       - `graph-native-route-r98` (0.6B and Flash, the Strata reference prompt twice): all 7 bank groups and all 23 cache chunks are in VRAM (6.36 GiB and 15.6 GB). The RAM tier starts with 880 slots and takes the chunks' 5,888 RAM copies after the first round (6,768 slots). The owner read 24,758 Expert parts over both runs, 2,909 of them in the second. With the same placement and no hand-over (`r97`) it read 119,921, and with 8B resident and no cache (`r94`) 200,135. r98's 256 row picks equal r97's, and its two runs agree with each other. Against `r73` (every Expert on the CPU) 246 of 256 agree, because a cached Expert is computed by the GPU's grouped kernels. The first output token is 321. `r96` (graph-image, standard inputs): no cache chunk fits beside 8B, the tier has 499 slots, and Flash gives [4, 5, 6, 24218] before and after a park. r97's build reused the role library built before the hand-over (`Filler::give`) was in the tree, although its `framework-source.patch` shows it: the patch is taken when the boot starts, after the build.
       - Still open: parking does not yet move the VRAM chunks down. (The weight reader's one read in flight: fixed by F4, `f3c62213`, 14:17 UTC on 11-18.)
    15. **The CPU share on every worker core, 11:43 UTC on 11-17.** The design's CPU workers, and the Workspace rule that every stage runs on every core. Until now one AP computed every missed Expert of a window while the other six were parked.
       - Every other online AP runs a helper: a copy of the walk with its own scratch, on a ring of its own (`walk::ASSIST`, `FlashContext::start_walks`). A round with walks carries one helper Op a helper; it runs from the round's start until the walk has run the round's last step.
       - The walk plans each step and asks for its fills as before, then puts the missed Experts on a board in `Fills`: a generation and a cursor in one word. The walk and its helpers take entries by moving the cursor, each computes its Expert into that Expert's `ymiss` rows, and the walk releases the step once every entry is computed.
       - The round's CPU device is one Device over the walk's ring and the helpers' (`CpuRings`): the Runtime port hands the engine a `dyn Device` instead of one ring (`Runtime::devices_mut`).
       - `r104` to `r106` (0.6B and Flash, the Strata prompt twice, 8 vCPUs, so the walk and 6 helpers): the first token in 13.7, 13.8 and 13.6 s cold (one AP, `r101`: 22.1 s) and 11.9 s after a park (`r101`: 12.0 s); in all three every one of the 32 rounds' picks equals `r101`'s. `r103`, the boot right after `r102`'s failed GPU bootstrap (`ROLE_GPU_BOOTSTRAP_ERROR op=5`), differed in 4 of its cold run's 16 rounds (first output 279) and agreed in its warm run; its round 0 read 6 fewer Expert parts (5,091 against 5,097), so a routing changed inside round 0 while that round's picks were still equal. Ruled out: the board (an entry is taken by moving the cursor, so a taker reads only its own generation's step, rows and slots), the C++ local-static guards (a compare-and-swap, `os/engine/cpu/support.rs`), `thread_local` (none in the four linked units). Not explained yet; every later boot compares its picks with `r101`'s.
       - **Fixed at 11:53 UTC: the helpers ran in no round after a park.** A helper stops when the walk has run its round's last step, counted in `Fills::walked`, which a park keeps; the new slot counted its rounds from 0 again, so every helper stopped at once and the walk computed alone. That is why `r104` to `r106` were 11.9 s after a park, the same as one AP. A slot's rounds now go on from the walk's last one (`Filler::last_round`). The walk also moved from the last AP to AP 1, a P-core in both guest profiles: on the 20-vCPU guest the last AP is an E-core (`r107`, before the fix: 18.2 s after a park).
       - **After the fix** (0.6B and Flash, the Strata prompt twice, every round's picks equal `r101`'s): `r109` on 8 vCPUs, the first token in 13.9 s cold and **5.05 s** after a park; `r108` on the 20-vCPU guest of `plan.md` (mode `graph-image-strata-offload`), 14.2 s and 5.17 s. A warm round of 8 rows takes about 280 ms (`t=` on each prepared and fenced line): the walk about 105 ms (planning 1 ms, fills 7 ms, the CPU share 95 ms; `plan_us`, `fill_us`, `compute_us` on the checks line), and about 175 ms the GPU window with its 48 rendezvous. A cold round is mostly fills: 1,196 ms of 1,466 in round 1, 256 of 513 in round 8, one read in flight. So the warm path is now the GPU's (G9, G8) and the cold path the reader's (G5).
       - A window reports its progress every 32 launches instead of after every launch (G9's first part).
       - **Corrected at 12:24 UTC on 11-18: the cause written here at 12:44 on 11-17 was wrong.** It said the window's `copy_rows_from_mapped` zeroes the GPU's own rows in the mapped `ymiss` late. The capture (`/workspaces/core/mtp-family/family`, template `window-8`) has no kernel that writes `ymiss`: `copy_rows_from_mapped_kernel` takes it as `volatile const float4*`, and no other launch's parameters point into it. What stands from `r130` to `r135`: rows the CPU share wrote read back as zeros before the walk raised `flag`, mostly rows the GPU held the step before. From `r145` to `r151` (with `c47d2e57`): the same, 4 to 11 rounds a boot; the mapped `ids` never changed within a step (`ids_changed` 0 in every step), each helper has its own scratch, and the port is a write-back direct-map alias. So the zeros come from the CPU side; `not_written` (`7c24f841`) tells a row never written this step from one changed after its write.
       - **G9's first part, 06:52 UTC on 11-18.** The window's chained QMDs had lost the system-scope CWD membar: `encode_captured` chained each launch with `chain_dependent(.., false)`, and `immutable_inputs(.., false)` ORs `2 << 16` into word 19, so CWD_MEMBAR_TYPE became L1_MEMBAR (3, GPU scope) in place of L1_SYSMEMBAR (1). The chain now passes `true`. Two breaks from other lanes stopped every boot first and are fixed: the moved bench reference (`7e4036b2`) and the Qwen3.5 routing that refused every Qwen3 Image at the directory phase (`cfc32f20`, fixed `b28c4620`). `r142` to `r144` (0.6B and Flash, Strata prompt twice): all pass; `r142` and `r144` equal `r101` at all 256 picked positions; `r143` differs at position 255 only, the after-park request's last row, which the planner now runs as a round of one row (rounds of 8, ..., 7, 1 since the planner commits of 11-17). Warm GPU window 162.5 to 163.8 ms against 158.0 in `r135`. The premise was wrong (above): CUDA's own capture has `CWD_MEMBAR_TYPE` 3 on 2,088 of 2,093 `window-8` QMDs, so the system scope costs about 5 ms a round for nothing; G9's second part encodes each QMD with its captured scheduling words, which replaces it.
       - Still open (the stray writes: fixed by `8a1ce4ce`, the board's count in its word): a helper spins through the round's GPU stretches; a helper Op whose walk never runs (a quarantined round) holds its AP until a walk fails and raises `abort`.
    - Still open in this port:
      - the prefill Program for prompts (Strata's path, and the design's: "Prompts run through the prefill Program in chunks");
      - the cache in VRAM;
      - Expert reads one part at a time (about 1,000 a round).
- **Flash parks and re-activates (design piece A), 06:21 UTC on 11-17.**
  - Park: the slot hands its channel back, the walks' AP gives its ring back, and Acceptance, Resources and Code retire as a native Instance's do. The GraphBody (its banks in RAM) and its in-place residency stay.
  - Activation: Code is rebuilt over the same residency and program list on the returned channel; then Resources, Acceptance and the binding run as for a native Instance.
  - A Request's first round now puts slot 0's state ranges (262 MiB: GDN states, convolution and PLE histories, K/V) back to the Image's initial state: zero, plus the captured tables inside them (item 10 above). Before this, a second Request ran on the first one's GDN state (`r59`: `[4, 5, 1, 46474]` after a park). Every Request uses slot 0, so Flash admits one at a time until Requests get slots of their own.
  - `graph-native-route-r60`: Flash `[4, 5, 6, 24218]`, park (state 5), activate (state 1), the same request again `[4, 5, 6, 24218]`. The 0.6B request then matched its reference on all 128 tokens.
- **What Flash still lacks against the design, and what each needs (06:25 UTC on 11-17):**
  - Prompts through the prefill Program in chunks. The Image carries four template kinds (window, window-slots, draft-prompt, draft) and not Strata's prefill Program. Prompts run 8 rows a round through the window templates (item 10), and decode runs in draft-head windows (item 12). The prefill Program needs a capture that records it (`kernels/capture/offload/program_family.py`).
  - Several Requests in one Program (design piece B). Every Request uses slot 0's state now, and Flash admits one at a time. The window-slots template and the Live slot port (4 slots, `slots.port_va`) are in the Image; using them needs each Request bound to a slot and the batch window's commit rule checked.
  - The Expert bank resident across VRAM and RAM. The cache is RAM the GPU reads in place, sized from the RAM left after the other Instances: with 8B resident it gets no slots, and every Expert streams from disk (about 1,000 reads a round). A graph upload stage would move the cache to VRAM after Code has a channel; a RAM tier would keep missed blobs between rounds.
  - Device-side planning for all-resident layers (Strata's `device_plan_`, design B's "the device decides hits"). It applies only when a layer's routed Experts are all resident.
- **M5.** `GraphBody` folds into `Body`, so the one body reads any declared part.
- **M6.** The native Image builder emits banks. Then `graph_body.rs`, `graph_loads.rs`, the `flash_body` stage and the second `ImageFormat` kind go. After that `ImageFormat` keeps one kind, and `graph_body.rs`, `graph_loads.rs` and the `flash_body` stage go.

**Qwen3.8-27B NVFP4:**
- The checkpoint is `RadixArk/Qwen3.8-27B-NVFP4`, 21.9 GB, at `/local-nvme/models/qwen3.8-27b-nvfp4`.
  - Architecture `qwen3_5`: 64 layers, 48 Gated DeltaNet and 16 full attention, hidden 5120, dense MLP 17408.
  - Quantization: NVFP4 W4A4 for the MLP and `lm_head`, FP8 for attention.
- Stock baseline guests now mount the models root read-only (`584c81be`). Scene `qwen38-27b-nvfp4-sglang` runs on the 8B floor shapes.
- **Run 1 failed.** SGLang loaded it (20.14 GB of weights in 28.4 s; 104,034 FP8 KV tokens; the Mamba state cache capped running requests at 3). Then FlashInfer's SM120 FP4 GEMM JIT build was OOM-killed in the 32 GiB guest (code 137), and the guest driver reported the GPU lost while the process exited. The host still sees the GPU at Gen5 x16, and no reboot was needed.
- **Runs 2 to 6 failed, each for a reason now fixed in the script:**
  - graph instantiation ran out of GPU memory with graphs to batch 64;
  - SGLang's automatic memory fraction leaves no hybrid state cache;
  - an edit of mine cut the environment lines;
  - prefill graph capture ran out of GPU memory.
- **Run 7 passes** (`bench-qwen38-27b-nvfp4-sglang-1794876402208524291`). Settings: stock SGLang 0.5.23, memory fraction 0.85, decode graphs to batch 16, prefill without graphs, 5 closed repeats per shape.
  - 128/128 B1: first token 90.0 ms, 12.74 ms per token, 74.9 tok/s.
  - 2048/128 B1: first token 152.3 ms, 72.1 tok/s.
  - 128/128 B16: 175.0 tok/s, but the median first token is 10.08 s, because SGLang's state cache caps it at 3 running requests.
  - ModelOS's B16 on this model is therefore an OS-level opening (one owner sizing the state and KV for all 16 rows).
- Next: capture what SGLang runs, then a native `qwen3_5` model in `models/`, reusing Flash's GDN code where it fits.

## Weight on Qwen3.8-27B NVFP4 and Flash (23:44 UTC on 11-16, quote 332)
The operator: "能不能更多看 27b nvfp4 和 flash? 小模型不太重要吧?" His earlier words on 27B: quotes 51 ("qwen 3.8 27b nvfp4 也可以试试?"), 151, 211 and 213.

Checked by the coordinator:
- **No Qwen3.8-27B checkpoint is on g485.**
  - The Hugging Face cache holds only an empty `models--Qwen--Qwen3.8-27B-FP8` entry (12 KB).
  - `/workspaces/models/strata-nvfp4` is empty.
- **Qwen publishes no NVFP4 build; community ModelOpt builds exist.** Two of them:
  - `RadixArk/Qwen3.8-27B-NVFP4`: NVFP4 W4A4 for the MLP and `lm_head`, FP8 attention, BF16 MTP and vision; Apache 2.0; served by SGLang, validated on GB300.
  - `bernhardbrieger/Qwen3.8-27B-NVFP4`: quantized on an RTX 5090 with ModelOpt 0.46.

**New order** (the coordinator's decision under 332). The small models stay as the regression carriers they are, and their rows and settings in the ten numbers stay as they are (300). No new work is started only for 0.6B or 8B.

- **`flash`: unchanged and first.** Flash on the native path, then one Flash request end to end against Strata, then Flash's numbers 6 and 7.
- **`codex`:**
  1. Finish the case-5 probe already in flight (one run). It checks state after a grown-KV park, which every model uses.
  2. **Qwen3.8-27B NVFP4 as a native model:**
     - Download `RadixArk/Qwen3.8-27B-NVFP4` to `/local-nvme/models`, one copy (quote 325).
     - Run stock SGLang on it on g485 at its documented settings, with one GPU and no TP. If SGLang cannot run its W4A4 path on the RTX 5090 (SM120), use `bernhardbrieger/Qwen3.8-27B-NVFP4`, which was made on an RTX 5090.
     - Record SGLang's own numbers on the 8B scenes: 128/128 and 2048/128, B1 and B16.
     - Capture what SGLang executes, as for 8B, and build the native Image through the same Qwen path. If its layer types differ, they are a new architecture in `models/`, not a second runtime.
     - Run one request against SGLang's own output (a number, never a gate), then B1 and B16.
  3. Then C's disk tier, measured on Flash and 27B rather than 0.6B, and D's open loop.
  4. Then your cleanup items.
- **Ten numbers:** number 5 becomes "Qwen3-8B and Qwen3.8-27B NVFP4 first token and time per token, B1 and B16". Its baselines are SGLang and vLLM on the same checkpoint.

## Dispatch after quote 329 (23:34 UTC on 11-16)
The operator: "所有 lane 停掉, 该删的你去删掉, 然后重新派". The coordinator stopped `flash` and `codex` at 23:26 UTC, by STOP files and exact pids. No GPU job was running. The AUDIT and REVIEW loops keep running: they are the scheduled checks of quotes 178 and 286 and write no code.

### What was deleted, and what was checked and kept
- **Committed as it stood (`ac384ef1`):** the stopped lanes' uncommitted edits. Its `graph_body.rs` part did not compile, and was deleted with `GraphRegistry` below.
- **Deleted (`49d8f678`):**
  - `docs/tmp`: 98 superseded documents (quotes 293, 304; Git history keeps them). Its 670 JSON and log records are raw data, so they moved unchanged to `results/archive/docs-tmp-2026-11-16`.
  - The RTL8126 note, still linked from `docs/bare-metal.md`, moved to `docs/hardware/rtl8126`.
  - `docs/maintenance/legacy-layout.md` and `legacy-index.md`.
  - The untracked `os/examples/probe.rs`.
- **Deleted (`c4e83bbc`): the graph path's own registry.**
  - The `flash_registry` boot stage (430 lines in `os/platform/boot_stages.rs`) and its seven `static mut` slots.
  - `GraphRegistry` and its host bind fixture in `graph_body.rs`.
  - 992 lines in all. The `x86_64-unknown-none` role check passes.
- **Checked and kept:**
  - `engine/training.rs`: the design makes a Job the training unit.
  - `eval/strata_baseline.py` and `eval/strata/bench.py`: a job adapter and the in-guest runner it starts, not two baselines.
  - `eval/strata/cpu_capture.py` and `kernels/capture/offload/cpu_layers_*.py`: an orchestrator and the observer it runs, not two captures.
  - `docs/kernel-trim`: design §5 keeps the trimmed Linux substrate.
  - `results/` and every job: raw data.
  - The graph body (`graph_body.rs` without the registry, `graph_loads.rs`, the `flash_body` stage): the weight arena's direct DMA, which works on the GPU (`graph-image-r7`, 5.17 GiB in 1.2 s). It merges into `body.rs` (flash item 1).

### flash (omp), in this order
1. **Flash on the native activation path, now** (cleanup item 1).
   - The Flash Image's program banks go through the native upload, code and `Resources` binding.
   - The native upload resolver learns the Image's two provider modules for imported names. The stopped lane measured them: `vprintf` and `__assertfail` in module 22, `__cuda_syscall_asmFuncs` in module 23. 9 of the 24 modules import them, and native's resolver today matches only callable modules.
   - The graph body's weight-arena DMA becomes parts the Image declares, read by the one `body.rs`.
   - Then `ImageFormat` keeps one kind, and `graph_body.rs`, `graph_loads.rs` and the `flash_body` stage are deleted.
   - No graph-only part is added. If a native capacity limit refuses Flash's entries, the limit grows.
   - Edits in `os/image` are settled with `codex` in the coordination file.
2. **The first Flash Op, then one Flash request end to end.** Compare its tokens with Strata as numbers only: mismatch rate, first divergence, Strata's own spread.
3. **Your items of the 18 UTC cleanup list:**
   - 2: boot stages as owner-polled activation Steps, after 1;
   - 3: a server Job entry for `Training`;
   - 7, 8, 9;
   - 10: `platform` and `nic`;
   - 14: `busy_ns` from the device for retirement and disk.

### codex (Codex), in this order
1. **Your committed work in progress** (`ac384ef1`: `eval/native_placement.py`, the native-request and placement host tests, the server and owner edits): finish it or replace it by forward commits. Read `c-native-prefix-ram-r1`'s receipt.
2. **The case-5 divergence after park** (21 UTC audit item 3). Do this before a physical C run relies on park and reactivation.
   - Read the top-2 logit gap at position 2 of the 0.6B case-5 B1 reference, or run case 5 at B1 on the same reactivated Instance.
   - A near tie is recorded; a state error is fixed first.
3. **C, the prefix cache:**
   - RAM hits first;
   - then the disk tier on the local NVMe, near the disk's line (quote 327);
   - then the agent traces of number 8.
4. **D's open loop:** the SLO goodput of number 4. The B128 step is level with vLLM's; the gap is admission waves and whole-batch stalls, recorded and not tuned yet (286).
5. **Your items of the 18 UTC cleanup list:** 10 (`pci/virtio.rs`, `memory/placement`, `disk/nvme_device.rs`, `memory/state/commit.rs`, `gpu/checkpoint.rs`); 14 (after B's GPU run).

### Both lanes
- Reproduce on the host in seconds, then confirm once on the GPU (quote 243). Read a GPU refusal in one boot with the gdbserver path. Errors print by name.
- No uncommitted change at the end of a turn. Commit only your own paths (`git commit --only`).
- No branches, stash or revert (319, 321). No SHA work (140). Raw data is never deleted. A comparison is a number, never a gate (157).

## After the 21 UTC audit on 11-16 (22:56 UTC)
Audit `detour-2026-11-16T21.md`. The coordinator checked each finding against the jobs, commits and tree (quote 320).

1. **Flash registry: 20 GPU boots of field-by-field serial debugging, and no Flash Op yet.**
   - **Verified:**
     - `graph-image-r8` to `r27`;
     - `2b1cb8ed` records that four boots read `mmu=1` as Invalid when it was Capacity;
     - the QMP gdbserver path exists in `eval/observe_logits.py:61-71`.
   - Since the coordinator's 21:40 order, `flash` runs the whole bind on the host (`ddb233aa`). Only `r28` and `r29` went to the GPU.
   - **`flash`:**
     - a refusal on the GPU is read in one boot, with the gdbserver path and a breakpoint at the refusal (stack and locals), and no longer with another printed field;
     - errors print by name (cleanup item 10).
2. **The merge into native came after the first Flash Op, while the graph path kept growing its own parts.**
   - **Verified:**
     - `graph_body.rs` is now 1,918 lines, and `boot_stages.rs` is 1,670;
     - commits `f54912e3` and `bf9d698f` describe re-finding what native `resources.rs` already does.
   - **Decided (order, the coordinator's):** cleanup item 1 is now, before the first Flash Op (see the cleanup list).
3. **0.6B B128: after park and reactivation, 29 of the case-5 outputs diverge at token 2** (121 of 128 tokens differ).
   - **Verified** in the 256 receipts of `d-state-capacity-06b128-r2`:
     - case 4: all 128 exact;
     - case 5: 82 exact, 17 diverging at token 81, and 29 at token 2.
   - **`codex`, before the next physical C run that depends on park and reactivation:** read the top-2 logit gap at position 2 of the 0.6B case-5 B1 reference, or run case 5 at B1 on the same reactivated Instance.
     - A near tie is recorded, and C goes on.
     - A state error after the grown-KV park and reactivation is fixed first.
   - The B128 step is level with vLLM's (row 4 of the table above). The gap is admission waves and whole-batch stalls, recorded for later; optimization waits (286).

Operator's words (the audit's required section: kind 1: 0, plus 1 it could not verify; kind 2: 1; kind 3: 0; kind 4: 2):
- **Kind 1, "我们不投 osdi" cited in todo: removed.** The decision on dates stands on quote 119 alone, and another Workspace's words do not ground this one's decisions.
- **Kind 2, quotes 301, 303 and 323 (one omp and one Codex): kept, for the third time.** He asked it three times, after 244 and 258, and the later words govern. Flash's merge is ordered within `flash`'s queue.
- **Kind 4, quote 243:** handled by item 1.
- **Kind 4, the firmware-disk check rewritten to "must be a file": not established.**
  - The coordinator's 16:56 order kept checks without which QEMU cannot start, and a missing firmware file is one of them.
  - The `raise` count rose from 351 to 359 in new code, such as cohort launch failures. None of the new ones was shown to gate runs.

## Best against current (quote 179, restored 16:56 UTC on 11-16, updated 23:41)
Standing direction: "One table records the best number each capability has ever reached against its current value, reviewed hourly, report-only." The table had stayed in `docs/tmp/capabilities.md` with C-era values since 11-15 (15 UTC audit, kind 4). The coordinator now keeps it here and updates it with each hourly report. The C-era column is the deleted C system's best (`docs/osdi/single-model-floor.md`, `docs/osdi/plan.md`). The Rust column is the current system's diagnostic job records. Each row is one of the ten numbers.

| # | Number | Best ever (C system) | Now (Rust, diagnostic) | Missing piece |
|---|---|---|---|---|
| 1 | Models per GPU at the same SLO | simulation only: 1.00x at 500 ms SLO; 0.6B 1.47x at 100 ms | not run through the harness. One three-model boot (0.6B, 8B and Flash, `inputs.json`; 8B resident and never parked under pressure): Flash 52.75 s (`boot-1795013799435075370`) and 54.04 s (`boot-1795022692333625774`, after the RAM tier commits) to the first token; the RAM tier holds 488 to 512 slots against a Round's 15.6 GB, because the parked 8B keeps its RAM (`os/engine/images.rs:159`); the three-Image headline scene through `./modelos bench run` (`bench-headline-qwen3-mixed-modelos-1795090060132140219`, `pass_` true, 3 of 3, one run): due to first token 0.6B 37.1 ms, 8B 453.8 ms; Flash's 61.2 s is void: its text went through Qwen3's tokenizer (13:17 UTC 11-19, below); **the Azure6 headline scene, first full replay** (`bench-headline-azure6-modelos-r8`, `36880a95`, one run, 246 arrivals of the unchanged trace over its 580.6 s window, six Instances: Qwen3-0.6B, Qwen3-8B and Flash, two copies each; recounted from `requests-observed.jsonl`): 139 of 246 complete, 134 of 246 within 500 ms TTFT and 30 ms TPOT (54.5%); Qwen3-0.6B copies 66/70 and 68/70 (median TTFT 151.4 and 124.6 ms), Qwen3-8B copies 0/17 and 0/13, Flash copies 0/65 and 0/11; the 8B and Flash zeros are function failures in cold activation (8B Upload refused for Capacity, Flash Graph body), not a capacity point; r9 and r10 on later commits complete 70 and 0 of 246 (06:15 UTC 11-20); r13 (`af42705f`, one run) completes 0 of 246, every copy at 0 (recounted, 16:37 UTC 11-20); r14 (`6f61dc51`, one run) completes 11 of 246, all from one Qwen3-0.6B copy (11 of 70), every other copy at 0 (recounted, 17:27 UTC 11-20) | A (interleaving seen once, `nvme-overlap-*-r4`), D, E, traces |
| 2 | Cold start to first token | 6.83 s (paper 7.00 s); SGLang 58.67 s, CRIU 28.54 s | 0.6B **4.16 s** (`timing-06b-r9`, one request, exact; tokenizer bind 0.283 s after `f52ee707`); was 47.4 to 47.8 s | — |
| 3 | Activation to ready | 0.30 s; vLLM sleep 1.57 s | **11-22 on the one-Step design** (`bench-activation-modelos-qwen-1795310270608871040`): 0.6B wakes, owner wall prepare to ready median 624 ms (826, 615, 624, 729, 609). Before: 0.69 s from RAM; 8B from disk 3.4 s with upload and code; **the standard scene, 0.6B alone, from retained RAM** (`bench-activation-modelos-qwen-1795089229817740298`, `fd65fe36`, 5 samples, one run, `client.py`): activate to ready 0.591, 0.592, 0.723, 0.753, 0.593 s (median 0.593 s), to first token 0.845, 0.847, 1.004, 1.006, 0.844 s (median 0.847 s); **park to wake, Qwen3-0.6B, per owner stage** (diagnostic, one run each): 602.9 ms before `49a5b16c` (Code 351.1 ms, State 208.3 ms); 255.6 ms after it (`qwen06-modules-wake-r1`: prepare 2.1, upload 34.6, code 4.5, state 205.4, acceptance 7.5, bind 1.5 ms), the 128 outputs exact before and after; **76.1 ms** after `7775d479` (`qwen06-state-wake-r1`: the park saves State to a RAM object, 43.6 ms, the wake restores it, 21.3 ms; prepare 2.3, upload 34.5, code 4.7, state 28.8, acceptance 4.3, bind 1.5 ms; park_begin to parked 51.6 ms), outputs exact before and after; the C system's 36.7 ms is the mark number 1 rests on; **the standard scene at HEAD** (`bench-activation-modelos-qwen-head-r1`, `bddc2e86`, 5 samples, one run, unload then load, storage disk): activate to ready 793.0, 613.5, 613.2, 694.5, 625.2 ms (median 625.2 ms), to first token median 0.905 s; this scene unloads, so it is a different path from park to wake (76.1 ms above), and both stand (17:27 UTC 11-20) | — |
| 4 | Qwen3-0.6B SLO goodput | level with vLLM at 192 req/s (q1: 1.0/1.0/0.972 against 0.939); B128 0.935x vLLM | B1: median 1.77 to 2.72 ms per token (SGLang step 1.274 ms). **128 clients of 128/128** (`d-admission-06b128-r1`, one run, closed): all 128 complete, 16,384 tokens in 1.978 s = **8,284 tok/s, 64.7 req/s** (vLLM B128 28,044 tok/s, 219.10 req/s; C system 204.76 req/s); served in waves by the 8,192-token KV pool, widest GPU batch 32; first token median 766.8 ms. **After KV growth to 32,768 tokens** (`d-state-capacity-06b128-r2`, second cohort, one run, closed): 128 requests in 0.970 s = **16,889 tok/s, 131.95 req/s** (0.60x vLLM's 28,044 tok/s, 219.10 req/s), fenced batch peak 128, first token median 96.87 ms, token gap median 4.61 ms. vLLM's B128 step is 4.56 ms (128 / 28,044 tok/s), so the step is level. The gap is admission waves, whole-batch stalls of about 187 ms and staggered first tokens (21 UTC audit); 210 of 256 exact against B1 references; `q1-rates-modelos` ran (`bench-q1-rates-modelos-1795085432337575787`, `pass_` true) but only the first 33 arrivals of each trace complete: the serving stage's connection table holds `requests*2+1` = 33 for `max_batch` 16 (`ROLE_SERVICE_CAPACITY connections=0x21`), the rest time out at 30 s; no goodput from it | open loop (the SLO goodput itself) |
| 5 | Qwen3-8B first token and time per token, B1 and B16 | B1 r12 withdrawn; SGLang 17.3 ms first token, 9.84 ms per token | **27B NVFP4, 11-22 on the one-Step design** (`bench-qwen38-27b-nvfp4-modelos-1795310631820095057`, one run, five repeats): B1 128/128 first token 0.06 s, 70.1 tok/s (14.3 ms a token; vLLM MTP 7.44 ms); B16 128/128 first token 0.51 to 0.56 s, 747 tok/s (21.6 ms a token; SGLang 16.38). Before: B1: 17.8 ms first token; median 11.1 to 12.0 ms per token; first decode device interval 10.68 ms, prefill 15.25 ms (`activation-discovery-8b-r2`); **B16** (`d-native-8b-cohort-r4`, 16 clients, one run): all 16 complete, 2,048 tokens in 1.724 s from the first POST, **1,188 tok/s** (SGLang B16 1,317; vLLM 1,311), per-token median 11.8 ms (SGLang 11.06), first token median 174.8 ms; batched outputs against B1 references only (no same-batch control); **Qwen3.8-27B NVFP4, native, diagnostic** (debugger on, no timing; 09:22 UTC 11-19): first token 17 equals SGLang's reference and the first 7 agree, 116 of 128 differ from position 7 (`qwen35-native-same-text-r1`, `563f0084`, after the original tokenizer replaced a mismatched one, `268d898f`); 16 requests complete with 16-request Programs, 15 of 16 first tokens match, 1,676 of 2,048 differ (`qwen35-native-cohort16-r1`); SGLang's own spread is 0 of 11,520; **27B standard** (`bench-qwen38-27b-nvfp4-modelos-native-r4`, 5 repeats a shape, 90 of 90 streams, no debugger): 128/128 B1 TTFT 41.8 ms, TPOT 14.38 ms, 68.5 tok/s; 2048/128 B1 TTFT 193.0 ms, TPOT 15.05 ms; 128/128 B16 TTFT 403.8 ms, TPOT 21.6 ms, 650.5 tok/s; 9,098 of 11,520 ids differ from SGLang's reference (reported, never a gate); TPOT is the response tail over 127; SGLang 27B on the same closed adapter (`bench-qwen38-27b-nvfp4-sglang-client-r1`, `eval/boundary.py` over `one_batch_server`, 5 repeats a shape): 128/128 B1 TTFT 86.9 ms, TPOT 12.74 ms, 75.1 tok/s; 2048/128 B1 152.3 ms, 12.78 ms, 72.1 tok/s; 128/128 B16 TTFT 10,066 ms, 12.76 ms, 175.2 tok/s (B16 looks serialized: to be checked against SGLang's best documented settings, quote 182); vLLM 27B on the same adapter (`bench-qwen38-27b-nvfp4-vllm-client-r1`, 5 repeats a shape): 128/128 B1 TTFT 80.1 ms, TPOT 14.78 ms, 65.4 tok/s; 2048/128 B1 168.8 ms, 14.82 ms, 62.4 tok/s; 128/128 B16 168.9 ms, 16.94 ms, 881.7 tok/s; SGLang's B16 at its documented capacity settings (`--disable-radix-cache --max-mamba-cache-size 16`, the Qwen3.8 cookbook) ran once (`bench-qwen38-27b-nvfp4-sglang-b16-capacity-r1`, one sample, 16 running requests confirmed in its log): TTFT 152.2 ms, TPOT 16.38 ms, 917.3 tok/s, the strongest B16 baseline; ModelOS's 650.5 tok/s is 0.71x of it; **27B's outputs, function (19 UTC on 11-19):** after the prefill gate (`53b02a7d`), causal prefill attention (`3785435a`) and decode's split KV plan and merge (`8c45a9c6`), the 125-id prompt's 128 outputs equal SGLang's reference, 0 of 128 differ (`qwen35-native-stages-r10`, diagnostic boot); batched and long prompts still differ (`28eac36c`), and the standard rows above predate these fixes; **27B standard on the fixed outputs (02 UTC on 11-20, supersedes the 27B standard rows above, which ran with the prefill gate and causal attention wrong)** (`bench-qwen38-27b-nvfp4-modelos-fixed-r1`, 5 repeats a shape): 128/128 B1 TTFT 147.2 ms, TPOT 14.38 ms, 64.7 tok/s, 0 of 640 ids differ; 2048/128 B1 TTFT 308.8 ms, TPOT 14.45 ms, 59.7 tok/s, 560 of 640 differ; 128/128 B16 TTFT 2,795 ms, TPOT 21.57 ms, 369.9 tok/s; against the strongest baseline: first token 1.7x SGLang's and vLLM's at B1, B16 throughput 0.40x SGLang's 917.3; **27B after the prefix snapshot's large RAM leaves** (`bench-qwen38-27b-nvfp4-modelos-prefix-large-r1`, `6e81f294`, 5 repeats a shape, 90 streams, shared-host diagnostic, read from `standard-summary.json` 18:06 UTC 11-20): 128/128 B1 TTFT 63.7 ms, TPOT 14.56 ms, 66.8 tok/s, mismatch 0; 2048/128 B1 TTFT 190.3 ms, TPOT 14.58 ms, mismatch 0.875; 128/128 B16 TTFT 577.8 ms (was 2,795), TPOT 21.84 ms, 611.0 tok/s (0.67x SGLang's 917.3); against the strongest baseline at B1: first token ahead of SGLang's 86.9 and vLLM's 80.1 ms, time per token behind SGLang's 12.74 ms; **vLLM 27B with its documented two-token MTP** (`bench-qwen38-27b-nvfp4-vllm-mtp-standard-r1`, 5 repeats a shape, read from `standard-summary.json` 18:49 UTC 11-20): 128/128 B1 TTFT 101.2 ms, TPOT 7.44 ms, 122.3 tok/s, mismatch 0; 2048/128 B1 TTFT 184.4 ms, TPOT 8.07 ms, 105.8 tok/s; 128/128 B16 TTFT 3,840.8 ms (queued admission), TPOT 8.15 ms, 420.0 tok/s; so the strongest B1 baseline is now vLLM with MTP (ModelOS 66.8 tok/s is 0.55x of it), the strongest B16 baseline stays SGLang's 917.3 tok/s; SGLang's MTP run refused on state capacity (Codex) | the Graph zero-fill stall (fix `38ebd483`, not yet seen in a run) |
| 6 | Flash first token and throughput | 681.67 ms first token (0.27x Strata's 186.47); four clients 89.9 tok/s (0.65x Strata's 139 to 140) | **11-22, the one-Step design** (`bench-flash-prefill-1client-1795307555894952246`, one client, one run): 5 of 5 coherent, first token 8.36 s (158 tokens on 8-row windows, Experts filled from disk in the first round), 41.7 to 100.5 ms a token; no prefill template in the Image. Before: 128-token Strata prompt, first token: best **1.87 s** after a park and **6.22 s** cold (`co24`, `co25`, 11-18 13:49: program banks in VRAM, the board fix, an Expert's tokens together on the CPU, the weight reads on four queues; the first output token 279, Strata's; 0.6B and Flash, cache in VRAM, RAM tier, the CPU share on 7 APs, 8 vCPUs); before them 5.05 s and 13.9 s (`r109`); a warm 8-row round 85 to 98 ms, of it 16 ms the GPU window and 52 to 66 ms the CPU share. 97.1 s with 8B resident and no cache (`r100`). Four concurrent 3-token requests complete with equal tokens (`r93`). Diagnostic, one run each; Flash's text path after the tokenizer fix (`bench-probe-flash-text-1795097173749643380`, three Images booted, VRAM groups 4 of 7, 8 tokens, cold, one run): TTFT 8,128.6 ms, TPOT 925.35 ms, its first token 248068 not yet set beside Strata's; **window path, two Images (Flash and Qwen3-0.6B, cache chunks 0x17), five ShareGPT prompts, one client, one run** (`bench-flash-prefill-1client-1795132715328585839`): 5 of 5 complete, TTFT 8.6, 20.5, 22.6, 20.3, 22.7 s, TPOT 96.6, 139.5, 144.3, 136.9, 65.7 ms; first token equal to Strata's on 4 of 5 (mismatch rate only); **[Image bandwidth floor](reports/qwen35-native.md#flash-image-bandwidth-floor), 11-20:** top-10 x 48 layers = 0.982272 GB expert weights/token. Captured RAM/VRAM split: uniform-routing expert-stream bounds 5.124 ms DDR5 / 7.808 ms PCIe / 0.288 ms VRAM; actual row-6 truncated cache: 7.789 / 11.869 / 0.138 ms. These exclude dense/KV/math/PLE and require routing/reuse assumptions. Strata: 186.47 ms first token, 139–140 tok/s at four clients. Largest observed residency gap: Azure6 r12 has zero VRAM expert-cache chunks and 256 RAM tier slots, exposing NVMe misses (67.743 ms/token at all-miss peak bandwidth) | G9 and G8 (the GPU window), G5's reader (cold), G2 (prefill Program), G4 |
| 7 | Models together beyond VRAM | Flash 46.9 to 64.3 tok/s against Strata plus vLLM 27.8 to 38.7; Flash first token 1.25 to 1.35 s (`core-flash-mtp-g176`: Flash and Qwen3-0.6B, five ShareGPT prompts) | the scene's models, Qwen3-0.6B and Flash: Flash **6.22 s** cold and **1.90 s** after a park to the first token 279 (`boot-1795018872767016172`, `1c1cae8c`, Strata's 128-token prompt, one run), so the comparison with the C row is rough | the scene's configurations (`flash-qwen-strata`, `flash-qwen-lru`) need the control plane's policy route |
| 8 | Agent traces with prefix cache and disk offload | no recorded number | RAM tier works: in `c-native-prefix-ram-r2` (one run), SAVE and RESTORE each move 63 inputs (7.2 MB) across a park and reactivation of the same Instance. The second request prefills only the 65-row suffix, both requests are exact, and POST to the first SSE is 3.845 ms against 5.113 ms. Disk tier not yet; **baseline, SGLang 0.5.23 HiCache** (committed configuration unchanged: BF16 Qwen3-0.6B, context 8192, page 64, no storage backend; `bench-agent-trace-qwen-0_6b-sglang-hicache-codex-r1`, `82e42355`, one replay, recounted from `replay-0-0.jsonl`): 16 of 16 streams complete, 1,024 tokens, TTFT median 63.3 ms and max 1,093.3 ms, TPOT median 1.58 ms, 15 of 16 within 500 ms and 30 ms; mismatch rate 0 (08:16 UTC 11-20) | C: the disk tier, then agent traces |
| 9 | What the OS-only policies add | no recorded number | not run | E |
| 10 | Memory left for the model | no recorded number | VRAM: **31.44 GiB** free before any model (graph-native-route-co29, ROLE_MEMORY before_models, c1bd48ad: vram_total = vram_free = 0x7dc000000); RAM: 29.17 of 31.97 GiB free. Linux with vLLM 0.85 on the same GPU, Qwen3-8B (bench-qwen3-8b-vllm-1794505586996242640): weights 15.27 GiB and KV 9.61, and by its own count 13.58 GiB of KV to fill the GPU, so at most 28.85 GiB for weights and KV. Boundary: one boot and one vLLM record; a model's own workspace (Flash reserves 4.1 GB of local memory) comes out of the 31.44 | the standard run: the same models, repeated, on both sides |

## After the 15 UTC audit on 11-16 (16:56 UTC)
Audit `detour-2026-11-16T15.md`. The coordinator checked each finding against the tree, the jobs and the operator's words (quote 320).

1. **The tokenizer's 44.9 s and the guest heap** (`flash`, current first item). Verified:
   - `text_binding::init` takes 44.9 s in the guest; the same file takes 0.18 s on one host core;
   - the C system ran the tokenizer as a wasm2c module with its own allocator (`c-reference-2026-11-14/os/server/text/kernel-runtime.c`);
   - `clock()` in `os/server/text/src/lib.rs:249-254` always returns 0, so the per-token text time has never been recorded.
   
   Since the audit's HEAD, `heap.rs` has bins, and the rewrite crashed `activation-discovery-8b-r1` (`Heap::take` bound, codex 16:35).
   - **Decided:** after the `take` fix, measure the bind (`be43c9da`). If it is still far from the host's 0.18 s, the hand-written heap gives way to the `dlmalloc` crate over the same charged regions.
   - `clock()` reads the TSC, so text time per token becomes raw data.
2. **The quote 179 table: restored above.**
   - **Kept:** the paper dates. `docs/osdi/plan.md` names OSDI '27 dates, quote 119 says "不需要写目标日期". So no date goes into todo or the reports.
   - **Kept:** `plan.md`'s C-era "Measured" rows. The paper and its numbers stay as they are (300); the table above names which system each number came from.
   - **Decided (design order):** `codex` takes D (any shape, batching) right after its current Program item and before the prefix cache's load and store. D feeds numbers 1, 4, 5, 6 and 9.
3. **Graph body: 17 GPU boots of serial-line debugging.**
   - **Verified:** `flash-graph-body-r5` to `r21` all failed, and `graph_body.rs` has 859 lines with no test.
   - `flash`: a CPU fixture with a file as the disk runs the Image's header, extent and arena plan on the host and reproduces the current refusal there first. After that, a GPU run of the graph path goes at least to the first Flash Op posted (workspace rule "Batch, then confirm once", quote 243).
4. **Harness checks** (`flash`, `eval/`).
   - **Verified:** `eval/guest.py:339` "Firmware disk must be a local disk-tier artifact" stopped `timing-06b-r2` and `nvme-overlap-06b-r2`, and `bb0dc8c3` widened it. `eval/native.py` has 132 `raise` and `eval/*.py` 351.
   - Delete that rule. Keep only checks without which QEMU cannot start, or which protect against OOM, a full disk or eviction. The rest go (157, 162).

Operator's words (the audit's required section: 0 / 2 / 0 / 3):
- **Kind 2, quote 325:** the standing line now cites 327 for the rule and 325 as the question.
- **Kind 2, quote 323 (one omp and one Codex): kept.** He asked it three times (301, 303, 323), after 244 and 258, and the later words govern. D is ordered in `codex`'s queue instead of adding a lane.
- **Kind 4:** handled by items 2, 3 and 4.

## After the move to the local NVMe (15:42 UTC on 11-16)
- **Disk: met in the guest.** Every model, the Flash pack, the system image and the cache disks are on `/local-nvme`, one copy each.
  - The guest reads the 0.6B Image at 8.70 to 8.76 GB/s and the 8B Image (16.57 GB) at 8.90 to 8.94 GB/s, in 1.86 s. That is 94 to 96% of the host's 9.3 GB/s (`timing-06b-r5`, `nvme-overlap-*-r3`, guest `ROLE_NATIVE_BODY disk_io_complete`).
  - The whole 8B activation, upload and code included, is 3.4 s.
  - The coordinator trimmed `/workspaces` (214 GiB), so g485's root went back from 87% to 77%.
- **The cold start is now the tokenizer** (`flash`, `os/server/text_binding.rs`, now, first item).
  - In `timing-06b-r5` the Image is admitted at 4.55 s after entry, and `ROLE_NATIVE_TEXT ready` comes at 49.48 s. The 44.9 s between them is `text_binding::init` building the 11.4 MB `tokenizer.json`.
  - The same file builds in 0.174 to 0.178 s on one g485 core (CPU 20) with the same tokenizers library on the host, so the guest is about 250 times slower.
  - Locate the cost from the existing BSP samples and the boot-line times: the heap (`grow`, `allocate`, `release`), the parse, or the guest CPU setup.
  - Fix it at the root, so the guest's tokenizer is ready in about the host's time. Record the time per boot as raw data.
- **The third disk's header refusal** (`code=5`) and the virtio ring bytes left from reused RAM: `codex` is fixing `Queue.bind`; `flash` added the refusal's site (`89319c69`).

## Where the speed is short (15:02 UTC on 11-16, quote 328)
The operator: "我们现在的速度哪里差?"

These figures come from the job records, one 128/128 request each. They are diagnostic and make no performance claim. Baselines are from `docs/osdi/single-model-floor.md` and `docs/design.md`.

| What | Now (Rust) | Baseline | Gap |
|---|---|---|---|
| Disk read in the guest | about 0.13 GB/s | host 9.3 GB/s, drive rated 14.5 | about 70 times |
| Cold start, QEMU to first token | 0.6B 47.4 to 47.8 s; 8B 59.2 s | C system 6.83 s (paper 7.00); SGLang 58.67 s | 7 times the C system |
| 0.6B time per token | median 2.72 ms (`decode-encoding-06b-r1`) | SGLang step 1.274 ms; C system 1.280 ms; read floor about 0.70 ms | 2.1 times |
| 8B time per token | median 11.5 to 12.0 ms; mean 13.4 to 13.9 ms (`decode-encoding-8b-r1`, `resident-root-8b-r1`) | SGLang 9.84 ms; vLLM 10.11 ms | 1.17 to 1.22 times at the median |
| 8B first token | 17.8 ms | SGLang 17.3 ms; vLLM 17.8 ms | level |
| Reactivation from RAM | 0.69 s | C system 0.30 s; vLLM sleep 1.57 s | 2.3 times the C system |
| Flash | no GPU run yet | Strata (C-tree ratios 0.27x first token, 0.65x four-client throughput) | open |

1. **The 8B stall** (`codex`, now).
   - Both 8B jobs stop once inside the guest, after token 32 to 34, for 264.7 and 267.5 ms. The guest's own clock shows the same gap.
   - Every other gap is about 12 ms.
   - Find what the owner does there, and remove it from the request's path.
2. **The 0.6B step** (`codex`, A and the Program builder).
   - Each step still uploads descriptors and reads back at its end (the codex coordination report of 13:49).
   - The C system went from 2.849 to 1.280 ms by moving these into VRAM and by one root submission with no wait for idle.
   - The split between GPU time and host waiting needs the device clock (cleanup item 14).

## Disks at the PCIe 5.0 x4 line (14:36 UTC on 11-16, quotes 325 and 327)
The operator: "我们所有模型都必须是本地 nvme? ofload 也是 nvme offload 包括前缀缓存?" and "带宽应该是 pcie5 x 4 的速度? 我们应该能打满? 你看看理论上来说加载只需要多少时间? 我们应该能基本上接近理论上线. 包括 kvcahe prefix cache 也是".

**Measured by the coordinator, 14:30 UTC.** O_DIRECT, 4 MiB blocks, read-only on the raw device.
- **The drive:** g485's one NVMe is a Crucial T710 2 TB (`CT2000T710SSD8`). Its link is up at 32 GT/s x4, i.e. PCIe 5.0 x4. It is rated 14.5 GB/s read and 13.8 GB/s write.
- **Host reads of the raw partition:**
  - 6.83 GB/s with one stream;
  - 9.22 GB/s with 16 streams, 9.33 GB/s with 32;
  - 9.24 GB/s with 8 processes of 4 streams.
- **Why the host stops near 9.3 GB/s is not verified.** Candidates: the IOMMU translates the host NVMe's DMA (`DMA-FQ`), the payload is 256 of 512 B, and commands are 128 KiB. No host setting was changed.
- **`/workspaces` is Longhorn, which reaches the same NVMe only through iSCSI** (`IET VIRTUAL-DISK`, `/dev/sdg`). The 8B Image file reads at 0.75 GB/s with one stream and 0.27 GB/s with 16. The 11-16 "683 against 625 MB/s" was one dd stream, and the 625 is wrong: the local NVMe gives 7.2 to 8.1 GB/s on one stream.
- **The guest's activation reads at about 0.12 to 0.14 GB/s** (09 UTC audit).
  - Every Image (`MOSNAT01`, `MOSFLC01`, `MOSGPU01`, GPT) stays on `/workspaces` by `eval/guest.py`'s `local_timing_copy`.
  - Image reads go through a single scratch buffer at depth one (`os/disk/README.md`).
- **The theoretical load time is the disk's, since the GPU link (PCIe 5.0 x16) and RAM are faster.** Times are at the drive's 14.5 GB/s rating, and in brackets at the host's measured 9.3 GB/s:
  - 0.6B Image, 1.38 GB: 0.10 s (0.15 s);
  - 8B Image, 16.57 GB: 1.14 s (1.78 s);
  - the Flash Expert pack, 86.5 GB allocated: 6.0 s (9.3 s) for all of it;
  - KV of a 4,096-token prefix, 4,096 B per token per layer in BF16: 8B 604 MB in 0.04 s (0.065 s); 0.6B 470 MB in 0.03 s (0.05 s).
  - At 0.13 GB/s the 8B Image takes about 127 s, and the 8B prefix about 4.6 s.
- **Done by the coordinator:** `/local-nvme` in the Workspace is a directory on g485's NVMe outside Longhorn. Its host path is `/var/lib/coder-local-nvme/coder-43928b23-…` and it persists across pod restarts. The template carries the same mount (spark-manage). It reads 9.29 GB/s and writes 9.84 GB/s with 16 streams.

**Standing (stated in 327, asked in 325):** every model Image, the offload source and the KV/prefix cache's disk tier live on the local NVMe, one copy each. Loads and cache transfers run near the disk's line.

1. **Placement** (`flash`: `paths.toml`, `eval/`, now).
   - Add `local_nvme = "/local-nvme"`.
   - Move each disk there, one copy each, moved not copied (290):
     - the current 0.6B and 8B Images;
     - the Flash pack (`default_disk`, 86.5 GB);
     - the system image;
     - every cache disk.
   - `local_timing` (`/var/tmp/modelos-timing`) moves under it. Today it is in the pod's overlay root, which is lost when the pod is recreated.
   - `local_timing_copy` keeps no second copy of an Image.
   - The coordinator then trims `/workspaces` so Longhorn returns the space.
2. **QEMU** (`flash`, `eval/guest.py`, now).
   - Every model and cache disk keeps `cache=none,aio=io_uring`, and its virtio queues spread over several iothreads (`iothread-vq-mapping`).
   - Cache disks change from `cache=writeback` to `cache=none`, so writes reach the NVMe and do not double in host RAM.
3. **Guest disk path** (`codex`: `os/disk`, `os/image`, `os/memory`, now; this is A's activation item).
   - Image reads and the prefix cache's disk tier keep every negotiated queue full: many 4 MiB requests in flight, DMA straight into the destination's pinned RAM with no depth-one scratch copy, and overlapped with the copy engine into VRAM.
   - Writes to the cache tier work the same way.
4. **Records** (`flash` and `codex`). Every activation, and every prefix-cache load and store, records bytes and seconds as raw data in its job. The guest's GB/s is written beside the host's 9.3 and the rating's 14.5. These are records, not gates (157).

## Cold start and where the disks live (14:20 UTC on 11-16, quotes 324 to 326)
The operator: "cold start?", then "0.6B 约 47 秒…为啥?", "我们所有模型都必须是本地 nvme? ofload 也是 nvme offload 包括前缀缓存?" and "我们现在还有线程的概念吗".

Checked by the coordinator from the job records and the Workspace:
- **Cold start now:** QEMU start to first token is 47.43 to 47.82 s for 0.6B (three jobs) and 59.24 s for 8B (one job). These are diagnostic times from the harness. The C system's number was 6.83 s; the paper says 7.00 s.
- **The disks (corrected at 14:36, see the section above).** g485 has one physical NVMe (`01:00.0`). `/workspaces` is a Longhorn volume whose replica sits on that NVMe, and `/var/tmp/modelos-timing` is a plain directory on it.
  - Read speed is the same on both paths: 683 and 625 MB/s, 2 GiB in 4 MiB direct reads.
  - The guest's model Images, Flash parts disk and system image are on `/workspaces`; the Flash Expert pack (the offload source) is in `/var/tmp/modelos-timing`.
  - The prefix cache's disk tier is not wired in the current Rust runs.
  - So disk location does not explain the 7 times.
- **The 32 GiB guest RAM preallocation is outside the 47 s.** QEMU's RSS is full 1.3 s before the harness's start mark. Its 4 threads are host QEMU threads on Linux. ModelOS has no threads: cores run Ops from rings, and one owner polls.
- **Where the 47 s goes is not recorded.** The boot's serial lines carry no time, so UEFI, GPU bring-up replay, Image reads at about 130 MB/s in the guest, and the tokenizer's synchronous cold parse cannot be split.
  - `flash` (`os/log`, `platform`): every boot line carries the TSC time in nanoseconds since entry. This is raw data.
  - Then the coordinator splits the 47 s by stage and records it here.
- **Standing (quote 325):** every model disk, the offload source and the prefix cache's disk tier stay on the local NVMe. Any new disk goes there too.

## After the 09 UTC audit on 11-16 (11:20 UTC)
Audit `detour-2026-11-16T09.md`. The coordinator checked it against the job records and the tree (quote 320). The jobs' new SSE times give the first time account of the Rust system.

1. **Activation blocks the owner and reads the disk at about 130 MB/s.** This is an architecture item, against design: "Activating a model is itself a Step of disk and DMA Ops", and one owner posts and polls every device.
   - **Verified:** in `native-image-cycle-r4`, the 0.6B request's first token came 122.65 s after its response header, while 8B (16.39 GB) activated. Park and reactivation of 0.6B took 9.95 s, from disk.
   - **Verified by the coordinator at 11:05:** the host reads the 8B Image file from `/workspaces` at 683 MB/s (2 GiB, 4 MiB direct reads). The guest's activation gets about 121 to 137 MB/s, so most of the loss is in the guest's disk path: request size, `QUEUE_MAX = 16` in `os/disk/virtio_blk.rs`, and staging that waits.
   - **`codex` (A):**
     - Activation runs as Steps the owner loop polls between other Steps, so a ready model keeps serving while another activates. Each job records the ready model's token gaps during the activation, as a record, not a gate.
     - The disk path gets deeper queues, larger requests, and staging that overlaps the reads.
   - **Design detail (coordinator, quotes 191 and 37):** park keeps a model's weights in pinned RAM while the RAM budget allows, the tier vLLM's sleep mode also keeps. Dropping them to disk is a policy choice under RAM pressure. Written into `docs/design.md`.
2. **Decode carries about 4.4 ms of fixed cost per token.** This is an architecture item.
   - **Verified:** 0.6B takes about 4.8 to 5.9 ms per token and 8B about 14.1 ms (SSE spans over 128 tokens). The C system took 1.280 ms per step at 0.6B B1.
   - The design already records how that cost went away (`docs/design.md` "At B1 the decode step went from 2.849 to 1.280 ms"): launch plans and operand metadata in VRAM, then a single root submission with dependent execution and no wait-for-idle.
   - **`codex`:** the one Program builder (cleanup item 6) is finished in that shape, not in today's prepare, fence and read back per round.
   - **`flash`:** `ring::flush()` runs after every fence (`models/src/qwen3/execution/mod.rs:645`), so the 03 UTC change still writes about 225 bytes per token to COM1. The flush moves to the end of the request, or its failure, where the server releases it. The 96-byte line buffer (`mod.rs:635`) that cuts the fenced line short is fixed in the same change.
3. **The optimization gate is narrowed** (see the cleanup list's last line and "Before any optimization").
   - It had tied optimization to an empty cleanup list that each six-hour review refills, together with "no lane times anything".
   - That is stricter than quote 286 and than quote 265.
4. **NVMe peer-to-peer cannot be exercised on the frozen KVM setup.**
   - **Checked by the coordinator from the Workspace pod:**
     - g485's only physical NVMe (`01:00.0`) is bound to the host's `nvme` driver and holds the host's storage.
     - The guest's NVMe and its model disks are QEMU devices backed by files.
     - QEMU (10.0.13, legacy VFIO container) cannot map the GPU's BAR for peer DMA: `vfio_container_dma_map ... = -22`, "PCI peer-to-peer transactions on BARs are not supported". The host kernel 7.3 has `/dev/iommu`.
   - `PeerDma` stays in the code. Activation reads disk into pinned RAM and copies with the copy engine. The design's hardware-mechanism line records this platform fact.
5. **Small items:**
   - `guest_start_ns` in `eval/native_request.py:54-62` is a wall-clock file mtime; cold start uses `boot.py`'s monotonic `guest_start` (`flash`).
   - The last SHA is in `tools/retire_native_tail.py:8,18,59` (`flash`; quote 140).
   - `flash`'s `cont.md` carries times ahead of UTC; write UTC.
   - Of the two 0.6B cases, only `sharegpt-5-128` (48 distinct reference tokens) discriminates; `sharegpt-4-128`'s reference is token 15 repeated.

Operator's words (the audit's required section: 0 / 1 / 1 / 2):
- **Kind 2, the one-omp-one-Codex rule (301, 303, 323): kept.** He asked the same question three times, which the coordinator reads as his direction.
- **Kind 3, the gate: narrowed** (item 3).
- **Kind 4:** NVMe peer-to-peer is now recorded with the platform fact (item 4); the last SHA goes to `flash` (item 5).

## After the 03 UTC audit on 11-16 (05:10 UTC)
Audit `detour-2026-11-16T03.md`, checked against the tree, the jobs and the operator's words (quote 320).

1. **Design work that leads to the key numbers comes first; renames and README passes ride along with real changes.** The ten numbers wait for the design to be implemented (quotes 275 and 276). "Implemented" means code that runs, and documents follow the code (310).
   - In the six hours to 03:40, 45 of 120 commits changed only `.md` files or inventories, and about 20 more were renames or moves.
   - `flash`'s first item is now B's GPU side: one Flash request end to end on the GPU, with the CPU Experts on the worker cores that already pass. Its cleanup items 5, 9 and 10 come after.
   - `codex`: after 8B, wire `park` and `activate` (`os/engine/objects.rs`) to the owner, so a model is activated from its Image disk and parked again (piece A's "done when").
   - Jobs record a host time for every SSE event and for the guest's start (`eval/native_request.py`, `eval/boot.py`). This is raw data, not a timing claim (`flash`).
2. **The per-layer "value by value against Strata" gate for Flash is dropped** (quotes 157, 57, 58). It was the coordinator's rule.
   - The CPU Experts are Strata's and ggml's own object files, so a per-layer check finds only wrong inputs, which end-to-end tokens also show.
   - Its reference captures failed twice (`flash-cpu-layer-reference-r1`, `r2`).
   - Flash goes end to end first, and its output tokens are compared with Strata's, with the mismatch rate reported. A layer is captured only when the output diverges.
3. **The per-round serial lines leave the production path** (`flash`; `models/src/qwen3/execution/mod.rs:463,729`).
   - Every decode round prints about 225 bytes to COM1, two port exits per byte. The audit estimates 0.9 to 2.3 ms per token (inferred, not measured).
   - The lines go to a memory ring that is written out when a request ends or fails, so jobs keep their evidence.
4. **SHA removed** (quote 140): `eval/boot.py:96-103`, `eval/native_request.py:7,34` and the digest assertions in `tests/test_entry_identity.py` (`flash`). `codex` stops recording a reference SHA. AGENTS.md now carries quote 140.
5. **A comparison is a number, never a gate** (quote 157; design: "it blocks nothing").
   - A native request job passes when the request completes. The mismatches, the first divergence and the reference's own spread are recorded beside it (`eval/native_request.py:86-88`, `flash`).
   - 8B's 54 matches with the first divergence at token 53, beside vLLM's self-divergence at 46, is such a record.
6. **Jobs keep no source copy** (`flash`). New jobs record the commit and the raw diff, as boot jobs already do (`b7adc096`). The 1,707 existing `jobs/*/source` copies are raw job records and stay.
7. **One index for three lanes.** Merge commits stopped after 02:00. AGENTS.md now says to commit only your own paths (`git commit --only` or a private index).

Operator's words (the audit's required section: 0 / 1 / 3 / 1):
- **Kind 2, a question made into a rule (quote 323, one omp and one Codex): kept.** He asked the same question three times (301, 303, 323), which the coordinator reads as his direction.
- **Kind 3: all three handled.**
  - "The design stays exactly as it is" read 300 more strictly than 190 and 191, where only the story is reserved and "具体的系统设计细节没关系". AGENTS.md now quotes 300, 190, 191 and 37: the story, the paper and the design's thesis and claims stay as they are, and design details are Claude's to decide.
  - The design document's three verified departures are fixed by targeted edits: "fusion" removed from the Program producers (204), the stale `experiments/` and fix-first sentences replaced (293, 304, 305, 288, 321), and the old Order marked superseded.
  - The exact-match gate and the Flash per-layer gate are dropped (items 2 and 5).
- **Kind 4: SHA** (item 4).

## cpu lane, 17:15 UTC on 11-15 to 02:00 UTC on 11-16 (stopped, quote 323)
- **Stopped.** The operator: "是不是一个 codex 一个 omp" (quote 323, the third time after 301 and 303). `cpu` got `STOP` at 02:00 UTC; its running turn finishes and commits. Each Workspace runs one omp lane and one Codex lane again.
- **Its remaining item passed to `flash`**, which owns B. Since the 03 UTC audit, Flash runs end to end first on the GPU, using `cpu`'s `CpuKernels` and the CpuPool dispatch; the per-layer Strata check is dropped.
- **Done:** the text component's runtime services are listed (`66292997`, `4174bb14`), and its first heap extent is sized to the measured peak (`527a9966`, `f8803226`).
- **Done:** Flash's CPU side of one whole MoE layer. Job `flash-cpu-layer-guest-r1`: 53,760 values with zero differences on the original final-layer CPU pairs, through the serial owner queue (`3a564d46`). Boundary: no worker-core dispatch, no router arithmetic, no GPU combine, no performance.
- **Next, in order** (`ws/cpu/coordinator.md`):
  1. CPU Experts on every worker core, from the one CPU queue, settled with `flash`;
  2. Expert selection driven by router outputs recorded from Strata;
  3. every routed layer of Flash on the CPU side.

## After the 21 UTC audit (23:15 UTC on 11-15)
Audit `detour-2026-11-15T21.md`, written at 21:48, before `native-model-r10` passed at 22:15.

1. **The text component's runtime services are listed in one host-side run, not one guest at a time.**
   - `libmodelos_production_text.a` (std `tokenizers`) imports 76 C and runtime symbols. `os/platform/support.rs` covers 52 of them, and its `syscall` returns ENOSYS.
   - From 20:47 the guest exposed one gap per run: TLS, then entropy, then the heap. Four GPU guests went into that chain.
   - `cpu` links the staticlib against `support.rs` and the role heap on the host, without glibc. It runs the real Qwen3 tokenizer data, logs every stub call and records the peak heap, then hands the list to `flash`, which fills the gaps in one change.
   - Native linking stays for now. If the list is long, the coordinator decides then whether the text component runs as wasm32 under a Rust no_std interpreter, as the C era ran it through wasm2c.
2. **`cpu` has a task of a day or more:** Flash's CPU side of one whole MoE layer (routing, Expert selection, `CpuKernels` from the owner's CPU queue), checked in the no-GPU guest value by value against the Strata reference.
   - It ran over 200 empty turns after 20:22. That was the coordinator's gap: it gave three hours of work and no next item.
   - A lane with no task now writes `next-task` into `wait`, and the loop sleeps until the coordinator gives it one.
3. **No lane waits on another (quote 270).** The breadth rule above is narrowed: breadth that edits the 0.6B GPU path's files waits until item 2 passes, and work in other files goes ahead.
   - Until item 2 passes, the boot-to-request GPU runs are `codex`'s alone. `flash` checks its own changes in no-GPU guests.
   - Cleanup that moves files on the 0.6B path (`os/image/activation/`, `entry.rs`, `os/server/text*`) lands in one commit between two `codex` builds, announced in the coordination file.
4. **One coordination file:** `/workspaces/.agent-state/lanes/ws/COORDINATION.md`, in plain sentences (quote 310). Its 533 KB of older records are in `COORDINATION-archive-to-20261115T2315.md` beside it. The repository-root `COORDINATION.md` moves to `docs/tmp/coordination-repo-root-2026-11-15.md`.
5. **One way to count guest runs.** Every lane reports guest starts, HTTP 200 responses, whole-job passes and model inference apart, the way `codex` does. A "pass" that includes no inference is never written as just a pass.
6. **The audit's copy of the control directory** was stale because the sync goes through `coder ssh`, which hangs at times. It now goes through `kubectl exec`.

Operator's words (the audit's required section: 0 / 1 / 2 / 3), all handled:
- **Kind 2, a question made into a rule.** The standing line from quote 25 (a question) now cites quote 58: "优先跑通现有的生产代码".
- **Kind 3, stricter than his words.**
  - The ban on branches and stashes sits under quotes 207, 208 and 290, which name neither. The audit read it as the coordinator's rule, and so did the coordinator at first. It is the operator's: quote 319 ("不许分支、不许 stash 我说的") and his words of 2026-11-09 in the kprog session ("以后禁止切换branch 和开不同的 tree"), which had never been copied into this repository. AGENTS.md and CONTRIBUTING.md now cite those words.
  - The breadth rule is narrowed (item 3 above).
- **Kind 4, work against his words.** The idle lane (item 2), lanes waiting on each other (item 3), and misleading old files (item 4; `tools/repo_inventory.py`'s last `serve/` path goes to `flash`).

## After the 15 UTC audit (17:15 UTC on 11-15)
Audit `detour-2026-11-15T15.md`, checked against the tree at `ced08de0`.

1. **Flash's CPU Experts have no Rust implementation, and they need no GPU, so they start now in parallel.**
   - Today the only `impl CpuKernels` is the test one (`os/engine/worker.rs:402`), and `run_batch` returns `Error::Engine`.
   - New Codex lane **`cpu`** (quote 244: "可以两个 codex lane"). It writes one runtime `impl CpuKernels` that calls the production Strata and ggml objects `tools/offload/build_math.py` compiles: `nvfp4_avx2.cpp`, `iq_avx2.cpp`, `q2_avx2.cpp` and ggml's `quants.c`, unchanged (quote 204). The bridge is Rust; the old `strata-cpu.cpp` in `/workspaces/tmp/c-reference-2026-11-14/serve/core/` is reference only.
   - It also removes the dead `serve/core/strata-cpu.cpp` line in `build_math.py:63`.
   - Done when one Expert's gate, up and down, computed in the no-GPU guest, equal the reference output.
   - `cpu` writes into `os/engine` only for that `impl` and settles placement with `flash` in the coordination file (`/workspaces/.agent-state/lanes/ws/COORDINATION.md`); build changes go through `codex`.
2. **One boot entry (quote 106).** `./modelos test boot` (`eval/boot.py`) and `./modelos test cpu` both boot a guest. `flash`, which owns the test framework, merges them into one entry. No lane adds a mode to a second one.
3. **The GSP RPC numbers `flash` lists as blocked are on disk.** `/workspaces/modelos/sources/nvidia-stock/src/nvidia/inc/kernel/vgpu/rpc_global_enums.h`:
   - `GSP_RM_CONTROL` 76 (line 86);
   - `GSP_RM_ALLOC` 103 (line 113);
   - `RM_API_CONTROL` 204 (line 214).

   The wrappers are in `src/nvidia/src/kernel/vgpu/rpc.c` and `rmapi/rpc_common.c`. The item moves from "Blocked" to "after item 2" in `flash`'s notes.
4. **Misleading lines (quote 304).** The root README says worker cores run row-Experts on the CPU; `flash` marks that as not yet in Rust until item 1 above lands.
5. **`COORDINATION.md` is written in plain sentences (quote 310).** Entries use whole words and sentences, the way the README is written. Older compressed entries move to `docs/tmp/`.
6. **Lane state.** `codex` deletes its old private indexes and `publish-*.py` scripts in `ws/codex/` (4,900 files, 839 MB); job records and results stay.
7. **No target dates (quote 119).** The milestone above keeps its order and drops its dates.

8. **Item 1 done at 17:37 UTC.** Job `cpu-expert-r3`, no GPU: the production Expert kernels ran in ring 0, and all 640 gate/up values and all 2,560 output floats match the references exactly (`68ad3eeb`). Boundary: one Expert, with no full model request and no performance number.
   - `cpu` takes next, in order: the 12 UTC review's cleanup items 1 (one capture and Image tool) and 2 (empty `serve/`), moved from `codex`, then the model facts of review 3.4 where `codex` is not in the same file. The order is in `ws/cpu/coordinator.md`.

Not taken:
- **Raising omp's one-hour turn limit.** A coordinator message reaches omp only at the start of a turn, so the limit bounds how long a correction waits. The session resumes after each limit, and jobs keep running.
- **Running baselines on the idle GPU now.** Quotes 275 and 276 put the key numbers after the design is implemented.

Recorded as a fact, with no change: result 1's corrected simulation (`9d29e980`) is 1.00x the strongest baseline at a 500 ms first-token SLO. The cause is structural:
- 0.6B reaches the trace's 64 models on every system that parks;
- 8B fits once in 29.50 GiB on every system;
- the one-process multi-model engine pays only a 20 ms switch more than ModelOS.

The benchmark settings stay as they are (quote 300). Park and wake work, when it comes, aims where the simulation separates the systems: 0.6B at the 100 ms SLO.

## First boot, then one Qwen3-0.6B request on the GPU (14:00 UTC on 11-15; audit 09 UTC, review 12 UTC)
Where it stands:
- The path `start_kernel` → envelope and processor → `Disk::bring_up` → `create_image_from` → registry → `pass_once` → `serve` → `admit_ready` → `sched::admit` exists in code (review 12 UTC).
- The kernel links with nothing undefined. `flash` linked `vmlinux` at 13:46, and `llvm-nm -u` shows only four weak `std` probes (`8925efa7`).
- Nothing has executed that path yet:
  - no guest has booted the Rust tree;
  - the last GPU job ended at 22:44 UTC on 11-14;
  - every passing count since then is a CPU test.

The milestone (the coordinator's decision, audit 09 UTC finding 1):
- **Item 1 passed at 15:57 UTC.** Job `firstboot-control-r8`, no GPU: eight cores, NVMe ready, the System catalogue read, and the first GET answered HTTP 200 (`5de4b628`).
- **The GPU bring-up also passed, at about 16:10 UTC.** Job `gpu-bootstrap-r1`, real VFIO guest: the whole original bootstrap Step ran, the private MMU space was set up, and HTTP answered 200 (`ee001aa7`). QEMU reports BAR peer-to-peer as unsupported (-22).
- The boundary of every pass so far: no model arithmetic, parity or performance. Item 2 is next.
- **Item 2 passed on one case at 22:15 UTC.** Job `native-model-r10`: one 128/128 request through HTTP and SSE on the GPU, with 128 of 128 output IDs and the final text equal to the vLLM reference (`bench/corpora/qwen3-0.6b-smoke-reference.json`, vLLM job `core-qwen06b-codex-b128-vllm-r1`).
  - The case was `sharegpt-4-128`. Its prompt is cut at "MOV AX, [1", so its reference output is token 15 ("0") 128 times.
  - That case checks less than the other one, `sharegpt-5-128`, whose reference has 48 distinct tokens.
  - Item 2 counts as done once `sharegpt-5-128` also matches; it runs next.
- **Item 2 is done (23:31 UTC).** Job `native-model-varied-r4`: case `sharegpt-5-128`, whose reference has 48 distinct tokens, matches 128 of 128 tokens and the text exactly (`3bd7b314`). The earlier `native-model-varied-r2` had 47 of 128 tokens different until the live GPU geometry and the original reduction recipe were restored (`8a40665f`).
  - Boundary: two 128/128 cases of Qwen3-0.6B, one request at a time; no performance number, no 8B or Flash.
  - Next, per item 3: 8B and Flash, with the cleanup list running alongside. Optimization still waits for the architecture review (quote 286).
- **A revert happened, against quote 288 ("不许 revert 提交").** `df8e6cfc` (22:40, `flash`) is a `git revert` of `58375230`, whose move of `models/` broke the image build because 15 Python sites import `models` as a package. The history stays as it is. From now on a breaking change is fixed by a forward commit, never by `git revert`.
1. **First serial boot with no GPU.**
   - Boot the 13:46 build, or the next full `tools/build.py` build, in one guest with no GPU passed through.
   - Done when the serial log shows the Rust envelope running after `start_kernel`, the Image header read from disk, and the owner loop answering one HTTP request. The answer's text may still be empty.
   - Owner: `flash`. `codex` fixes any failure in its own areas the same hour.
2. **One Qwen3-0.6B request on the GPU, with output equal to the reference.** The review's five break points come first:
   - `flash`:
     - size the catalog buffer from the Image header (`entry.rs:151` holds 8,192 B; the native catalogs are 23,194 and 27,909 B);
     - read model disks with one reader. Today they are virtio-blk and the entry reads NVMe; `flash` and `codex` settle which, in the coordination file (`/workspaces/.agent-state/lanes/ws/COORDINATION.md`);
     - make `GpuBootRestore` call `dev/gpu/bootstrap` (2,382 lines whose only callers are tests);
     - make `drain` carry text (`owner_loop.rs:300` yields empty frames);
     - commit the Linux tree's `init/modelos_role/Makefile`.
   - `codex`:
     - make `NativeAcceptance` call `bind_image_activation`, so `Gpu.native` is set at run time;
     - claim the real GPU BAR for the bring-up.
   - Each step runs in the real guest as soon as it exists, not only in CPU tests.
3. **Then 8B and Flash.** The cleanup list below runs alongside: step 0 first, then the items marked "now" or with no precondition; items that move files on the 0.6B path land between two `codex` builds.

How progress is reported (audit 09 UTC finding 2):
- `cont.md` and commit messages keep two counts apart: CPU tests passing, and checks in a real guest. The second count is 0 until item 1 passes.
- Breadth that edits the 0.6B GPU path's files (`os/image/activation/`, `os/engine/gpu_step.rs`, `os/engine/owner/`) waits until item 2 passes. Work in other files goes ahead (21 UTC audit; quote 270).

Two small items from the audit:
- Commit inside a turn. `flash`'s three one-hour turns from 06:30 ended at the limit with `nic.rs` uncommitted.
- Write `cont.md` times in UTC. Some `flash` entries carry UTC+8 times labelled as UTC.

Cleanup list from the 18 UTC review on 11-16 (`REVIEW/review-2026-11-16T18.md`), by owner. It replaces the 12 UTC list.

From that list, 5 steps landed whole and 2 mostly; 1, 2, 3, 4 and 10 did not land. The files of 1, 2 and 10 grew by about 1,150 lines this period, all on the Flash graph path. A to E remain partial.

**The graph path adds no part of its own beside the native one** (the review's rule; since the 21 UTC audit with no time limit, see item 1).

1. **One Image format and one activation body** (`codex` for `os/image`; `flash` for the boot-stage part).
   - `graph_body.rs` (1,223 lines) and `graph_loads.rs` (214) merge into `body.rs` (593), which reads the parts the Image declares.
   - `flash_registry` (about 200 lines) reserves its windows through the native `resources.rs`, and the `static mut` `GRAPH_MAPPED` and `GRAPH_WINDOWS` go.
   - `ImageFormat` keeps one kind. At most about 1,640 lines go.
   - **Now, before the first Flash Op** (reversed after the 21 UTC audit):
     - the graph Image's program banks go through the native upload, code and `Resources` binding, and only the weight arena keeps its direct DMA;
     - the first Flash Op is posted on the merged path;
     - `flash` does it, since it has carried `graph_body.rs` all day, and settles `body.rs` and `resources.rs` edits with `codex` in the coordination file;
     - if a native capacity limit refuses Flash's 269 entries, the limit grows; no second path is written.
2. **Boot stages as owner-polled activation Steps** (`flash` with `codex`'s activation item, after 1).
   - `platform/boot_stages.rs` (1,468 lines) moves to `os/image` or `os/engine`, and `entry.rs:176-177` keeps one pass.
   - This removes platform → server (5), platform → engine (19) and platform → image (36).
3. **`engine/training.rs`** (428 lines, its test and the `lib.rs:19` export): wire it to a Job, or delete it (`flash`, now; third period open).
4. **One CPU-layer reference capture**: `eval/strata/cpu_capture.py` (99) or `kernels/capture/offload/cpu_layers_*.py` (389) (`flash` and `codex` settle which, now; third period open).
5. **`eval/strata_baseline.py` (231) against `eval/strata/bench.py` (321)**: delete one if they duplicate (`flash`, now). The 12 UTC step checked the manifest scenes instead.
6. **`gpu/device/space.rs:329-416` stops building engine Steps**: unmap becomes an `Op` the caller places in its Step, and `model/runtime.rs` takes `Status` from `os/resources` (`codex`, now).
7. **The server uses only the engine's root interface** (`serve.rs:345-356`, `stage.rs:36-440`, `admit.rs:38`; 16 sites) (`flash`, after 2).
8. **Name `flash_body` and `flash_registry` by format**, their log names too (`flash`, after 1).
9. **Fixed limits** (`flash`, now).
   - `MAX_PROMPT` and `MAX_REQUESTS` (`flash/runtime.rs`) and `MAX_LAYERS` (`engine/prompt.rs:21`) are sized from the Image, for example as slices from the budget.
   - The `.min(MAX_*)` go.
10. **The remaining `i32` error codes** (28):
    - `codex`: `pci/virtio.rs`, `memory/placement`, `disk/nvme_device.rs`, `memory/state/commit.rs`, `gpu/checkpoint.rs`;
    - `flash`: `platform/boot.rs`, `system.rs`, `boot_stages.rs`, `nic/mod.rs` `init`.
11. **`memory/prefix/snapshot.rs:26` stops calling gpu**: the caller passes `frame_layout` (`codex`, now).
12. **Leftovers in the tree** (`codex`, now):
    - the untracked `models/examples/pk.rs` goes;
    - `disk/extents.rs:550` reads its path from configuration;
    - the `__pycache__` directories go.
13. **`#[path]` become plain submodules**: `disk/{mod,nvme,virtio_blk}.rs` and `flash/decision.rs:482` (`codex`, now).
14. **Hardware mechanisms** (new code, after B's GPU run).
    - `codex`: GPU faults, access counters and placement in the owner loop; `waits.rs` at Flash's rendezvous; the prefix cache's load and store (C).
    - `flash`: `busy_ns` from the device for `gpu/retirement.rs:147` and `disk/mod.rs:185`; one Step checks preemption.

Optimization (tuning against the baselines) waits until A to E and the architecture items are done (quote 286). Reading recorded times and fixing time behaviour that departs from the design are allowed now.

## Code and documents in open-source form (07:50 UTC on 11-15, quote 310)
The operator: "代吗文档都需要按照高价值开源项目整理". Code and documents are organized the way a high-value open-source project organizes them: a reader finds what the project is, its status, how to build and test it, and where each piece lives, from the root README in a few minutes; every directory says what it is; no link points at a moved or deleted file. The design, paper, story and benchmark settings stay as they are (quote 300); only how they are presented and found changes.

Stale now (read at 07:40 UTC):
- `README.md` describes M5 offload, `./modelos bootstrap`, the `c33f97a` pair and the old serve path.
- `docs/README.md` links `architecture.md` and `STATUS.md` (now in `docs/tmp`), `serve/core/README.md`, `serve/gpu-l1/generic/README.md`, `experiments/README.md` and `test-plan.md`, all moved or deleted.
- `docs/repo-layout.md` lists `serve/core`, `serve/gpu-l1`, `serve/eval` and `experiments`, none of which exist.
- `CONTRIBUTING.md` tells lanes to use private worktrees; quote 290 allows one tree on main only.
- `os/dev`, `os/mem`, `os/resources`, `kernels/` and `models/catalog` have no README.

The form, with owners:
1. **Root `README.md` (`flash`).** It has:
   - one paragraph on what ModelOS is;
   - the status in two or three lines, from the latest architecture review: what boots and what does not yet;
   - a quick start (`./modelos build`, `./modelos test ...`, and what each needs);
   - one layout table, one line per top-level directory;
   - links to design, engineering, getting started, contributing and license.
   No history. Measured numbers appear only as the paper states them, with a link to where they come from.
2. **`docs/README.md` (`flash`).** An index by reader, in which every link resolves:
   - users: getting started, environment, bring-up;
   - developers: engineering, repo layout, conformance, kernels;
   - research: design, `osdi/`, related work, `research/`;
   - project records: user-instruction, todo, `audit/`, `history/`;
   - `docs/tmp`: deleted on 11-16 (quote 329); its raw records are in `results/archive/docs-tmp-2026-11-16`.
3. **`docs/repo-layout.md` (`flash`).** The current tree, one row per directory, with its owner and its one public interface (quote 282). The root README table is a short form of it.
4. **`CONTRIBUTING.md` (`flash`).** It covers:
   - one tree on main, with no worktrees, clones, branches or stash (quote 290);
   - the build and test commands;
   - the commit style;
   - where the rules live.
5. **Module READMEs, one screen at most.** Every module directory under `os/`, `models/`, `kernels/`, `kernel/`, `eval/`, `bench/`, `tests/` and `tools/` has one. It says:
   - what the module does;
   - its one public interface;
   - what it depends on;
   - how to test it.
   Each owner writes its own:
   - `codex`: `os/image`, `os/mem`, `os/dev`, `os/resources`, `models/`, `kernels/`, `kernel/`;
   - `flash`: `os/engine`, `os/server`, `os/platform`, `os/boot`, `tests/`, `eval/`, `bench/`, `tools/`.
6. **Doc comments.** Public Rust items carry `///` doc comments, and each module file starts with a `//!` paragraph. A lane that rewrites a module puts the README and the doc comments in the same commit.
7. **`serve/`.** It empties into the target layout as its code is rewritten or deleted (quote 304), and no document presents it as current.
8. **Kept as they are:**
   - the coordinator files `docs/design.md`, `docs/osdi/`, `docs/todo.md` and `docs/user-instruction.md` (quote 300);
   - `results/` and all other raw data, which is never deleted and is indexed from `results/README.md`.

Order: wiring the entry (06 UTC review, item 1) stays first for both lanes. `flash` does items 1 to 4 right after its current commit, because those files mislead readers today (quote 304), then returns to the wiring. Items 5 and 6 go with each module as it is wired.

## Lanes: one omp and one Codex (quotes 301, 303, 323)
- Since 02:00 UTC on 11-16: `flash` (omp) and `codex` (Codex). The second Codex lane `cpu` ran 17:15 to 02:00 and is stopped (quote 323).
- Quotes 301 and 303 ("每个 workspace 一个 omp 一个 codex?") and 302 are questions. Quote 244 allows two Codex lanes. Since 17:15 UTC a second Codex lane, **`cpu`**, takes Flash's CPU Experts (see "After the 15 UTC audit").
- History of this section, 01:00 UTC on 11-15:
The operator: "每个 workspace 一个 omp 一个 codex?" and "是切换到集群里面 workspace 里面跑的 codex 吧". The other two projects run the same way.
- **`flash` (omp):** B, E, `os/server` and `os/platform`, as below.
- **`codex` (Codex on the cluster login):** A, D, the build, `models/`, `os/image` and `os/dev/gpu`. It also takes C from `kv`: `os/mem`, `os/dev/disk`, and the GPU faults, access counters and BAR. `kv` stops after its running turn, and `codex` starts from the end of `ws/kv/cont.md`.
- The ownership table below follows: every `kv` row is now `codex`.
- The operator also said: "旧的会误导的不要关闭, 要拆掉丢掉. 你看看有啥不符合设计的都要删掉. 免得误导." and "不需要编译通过, 先清理不干净的东西". Old code and documents that could mislead are deleted outright, never switched off; cleaning comes before compiling.

## Since 23:40 UTC on 11-14: the C is out, write the new runtime in Rust (quotes 292 and 293)
The operator: "你去直接停下来所有的. 把 c 直接删除到 tmp 里面. 要求他们直接开始写新的, 不需要确保编译过. 把 c 直接删除到 tmp 里面, 仅仅作为参考. 从项目里面移动出去", then "所有不符合设计的, 要拆掉的东西也立刻删掉, 不需要注意是不是编译过".

- **Every C-family file left the tree** (`3594c717`: 205 files moved, 265 files of removed directories deleted; the 7 left are evidence headers under `results/` and one file in `docs/`). They are in `/workspaces/tmp/c-reference-2026-11-14/`, as working-tree copies with uncommitted edits included. That directory is a reference only: read it to port what the code did, and never copy it back. Git history holds the same files.
- **Deleted, because the design and `docs/engineering.md` name them for removal:** `serve/gpu-l1/`, `experiments/` (one-off code; their results stay in `results/`), `serve/gpu/` and the `serve/` symlinks into `experiments/`.
- **Write the new runtime directly, in Rust, in the target layout** (`os/`, `models/`). The tree is not expected to compile for now. Commit and push every step anyway (quotes 141 and 288). The smoke runs again once the Rust runtime builds.
- **Who writes what** (the ownership table above still applies):
  - `flash`: `os/engine`, meaning the one owner loop, the Step, the prompt pass with no per-layer host post or wait, CPU workers, and the policy hooks; `os/server`, meaning HTTP and SSE; `os/platform`, meaning boot glue and cores.
  - `codex`: `os/image`, meaning activation and binding; `models/`; in `os/dev/gpu`, launch, channels and page tables; the build.
  - `codex` (C, from `kv` since 01:00 on 11-15): `os/mem`, meaning objects, versioned state, Commit, prefix and placement; `os/dev/disk`, meaning the NVMe queues, tiers and Moves; in `os/dev/gpu`, faults, access counters and BAR.
- **Suspended by these quotes until the runtime builds again:**
  - "no lane ends a turn with edits that break the build";
  - "a directory moves only after its code builds";
  - the per-landing smoke.
- **Still in force:**
  - one tree, one kernel, one image and base;
  - raw data is kept;
  - no GPU kernels of our own;
  - no SHA;
  - no optimization or timing until the design is implemented and reviewed clean.

## Before any optimization: correct architecture, clean code (21:10 UTC on 11-14, quotes 285 and 286)
The operator asked: "代码和功能咋样了? 要不要清理? review 了设计混乱程度和 match 吗". Then: "我们是不是有定时跑的任务? 也要审查软件架构和代码质量? 开始优化之前必须确保架构正确, 代码干净, 清理掉不用的".

So:
1. **Optimization starts only when** the architecture review reports every design piece done and its architecture items done (narrowed after the 09 UTC audit on 11-16; quote 288: a rule that is not his is relaxed when it blocks). No lane tunes against the baselines before then. Reading recorded times, and fixing behaviour in time that departs from the design, are allowed now.
2. **A review of the software architecture and code quality runs every six hours.** It runs at 00:41, 06:41, 12:41 and 18:41 UTC, from `/workspaces/.agent-state/lanes/REVIEW/review-loop.sh`: a fresh `claude -p` with the Agent tool disallowed, beside the detour audit, whose prompt stays fixed (quote 219). It writes `REVIEW/review-<UTC hour>.md` with four parts: design match per piece and per mechanism, duplication and dead code, layout and coupling, and a cleanup list per owning lane. The first one ran at about 21:10 UTC on 11-14. The coordinator checks each review, and moves its cleanup steps into the lanes' lists here.
3. **Cleanup is landing work, now.** Each lane deletes the old C that its Rust has replaced, starting with the largest. Owner loops: `flash` (B) folds the C loops into `os/engine`, and `codex` moves the native Qwen path onto it, then both delete the C loops. Capture paths: `codex` keeps one. Code nothing calls is deleted by whoever owns it. Git keeps history; raw data stays.

**Where tests live (decided, review 3.1):** a module's unit tests stay beside it (Rust `#[cfg(test)]` modules and `*_tests.rs`). Fixtures, probes, job runners and tests that span modules go to `tests/`. So the 146 test files in runtime directories split by that line, and each owner moves its own share when it next touches the directory.

## Who owns which code (09:55 UTC on 11-14, quotes 270 and 271)
The operator: "不要互相等等", and "明确记录, 以后建议每个 lane 负责一部分代码. 所有 research 都生效". The operator suggests that each lane own one part of the code, so its piece seldom needs another lane's part and no lane waits for another. The table is that suggestion; lanes change it by agreement.

Since 02:00 UTC on 11-16 (quotes 301, 303, 323: one omp and one Codex):

| Lane | Owns |
|---|---|
| `flash` (omp) | B (the device-driven Flash Step, including its CPU Experts), E (Step replay and policy tables), `os/engine`, `os/server`, `os/platform`, `os/net`, `os/nic`, the test framework, `eval/`, `tools/`, READMEs and docs except the coordinator files |
| `codex` (Codex) | A (models bound at activation, park and reactivation), C (versioned state and tiers), D (any shape), the build, `models/`, `os/image`, `os/memory`, `os/gpu`, `os/disk`, `os/resources`, `kernels/`, `kernel/` |

The table of 11-14, which named `serve/` paths and the stopped `dma` and `kv` lanes, is in `docs/tmp/todo-superseded-2026-11-15.md`'s history; `serve/` no longer exists.

A file not in the table belongs to the lane whose piece it serves. The lane that takes one says so in COORDINATION.md.

Why this split, from the last two hours of commits:
- `serve/offload/model.c` was changed by all four lanes (nine commits), `kernel/role/build-runtime.sh` by all four, and `serve/build.py` by three.
- At 09:23 flash's full-image build failed on uncommitted edits in `serve/image/strata_data.py` (line 201, `with payload.open('rb') as source`, shadows the dict built at line 187). Flash then reported that its build "has to wait for NativeA's refactor to land". Sixteen files in the one tree were uncommitted.
- The GPU is a small wait while no speed tests run: three jobs between 08:00 and 09:40, each under five minutes.

How the shared spots work:
- **`dma` restructures `model.c` and `engine.c`.** Other lanes change them as their pieces need and say so in COORDINATION.md.
- **The build is `codex`'s.** Since `cd5441fa` it finds each module and its tests by directory, so most moves need no build-script edit.
- **`mod` lines in a crate's `lib.rs`** are one-line entries any lane adds for its own module.
- **Every lane builds whatever is in the one tree, including the other lanes' uncommitted edits.** So each step is committed and pushed as soon as it builds (the standing rule "commit and push every step"), and no lane ends a turn or starts a long step with edits in the tree that break the build.
- **No lane waits on another.** If your piece needs a change in another lane's part, make the smallest change yourself, say so in COORDINATION.md, and carry on; the owner reviews it at its next turn. If a lane's edits break your build, write the exact file and line to that lane's `resume-msg.md`, then work on the parts of your piece that need no full build.


**Relaxations kept after quotes 287 and 288** (the operator's own words are never relaxed; another rule is relaxed only when it blocked work):
- The code ownership table is the operator's suggestion ("建议", quote 271), so `model.c`, `engine.c` and the build are open to every lane. The stricter version blocked work: on 11-14 at 14:08 `flash` found the Flash decode fault in `model.c` and only reported it, "Both files are DMA's" (`6b649a33`).
- `AGENTS.md` lets code, documents and scripts be deleted (quote 265: "旧的不合理的删掉"), and allows one Image disk per model (`docs/design.md`; the three-model smoke needs them).
- `docs/engineering.md` has no counting tool for bad practice (operator, 11-13: no fixed linters).
- The sections removed on 11-14 at 12:10 were stale orders from before the landing; they are in git history.
All other rules relaxed in `a185e636` are restored.

## Policies that are hard to build on a Linux LLM server (10:45 UTC on 11-14, quote 274)
The operator: "我们是不是重点也需要考虑各种不同的 policy, 别的很难实现的 policy?"

**This section starts after the design is implemented** (quote 275: "先把设计实现做好"). Until then no lane works on it. The landing only keeps each mechanism drivable from a table, as `docs/design.md` item 7 already requires.

`docs/osdi/story.md` §3 makes the argument: our decision algorithms are no more complex than vLLM's, SGLang's or Strata's, and many are borrowed from them. The difference is what a policy can act on. So a policy counts as evidence only when both of these hold:
- it needs an action that a server on Linux reaches only at a large cost, or never reaches: physical placement, GPU page tables, copy-engine scheduling, runlist priorities, GPU faults and counters, another model's memory;
- it wins measurably in a real scene.

A policy that vLLM or SGLang can also run, such as prefix caching or chunked prefill, gives no evidence.

Each policy is a short function behind the design's hooks (`fill`, `observe`, `plan`, `route`, `batch`) in `os/engine/policy`, owned by `flash`. The mechanism it drives belongs to the lane in the "Mechanism" column. Each policy gets:
- its scene;
- its strongest Linux approximation;
- an on/off comparison.

The first five serve the many-model headline; P6 and P7 serve the Flash floor.

| # | Policy | Why a Linux server cannot do it cheaply | Mechanism (owner) | Scene |
|---|---|---|---|---|
| P1 | One VRAM budget across models by marginal value: shrink one model's expert or KV share when another model's queue grows | Each server process holds a static slice; the driver, MPS or MIG splits VRAM without the models' semantics | Placement and `Move` (`kv`) | Many-model host |
| P2 | Latency-sensitive models preempt batch work on the GPU, mid-Step | Stream priorities stop at the process boundary, and preemption across processes is the driver's | Runlist priorities and compute preemption (`dma`) | Many-model host, mixed SLOs |
| P3 | Activation while weights still stream: serve the first layers while the later ones copy | Process start and weight load come before the first request | Copy engines, activation as a Step (`codex`, `dma`) | Many-model host, cold models |
| P4 | Park a session's KV in RAM or NVMe during an agent's tool call, and restore it before the predicted next turn, under the global budget | Each engine parks only inside its own process and pool | Versioned state, tiers, Commit (`kv`) | Agent traces (quote 255) |
| P5 | Disk reads and copies ordered by the deadline of the request that needs them | The block layer and the driver's copy queues know no request deadlines | Polled NVMe queues, copy-engine runlists (`kv`, `dma`) | Many-model host, Flash under load |
| P6 | Router-driven expert prefetch: start the next layer's chosen Experts on their own copy engine as soon as the router picks them, and send the few-token Experts to CPU workers | The copy engine behind a stream is the driver's choice; graphs are captured per shape | Copy engines, device semaphores (`dma`) | Flash floor |
| P7 | Admission and batching free of shapes: any request into any row at any Step, with a different speculative proposal count per row | A captured graph per shape: Strata admits one new request per Step, with one proposal per slot | Rows as data (`dma`, `codex` D) | Flash floor, 8B at batch 16 |
| P8 | Placement driven by GPU faults and access counters: KV and n-gram rows on first touch, hot and cold tiers from the counters | Fault handling and counters sit inside the vendor driver, with its generic policy | Replayable faults, access counters (`kv`) | Long context, agent traces |

Order:
- the policies the headline needs go first (P1, P2, P3, then P4 and P5), as their mechanisms land;
- `flash` writes the policy functions, and the on/off and Linux-approximation scenes, as the mechanisms arrive;
- the capacity search reports the full set, then one policy removed at a time.

## Scenes on large GPUs such as B300 (01:30 UTC on 11-15, quotes 307 and 308)
The operator asked, "对于什么场景有用现在? 对于大的模型on b300 呢", and, after the coordinator's answer, "几个场景也得记录一下". Recorded here as scenes for work after the landing. They change neither the story nor the paper.

On one B300 GPU (288 GB HBM; eight per host, linked by NVLink) a large model usually fits whole in device memory. So the offload gain measured on the 32 GB RTX 5090 shrinks, and the steady decode of one large model is expected to be level with the strongest engines, since the kernels are the same production kernels. Three scenes keep the OS's advantage, and it grows with the size of the GPU and the model:
1. **Many models on one large GPU.** Many mid-size models share one 288 GB GPU through one VRAM budget, with fast parking and activation. This is the headline scene, models per GPU at the same SLO; a larger GPU holds more models.
2. **Long context and agent load.** Here the KV cache is the bottleneck. It moves in tiers across device memory, host memory and NVMe, and the OS owns the placement and the copy engines.
3. **Cold start and activation of hundreds of GB of weights.** Loading takes a larger share of the time. The OS lays the Image out directly in memory and streams from NVMe to the GPU peer to peer, so the gain grows with the model.

Needed first: several GPUs (feature item 9: one owner per device and Steps across devices), and a fresh capture of the GPU bring-up and the kernels on B300, a data-centre Blackwell part (feature item 8). One ModelOS guest per GPU through passthrough works as it does now.

## After the landing: at most ten key numbers, from standard experiments (quote 276)
The operator: "先把设计实现做好", then "做好之后, 我们只需要 10 个以内的 kill 数字, 但是誓言要规范" (voice input: "killer 数字", "实验要规范").

Nothing here starts before the design is implemented.

The ten numbers below are the measurement list. The paper's story and claims stay as the frozen story states them (quotes 190 and 191); nothing is put to the operator as a question (quotes 297 and 298). Each comes from one scene against its strongest baseline:

| # | Number | Scene | Strongest baseline |
|---|---|---|---|
| 1 | Models per GPU at the same SLO | Many-model host, Azure Functions arrivals, Azure LLM lengths | vLLM sleep levels 1 and 2, CRIU restore, ServerlessLLM-style |
| 2 | Cold start to the first token | Fresh guest, Qwen3-0.6B | CRIU restore, fresh SGLang |
| 3 | Activation to ready, including parking the model that was running | Parked model to its first token | vLLM sleep, run for real (its park takes 1.35 to 2.06 s in `bench-vllm-sleep1-*/lifecycle/activation.json`) |
| 4 | Qwen3-0.6B SLO goodput | Open loop, 128/128 | vLLM, SGLang |
| 5 | Qwen3-8B and Qwen3.8-27B NVFP4 first token and time per token (27B added by quote 332) | Closed loop, B1 and B16 | vLLM, SGLang on the same checkpoint |
| 6 | Flash first token and throughput | 1 and 4 clients, distinct prompts | Strata |
| 7 | Models together beyond VRAM | Flash plus Qwen in 32 GiB | Strata and vLLM in the same guest |
| 8 | Agent traces with a prefix cache and disk offload | Standard agent traces (quote 255) | SGLang HiCache, Strata |
| 9 | What the OS-only policies add | Number 1 with the full set, then one policy removed at a time | The same system without that policy |
| 10 | Memory left for the model | The same machine | Linux with the strongest engine |

What "standard" means for each number:
- one entry point (`./modelos bench`, quote 232) and a committed configuration;
- cold runs, repeated, with the spread reported;
- outputs checked against the reference engine;
- the strongest baseline at its own best documented settings;
- raw data kept;
- the table regenerated from results by one command.

## Architecture first (07:30 UTC on 11-14, quote 261: "我们是不是把这个架构做好更好? 不然优化太慢了. 这周看起来没进展")
This week went into tuning and re-measuring on a structure that departs from `docs/design.md` in the places listed in the next section. From now on every lane builds one piece of the design's architecture.


| Piece | Governing design sentence | Done when | Lane |
|---|---|---|---|
| **A. Models bound at activation** | "An Image is what a model starts from … An Instance is a running model"; "Activating a model is itself a Step of disk and DMA Ops" | One build serves Qwen3-0.6B, Qwen3-8B and Flash. In one boot, each is activated from its own Image disk and parked again, with no rebuild | `codex` |
| **B. A device-driven Flash Step** | "Inside a Step everything dynamic is data … which rules out posting work per layer from the owner"; Join `resident`: "no host rendezvous, decided on the device"; "semaphores at rendezvous"; "Rows are data, so any mix of Requests … runs on one Program" | Prompt and decode passes run as Programs with patch points. The device decides hits and the split, with no per-layer host wait in the pass. Several requests share one Program | `flash` (from `dma`, 19:10 UTC on 11-14) |
| **C. Versioned state and tiers** | "A Step writes shadow state and `Commit(n_keep)` … prompt checkpoints and parking all use it"; "Tiers are VRAM, pinned RAM and disk … `Move` is a batched Op overlapping compute, published at its fence" | A request that shares a prefix with an earlier one skips that prefix. Checkpoints move between VRAM, RAM and NVMe and come back. Experts stream from NVMe under a RAM limit | `codex` (from `kv`, 01:00 UTC on 11-15) |
| **D. Any shape** | M6: "Qwen served with kernels launched for any batch size and prompt length" | 8B and 0.6B serve any prompt length and batch through native composition | `codex`, after A |
| **E. Step replay and policy tables** | "Step replay: … a recorded event log replays on a null GPU with a cost table; scheduling, batching and placement changes are then evaluated in CPU minutes"; "Policies produce tables. Hooks `fill`, `observe`, `plan`, `route`, `batch`" | A recorded Flash or 8B run replays on the CPU and predicts its first token and per-token time, close enough to rank policy changes. `route` and `batch` are wired and read by the mechanisms | `flash` (omp), with designs reviewed by a Codex lane |

E is what makes later optimization fast: a change is ranked in CPU minutes before it costs a GPU run.


## Shared resources: the lanes settle them among themselves
The lane sections from before the landing (priorities of 06:00 and the old per-lane lists) were removed at 12:10 UTC on 11-14 (quote 284); git history keeps them.

- **The GPU.** There is one, held through `flock /workspaces/gpu.lock`, which `./modelos bench run` and `./modelos test` take.
- **The build.** Builds go through `flock /workspaces/core/mtp-build.lock`.
- **Coordination file:** `/workspaces/.agent-state/lanes/ws/COORDINATION.md`. A lane that needs something from another lane writes it there with its lane name and the time, and the other lane answers there. That covers a change in a file the other lane works on, a long hold on the GPU, or an interface. Agree among yourselves.
- **Who owns which code**: see the section of that name at the top (quotes 270 and 271). Lanes may change the split by agreement in the coordination file.
- **Model weights stay outside the boot image.** Each model is its own model Image on its own disk, loaded at activation (`docs/design.md` lines 23 and 553).

Since 06:50 UTC on 11-13, every lane holds at least a day of work as one large task. The operator: "能不能派一些比较大的任务", "确保至少一天的任务, 你去看看, 让它自由开发并且和 codex 讨论", "3个 research 都是这样的" (quotes 251 to 253). Each lane chooses its own way through its task. Designs and cross-lane changes are discussed with the Codex lanes in COORDINATION.md. The steps below are evidence and a suggested order.

Update at 23:20 UTC on 11-13, after the sixteenth audit (`audits/detour-2026-11-13T09.md`):
- The 06:43 message to `codex` was garbled in transport and carried flash's task, so Codex built many-model runtime pieces, which is flash's task, until the Workspace went down at about 10:52.
- g485 came back at 17:34, and the loops were restarted at 23:00.
- A lane keeper now restarts dead loops every ten minutes: spark-manage `c06bace7`, CronJob `modelos-lane-keeper`.

**Since 05:40 UTC on 11-14 the Codex lanes run on the local Codex** (operator: "云端 codex 换成本地的 codex", "可增加一个 codex lane"; quotes 257 and 258).
- `codex`, `dma` and the new `kv` run as Codex on the operator's Windows machine with its own login, and run project commands in this Workspace through `ws.sh`.
- Their notes and messages stay in `/workspaces/.agent-state/lanes/ws/<lane>/`. The Workspace loops of `codex` and `dma` have STOP files.
- `flash` (omp) stays in the Workspace.

## All lanes
Stop processes by their exact pid: a broad `pgrep | kill` once stopped another lane's guest (omp Turn 346).

## Coordinator (advisor)
- Every hour: read the lanes' `cont.md`, their results and the coordination file; adjust goals and lists here; message a lane only to steer it.
- Draft the paper sections that need no results: background, design, implementation and related work. They come from `docs/design.md` and `docs/osdi/plan.md`, and go to the operator in batches (quote 243). Result sections wait for the final pass.
- The final standard pass: every paper table once, after the lanes' items land.
