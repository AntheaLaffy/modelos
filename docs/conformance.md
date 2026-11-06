# Kernel conformance (report only)

Text bytes include all executable ELF sections, including init text. Subsystems use exclusive symbol-name heuristics; LTO inlining prevents exact source attribution. Aliases are counted once. Unclassified and padding/unsized bytes are explicit and totals reconcile. RM includes GSP host code, not firmware data.

A present symbol is certain. An absent symbol means **gone or inlined under LTO**, not proof of removal. No acceptance gate is imposed.

| Date / image | Text bytes | RM | tokenizer | service | net | sched and tasks | softirq/timers/RCU/workqueues | mm | fs | boot | unclassified | padding_or_unsized |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026-11-05 native-2026-11-05 | 12475068 | 2858790 | 4927471 | 18480 | 354837 | 43267 | 70215 | 60762 | 490 | 67189 | 1748451 | 2325116 |
| 2026-11-05 role-boot | 3350 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 762 | 1763 | 825 |
| 2026-11-05 static-text | 4952605 | 0 | 4927636 | 2794 | 0 | 0 | 0 | 0 | 0 | 762 | 4324 | 17089 |
| 2026-11-05 disk-image | 4955541 | 0 | 4927646 | 4124 | 0 | 0 | 0 | 0 | 0 | 762 | 5833 | 17176 |
| 2026-11-05 dynamic-roles | 4961045 | 0 | 4927646 | 7259 | 0 | 0 | 0 | 0 | 0 | 1013 | 7700 | 17427 |
| 2026-11-05 dynamic-tcp-ram | 4996222 | 0 | 4927646 | 8420 | 29961 | 0 | 0 | 2629 | 0 | 1705 | 7514 | 18347 |
| 2026-11-05 one-system-first-gpu | 5029677 | 0 | 4927294 | 11503 | 29970 | 0 | 110 | 2629 | 0 | 1782 | 36944 | 19445 |
| 2026-11-05 one-system-runtime-api | 5036701 | 0 | 4927294 | 15370 | 29970 | 0 | 110 | 3675 | 0 | 1782 | 38751 | 19749 |
| 2026-11-06 one-system-fresh | 5036701 | 0 | 4927294 | 15370 | 29970 | 0 | 110 | 3675 | 0 | 1782 | 38751 | 19749 |
| 2026-11-06 one-system-reviewed-source | 5034237 | 0 | 4917076 | 16337 | 30120 | 0 | 110 | 3661 | 0 | 1875 | 45814 | 19244 |
| 2026-11-06 one-system-worker-source | 5034573 | 0 | 4917076 | 16514 | 30120 | 0 | 211 | 3661 | 0 | 1875 | 45873 | 19243 |
| 2026-11-06 one-system-wc-source | 5034685 | 0 | 4917076 | 16514 | 30120 | 0 | 211 | 3661 | 0 | 1875 | 45979 | 19249 |

| Symbol | native-2026-11-05 | role-boot | static-text | disk-image | dynamic-roles | dynamic-tcp-ram | one-system-first-gpu | one-system-runtime-api | one-system-fresh | one-system-reviewed-source  one-system-worker-source  one-system-wc-source |
|---|---|---|---|---|---|---|---|---|---|---------|
| `__schedule` | present | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO)  gone or inlined (LTO)  gone or inlined (LTO) |
| `pick_next_task_fair` | present | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO)  gone or inlined (LTO)  gone or inlined (LTO) |
| `copy_process` | present | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO)  gone or inlined (LTO)  gone or inlined (LTO) |
| `kthread_create_on_node` | present | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO)  gone or inlined (LTO)  gone or inlined (LTO) |
| `queue_work_on` | present | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO)  gone or inlined (LTO)  gone or inlined (LTO) |
| `__do_softirq` | present | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO)  gone or inlined (LTO)  gone or inlined (LTO) |
| `rcu_core` | present | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO)  gone or inlined (LTO)  gone or inlined (LTO) |
| `hrtimer_interrupt` | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO)  gone or inlined (LTO)  gone or inlined (LTO) |
| `kmem_cache_alloc_noprof` | present | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO)  gone or inlined (LTO)  gone or inlined (LTO) |
| `__alloc_pages_noprof` | present | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO)  gone or inlined (LTO)  gone or inlined (LTO) |
| `vmap` | present | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO)  gone or inlined (LTO)  gone or inlined (LTO) |
| `tcp_v4_rcv` | present | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO)  gone or inlined (LTO)  gone or inlined (LTO) |
| `net_rx_action` | present | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO) | gone or inlined (LTO)  gone or inlined (LTO)  gone or inlined (LTO) |

Image identities:

- native-2026-11-05: `/workspaces/hw/eval-image/native/vmlinux`; SHA-256 `c4e92445a215294204f4438c352dc84887e53f2edc8926666296aa9e8ed2658f`.
- role-boot: `/workspaces/trim/build/vmlinux`; SHA-256 `c67c0979da9e88ad341a3e9a771ecfd90f5553542a8af387c88b2ddb2929e53f`.
- static-text: `/workspaces/trim/build/vmlinux`; SHA-256 `25b9fb614c6b03aff128509dc74864a3a4b094f7b5674d2112a544f59f187724`.
- disk-image: `/workspaces/trim/build/vmlinux`; SHA-256 `4c81e6783c51ee963f45624dfb66b8e1708c588a01ac57adbcbdf4711d37f4db`.
- dynamic-roles: `/workspaces/trim/build/vmlinux`; SHA-256 `2045afa31c2c61947229a74b8110ebf6023bed15ffd7577d58c785e5f54e9c09`.
- dynamic-tcp-ram: `/workspaces/trim/build/vmlinux`; SHA-256 `b41c61f1e42c8849608bae3a0c3876cf4c33b103188c1ed8c160fd3cc7008cbd`.

- one-system-first-gpu: `/var/tmp/modelos-build/vmlinux`; SHA-256 `995477a9e0d0ae52c50263da6fbd8766ae495c7c2e6f24bb642e6060f7be723e`; Linux `e7ba29c6a9e52e2784d791b3587aa2454c1adc24`; bzImage `24615d50afb1aab0883c2e4f74f88fd8ec47241ba10b995b8a7039370c992396`. The same image passed CPU absent-device fixture and Qwen BF16 full HTTP/SSE exact-token/text gates: 128/128 B1 and B64, 64/1, 512/1 (two requests per shape). Diagnostic before M5; B24/B48 and chunk/prefix asset integration remain unfinished.

The 110 bytes attributed to timers in this row are the custom GPU boot polling helper `timer`, not a Linux timer or tick. Name-based subsystem totals are approximate; all 13 listed Linux symbols are absent (gone or inlined with LTO). The linked RM bucket is zero.

- one-system-runtime-api: `/var/tmp/modelos-build/vmlinux`; SHA-256 `6e218bc3e1c4bae99fe6cb2f4a559f3dc3a09f31399f7c66cf9a8022fc4840d1`; Linux `63cb67e76c65b92935d6e9a92b8b9d2f295dc12b`; bzImage `811ce03a4d7bf536dfc27e3cedf8eda424ad775f9d5ec8a8cb8849aaf36e2c8f`. Includes retained public runtime object/PTE APIs and canonical restore source. Same-image CPU fixture plus both GPU exact-token/text sides passed; mapping API retention is not qualification of live Qwen object migration.

- one-system-fresh: `/var/tmp/modelos-build-fresh/vmlinux`; SHA-256 `62fd45727adae6184bd874c797dc9591fc2081400ce46962e85fadcb04093bb7`; Linux `35784ffc31c36e5cdf53fa3188736c7f82ee19c6`; bzImage `9b5670ab5215f0dc27e3197e89ab9f9e9d1dbb14633fc0f596adbbaaa382b819`. Empty-output build, same immutable disk and post-retirement source. `merge-gpu-final-r1` passed CPU1024 exact IDs/text plus280 compiled streams and GPU16644 exact IDs/final text across four required shapes; eight vCPU counters were zero in the sampled idle second. This is a pre-M5 correctness diagnostic, not a latency-regression fix or production object-migration qualification. The timer110B caveat above still applies.

- one-system-reviewed-source: `/var/tmp/modelos-evidence/review-r1/vmlinux`; SHA-256 `0ab29d9a3d454d35e4c1d480a58313fa57c5b58909ab9dddee59249a44d7cf30`; Linux `41b22d4d0642151da05be7a80869f17fc1d204b9`; bzImage `a9c27c960fddad233f3d1e26cf6edb48c06b8cb9e2ff68ef1259da09c91be2ce`; immutable disk `37f76718a298a6468894f89149680cc8183a25573fa60d57610e3da56813939e`. Text AOT was compiled from canonical sources, not the external frozen object. Full CPU traffic/loss/negative-image acceptance and both GPU16644-ID/final-text gates passed (`merge-review-cpu-r1`, `merge-review-gpu-r1`); five cold starts per side also passed their first-ID check. Optional runtime PTE APIs remain distinct from unqualified production object migration. Eight-vCPU acceptance does not qualify the new single/two-core or masked-TSC-deadline branches.

- one-system-worker-source: `/var/tmp/modelos-evidence/worker-r1/vmlinux`; SHA-256 `951c0cd97e68f5501e7835772dbf05ae72673c5831470f0e8838e473cdb67c0f`; Linux `1f1f4ded8df1f51f3960f64cad9d25829651ce3f`; bzImage `4d5e2357936a34d294c3c6e74327b1c8fc25e88bbe840882800646c522637092`; same immutable disk37f76718. Source f61a590 retains an active CPU worker across queued encode Ops and parks it at an owner fence; only parked workers receive an IPI. `merge-worker-cpu-r1` passed full loss/negative-image acceptance, idle all eight zero ticks and eight-core NMI; `merge-worker-gpu-r1` and control passed16644 exact IDs and final text each. The211 bytes in the timer/workqueue heuristic comprise the110-byte custom boot helper and101-byte `role_acquire_worker`; neither is a Linux tick, task or workqueue. This row does not qualify live GPU object migration or untested CPU topologies.

- one-system-wc-source: `/var/tmp/modelos-evidence/wc-r1/vmlinux`; SHA-256 `0f60a6df7fc3e1e97d9edaee1820f60136733ee5fefb22b7e02301884f95cca3`; Linux1f1f4ded8; bzImage `e9d59317176c8819c019caddea5971c95ab8ca575be19411931ae919b379c743`; same disk37f76718. Source f621405 changes allocation-memory writes to aligned qwords, with architecture helpers for the short ends and unchanged register MMIO. `merge-wc-cpu-r1` full acceptance and both `merge-wc-gpu-r1` exact16644-ID/final-text sides passed; five cold starts per side checked the first ID. The211-byte heuristic timer/workqueue attribution still has the custom boot/worker explanation above. This does not qualify live production VRAM object movement.
