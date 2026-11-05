# Kernel conformance (report only)

Text bytes include all executable ELF sections, including init text. Subsystems use exclusive symbol-name heuristics; LTO inlining prevents exact source attribution. Aliases are counted once. Unclassified and padding/unsized bytes are explicit and totals reconcile. RM includes GSP host code, not firmware data.

A present symbol is certain. An absent symbol means **gone or inlined under LTO**, not proof of removal. No acceptance gate is imposed.

| Date / image | Text bytes | RM | tokenizer | service | net | sched and tasks | softirq/timers/RCU/workqueues | mm | fs | boot | unclassified | padding_or_unsized |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026-11-05 native-2026-11-05 | 12475068 | 2891429 | 4927412 | 18480 | 354837 | 40283 | 68579 | 53278 | 490 | 64170 | 1730994 | 2325116 |

| Symbol | native-2026-11-05 |
|---|---|
| `__schedule` | present |
| `pick_next_task_fair` | present |
| `copy_process` | present |
| `kthread_create_on_node` | present |
| `queue_work_on` | present |
| `__do_softirq` | present |
| `rcu_core` | present |
| `hrtimer_interrupt` | gone or inlined (LTO) |
| `kmem_cache_alloc_noprof` | present |
| `__alloc_pages_noprof` | present |
| `vmap` | present |
| `tcp_v4_rcv` | present |
| `net_rx_action` | present |

Image identities:

- native-2026-11-05: `/workspaces/hw/eval-image/native/vmlinux`; SHA-256 `c4e92445a215294204f4438c352dc84887e53f2edc8926666296aa9e8ed2658f`.
