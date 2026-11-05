# Serve-lane product failure: retained user-entry/user-MM code

Owner: **serve lane**. Test lane changed no `serve/`, `kernel/` or lane reports.
Product snapshot: `70efad4c59cf4e745bd00e9904379b4685d9d20b`. Fresh Linux build used the serve builder's
recorded upstream commit and patch pins, not the trim lane's current fork.

The common existing `kernel/audit-entry.py` fails on the rebuilt serving ELF:

```text
remaining_user_entry_symbols = [do_mmap, handle_mm_fault, start_thread, user_mode_thread]
```

User GDT entries 4–6 are zero; syscall/sysenter/sysret/sysexit instructions
are absent. The failure is the surviving defined text symbols, not an observed
transition to user mode. `start_thread` is 0x6d bytes and `user_mode_thread`
is 0x53 bytes in this image; retained disassembly shows `start_thread`
constructing user CS/SS values and `user_mode_thread` calling `kernel_clone`.
The no-user-MM source-deletion contract additionally rejects `do_mmap` and
`handle_mm_fault`. No product fix was attempted by the test lane.

Reproduce from the repository in modelos-dev:

```sh
tests/run.sh integration
# Direct common audit on the newly generated sandbox image:
python3 kernel/audit-entry.py <sandbox>/workspaces/build/serve/kernel/vmlinux
```

Default build/source trees are preserved. Look up the sandbox path in the
run's `run.json`. The most recent fresh serving build is
`/workspaces/build/tests/2026-10-31-000518Z-578011/workspaces`.

- [Full common audit with four symbols](2026-10-31-0012-runtime/serve-entry-audit.json)
- [Final common-helper size/hash/audit record](2026-10-31-0012-runtime/static-recheck/kernel-image.json)
- [start_thread disassembly](2026-10-31-0012-runtime/evidence/start_thread.disassembly.log)
- [user_mode_thread disassembly](2026-10-31-0012-runtime/evidence/user_mode_thread.disassembly.log)
- [Fresh serving build log](2026-10-31-0012-runtime/evidence/integration-build.log)
- [Functional client log](2026-10-31-0012-runtime/evidence/integration-client.log)
- [Full runtime tokens/counters](2026-10-31-0012-runtime/evidence/integration-results.json)
- [Serial/QMP cleanup](2026-10-31-0012-runtime/evidence/integration-boot.log)

Functional tests all passed: 320 greedy token IDs, four concurrent streams,
fifth-stream prefix cancellation, 100-request accounting, invalid budget
rejection and all four active workers. Final counters are admitted/released
115/115, active/live/arena bytes 0/0/0, userspace tasks 0. QEMU exited 0 after
QMP quit. These observations do not override static source-deletion failure.
The existing client prints `S5_ALL_PASS` because its own static pattern does
not include these four names; the unified wrapper deliberately remains FAIL.

bzImage: 1373184 bytes, SHA256 `38dfc8b88d041551b792dab376add0672304818f6093d890597405f4a670da53`.
ELF: 12769280 bytes, SHA256 `802c0c848d5289d387de02d4f6226f5402198209b6f855ae9c166ad1ab6a9c43`.
Both size budgets passed. After an owner fix, rerun the integration suite;
do not change test expectations to accommodate retained user-mode code.
