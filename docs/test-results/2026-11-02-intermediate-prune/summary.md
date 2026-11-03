# Test intermediate cleanup, 2026-11-02

Result filenames use the America/Los_Angeles date; receipts retain full UTC timestamps.

Removed **35 files**, **58,485 logical bytes / 172,032 allocated bytes**. They are unreferenced saved-command files for older vDSO generation/link steps. No object, archive, final image/ELF, config, log, JSON, hash list, source/model input or audit-owned file was removed.

The combined 40-GiB-free target is **not met**: the shared PVC had 6,894,288,896 bytes (6.42 GiB) available at this observation. This lane exhausted its permitted candidates. Even all discovered candidate-type files before protection total only 4.07 GiB. Large source/model copies, cited original artifacts and files used by measurement scripts remain. A nominal equal 20-GiB split was not an operator-specified quota and cannot be obtained from these allowed compiler files.

These are removed file blocks, not a claim of equal net PVC headroom after new verification/report evidence or concurrent audit-owner activity. No volume expansion was attempted.

## Dry run

| Type | Files | Logical bytes | Allocated bytes | Eligible allocated bytes |
| --- | ---: | ---: | ---: | ---: |
| objects | 32,143 | 1,021,570,968 | 1,087,684,608 | 0 |
| archives | 17,976 | 31,236,654 | 102,547,456 | 0 |
| commands | 53,699 | 1,801,235,406 | 1,947,353,088 | 172,032 |
| dependencies | 41 | 47,546 | 167,936 | 0 |
| modules | 0 | 0 | 0 | 0 |
| assembly | 164 | 1,581,960 | 2,023,424 | 0 |
| other_compiler_output | 12 | 37,116 | 49,152 | 0 |
| rust_debug_metadata | 96 | 1,095,532,977 | 1,095,913,472 | 0 |
| lto_cache | 0 | 0 | 0 | 0 |
| symbol_temporary | 40 | 29,496,317 | 29,560,832 | 0 |
| generated_source_preserved | 2,953 | 98,340,435 | 107,495,424 | 0 |
| config_command_preserved | 41 | 2,309,207 | 2,351,104 | 0 |
| linker_temporary | 0 | 0 | 0 | 0 |

[Dry-run summary](dry-run-summary.json), [complete removed paths and pre-deletion SHA256 values](deletion.json), [pre-delete checks and directory spot checks](pre-delete-check.json).

## Citation and reader checks

The Git scan covered all tracked files at the exact refs in the summary, plus the shared checkout's tracked working files. `git grep -a` included binary blobs, JSON manifests and SHA256 lists; tracked pathnames were checked too. A linear extraction query collected complete filename tokens and 64-or-more hexadecimal runs; substring closure covers embedded/overlapping basenames and all 64-digit windows cover SHA256 values case-insensitively. Names outside that grammar were preserved.

Before unlinking, **every proposed deletion basename and SHA256** was checked again by a direct, case-insensitive literal `git grep -a -i -q -F -f` over the current tracked refs and working tree. Both queries returned 1 (no match). Positive controls for `.config`, `built-in.a`, `vmlinux.o` and an actual recorded serving-image SHA256 returned 0. A nonexistent object-name control stayed absent. [Control examples](citation-control-examples.json). This was not a surprising zero-citation result: **102,904 files** matched bare-name citations and **123 files** matched recorded SHA256 values; reasons overlap.

Local control scripts were checked literally against all deletion names/hashes as an extra reader check, with no match. Dynamic readers were reviewed separately: `kernel/measure.py`, `kernel/inventory.py` and `kernel/inventory-groups.py` enumerate archive members, inspect object bytes and read corresponding `.o.cmd` files. All objects, archives and `.o.cmd` files were retained. All ELF files encountered by the classifier were preserved, including Rust metadata containers. Generated source/config inputs and symbol-hash metadata were preserved. No LTO-cache files were found.

[Archive-member reader spot checks](reader-member-spot-checks.json) confirm the actual object-to-command dependency in three retained trees. Of the kept files, 4,214 command files (342,474,752 allocated bytes) rely on this dynamic-reader rule rather than a literal name/hash match; they remain available to measurement tools.

The largest three full test trees (064743Z, 092049Z, 000518Z), and the largest intermediate-product directories (195649Z, 235652Z, 204646Z), were inspected by hand. Their source/model copies, generated commands and final build outputs were distinguished. 28 final-image/ELF/config/map hashes were checked before and after deletion and matched. Inode, size, mtime, single-link count, SHA256 and containment were rechecked for every deletion; active sandbox consumers/open candidates were excluded. Only the listed files were unlinked; no directory was recursively removed.

## Rebuild and post-check

`tests/run.py` creates a unique detached committed snapshot and new build/model-output directories. `tests/sandbox.sh` maps that private snapshot to the unchanged owner scripts. `kernel/build.sh` and `serve/build.sh` compile from pinned source into that new output directory; acceptance never reuses an old test-run object or command file. Separate measurement tools can use old objects/commands, so those readers were preserved despite acceptance not needing them.

The requested `JOBS=4 tests/run.sh unit` ran with an empty test-build root privately bound from `/tmp`; old `/workspaces/build/tests` artifacts were hidden from that namespace. This avoided adding new build/model copies to the PVC without altering the shared mount namespace or product code. Source commit `b2ecccf0b2ed04a8d9f1879d3195018a8f23fa43`. **PASS, 107.6 s**: regenerated reference, layer numerics and host greedy checks all passed. [Unit receipt](../2026-11-02-001757Z-3820852/run.json), [storage map](../2026-11-02-001757Z-3820852/storage-map.json). Scratch originals remain at the physical path in that map; `/tmp` is Pod-ephemeral, while authoritative JSON/log evidence is committed.

The first attempt stopped before assertions on an `Invalid cross-device link` during Git cloning. [Original failed receipt](../2026-11-02-001546Z-3820212/run.json) and stderr are retained. The test-only fix selects `--no-hardlinks` when the worktree common object store and destination are on different devices; same-device cloning retains its original behavior. The successful retry exercised that cross-device copy branch. This was harness setup, not a model/product failure. The earlier full CPU acceptance remains its own immutable 092049Z run; no kernel/GPU/performance rerun is claimed here.

[Historical dry-run implementation](prune.py), [historical guarded apply command](apply.sh). These are records of this cleanup, not a fresh authorization to rerun it. Original inventory/hash files remain at the recorded `/tmp` paths. Publication uses a lane-private Git worktree; no foreign dirty work was stashed and no force push was used.
