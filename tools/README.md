# tools

Build-time and analysis scripts. Nothing here runs in the image: these read
`results/`, the job directories and the source tree, and write reports or
release files.

```sh
python3 tools/repo_inventory.py       # the tree's shape, per top-level path
python3 tools/catalog_results.py      # catalog retained JSON evidence
python3 tools/capture_provenance.py   # trace a capture back to its source
python3 tools/audit.py                # the audit checks over a job
```

- `capture_provenance.py` / `capture_timeline.py` / `bench_identity.py` —
  what produced a recording, and in what order. A capture is only usable if
  its provenance is complete.
- `catalog_results.py` — indexes retained evidence without copying it; the
  payloads stay where they were written.
- `repo_inventory.py` — the canonical list of what each top-level directory
  contains, so a reader can tell a stale path from a live one.
- `harness_inventory.py`, `dry_run_bench.py`, `export_release.py` — bench
  dry-run checking, and the release export.

These are Python by design: they run before a build or after a job, never in
the runtime. The rule that the runtime is Rust does not reach here.

runtime.py derives partial-link roots from each compiled component's defined
mos_ / m3_ public C ABI, including dependencies. Components already provided
by another partial link are excluded, keeping shared exports owned once.
Rust modules use ordinary Cargo dependencies and mod declarations; a new
module requires no build-script root list. The core is linked before the
device runtime and network archive.

The unit command discovers Cargo library crates and adjacent test_*.py in
the active source inventory. Each library may declare its needed unit
features under [package.metadata.modelos] unit-features; freestanding entry
archives use their host adapters. Python test files are loaded by path in a
source namespace, so moving them under os/ does not shadow Python's standard
os module. Ignored build outputs and retained results are not source inputs.
test_runtime.py checks actual archive linking and source-directory moves.

The compiler target for one source file uses the last canonical build's Kbuild flags:

    ./modelos build --check-file serve/offload/model.c

compile_target.py finds the translation unit that includes the requested source,
including normalized dependency paths. It holds the same shared build leases as
other readers and runs the actual compiler in syntax-only mode, leaving objects,
the kernel and Image unchanged. The Image integration fixture uses this same
API with its generated-input VFS overlay; its separate command parser is removed.
A new or moved file needs one normal build before its dependency receipt exists.
