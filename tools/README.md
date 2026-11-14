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