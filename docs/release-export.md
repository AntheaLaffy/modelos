# Local public-tree export

Publication still requires the operator's explicit instruction. This tool only
writes a new local directory and a report, with no Git history; it never pushes,
creates a repository/remote, edits the private history, or deletes evidence.
The coordinator's [decisions](proposals/repo-cleanup-20261105.md#coordinator-decisions-2026-11-05)
authorize omitting exactly the two retained queue-poll cubins from this export.

```sh
tools/export-release.sh TAG /var/tmp/modelos-public-tree \
  --report /var/tmp/modelos-public-review.json
```

TAG must be an exact existing local tag, not HEAD/a branch. The output/report
must not exist. The commit/tag are recorded in `EXPORT-MANIFEST.json`. Archive
paths are validated and symlinks are preserved without following them outside
the output tree. Nothing under `.git` is copied.

`original.cubin` and `leader.cubin` in the archived queue-poll artifacts directory
are verified against the coordinator-named SHA256 values, then replaced by
`.cubin.sha256` and `.cubin.REBUILD.json`. The latter names the original rebuild
script, historical input requirements and provenance limits. Rebuilding is not
run by export, and the record does not pretend missing historical inputs exist.
A changed hash or a tag missing either artifact fails explicitly.

The scanner reports token/private-key/credential candidates, personal/root home
paths, internal Workspace references, compiled or potential proprietary binaries,
embedded ELF candidates, and external symlinks. These are candidates, not legal
or secrecy certifications. It records paths/counts/line numbers, never secret
values. Protected documents are flagged explicitly and left byte-for-byte intact.
Quotes/internal records are not automatically omitted or redacted.

Exit 0 means no scanner findings, 2 means an export was written but requires
coordinator review, and 1 means export failed. A review exit does not authorize
publication. Do not treat the absence of a regex match as proof of absence of
all secrets or vendor code. Read every flagged location before selecting a
release tree; the coordinator decides protected-document/internal-record policy.
