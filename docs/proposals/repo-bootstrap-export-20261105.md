# Repo follow-up: clean bootstrap, local export, freeze check

Implemented after the coordinator decisions in `repo-cleanup-20261105.md`.
No governing document, frozen source path, private cubin or published history
was edited/moved/removed by this follow-up.

## Clean-machine path

`./modelos bootstrap --cpu-only --state DIR` creates a new pinned Ubuntu rootfs
and installs its tools from the fixed apt snapshot and official Rust downloads.
The fresh-container run built the core and passed all ten existing unit tests;
no host build tree/venv/cache, GPU nodes or KVM device was available in CPU mode.
A subsequent invocation checked the owned-state CPU path. See the
[receipt](../maintenance/bootstrap-validation-20261105.json).

The native GPU continuation is **implemented, not run**. It fetches exact public
source commits and pinned stock kernel/header packages, builds QEMU/WABT and
kernel/module/initrd inputs, snapshots the operator-supplied licensed assets,
captures the original SGLang worker, builds native HTTP/tokenization and checks
its first answer against the worker's exact IDs before leaving the native
server running. Every command/stage is logged. It does not use another lane's
prepared Workspace or install/rebind a host driver. A missing input, package,
namespace, source identity or hardware capability is an explicit error.

The one command for the coordinator's freeze hardware window, after filling the
[input manifest](../../bootstrap/config.example.json), is:

```sh
sudo ./modelos bootstrap --gpu --config bootstrap.json --state /var/lib/modelos
```

Use g485's existing GPU lock/stop marker and assigned functions in that config.
[Bootstrap guide](../../bootstrap/README.md) states exact input layout, packages,
pins, state files, endpoint and unsupported-shape boundaries. No GPU build,
capture or HTTP acceptance is claimed by the CPU check.

## Public export

`tools/export-release.sh TAG NEW_DIR --report NEW_REPORT` is local only. It
reads an exact tag, omits history, and replaces the two named cubins with
rebuild receipts recording paths and byte sizes under that tag/commit, then
reports candidates without redacting quotes or internal records. Private source
bytes/history are preserved. It never
pushes or creates a remote; publication remains the operator's decision.

A local fixture tag at `643ff643b9d4092a1303e45b9add2508aa8e1eba` produced a
7,807-file tree with no `.git` or `.cubin`. Protected files matched the tag's
bytes exactly. The review exit was 2, with:

- 3,909 files flagged for internal Workspace references (not secret values).
- Five files flagged for `/root` path candidates: the diskroot init, checkpoint
  guest, CRIU activation/restore controls, and the scanner's own detection rule.
- No token/private-key/credential, compiled/proprietary binary or embedded ELF
  candidate hit under the implemented patterns.
- Protected `docs/osdi/plan.md:17` contains the internal Workspace reference;
  it was reported and left unchanged. No operator quote was omitted/redacted.

These are pattern scan results, not a certification of redistribution rights
or absence of every secret. The coordinator decides all flagged internal/quoted
content. See the [summary](../maintenance/export-validation-20261105.json),
[tool semantics](../release-export.md), and preserved external raw report.

## Freeze migration

Only AST/Git-tree/source-reference inspection was performed; the script was
**not invoked**. All five deferred sources exist and destinations are absent
at the recorded current origin/main. Repository depth is unchanged. The script
now preflights the complete move list before mutation and supplies the composed
modules' `inventory.py` sibling compatibility link. It retains the date guard,
private clean-worktree requirement and old-path aliases. See the
[exact snapshot/checks](../maintenance/freeze-check-20261105.json).
The owner must repeat reference checks on the actual freeze snapshot; static
applicability today does not qualify a future GPU runtime.
