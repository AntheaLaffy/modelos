# Repository maintenance snapshot

This is the repo lane's 2026-11-05 source/evidence audit, not a new design.

- [Implementation status](../tmp/STATUS.md): design §§4–8 and plan §5, bounded
  evidence, as of 2026-11-05.
- [Every top-level directory, plus the frozen ones](directories.md), with full
  conservative code consumers in [JSON](directory-inventory.json).
- [Code moves](code-moves.json), [evidence moves](evidence-moves.json) and
  [relative-link repairs](link-moves.json).
- [Tracked-byte credential/binary/license scan](security-license-scan.json).
- [Verification receipt](verification.json): 2,075 moved non-Markdown blobs unchanged;
  all 2,013 moved paths originally present in the shared checkout remain readable.
- [Old documentation index](legacy-index.md): historical navigation snapshot,
  with local links adjusted; its claims are not current status.
- [Static freeze check](freeze-check-20261105.json); the freeze window closed
  and its command script is gone with it.
- [Clean bootstrap validation](bootstrap-validation-20261105.json), [local export review](export-validation-20261105.json), and [coordinator handoff](../proposals/repo-bootstrap-export-20261105.md).

No GPU job, host mutation, new test suite, governing-document edit or history
rewrite belongs to this cleanup. Bare-name references are deliberately
conservative: a common `run.py` name does not prove a runtime import. The
active imports explicitly found include generic → production, core →
throughput/production, CLI → production/launch/image tools, kernels → perf
server-command input, and tests → trim result inputs. Those paths stay stable.

Known unresolved release issues, reported rather than silently decided:

1. Two cited queue-poll cubins remain in the archived evidence; build metadata
   says selected-DPS compilation, not cuBLAS. Redistribution/provenance and
   whether Git should retain them need coordinator disposition.
2. Root MIT now covers original ModelOS contributions, consistent with Cargo
   manifests and existing headers. Explicit GPL and third-party terms remain;
   the root grant does not certify rights to captured/vendor assets.
3. Historical numeric rows often omit a complete command/source pin/date/raw
   location. The result index exposes nulls, not manufactured provenance.
4. Protected design/operator/plan links still name old evidence paths. Local
   compatibility symlinks work; GitHub directory-link navigation needs Claude's
   targeted updates from `link-moves.json`.
5. The new clean-machine bootstrap builds a private pinned environment instead
   of relying on prepared Workspace trees. Its CPU path passed a fresh Ubuntu
   check; the native GPU build/capture/first-HTTP command is unrun until the
   coordinator's freeze window. Final quiet-host validation stays with hw/serve.

Coordinator follow-up: the original three protected links/design sentences were
reconciled by Claude; cubins stay private and are omitted only from a local
publication export. Missing historical provenance remains missing.
