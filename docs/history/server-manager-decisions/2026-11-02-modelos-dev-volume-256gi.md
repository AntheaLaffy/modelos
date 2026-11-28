# ModelOS CPU Workspace volume: 256 GiB expansion refused by Longhorn

- Date: 2026-11-02
- Scope: `services/coder/workspace-shared-storage.yaml` (the retained PVC of `yunwei356/modelos-dev`) and the live PVC in namespace `coder`
- Status: not applied; the PVC stays at 128 GiB

## User request and approval

> “去做啊, 自己决定, 不要问我, 记住”

the coordinator decides capacity for this project under that direction. Pruning was tried first:
the test lane checked 49 of its build directories against the repository, found 48 cited
and deleted none, as the deletion rule requires.

## Defaults and decisions

| ID | Setting | Current | Proposed value | Reason | Risk | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| MD1 | `modelos-dev` Workspace volume | 128 GiB, 125 GiB used, under 1 GiB free | 256 GiB, **refused**; stays 128 GiB | ENOSPC already failed one full test run | Longhorn would have left lab's disk below its minimal free space | Withdrawn |
| MD2 | Reclaiming space | `/workspaces/build/audit` 59 GiB, `/workspaces/build/tests` 49 GiB, mostly cited directories | Owners remove uncited intermediate build products inside those trees, after matching file names and hashes against the repository | Cited evidence stays and compiler output goes | A wrong match loses data, so the owner checks and reruns | Decided, handed to the audit and test lanes |

## Evidence and implementation

Facts on 2026-11-02 UTC: live PVC `coder-21b4f7a2-4aca-4772-91b6-de8764c961b4-workspaces`,
128 GiB, volume `pvc-42a60526-fe16-40ab-890f-3f3f4fd24900`, attached, healthy, one replica
on lab; `/workspaces` at 860-965 MiB free. the coordinator declared the size in `63f62ad7` before
testing the patch. The Longhorn admission webhook then refused the live patch:
`disk ... does not have sufficient physical space for expansion: physical free space would
drop below minimal: left=100692656128 < minimal=196784606822`. `lab-work-ssd` has about
238 GB physically free against a 197 GB minimum, so only about 41 GB of growth is possible,
and that margin serves every Workspace on lab. `0150b207` withdrew the declaration.

## Validation and rollback

Checks after withdrawal: PVC request and capacity both 128 GiB; volume attached and healthy.
Flux applied neither the declaration nor the patch. `coder` read `DependencyNotReady` while
the dependency chain caught up with three quick pushes, which was not an effect of this
declaration. Rollback is complete: nothing remains to undo.

## Outcome

Refused and withdrawn. Lesson: run the patch with `--dry-run=server` before declaring a size.
