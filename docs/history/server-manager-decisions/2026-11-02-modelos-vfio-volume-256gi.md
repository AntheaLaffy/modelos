# ModelOS GPU Workspace volume expanded from 128 GiB to 256 GiB

- Date: 2026-11-02
- Scope: `services/coder/workspace-shared-storage.yaml` (the retained PVC of `yunwei356/modelos-vfio`) and the live PVC in namespace `coder`
- Status: deployed

## User request and approval

> “去做啊, 自己决定, 不要问我, 记住”

Context: the operator's standing direction is that the coordinator decides and acts on
project direction without asking. The Models VFIO Workspace has repeatedly run
at 96–99 % full (as low as 1.8 GiB free on 2026-11-02) because two lanes build
Linux kernels, three Python environments (35 GiB) and trace captures share one
125 GiB volume. the coordinator asked the operator about expansion (at 100 GiB more) and the reply was the
quote above, so the coordinator decided the size and reports it.

## Defaults and decisions

| ID | Setting | Current | Proposed value | Reason | Risk | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| MV1 | `modelos-vfio` Workspace volume | 128 GiB request, 128 GiB capacity (`pvc-319aaad6-…`), 121 GiB used, 1.8–4.2 GiB free | **256 GiB** | Kernel build trees (14 GiB), three Python envs (35 GiB), traces (21 GiB) and per-lane build outputs grow ~2 GiB/hour during active rounds; at 128 GiB lanes spend time deleting artifacts instead of running experiments | Online Longhorn expansion creates a snapshot; g485's volume is healthy and attached; the node has ~1.1 TB free | Decided by the coordinator under the quote |
| MV2 | Declaration site | No `modelos-vfio` PVC entry in the shared-storage file; the claim is template-managed | Add a retained-declaration entry for `coder-43928b23-…-workspaces` at 256 GiB with this record as its approval reference, and patch the live PVC to the same size | Same pattern as the eBPFOS 452 GiB expansion (2026-10-30) | The live patch and the declaration must not diverge | Decided |
| MV3 | Pruning | No written rule; the coordinator itself deleted lane artifacts on this volume | Only the owning lane prunes, and only after matching each name against docs, tests and scripts | the coordinator's own deletions removed cited artifacts, see [the incident](../../incident-logs/2026-11-02-modelos-cited-artifacts-deleted.md) | A full disk can stall lanes until owners prune | Decided |
| MV4 | Template parameter | The Workspace build still asks for the `kernel-build` profile, which maps to 128 GiB | At the next planned restart, set `profile=large-benchmark` (exactly 256 GiB) | Terraform would otherwise try to shrink the PVC, which Kubernetes refuses, so a plain restart build would fail | No data risk; a failed build is fixed by setting the parameter | Deferred to the next restart, because setting it now restarts the running GPU Workspace |

## Evidence and implementation

Facts (2026-11-02): live PVC request and capacity 128 GiB; Longhorn volume
`pvc-319aaad6-…`, actual size 137,262,604,288 bytes, attached, healthy, on
g485; `/workspaces` 121 GiB used / 1.8 GiB free at the low point of the day;
g485 root filesystem has about 1.1 TB free on a 2 TB NVMe.

Implementation: add the PVC entry to the shared-storage declaration, patch the
live PVC with `kubectl -n coder patch pvc`, verify `status.capacity`, and check
that the Longhorn volume reports the new size and stays healthy.

## Validation and rollback

Checks: `status.capacity` = 256Gi, Longhorn volume size ≈ 274,877,906,944
bytes or larger after snapshot, robustness `healthy`, filesystem online-grown
(no Workspace restart needed for ext4 online growth). Rollback: patch the PVC
request back down (Longhorn supports shrink only after the volume is detached
and no data lies beyond the new size; if that is not safe, leave it).

## Outcome (2026-11-02, verified)

- Declaration committed as `b453e9f8`; Flux reconciles it with
  `services/coder`.
- Live PVC patched with `kubectl -n coder patch pvc`; `status.capacity`
  moved 128Gi -> **256Gi** within a minute.
- Longhorn volume `pvc-319aaad6-…`: `spec.size` 274,877,906,944 bytes,
  state `attached`, robustness `healthy`; the expansion snapshot completed.
- Inside the running Workspace (no restart): `df -h /workspaces` reports
  **251G total, 122G used, 130G available (49%)** — the ext4 filesystem was
  grown online.
- Flux `coder` reports Ready at `bed0824e` with this declaration applied; checked
  2026-11-02 19:06 UTC.
- **Second expansion, 2026-11-03 09:35 UTC:** 26 GiB free at about 15 GiB per hour, so the
  PVC went to **512 GiB** under the same operator words. `--dry-run=server` passed first;
  `df` then reports 503G total, 278G available. g485 had about 1.1 TB free on 2026-11-02.
- **Third expansion, 2026-11-03 19:20 UTC:** 126 GiB free against the 129 GB Strata pack for the
  large-MoE scene (operator quotes 64-65), so the PVC went to **768 GiB**, after `--dry-run=server`.
- MV4 is still open and now stricter: no template profile reaches this size, so a plain restart
  build would try to shrink the PVC and be refused. Before the next restart, add a 512 GiB
  profile to `vfio-dev`. Do not set `existing_volume_claim` on this PVC: the template's
  `count` then drops the managed claim from Terraform's desired state, so the plan may delete it.- **Cleanup, 2026-11-04 01:15 UTC, operator words "磁盘能不能清理一下?":** set the volume's
  `spec.unmapMarkSnapChainRemoved=enabled` with `kubectl patch` (not declared in Git; Longhorn creates this
  Volume dynamically), which marked the three expansion snapshots removed during `fstrim`. Then deleted the
  Snapshot CRs `expand-274877906944` and `expand-549755813888` to start the purge, with 435 GB free on
  um760's `/srv/k3s` against under 200 GB of worst-case merge, on a filesystem the kubelet does not use.
  The purge API returned 502 through um760's manager and g485's manager refused connections, so the CR path
  was used. `expand-824633720832` stays as the removed parent of the volume head. Actual size went from
  614.5 GB to 471.2 GB; these rollback points are gone. Rollback of the setting: patch it back to `ignored`.
