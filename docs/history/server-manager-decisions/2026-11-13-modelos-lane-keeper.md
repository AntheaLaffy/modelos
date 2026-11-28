# ModelOS lane keeper in the modelos-vfio Workspace

- Date: 2026-11-13
- Scope: new CronJob `agent-duties/modelos-lane-keeper` in `services/agent-duties/duties.yaml`, which runs in the `yunwei356/modelos-vfio` Workspace
- Status: committed; live after Flux or the hand apply
- Acting agent: the ModelOS coordinator

## User request and approval

> “检查所有的实验, 必须都要有这样的东西”

The operator said it in the kprog session on 2026-11-13 at about 23:05 UTC. It is recorded in [2026-11-13-kprog-lane-keeper.md](2026-11-13-kprog-lane-keeper.md) and, for ModelOS, as quote 254 in the operator's instruction log (private) (`1317daf`). It applies to every experiment.

## Defaults and decisions

| ID | Current state | Approved state | Reason | Risk and rollback |
| --- | --- | --- | --- | --- |
| KEEPER | No duty restarted the ModelOS lanes. All four loops died around 10:52 UTC on 2026-11-13: `flash` (aux), `dev` and `dma` (a lane), and the six-hourly AUDIT loop. g485 came back at about 17:34 UTC, and the loops stayed dead until the coordinator restarted them by hand at 23:00. That cost about 12 hours of lane time and the 15:41 and 21:41 audits. | A CronJob runs `/workspaces/.agent-state/lanes/ensure-lanes.sh` in modelos-vfio every ten minutes. It starts each lane loop that is gone and has no `STOP` file, and the AUDIT loop unless `AUDIT/STOP` exists. | Operator words above | It never touches a running loop or turn. Rollback: remove the CronJob from Git, and Flux deletes it. |

## Evidence and implementation

- **Change.** `services/agent-duties/duties.yaml` gains `modelos-lane-keeper`, built like `kprog-lane-keeper` and `ebpfos-supervisor`:
  - schedule `*/10 * * * *`, UTC;
  - `activeDeadlineSeconds: 480`;
  - the shared runner;
  - state folder `/workspaces/.agent-state/modelos-keeper`, log `/workspaces/.agent-state/modelos-keeper/run.log`.
- **Script.** `/workspaces/.agent-state/lanes/ensure-lanes.sh`, whose source copy is `modelos-control/workspace-lanes/ensure-lanes.sh`. Run by hand on 2026-11-13 at 23:06 UTC, it reported `flash RUN`, `dev RUN`, `dma RUN` and `AUDIT RUN`.

## Validation and rollback

- **Validation.** The next run ends with `agent_exit=0` in `/workspaces/.agent-state/modelos-keeper/run.log`. A lane whose loop is gone, with no `STOP` file, comes back within ten minutes.
- **Rollback.** Remove the CronJob from Git; Flux deletes it.
