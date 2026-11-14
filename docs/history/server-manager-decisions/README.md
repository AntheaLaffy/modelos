# Decisions moved from the server manager

These records were moved from spark-manage (the server-manager repository) on 2026-11-14 under the operator rule “尽可能检查都是在 workspace 里面, 除非需要跨 workspace; workspace 里面的规则不能扩散到别的地方, 也不需要 servermanager 里面记录.”

- 2026-11-02, ModelOS CPU Workspace volume: 256 GiB expansion refused by Longhorn: [2026-11-02-modelos-dev-volume-256gi.md](2026-11-02-modelos-dev-volume-256gi.md)
- 2026-11-02, ModelOS GPU Workspace volume expanded from 128 GiB to 256 GiB: [2026-11-02-modelos-vfio-volume-256gi.md](2026-11-02-modelos-vfio-volume-256gi.md)
- 2026-11-02, ModelOS Workspace artifacts deleted without a citation check: [2026-11-02-modelos-cited-artifacts-deleted.md](2026-11-02-modelos-cited-artifacts-deleted.md)
- 2026-11-03, g485 DiskPressure from ModelOS data in a container's /tmp: [2026-11-03-g485-diskpressure-modelos-tmp.md](2026-11-03-g485-diskpressure-modelos-tmp.md)
- 2026-11-04, g485 RTX 5090 fell off the PCIe bus during ModelOS work: [2026-11-04-g485-gpu-fell-off-bus.md](2026-11-04-g485-gpu-fell-off-bus.md)
- 2026-11-06, g485 DiskPressure evicted the modelos-vfio Workspace after its volume moved local: [2026-11-06-g485-diskpressure-evicted-modelos-vfio.md](2026-11-06-g485-diskpressure-evicted-modelos-vfio.md)
- 2026-11-07, modelos-vfio Workspace container OOM-killed on g485: [2026-11-07-modelos-vfio-workspace-oom-killed.md](2026-11-07-modelos-vfio-workspace-oom-killed.md)
- 2026-11-13, ModelOS lane keeper in the modelos-vfio Workspace: [2026-11-13-modelos-lane-keeper.md](2026-11-13-modelos-lane-keeper.md)
