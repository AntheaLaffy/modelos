# g485 RTX 5090 fell off the PCIe bus during ModelOS work, 2026-11-04

- Owner: the coordinator, ModelOS the coordinator.
- Status: recovered at 12:31 UTC by a soft reboot; lanes restarted at 12:36 UTC. Root cause of the fault is not established.

## Impact

The RTX 5090 on g485 stopped answering config reads from 12:03:55 UTC. The `serve` and `core` ModelOS lanes saw vendor `0xffff` and stopped by their own rule at about 12:07, so no GPU work ran for about 30 minutes before the reboot. The reboot replaced the `modelos-vfio` Workspace pod, which lost `/var/tmp/modelos-disk-tier/`; the copy on `/workspaces` is intact. `telegram-export-supervisor-29896410-xq9v4`, about three hours into its run, was killed by the reboot and its CronJob started a replacement pod (`-h97db`). Other Pods on the node were DaemonSets.

## Timeline (UTC)

- 12:03:39 A `core` capture guest started (`20261104T120339Z-iq3-segment-capture`).
- 12:03:42 `vfio-pci 0000:02:00.0: resetting`; `reset done` only at 12:03:51.
- 12:03:55 `Device config space inaccessible; unable to FLR`, then `Unable to change power state from D3hot to D0` on the audio function. The root port's LnkSta read `0x1901`, link training set.
- 12:06 to 12:08 Later guests failed. Both lanes reported `0xffff` and stopped.
- 12:26 The hourly check found both lanes stopped and the GPU idle.
- 12:27 Runtime power control set to `on` for the GPU, audio function and root port, then a secondary bus reset on `00:06.0`. Vendor stayed `0xffff`.
- 12:29:39 `systemctl reboot`, after listing the node's Pods. Shelly was not used.
- 12:31:37 Boot complete; vendor `10de`, bound to `vfio-pci`, `devic.es/vfio=1`.
- 12:35 `nvidia-persistenced` masked (below).
- 12:36 Lane waker and both lanes restarted.

## Cause and contributing process failure

Not established. The first error came during the reset for a guest start, so the device was already bad or went bad during that reset. The guests before it were ModelOS experiments, including native guests in CPL 0 and capture runs that change RM-level behaviour; the last guest before 12:03:39 has not been identified. `power_state=D3cold` in sysfs is what Linux records after reading all-ones, so it is not evidence of a real D3cold transition. Idle D3 between guests (`disable_idle_d3=N`) stays a candidate and was not changed. The monitoring process was also slow: the lanes stopped at about 12:07 and nothing told the coordinator until the 12:26 check.

## Finding: a host module-load loop, present since 2026-10-31

Each failed `nvidia` load produces a udev `add` event for the driver. `/lib/udev/rules.d/71-nvidia.rules` then runs `modprobe nvidia-modeset`, `nvidia-drm` and `nvidia-uvm`, each of which loads `nvidia` again, so the loop sustains itself through the rule alone. The module cannot claim the device because `vfio-pci` holds it. That made about 5 loads per second and kept `systemd-udevd` at about one full core, with 581,591 probe log lines in the boot ending 11-03 and 313,565 in the next. Every ModelOS and Linux control measured on g485 before 2026-11-05 01:45 UTC ran with this load. Its effect on those numbers is being measured, and no link to the bus fault is established.

**Correction, 2026-11-05.** At 12:35 UTC on 11-04 the coordinator masked `nvidia-persistenced` and reported the loop stopped, because a count of `is already bound` lines in `dmesg` went flat. That count was wrong: the kernel ring buffer had wrapped, so the line count no longer grew. A later measurement with `bpftrace` on `module_load` showed 29 loads in 6 s with the mask in place, and `systemd-udevd` at about 100% of a core. The operator was told the loop had stopped and had little effect on the numbers; both statements were unfounded and were corrected on 11-05.

## Configuration audit

- Changed on g485, 2026-11-04 12:35 UTC: `systemctl mask nvidia-persistenced`, a persistent symlink to `/dev/null`. It is a static unit started by udev, so disabling was not possible. This did not stop the loop. Rollback: `systemctl unmask nvidia-persistenced`.
- Changed on g485, 2026-11-05 01:43 UTC: `/etc/udev/rules.d/71-nvidia.rules` is a symlink to `/dev/null`, overriding the packaged rule, then `udevadm control --reload`. Measured by `bpftrace` on `module_load`: 48 `nvidia` loads in 10 s before, none in 10 s after; one kernel uevent in 5 s; `systemd-udevd` no longer among the top CPU users; one-minute load 0.04 with no guest running; GPU vendor `0x10de` on `vfio-pci`. Rollback: remove the symlink and reload. Both are recorded in [the VFIO record](../docs/configuration-decisions/2026-10-31-vfio-dev-template-g485.md).
- The runtime `power/control=on` values were lost at the reboot and are back to `auto`.

## Validation and rollback

Live revalidation at approximately 17:00 UTC found boot ID
`fa974283-0283-411a-a013-9df469d523af`, `k3s-agent` and Tailscale active,
the node Ready, PCI vendor `0x10de`, the GPU bound to `vfio-pci`, and
`/dev/vfio/{10,14,vfio}` present. The `modelos-vfio` Workspace was again
reported healthy by Coder. These checks prove the host and declared VFIO path
recovered; they do not establish the cause of the earlier bus loss or prove it
cannot recur.

The reboot itself has no retained rollback. The persistent mitigations in this
incident are the `nvidia-persistenced` mask and the override of
`71-nvidia.rules`. Roll them back only when the host is no longer dedicated to
VFIO. If the GPU falls off the bus again, preserve the last guest and host
logs before using the already-approved single-reboot recovery path.

## Follow-ups

- Lanes re-measure a same-kernel pair at B16 and B64 to see whether removing the loop moved anything.
- If the GPU falls off again, record the last guest first, then consider `disable_idle_d3=1`.
