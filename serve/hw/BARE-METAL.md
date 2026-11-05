# Bare metal: preparation is feasible; automatic recovery is not yet verified

Read-only inventory on g485,2026-11-05. No reboot,kexec load,driver rebind,
module/bootloader change or host setting change was performed. This is a
feasibility estimate, not an executed deployment or a change to plan-v2.

The physical NIC is82:00.0,10ec:8126,host r8169(enp130s0 in the host namespace).
The T710 is01:00.0,c0a9:5428,PCI class010802,host nvme. GPU02:00.0 is10de:2b85,
currently vfio-pci; the Intel iGPU00:02.0 is i915. The inspected small-model and
core/highres native configs have BLOCK,R8169,PHYLIB and WATCHDOG disabled; NVMe
options are absent because BLOCK is disabled. Small-image NR_CPUS is20 after
its private rebuild, and the current highres offload config is also20.

The native6.18.57 source already lists8126 in r8169. The frozen Linux6.12.113
r8169 module has the8126 PCI alias, and its nvme module is present, so no NIC
backport is indicated by this inventory. Neither was boot-tested on real
hardware. ModelOS needs BLOCK/BLK_DEV_NVME/NVME_CORE and the Realtek PHY/MDIO
requirements for r8169, plus firmware if the NIC requests it. Existing guest
virtio paths do not prove those real devices work. `bare-metal.py` reproduces
the checks without importing CUDA or scanning evidence trees.

ModelOS already has PCI discovery and a built-in NVIDIA RM bridge; on bare
metal that driver would own02:00.0 directly. VFIO and QEMU disappear from the
path. The new boot entry must avoid vfio-pci binding and initialize a reset
physical GPU. Reset/IRQ/IOMMU/BAR setup and GSP startup still need a real boot
validation; guest passthrough success does not establish this. Frozen Linux
needs its615.78.08 modules/userspace and the same local models/disk.

A full serving image also needs a boot payload path: the current small image's
~2.88GB snapshot and tokenizer are loaded at reserved physical addresses by
QEMU loader devices. GRUB loading bzImage alone does not supply them. Prepare
an EFI/kexec segment loader or an early read from local NVMe with corresponding
memory reservations. Core's offload path likewise needs the real NVMe. Stage
only the required boot/model assets onto local storage, verified before the
Workspace is stopped; do not depend on its9p shares surviving a reboot.

Prefer a one-shot GRUB trial entry with the existing Linux entry retained as
the default, and an **independent tested watchdog/BMC reset**. GRUB
[next_entry](https://www.gnu.org/software/grub/manual/grub/html_node/next_005fentry.html)
is cleared when used, requiring writable environment storage. It selects the
old default on the *following* boot; it cannot itself reset a hung kernel.
Validate /boot filesystem/env-block writes, EFI boot order, serial console and
an automatic reset back into the current host before trying ModelOS. A panic
reboot setting only covers panics. kexec alone provides no hang rollback and
adds warm GPU/NIC/storage DMA handover concerns; it is not the safe-fallback
answer without the same independent reset path.

Workspace /proc shows host kernel7.3.0-rc3 and kexec_load_disabled=0, but that
is not permission or proof of safe recovery. The host GRUB env/config and
current EFI boot entries are unverified. This namespace has no kubectl;
SSH with strict known-host checking failed because the g485 host key is not
provisioned. Required coordinator-side read-only checks: findmnt for /boot and
/boot/efi, grub-editenv list and boot entries, watchdog/BMC inventory, and
kubectl pod/volume placement on g485. These are access/recovery blockers, not
reasons to reboot speculatively.

During a bare-metal trial the g485 Linux host,Coder Workspace,all KVM/GPU lanes
and node-local services stop. /workspaces is a shared Longhorn volume backed
outside this node; stopping g485 is not deleting it, but actual attachment and
other-pod effects require the missing host/cluster inventory. The coordinator
must arrange cordon/drain/volume handling and recovery from another machine.

Estimated work after that access/recovery path is available:4–6person-days for
NIC/NVMe/config and boot-assets integration, direct-GPU checks, Linux control
staging and a recovery rehearsal. Budget a30–60minute first smoke-test
maintenance window; both are planning estimates, not observed downtime.
Final evaluation reruns are additional. Native clients need an external load
machine, since the Workspace/host generator no longer exists, and both systems
need explicit8/20worker CPU masks, I/O placement and an equivalent32GiB usable
RAM budget. Those details require the coordinator to amend/refreeze setup;
current measurements continue in the specified KVM guests.
