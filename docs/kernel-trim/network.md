# Kernel-only TCP integration and residual syscall source removal

This is a bounded CPU validation in `modelos-dev`, not a deployed service or a
GPU run. The guest has four vCPUs, 4 GiB RAM, a virtio NIC and a Pod-loopback TCP
forward. It has no initrd, guest disk, filesystem export or GPU. Qwen weights
are loaded into reserved physical RAM before kernel entry. The tokenizer and
reference/client run outside the guest. All guest execution remains in ring 0.

The independently tested network source commit is
`80f07dc9512651d2f90b405e9acf6b19d57c56cf`. While publishing, the public branch
advanced to `22ca1337e`, adding the serve lane's own CPU/GPU TCP port and
alternatives/SMP-lock metadata GC. The normal merge
`ec7cb5647d45d804fbf248cefa389ef0d1f2a314` preserves that application, GPU and KHO
work. It selects the upstream socket/iterator specialization instead of the
parallel prototype copies `net/modelos-socket.c` and `lib/modelos-iov.c`; those
superseded copies were removed. Neither public history was rewritten.

The public follow-up `096922622e9895141580fde8ab6a8b638d604b69` omits
`kernel/sys.o` (measured locally before rebase as `a27db9238`).
Use the exact tested Linux/NVIDIA pins in `kernel/sources.env`; the export
manifest contains immutable source commits, not a second implementation patch
stack. The source-only series excludes the application payload and the
parallel architecture metadata-GC change. Consequently its image sizes need
not equal the whole fork's sizes.

## Consumer evidence and source exclusions

[Object relocation references](net/consumer-references.json) record the actual
calling sections, independently of symbol names. Earlier deletion/reference
maps remain in [the serving handoff](serving-rebase.md) and the main report.

| Actual consumer | Retained mechanism | Removed user mechanism |
| --- | --- | --- |
| `serve_core.o` -> `sock_create_kern`, `kernel_bind/listen/accept`, `kernel_sendmsg/recvmsg`, `sock_release` | Protocol sockets, wait queues, accept/close, kernel TCP buffers | Socket files/fds, sockfs mount, file operations, syscall frontends |
| `kernel_sendmsg/recvmsg` -> kernel `iov_iter` engines | KVEC/BVEC/FOLIOQ/XARRAY/DISCARD engines and kernel page extraction | User iovec initialization/import, GUP/user-page extraction, user-copy callbacks |
| skb/TCP/IP checksum callers -> `csum_partial_copy_nocheck` | Original checksum-copy assembly and kernel wrappers | `csum_and_copy_from_user/to_user` |
| `ip_auto_config` -> `devinet_ioctl`, `ip_rt_ioctl` | Typed kernel `ifreq`/`rtentry`, static IP/route setup | FD ioctl transport, module autoload, nested user device-name copy and root-NFS policy |
| `dev.o` -> `full_name_hash` | Byte-wise kernel netdev-name hash using the upstream fallback algorithm | VFS/namei compilation unit |
| virtio and net-failover -> ethtool/RSS callbacks | Link state/settings, statistics formatting, timestamp info, RSS random key | Entire ethtool ioctl frontend and ethtool userspace netlink interface |
| TCP send/receive -> wait queues and kernel buffers | Kernel wakeups, trusted kernel `ubuf` lifetime callbacks | SIGIO/SIGPIPE/SIGURG delivery, user zero-copy pin/accounting and user MMAP |
| Internal routing/control registrations | Kernel netlink callbacks and notifications | User netlink send/recv/options, SCM_RIGHTS/credential transport, pidfd allocation |

`sock_alloc` allocates socket storage directly; release invokes the actual
protocol close and defers storage release through RCU. Some inode-shaped
identity/UID/GID fields remain because `SOCK_INODE` readers consume them; no
inode allocation, file, fd, filesystem or mount API backs those fields.
`SOCK_INODE` data is not proof that VFS execution was restored.

Socket/BPF control pointers in the specialization contain one kernel pointer;
the user-pointer member, domain bit and user constructors are excluded.
Iterator dispatch no longer parses user callbacks. Protocol tables no longer
retain user ioctl, mmap, poll, get-option or pipe-splice entry points. Normal
Linux branches remain available for the Linux-first KHO producer. Ordinary
socket/iterator/ethtool objects were compiled too; the moved ethtool objects
were combined with `ld -r` to check duplicate definitions.

## Removing the unused system-call compilation unit

With `MULTIUSER=n` and `SYSCTL=n`, `kernel/sys.o` retained only empty overflow-UID
sysctl init metadata in the CPU/Rust images. Its user priority, times, sessions,
resource-limit, prctl, user-VMA/auxv and sysinfo helpers had no kernel consumer;
17 compiler warnings identified orphan private helpers. Omitting the whole
unit removes the unused definitions and registration rather than substituting
panic functions. The normal Linux object selection is unchanged.

The C profile's active main-source positions decrease **180781 -> 180189
(-592)**, with one fewer selected source unit. Its compressed image stays at
609 KiB; do not equate source reduction with a mandatory compressed-size gain.
The [shared network-unit comparison](net/source-comparison.json) separately
records **44791 -> 40725 (-4066)** preprocessed nonblank main-source positions
under the same final network config. That is a changed-unit comparison, not
whole-kernel or resident LOC. The pre-network parent did not link a working
network image; no parent network ELF size is invented. Whole-profile figures,
section sizes and symbol counts are recorded in the linked JSON measurements.

## Configuration and validation

`kernel/build-network.sh` builds the existing application at the public fork
pin. It does not copy or rewrite serve-owned source. PCI and VIRTIO_MENU are
necessary parent options for VIRTIO_PCI/VIRTIO_NET; final assertions prevent a
Kconfig dependency from silently turning the service off. IP_PNP supplies the
static address. IPv6, netfilter, AF_UNIX/packet, XFRM, dynamic IP protocols,
INET_DIAG, busy polling, legacy virtio PCI, VGA arbitration and Intel MEI are
disabled for this consumer. Enabling PCI had otherwise auto-enabled unused
VGA/MEI character-device frontends: their link failures were not grounds to
restore user-copy or VFS code.

The canonical serve client is reused with only output locations changed. It
checks five 64-token sequences, four concurrent streams plus a fifth cancelled
stream, 100 further requests, zero-budget rejection, balanced arena lifetime,
progress on all four workers, zero sampled userspace tasks and the final ELF.
The common entry audit and broader symbol-family audit run before the VM.
Only loopback is exposed; QMP quits this runner's own VM in a finally block.
The logs contain functional rate samples, not a controlled performance claim.
The original source-only checkpoint and merged application checkpoint both
passed; final post-sys.o evidence is linked from the README.

One integration build exposed an LLD 19.1.7 ELF edge: the relocatable output had
65279 sections and `.symtab_shndx.sh_link=0`; objtool then added two sections,
and modpost correctly rejected `0 != 65275`. The [before/after-objtool reproduction](net/lld-section-repro.json)
shows the malformed link was already in LLD's output. This is not a missing RM
Linux subsystem. See LLD's [section-needed/finalization code](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/lld/ELF/SyntheticSections.cpp#L2165)
and Linux's [strict check](https://github.com/torvalds/linux/blob/v6.18/scripts/mod/modpost.c).
The next removal is the independently justified unused sys.o unit; modpost
validation remains enabled. After omitting sys.o, the RM build has 65269 sections and passes; the real
RM+KHO combination also builds. No ELF header is rewritten and no check is
bypassed. The narrow LLD edge is a recorded toolchain limitation, not an
upstream fix claimed by this work.

## Remaining boundaries

The four historical serving symbols are absent: `do_mmap`, `handle_mm_fault`,
`start_thread`, `user_mode_thread`. The images have no syscall ABI, user return
path, exec/binfmt, user VMA/fault/COW/swap/GUP, queued user signal delivery,
ptrace, socket/VFS frontend or module loader. The audit is a specified set of
symbols/instructions and source exclusions, not proof that every shared Linux
data field is minimal. The shared uio header still has ITER_UBUF/IOVEC type
definitions and an unused inline `iov_iter_ubuf`; no consumer or emitted body
is retained, and user copy/GUP/iterator dispatch is excluded. Header/API
minimization is not claimed complete. Generic task/credential/namespace anchors still back
kernel workers. Kernel page tables, allocation/vmap, RCU, scheduling, IRQ/APIC,
timers and SMP remain actual consumers. The NVIDIA RM path additionally
consumes PCI/DMA/firmware and kernel synchronization; none requires a CPU user
VMA or libcuda. KHO receiver support retains only incoming restore/reservation
operations; see the main report for its actual delta and warm RAM test.

This lane accessed no GPU and no VFIO Workspace. L1 and the later GPU TCP
results validate the shared RM bridge, not the separate `modelos.nv_test=1`
1025-launch store-test entry. The serve lane must record that opt-in entry's
expected PASS line, firmware/image hashes, four workers and teardown using the
bounded NVIDIA-fork runner described in the main README. Until such a log is
published, its hardware acceptance remains pending.
