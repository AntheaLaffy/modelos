# Applying the deletion series to the serving kernel

The canonical public pin for this handoff is Linux
`d2d392a2e8caff8ce42baa29c460f75d9aba5ed4`, branch `modelos/v6.18.57`.
The runtime removal commit is `9ecd8efd56dc52aec84140c4af86d92f579d70e7`;
`d2d392a2e` only adds the export manifest/tool and instructions. The branch
also preserves the serve lane's intervening L1 commits, including `bb3f4e451`.
No source history was rewritten. NVIDIA remains `194190ef8111df5b95eee594b8750afa2646b03f`.

## What the four serving symbols reference

This evidence is for the test lane's archived serving ELF, SHA-256
`802c0c848d5289d387de02d4f6226f5402198209b6f855ae9c166ad1ab6a9c43`,
not a claim about any unmeasured later image.
[Direct call disassembly](kho/serving-four-symbol-refs.json) and
[prelink relocation evidence](continuation/serving-retention-relocations.log).

| Retained symbol | Incoming reference in that ELF/input | Deletion in the complete series |
| --- | --- | --- |
| `do_mmap` | `vm_mmap_pgoff` calls it | `73ae10c61`: exclude user mmap/memory/GUP compilation units and the wrapper |
| `handle_mm_fault` | `__get_user_pages` and `exc_page_fault` call it | `73ae10c61`: exclude memory/GUP and the CPU user-address-fault branch |
| `start_thread` (109 bytes) | No direct call found; `.export_symbol`/`.discard.addressable`, `.altinstructions` and `__ex_table` reference it | `53f3f30bd`: exclude user CS/SS frame construction and its export |
| `user_mode_thread` (83 bytes) | No direct call found; `.ibt_endbr_seal` references its text | `53f3f30bd`: exclude the user-clone wrapper; retain `kernel_thread` |

The historical syscall-entry patch alone is insufficient. Metadata can keep
uncalled code alive under `--gc-sections`; a runtime task count cannot prove
that code was removed. Apply the remaining source specialization and audit
the actual final image. Never relax the four-symbol check to accept an image
that only happens not to call the retained user code.

## Clean series, without a second implementation copy

The public fork maintains **commit IDs**, not another set of edited patch files:

- `tools/modelos/trim-series`: nine ordered core commits on v6.18.57.
- `tools/modelos/export-trim-series.sh OUT [--with-kho]`: generate mail patches;
  `--with-kho` adds the independent receive-only KHO commit as patch ten.
- `Documentation/modelos-trim-series.rst`: public application instructions.

Both exports were applied to the upstream tag in isolated Git indexes, with
no worktree changes and no conflicts. [Resulting trees, patch hashes and counts](continuation/series-application.json).
L1 payload commits, unrelated documentation/defconfigs and later application
changes are not pulled into this source-only series. The NVIDIA integration
commit declares an optional built-in driver; CPU images need no driver tree.
The normal-Linux clone guard fix is included, so disabling specialization
still builds the ordinary producer used by the warm KHO test.

Example for an application-owned **clean** checkout (preserve existing dirty
checkouts/build outputs; do not reset them):

```sh
# Fetch the pinned branch with enough ancestry, not a one-commit snapshot.
git clone --depth=64 --single-branch --branch modelos/v6.18.57 \
  https://github.com/yunwei37/linux.git "$PORT"
git -C "$PORT" checkout d2d392a2e8caff8ce42baa29c460f75d9aba5ed4
# OUTSIDE the source/repository; exporter refuses a nonempty destination.
"$PORT/tools/modelos/export-trim-series.sh" "$SERIES"
# Optional alternative: "$PORT/tools/modelos/export-trim-series.sh" "$SERIES" --with-kho
# To reconstruct the source-only base instead of using the whole fork:
git -C "$PORT" switch -c serve-source-only 2ff600d29ee478d0a8d46ef8a58afb5e038fe692
git -C "$PORT" am --3way "$SERIES"/[0-9]*.patch
```

The fork's minimal configs are reference configs at the published pin; the
source-only reconstruction intentionally does not copy them. Use the ModelOS
full profile or read the desired minimal config from that pin, then merge the
application's actual kernel networking/driver options and run olddefconfig.
A general defconfig cannot simply enable MODELOS_KERNEL_ONLY while retaining
incompatible user facilities. This series targets x86-64/v6.18.57, not every
Linux version or architecture.

## Moving the existing serving payload

Prefer the **whole pinned fork** as the new source base, then carry only the
serving application changes. The serving builder must stop reapplying its
historical first three trim patches to the upstream tag. Those three patches
produce tree `7b458e25969df2d3b8f108a5f1762fb83a147165`, exactly the fork tree
at `915f1376a`. [Independent equivalence check](continuation/serving-prefix.log).
Do not apply that prefix twice.

The historical serving patches have no full-index base hashes, so blindly
using `git apply --3way` on them cannot perform a proper three-way rebase.
The following creates a full-index **application-only** patch from the known
prefix without touching the source worktree. `REPO` is the ModelOS checkout;
`PORT` is the clean, application-owned checkout pinned above.

```sh
idx=$(mktemp); rm "$idx"
GIT_INDEX_FILE="$idx" git -C "$PORT" read-tree 915f1376a
GIT_INDEX_FILE="$idx" git -C "$PORT" apply --cached \
  "$REPO/kernel/patches/serve-0001-kernel-token-service.patch"
GIT_INDEX_FILE="$idx" git -C "$PORT" apply --cached \
  "$REPO/kernel/patches/serve-0002-remove-network-user-entry.patch"
GIT_INDEX_FILE="$idx" git -C "$PORT" diff --cached --full-index 915f1376a > "$PAYLOAD_PATCH"
rm "$idx"
# On the whole pinned fork, or the reconstructed source-only base:
git -C "$PORT" apply --3way "$PAYLOAD_PATCH"
```

The last command is expected to report the following three source conflicts;
this rebase was tested in a private index. [Exact result](continuation/serving-rebase.log).
Keep both sides' required changes:

1. `init/Kconfig`: retain kernel-only/NVIDIA/L1 options and append the serving
   lane's MODELOS_SERVE declaration and its real NET/INET/VIRTIO_NET consumers.
2. `init/Makefile`: retain ModelOS C/Rust/L1 objects and add the existing
   `obj-$(CONFIG_MODELOS_SERVE) += modelos_serve/` application entry.
3. `init/modelos.c`: keep the newer `modelos_lifecycle_probe`, its stop/return-37
   block and the kernel-only `__set_task_comm`. Retain the serving prototypes,
   the `modelos_serve_worker(cpu)` worker hook, prepare the model before starting
   workers, and start the listener after workers are ready. Do not replace the
   whole file with its historical version.

The other five application-touched files merged cleanly in that check.
Copy/build the serve lane's existing `qwen.h`, `qwen_fp.c`, `serve_core.c` and
`Makefile.kernel` using its current ownership/build flow. Regenerate its
application patches/pin on the new base, stage only its own paths and run its
full `tests/run.sh integration` acceptance. This lane did not edit those
application files or the serve-owned patches/tree.

This is a checked **source rebase recipe**, not a serving-image acceptance.
In particular, adding kernel TCP networking introduces real consumers absent
from the CPU/RM profiles: upstream `sock_alloc` uses `new_inode_pseudo`,
`sock_release` uses `iput`, and `sock_init` mounts sockfs. The serving port must
provide kernel socket ownership without reinstating the user file/ioctl/mmap
frontend, or explicitly retain only genuinely consumed kernel mechanisms.
A compile/link probe has now exercised this exact rebase with the existing
serving payload copied read-only. Using its legacy config also enabled unused
TTY/VGA/MEI character frontends, so a second probe starts from the public minimal
CPU config and adds only NET, INET, NETDEVICES, NET_CORE, VIRTIO, VIRTIO_PCI,
VIRTIO_NET, IP_PNP and MODELOS_SERVE; it disables IPv6, netfilter, UNIX/packet,
XFRM and dynamic IP protocols. The existing qwen Makefile uses GCC-only
`-mpreferred-stack-boundary=5`, so use GCC for this application port, or have
its owner adapt that flag before choosing Clang. The minimal GCC probe reaches
final link but fails: [exact errors](continuation/serving-port-link-errors.log)
and [result/symbol inventory](continuation/serving-port-result.json). No VM was
started; all temporary source overlays were restored afterward.

The follow-up is now concrete: upstream sockfs lifecycle/fops pull inode/fd/
splice helpers; generic skb/iov-iterator code retains user pin/unaccount/copy
branches; `ip_auto_config` still references `ROOT_DEV` for root-NFS boot policy.
Separate those user-only branches from the actual kernel socket/kvec consumer.
Conversely, `skb_copy_and_csum_bits` genuinely calls
`csum_partial_copy_nocheck`: that **kernel-only checksum-copy** path must be
retained or provided for NET, independently of the user-copy wrappers in the
same upstream assembly unit. The earlier no-NET CPU/RM profiles have no such
consumer. This is a consumer-port follow-up, not evidence that user VMAs are
needed. Keep socket lifetime ownership, kvec send/recv and kernel checksum
semantics; then repeat the final link, audit and serving acceptance.

A new link failure is not grounds to re-enable `mm/memory.o`, user GUP, a user
ELF loader or return-to-user code. Record the actual consumer and recheck the
resulting image. No complete rebased TCP-serving build is claimed here.

Required final checks remain the common user-entry audit (including all four
symbols), the broader family accounting, four CPL-0/mm-none workers, model/token
correctness, concurrent clients, cancellation and request-resource cleanup.
The existing serving acceptance stays separate from the trim/KHO VM evidence.
