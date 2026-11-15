# os/boot

The kernel-side link: what the Linux-source build compiles into the Image's
`init/modelos_role/`, and the one rule that shapes it.

## What it is

`Kbuild` is the `obj-y` list the trimmed kernel build links. It is `head.o`
plus `role-runtime.o`: the assembly entry and the Rust `staticlib` that
`kernel/role` produces. Everything else — the C envelope, the C owner and the
C NIC — is out of the tree, and its Rust replacements live in `os/platform`.

`head.S` is the only file here that the CPU enters directly. It builds the
direct map, jumps to `start_kernel`, and provides `role_fault_stubs`,
`role_pml4` and `role_ap_begin`/`role_ap_end`.

## Public interface

The `obj-y` list, and the `.o` names the link expects:
`role-runtime.o` (from `kernel/role`), and the symbols `head.S` defines:
`startup_64`, `role_pml4`, `role_puds`, `role_phys_delta`,
`role_ap_begin`, `role_ap_end`, `role_wake_isr`, `role_spurious_isr`,
`role_fault_stubs`.

## Depends on

`kernel/role` for the archive; `tools/build.py` for the link. Its sole
`role-runtime.o` also contains the existing text archive and the unchanged
Strata/ggml production CPU object built by `tools/offload/build_math.py`.
Those vendor objects are compiled only under the canonical build directory;
CPU arithmetic and guest parity need their own actual execution receipts.

## Test

There is no unit test here: the check is that the boot image links.

```sh
| ld.lld -T vmlinux.lds --gc-sections -o boot.elf head.o role-runtime.o
```

After the envelope port the only unresolved symbols there are the six
`mos_nic_*` device calls, which need a Rust NIC driver.
