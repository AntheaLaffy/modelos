# kernel

The kernel side: the role runtime the owner and CPU Ops execute in, the kernel
config, and the capture patches that let a Linux boot produce the recordings a
ModelOS image runs on.

## `role/`

A Rust `no_std` runtime, built as a staticlib and called from the model code as
plain C functions. It owns what the kernel gives a live role: the object table,
the allocator, the image and system objects, the GPU-native channels, and the
smaller primitives (now, pause, fault).

```sh
./kernel/role/build-runtime.sh /tmp/role    # the runtime alone, about 7 s
```

`build-runtime.sh` lists the exported roots by name; a new
`#[no_mangle] extern "C"` function is not callable from the model code until it
appears in that list. The build is freestanding
(`x86_64-unknown-none`), so there is no std and no test harness — a change
there is proven by disassembling the built object, which is how the UMWAIT wait
was checked.

## `configs/` and `modelos.config`

The kernel config the one build uses. One kernel, one build directory (see the
workspace rule in `AGENTS.md`); this directory holds the configuration, not a
second build.

## `conformance.py`

Checks that a built kernel matches the configuration it claims: the syscall
surface, the role entry points and the boot contract.

## `capture/`

The patch and configuration for the offline side: an ordinary Linux/CUDA boot
whose allocations, mappings and GPU programs are recorded, so the same work can
later be replayed by an image with no driver and no tasks. The recordings are
raw data; they live under `results/`, not here.