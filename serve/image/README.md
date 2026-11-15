# Image packaging inputs

This directory still holds the MOSGPU01 disk writer, native descriptor and
firmware ESP packager used by `tools/build.py`. Runtime readers and activation
live in `os/image`; native bootstrap admission/emission lives solely in
`kernels/capture/native.py`. There is no second direct raw-replay build path.

Dependencies are the original immutable model/capture inputs and the canonical
build directory. The original Flash pack stays read-only on its own disk;
Programs and initializer bytes have one separate small parts disk.

Run the touched metadata checks in `tests/`, including
`python3 -m unittest tests.test_native_boot_promotion`. Historical jobs and
measurements remain under `results/` and the Workspace evidence directories;
they do not qualify the new Rust runtime. Remaining packaging tools will move
into the target layout as their actual callers are replaced.

Canonical builds now publish one bootable GPT/ESP containing the existing
EFI kernel and MOSGPU01 payload. Raw MOSGPU01 is only an unpublished transient
writer input; it is removed before publication. Jobs reference this same
bootable disk without another per-job ESP. Tests preserve the raw-writer API
for metadata fixtures; it is not a second active canonical boot path.
