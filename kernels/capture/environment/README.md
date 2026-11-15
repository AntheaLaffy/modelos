# Pinned capture/build environment

Use `./modelos capture environment --help`. `--unit` installs pinned public
Ubuntu dependencies; `--check` admits retained inputs without installation;
`--gpu` prepares explicitly supplied licensed inputs and checks the reserved
device. `--training DIR` prepares the existing training reference inputs.
These commands preserve `pins.json`, `environment.lock.json` and `sources.env`
as dependency/provenance records. Missing inputs remain explicit failures.

The serving build is `./modelos build`; the one output directory is
`/workspaces/core/mtp-build`. The old isolated-rootfs and C capture-kernel
builders are removed. Their retained job logs remain evidence, not executable
build entry points or clean-machine reproduction qualification.
