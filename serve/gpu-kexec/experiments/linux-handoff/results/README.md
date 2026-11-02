# Matched kernel-handoff evidence

`samples.csv` holds all 15 positive samples; `summary.txt` records median,
range, pause ratio and the independent Linux corrupted-state rejection.
`runs.json` maps JSON/console excerpts to full raw PVC directories.
`artifacts.json` freezes source/tool pins, model/code and both target image
hashes, shared initramfs, read-only disks and configs. Full Linux's config is
included; ModelOS's unchanged config is linked to the previous experiment.

The negative `corrupt.json` intentionally has pass=false. Acceptance requires
state-FNV rejection before CUDA init, not inference success. No negative row
is mixed into positive timing summaries. No positive failure was excluded.

Large images and physical checkpoint dumps remain under
`/workspaces/kexec/linux-handoff`; no weights or binaries are committed.
The ModelOS image and model disk are reused byte-for-byte from request-state.
Linux maps named KHO regions read-only, so it also avoids model-file reload.

The three diskroot-8 samples use a tiny bootstrap and read-only block root.
The original Linux RAM-root profile remains a packaging control. The corrupted
state control uses RAM-root and the same client validation code. The no-GPU
bootstrap log is setup evidence only, not a model/GPU/recovery result.

The inherited init script attempts to create an unused /handoff mountpoint
on the read-only receiver root and reports a read-only warning. The receiver
branch never uses that path; successful token/drain/release checks are required.
