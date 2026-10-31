# Repository layout and owner handoff

This is the target organization and a migration handoff, not a claim that
the moves below have already happened. Each owner applies its moves on its
next turn, choosing a safe point in its existing work and updating consumers
and links in the same commit. Do not interrupt an active experiment or alter
its paths underneath it. No files outside the repo lane were moved here.

## Target layout

```text
README.md                    project, status, build/boot/serve/test entrypoints
CONTRIBUTING.md               shared-checkout and evidence rules
AGENTS.md                    repository contract
docs/README.md               one-line index of every Markdown document
docs/user-instruction.md     operator words; governing source
docs/design.md               design entrypoint
docs/design/                 detailed requirements and design
docs/test-plan.md            acceptance plan and test entrypoints
docs/test-results/<run-id>/  test reports and bounded evidence
docs/kernel-trim/README.md  trim status and reproduction
docs/kernel-trim/trim/      classification and direct-RM explanation
docs/kernel-trim/evidence/<run-id>/  boot/build/audit/size evidence with an index
docs/minimal-serve/README.md         CPU serving status and reproduction
docs/minimal-serve/evidence/<run-id>/  bounded CPU evidence with an index
docs/gpu-serve/README.md     GPU reference and lane status
docs/gpu-serve/{l1,l2,kexec}.md       path-specific reports when introduced
docs/gpu-serve/evidence/<run-id>/    bounded GPU evidence with an index
docs/related-work.md        navigation into the research audit
docs/research/              literature taxonomy, matrices and feasibility
docs/references/            original source material, kept distinct from analysis
kernel/sources.env         tested public-fork revision pins
kernel/configs/             current and reference profile configs
kernel/configs/history/<checkpoint>/  superseded configs, if retained outside Git history
kernel/patches/README.md    canonical source and remaining integration-patch guide
kernel/                     build, boot, measurement and audit tools
serve/                      CPU runtime, client and model preparation
serve/gpu/                  stock Linux GPU reference tools
serve/gpu-l1/               RM recorder, symbolic trace and replay integration
serve/gpu-l2/               GSP/MMIO recording and replay integration
serve/gpu-kexec/            Linux-to-ModelOS handoff experiments
tests/                      test-lane runners and checks
```

Directories appear only when they have actual content. Linux and NVIDIA
source implementations belong in their public forks; this repository holds
pins, integration tools, configuration and small reviewable evidence.
Keep source checkouts under `/workspaces/src`, builds under
`/workspaces/build`, models under `/workspaces/models`, and large/raw traces
in the owning Workspace's existing trace directory. These are artifact
locations, not additional repositories or new services to create.

## Names and evidence

Use lowercase descriptive names with hyphens for new documents; `README.md`
is a directory's entrypoint. Keep established executable paths stable unless
the owning lane updates all consumers. Name run directories with a UTC
timestamp and purpose, such as `<YYYYMMDDTHHMMSSZ>-<profile-or-path>`;
retain original basenames within a run so hashes and audit trails stay clear.

Each evidence directory gets a short `README.md` listing every artifact with
one line for its purpose, source/checkpoint, exact command or linked recipe,
environment, verdict and cleanup. Group related logs, measurement JSON,
inventories and config diffs by the run that produced them. Mark historical
failures and superseded trials; avoid treating `final` or `current` filenames
as immutable identifiers. Preserve original bytes and hashes when moving
evidence. Record large artifacts by location and hash instead of committing
their contents. Do not globally ignore `.log`, `.json`, `.tsv` or `.config`
files, since small evidence and resolved configs are intentional inputs.

## Concrete owner-applied moves

| Owner | Files now | Move or disposition on the owner's next turn |
| --- | --- | --- |
| Trim | `docs/kernel-trim/trim/*-boot.log`, `*-build.log`, `lifecycle-before-fix.log`, `*-measure.json`, `*-entry.json`, `*-groups.json`, `*.tsv`, `*-bloat.txt` | Move into `docs/kernel-trim/evidence/<checkpoint-or-run>/`, grouped by the recorded source/profile. Add artifact indexes and update the trim report, classification/direct-RM links and root/index links. Keep explanatory `classification.md` and `direct-rm.md` under `trim/`. |
| Trim | `docs/kernel-trim/logs/*`, `inventory/*`, `forks/publication-{build,boot}.log`, `measurements.tsv` | Consolidate into the corresponding evidence run or a labeled baseline/publication run; preserve the TSV-to-log mapping and provenance. Do not merge unrelated checkpoints just because filenames look alike. |
| Trim | `kernel/configs/modelos-cut-entry*.config`, `modelos-trim-core*.config`, `modelos-trim-final*.config`, `modelos-trim-mm*.config`, `modelos-trim-gpu.config` | Review against still-supported build commands. Retire superseded profiles to Git history or `configs/history/<checkpoint>/`, updating callers and reproduction docs. Keep `baseline.config`, `tiny.config` and current CPU/Rust/NVIDIA configs at active paths; coordinate any shared serving dependency before moving it. |
| Trim | Duplicate source/driver patches now represented by `yunwei37/linux` `modelos/v6.18.57` and `yunwei37/open-gpu-kernel-modules` `modelos/615.78.08` | Canonical publication already removed the numbered stack and submission copy. Keep that single source of truth; fix stale links in `docs/kernel-trim/trim/direct-rm.md` to removed `kernel/patches/nvidia/0001-kernel-owner-no-user-interfaces.patch` and `kernel/nvidia/modelos-submit.c` using pinned fork files or historical commit links. Update historical patch-application prose in the trim README. Do not recreate copies here. |
| Serve / L1 | `kernel/patches/serve-0001-kernel-token-service.patch`, `serve-0002-remove-network-user-entry.patch` | These are live integration inputs, not duplicates to delete. When their implementation is published in the forks, update `serve/build.sh` and source pins together, then remove the patches. The current serving recipe also reads old trim patches from Git history: preserve or replace that dependency explicitly. |
| Serve | `docs/minimal-serve/{boot.log,tests.log,host-check.json,reference.json,results.json,config-diff.txt}` | Move to `docs/minimal-serve/evidence/<recorded-run>/` with an index. Update report links and the report-output paths in `serve/prepare_model.py`, `serve/check_host.py`, `serve/client.py` and any test consumers before changing destinations. |
| Serve / L1 | `docs/gpu-serve/reference-result.json`, `reference-boot.log`, future L1 captures | Put bounded reference evidence in `docs/gpu-serve/evidence/<reference-run>/` and L1 evidence in its own run; update reference packagers/report writers and links. Large raw L1 traces stay in `/workspaces/traces/l1/`; only reviewable normalized traces/tools belong in `serve/gpu-l1/`. |
| L2 | `serve/gpu-l2/`, future `docs/gpu-serve/l2.md` and captures | Keep tools and normalized replay inputs under `serve/gpu-l2/`; report under `docs/gpu-serve/l2.md`; bounded run evidence under `docs/gpu-serve/evidence/<l2-run>/`. Keep raw captures in the existing `/workspaces/traces/l2/` location and update report consumers if moved. |
| Kexec | `serve/gpu-kexec/`, future `docs/gpu-serve/kexec.md` and captures | Keep executable handoff experiments under `serve/gpu-kexec/`; status and results under `docs/gpu-serve/kexec.md`; bounded evidence under `docs/gpu-serve/evidence/<kexec-run>/`. Preserve existing `/workspaces/kexec/` artifacts and guest lifecycle. |
| Design | `docs/design.md`, new detailed requirements/status documents | Keep the root design as the entrypoint and place detailed documents in `docs/design/` with descriptive names. Link requirements to the governing operator record and observed status to lane evidence; no operator quotes are relocated by this plan. |
| Test | `tests/`, `docs/test-plan.md`, `docs/test-results/` as introduced | Keep executable checks under `tests/`; plan under `docs/test-plan.md`; run reports and bounded outputs under `docs/test-results/<run-id>/` with an index. Update all evidence consumers alongside owner moves. |
| Repo | `docs/related-work.md`, `docs/research/`, `docs/references/` | The seed taxonomy now lives in `docs/research/related-work.md`; `docs/related-work.md` remains the stable research entrypoint. Research matrices stay together; the original conversation stays at its governing reference path. Refresh `docs/README.md` as owners land documents or moves. |

The handoff changes organization only. An owner decides how to implement its
move safely; this list does not prescribe its technical investigation,
backend, model division or validation schedule. Keep `docs/user-instruction.md`
under the operator-words rule and never add this plan or lane briefs there.
