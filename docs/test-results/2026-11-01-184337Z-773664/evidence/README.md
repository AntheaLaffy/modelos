# CPU evidence: 2026-11-01-184337Z-773664

Inventory snapshot: `6953b81bf1cf`. **26 files, 357,161 bytes**.
Sizes/SHA256 describe committed Git blobs. Content commits identify the last
blob change, not necessarily the experiment's source pin. [The run report](../summary.md)
and [consolidated summary](../../2026-11-01-summary.md) record commands,
environment, pins, static/runtime verdicts and cleanup. Unit and kernel pass;
serving runtime passes but the common static audit makes integration and overall
acceptance FAIL. GPU/performance acceptance is not claimed by this CPU run.
Original artifacts, generators and guest lifecycle are unchanged.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [host-check.json](host-check.json) | 855 | `c5f0bbcc898221ca4acf962a936120d1e5aa7ed9f29ad2aac0978b146a8f6bc0` | `6953b81` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [integration-boot.log](integration-boot.log) | 38,256 | `223886677611317eb5b566cda0ac168a3c0baf4a078032f758e4d42b29613ae9` | `6953b81` | Observed command/guest output and lifecycle |
| [integration-build.log](integration-build.log) | 99,417 | `7bdcae7087659852b68aff6451252f5133667b3655611101b4988fe997b72ac3` | `6953b81` | Full compiler output; owner-reviewed externalization candidate |
| [integration-client.log](integration-client.log) | 1,241 | `a2a492ecae8675fdcf74f8d47b545cd1d1f90089c9bc6dbb273a0a33e3dba7a6` | `6953b81` | Observed command/guest output and lifecycle |
| [integration-controller.log](integration-controller.log) | 251 | `478c4c6d64cdeff8ae24ed7a1ead77cbaa4adae004d820b1ce919619fcb36212` | `6953b81` | Observed command/guest output and lifecycle |
| [integration-results.json](integration-results.json) | 11,309 | `2a7f3b3225139b1f686a3b07cdab2c0572ccd3071be9a0da5305bfdd54a2c603` | `6953b81` | Actual generated tokens, concurrency/cancellation and counters |
| [integration-static.json](integration-static.json) | 688 | `031f825b474def0cc7aeeaf798c3a42d141f9212b35b93aa3ceaefdeb74ad254` | `6953b81` | Actual image/config provenance and common static audit |
| [integration-stop.log](integration-stop.log) | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | `6953b81` | Observed command/guest output and lifecycle |
| [kernel-entry-audit.log](kernel-entry-audit.log) | 716 | `90edad0cc6e6c3a9c1821a62d84f4c74feaaebd3708e2e7dae682aa3151e25ed` | `6953b81` | Actual image/config provenance and common static audit |
| [kernel-image.json](kernel-image.json) | 911 | `9a82d480919e127a6d124d422bcede509dfcd7b17b5f43e4a093e7ef44fb02da` | `6953b81` | Actual image/config provenance and common static audit |
| [kernel-profiles.json](kernel-profiles.json) | 2,442 | `315ac758360cc94e7a1c6d2f3ed785a7e0dfcc559bbaf2a8b10a4ae6cb7d5297` | `6953b81` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [kernel-series.json](kernel-series.json) | 3,887 | `264823061668f9ef8cb9d9fb5c6639d497d536e53a667c0169c83ec5b07fc2f1` | `6953b81` | Fresh upstream-to-fork source reconstruction |
| [kernel-series.log](kernel-series.log) | 494 | `85f2e35a2d53b9d45e52daf226916c01007ba1b7a53bb519f0277441d19861ab` | `6953b81` | Fresh upstream-to-fork source reconstruction |
| [modelos-trim-cpu-boot.log](modelos-trim-cpu-boot.log) | 10,699 | `c61c60e2b47c93492bfdd1dc2f46b4626a51e12bfb2adf8501a516443bd7e016` | `6953b81` | Observed command/guest output and lifecycle |
| [modelos-trim-cpu-build.log](modelos-trim-cpu-build.log) | 65,815 | `a39504e71841bd278145bb8991a651682bce63a67c2629c49b59e0de01d16d01` | `6953b81` | Full compiler output; owner-reviewed externalization candidate |
| [modelos-trim-cpu-entry-audit.log](modelos-trim-cpu-entry-audit.log) | 382 | `edfa8878e1376e79c93b2f9746bd40f8469106d7ec2367b9e13f69a9d5d81417` | `6953b81` | Actual image/config provenance and common static audit |
| [modelos-trim-cpu-image.json](modelos-trim-cpu-image.json) | 818 | `f19f081cbbd3959bc801f671e378fa55e31b22872bb4a7d00450f4dda2a9dbea` | `6953b81` | Actual image/config provenance and common static audit |
| [modelos-trim-cpu-rust-boot.log](modelos-trim-cpu-rust-boot.log) | 10,838 | `a37d2b18594689c6f9e106f1a9cc7d0739f1a50c7be4ed62c75d0b4ef09211c6` | `6953b81` | Observed command/guest output and lifecycle |
| [modelos-trim-cpu-rust-build.log](modelos-trim-cpu-rust-build.log) | 67,169 | `515c286c55f97f3dc4f57f0fd3cf40570970d2aa8cc79d3baeb10033f37e9732` | `6953b81` | Full compiler output; owner-reviewed externalization candidate |
| [modelos-trim-cpu-rust-entry-audit.log](modelos-trim-cpu-rust-entry-audit.log) | 387 | `819bb7486d6f46e67b4fd44754724df73c6f2623f76ec12863a9c3fafa00b42c` | `6953b81` | Actual image/config provenance and common static audit |
| [modelos-trim-cpu-rust-image.json](modelos-trim-cpu-rust-image.json) | 823 | `595693cb7881521b80aae583ca13ff8e02228c6fca30aa185f5d54db46c2793e` | `6953b81` | Actual image/config provenance and common static audit |
| [numerics.json](numerics.json) | 28,102 | `cac60b728cf8f134cd23780a41eafceba7df3e2d6babc4a63952166c3c2b9afb` | `6953b81` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [reference.json](reference.json) | 10,053 | `2bcc1cca2c3174ec05a7328fe0db3727277625aa60ca4571a0fc0139e985ccdd` | `6953b81` | Structured run/reference/numerical/protocol evidence; retain literal verdict |
| [unit-host.log](unit-host.log) | 686 | `5394bc49f134a491725fc34fc68ee78b598af0f0ee4d2e869795248d71b9981f` | `6953b81` | Observed command/guest output and lifecycle |
| [unit-numerics.log](unit-numerics.log) | 61 | `da2a3fed93faea69e5f9c1d577d33ba4542549090635f74c0571a7fa0396eb7a` | `6953b81` | Observed command/guest output and lifecycle |
| [unit-reference.log](unit-reference.log) | 861 | `20daf6787151d7e038ae27d5fae46efe38f7550bf0b3d65f592df75b52f40083` | `6953b81` | Observed command/guest output and lifecycle |
