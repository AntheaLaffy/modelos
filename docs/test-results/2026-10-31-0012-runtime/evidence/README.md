# CPU test evidence: 2026-10-31-0012-runtime

Inventory snapshot: `2198e7fbc662`. **9 files, 155,137 bytes**.
Sizes and SHA256 values describe committed Git blobs, not resident memory or
PVC files. The content commit identifies the last change to each blob; it is
not necessarily the experiment's source revision. See [the owner report](../summary.md)
for source pins, exact commands, environment, acceptance boundaries and cleanup.
Original artifact bytes and producer paths are unchanged. Full build logs and
unbounded dumps are owner-reviewed externalization candidates, not new Git inputs.

The [consolidated summary](../../2026-10-31-summary.md) preserves overall FAIL despite runtime PASS.

| Artifact | Bytes | SHA256 | Content commit | Purpose |
| --- | ---: | --- | --- | --- |
| [integration-boot.log](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-0012-runtime/evidence/integration-boot.log) | 38,256 | `e89b435af9e7751e1d2dd33775cdef10984628569e97390a66f38fc2cdbe9bc4` | `96b3b39` | Guest serial boot and lifecycle output |
| [integration-build.log](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-0012-runtime/evidence/integration-build.log) | 99,907 | `a100ce4ef3f875004a11e6c4ef7566cc2567c372ff50f28c56b464092a2ef4de` | `96b3b39` | Compiler/build output; full-log externalization candidate |
| [integration-client.log](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-0012-runtime/evidence/integration-client.log) | 1,248 | `db15aaeab2a08e197acd20b4e17bf7dda7a49fba80a611720b4b58649f34aac9` | `96b3b39` | Retained command, diagnostic or lifecycle log |
| [integration-controller.log](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-0012-runtime/evidence/integration-controller.log) | 250 | `1eebce5833e498d8f43f9cf5b6426ba2eaab03df0316a211d150af31336ca78d` | `96b3b39` | Retained command, diagnostic or lifecycle log |
| [integration-results.json](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-0012-runtime/evidence/integration-results.json) | 11,314 | `7616f630b9a9a8851490775b0b890ec295a9d4ea74bcfdc2e672b02f4e4aae7c` | `96b3b39` | Run manifest, observed checks and artifact/lifecycle metadata |
| [integration-static.json](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-0012-runtime/evidence/integration-static.json) | 584 | `8f03b41a049b5cf3689898f4eb65786c9b510f50801286a43468755dad4d1236` | `96b3b39` | Structured observed run/audit record; inspect fields for scope |
| [integration-stop.log](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-0012-runtime/evidence/integration-stop.log) | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | `96b3b39` | Retained command, diagnostic or lifecycle log |
| [start_thread.disassembly.log](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-0012-runtime/evidence/start_thread.disassembly.log) | 2,093 | `4c50d93a960bd5eca20a5618422887a769c0b18a896baf9c3666f6de12188edf` | `96b3b39` | Retained command, diagnostic or lifecycle log |
| [user_mode_thread.disassembly.log](https://github.com/yunwei37/modelos/blob/96b3b39bd795b3d737c4c3edacc1a2038bbf0c3b/docs/test-results/2026-10-31-0012-runtime/evidence/user_mode_thread.disassembly.log) | 1,485 | `d4b22270527a7e9a222673bb31ae0a7f4cb0dd2787469ed18ac3a1bfc44b31df` | `96b3b39` | Retained command, diagnostic or lifecycle log |
