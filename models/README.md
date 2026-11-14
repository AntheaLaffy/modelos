# models

Architecture adapters live in one directory each; mod.rs is their registry.
They consume the public os/image interface. qwen3/ owns its tensor semantics,
which are checked against the selected Image at activation.

One catalog TOML describes each model for its Image producer, giving the
checkpoint identity and serving geometry. Those facts travel in the Image;
the OS reads them at activation.

```toml
[catalog/qwen3-0.6b.toml]
name = "Qwen3-0.6B"
key = 1
architecture = "qwen3"
source = "Qwen/Qwen3-0.6B"

[serving]
batch = 128
context = 8192
```

`key` is the number the image and the request route carry; `source` is the
upstream identity the weights came from, not a path. Dimensions and tensor
geometry are read from the checkpoint's own configuration, so a catalog entry
records what serving needs to know and nothing the checkpoint already says.

The **weights are not here**. They are large local inputs named by
`paths.toml` (for example `{models}/strata-resident/iq3_s/...`), because a
checkpoint is tens of gigabytes and several scenes share one copy. A catalog
file says which model a path is, not where it is.

`serve/build.py` takes the catalog (or `serve/image/inputs.json`'s `catalog`
key) and bakes the descriptions into the image; the owned description is
verified at bind time before Expert memory is admitted.