# Execution layer component modules

| Lane | Components | Public module |
|---|---|---|
| q27 | C4 overlap and unified row policy; C8 native model binding and shared registration | `modelos_core::engine::policy::batch`; `modelos_models::activation` |
| refactor2 | C7 resource and activation lifecycle | `modelos_core::image::activation::resources` |
| refactor1 | C3 Program binding and launch; C5 KV, prefix, and state | `modelos_core::model::program`; `modelos_core::memory::state` |
| C1/C2 | Architecture data, composition, and recording | `modelos_core::model::graph` for `Graph` and `ShapeClass`. `modelos_core::gpu::program` for `compose_program`, `Sequence::import_captured`, and `ProgramTemplate`. |
