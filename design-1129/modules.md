# Execution layer component modules

| Lane | Components | Public module |
|---|---|---|
| q27 | C4 overlap and unified row policy; C8 native model binding and shared registration | `modelos_core::engine::policy::batch`; `modelos_models::activation` |
| refactor2 | C7 resource and activation lifecycle; C6 Flash model binding | `modelos_core::image::activation::resources`; `modelos_models::flash` |
| flash | C6 expert objects, residency, placement, PCIe and CPU allocation; os side only (`models/src/flash/**` and `tests/flash_*` are refactor2's) | `modelos_core::model::experts` for the requirement and ready dependency C7 charges; `modelos_core::model::join` for the layer dictionaries a policy publishes and a reader consumes. `modelos_core::engine::policy::{join,pcie,adapt}` for the layer split, the PCIe share window and the adaptive swap choice. `modelos_core::memory` for the tier ledgers, pool adoption and room queries. |
| refactor1 | C3 Program binding and launch; C5 KV, prefix, and state | `modelos_core::model::program`; `modelos_core::memory::state` |
| C1/C2 | Architecture data, composition, and recording | `modelos_core::model::graph` for `Graph` and `ShapeClass`. `modelos_core::gpu::program` for `compose_program`, `Sequence::import_captured`, and `ProgramTemplate`. |
