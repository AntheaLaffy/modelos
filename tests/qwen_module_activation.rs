// SPDX-License-Identifier: MIT
//! Full original modules and actual Rust allocation/MMU transactions. No
//! physical alias/copy/init/device-completion or numerical qualification.
use modelos_core::{
    image::modules::upload::{Layout, Modules},
    image::{MappedPart, NativeBinding, ProgramPayload},
    memory,
};
use modelos_models::qwen3::Model;
#[path = "support/model_modules.rs"]
mod model_modules;
#[path = "support/paths.rs"]
mod paths;
#[path = "support/gpu_program.rs"]
mod support;
fn actual() {
    for path in [paths::native_image("0.6b"), paths::native_image("8b")] {
        let (h, data, payload_bytes) = support::current(&paths::present(path));
        let directory = h.bind(&data).unwrap();
        let mut owner = support::Owner::new();
        let weights = owner.map(0x100000000, h.weights().bytes);
        let rotary = owner.map(0x1000000000, h.rotary().bytes);
        let parts = [
            MappedPart {
                more: &[],
                source: h.weights(),
                mapping: &weights,
            },
            MappedPart {
                more: &[],
                source: h.rotary(),
                mapping: &rotary,
            },
        ];
        let model = Model::bind(NativeBinding::new(directory, &parts).unwrap()).unwrap();
        let payload = ProgramPayload::new(h.programs(), &payload_bytes).unwrap();
        let layout =
            Layout::for_image(&modelos_core::image::Programs::Native(directory), payload).unwrap();
        assert!(layout.entries > 0);
        assert_eq!(layout.modules, layout.entries + layout.functions);
        // A module named by several programs is mapped once, by its first
        // program (`upload::owner`); the others name that same mapping.
        let programs = modelos_core::image::Programs::Native(directory);
        let owners: Vec<_> = (0..layout.modules)
            .map(|i| modelos_core::image::modules::upload::owner(&programs, i).unwrap())
            .collect();
        let mut code = Vec::new();
        let mut slot = vec![usize::MAX; layout.modules];
        let mut va = 0x2000000000;
        for (i, source) in model.programs().enumerate() {
            let source = source.unwrap();
            if owners[i] != i {
                slot[i] = slot[owners[i]];
                continue;
            }
            let c = modelos_core::gpu::Cubin::parse(payload.module(source).unwrap()).unwrap();
            let map = owner.map(va, c.image_bytes().unwrap() as u64);
            va += (map.bytes() + (2 << 20) - 1) & !((2 << 20) - 1);
            slot[i] = code.len();
            code.push(map);
        }
        let refs: Vec<_> = slot.iter().map(|&k| &code[k]).collect();
        assert!(Modules::new(programs, payload, &refs[..refs.len() - 1]).is_err());
        // Two distinct modules may not share one mapping.
        let distinct: Vec<_> = (0..layout.modules).filter(|&i| owners[i] == i).collect();
        let mut duplicate = refs.clone();
        duplicate[distinct[1]] = duplicate[distinct[0]];
        assert!(Modules::new(programs, payload, &duplicate).is_err());
        drop(duplicate);
        let modules = Modules::new(programs, payload, &refs).unwrap();
        assert_eq!(modules.layout(), layout);
        assert_eq!(modules.image_key(), model.facts().key);
        for i in 0..layout.modules {
            let m = modules.module(i).unwrap();
            assert_eq!(m.source, model.programs().nth(i).unwrap().unwrap());
            assert_eq!(modules.code(i).unwrap().object(), refs[i].object());
            assert!(m.staging_offset + m.image_bytes <= layout.staging_bytes);
        }
        let ready = model_modules::upload(&mut owner, modules);
        let template_map = owner.map_in(memory::Tier::Ram, 0x4000000000, 1 << 20);
        let windows = modelos_core::gpu::entry::DriverWindows {
            shared: 0x5000000000,
            local: 0x5800000000,
        };
        for i in 0..layout.modules {
            let m = ready.module(i).unwrap();
            if m.source.function_only {
                let f = ready.function(i).unwrap();
                assert_eq!(f.address(), m.function_address);
                assert_eq!(f.code().object(), refs[i].object());
            } else {
                let mut template = vec![0; m.template_bytes];
                let e = ready
                    .entry(i, &mut template, template_map.virtual_address(), &windows)
                    .unwrap();
                assert_eq!(e.source(), m.source);
                assert_eq!(e.code().object(), refs[i].object());
                assert_eq!(e.resources().image_bytes, m.image_bytes);
            }
        }
        owner.retire(template_map);
        drop(ready);
        drop(refs);
        drop(model);
        for m in code {
            owner.retire(m);
        }
        owner.retire(weights);
        owner.retire(rotary);
    }
}
#[test]
fn actual_images_complete_module_activation_retains_and_recovers_original_owners() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(actual)
        .unwrap()
        .join()
        .unwrap();
}
