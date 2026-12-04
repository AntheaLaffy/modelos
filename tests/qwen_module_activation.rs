// SPDX-License-Identifier: MIT
//! Full original modules and actual Rust allocation/MMU transactions. No
//! physical alias/copy/init/device-completion or numerical qualification.
use modelos_core::{
    image::{MappedPart, NativeBinding, ProgramPayload},
    memory,
};
use modelos_models::qwen::binding::Model;
#[path = "support/model_modules.rs"]
mod model_modules;
#[path = "support/paths.rs"]
mod paths;
#[path = "support/gpu_program.rs"]
mod support;
fn actual() {
    for path in [
        paths::native_image("0.6b"),
        paths::native_image("8b"),
        paths::root("model_disks").join("qwen3.8-27b-nvfp4-recipe-r3/image.bin"),
    ] {
        let (bytes, ranges, data, payload_bytes) = support::current(&paths::present(path));
        let directory = modelos_core::image::NativeDirectory::embedded(&data, bytes).unwrap();
        let mut owner = support::Owner::new();
        let weights = owner.map(0x100000000, ranges[0].bytes);
        let rotary = owner.map(0x1000000000, ranges[1].bytes);
        let parts = [
            MappedPart {
                more: &[],
                source: ranges[0],
                mapping: &weights,
            },
            MappedPart {
                more: &[],
                source: ranges[1],
                mapping: &rotary,
            },
        ];
        let model = directory
            .tensor_named(b"modelos.qwen3_5")
            .is_err()
            .then(|| Model::bind_dense(NativeBinding::new(directory, &parts)).unwrap());
        let payload = ProgramPayload::new(ranges[2], &payload_bytes);
        let sources: Vec<_> = directory.programs().map(Result::unwrap).collect();
        let programs: &[modelos_core::image::Program<'_>] = &sources;
        let (layout, modules) = model_modules::metadata(programs, payload);
        assert!(layout.entries > 0);
        assert_eq!(layout.modules, layout.entries + layout.functions);
        let owners: Vec<_> = modules.iter().map(|m| m.owner).collect();
        let mut code = Vec::new();
        let mut slot = vec![usize::MAX; layout.modules];
        let mut va = 0x2000000000;
        for (i, source) in directory.programs().enumerate() {
            let _ = source.unwrap();
            if owners[i] != i {
                slot[i] = slot[owners[i]];
                continue;
            }
            let map = owner.map(va, modules[i].image_bytes as u64);
            va += (map.bytes() + (2 << 20) - 1) & !((2 << 20) - 1);
            slot[i] = code.len();
            code.push(map);
        }
        let refs: Vec<_> = slot.iter().map(|&k| &code[k]).collect();
        let distinct: Vec<_> = (0..layout.modules).filter(|&i| owners[i] == i).collect();
        let ready = model_modules::upload(&mut owner, programs, payload, &refs);
        assert!(ready.code(layout.modules).is_err());
        assert_ne!(ready.code(distinct[0]).unwrap().object(), ready.code(distinct[1]).unwrap().object());
        assert_eq!(ready.layout(), layout);
        assert_eq!(programs.len(), directory.metadata().program_count as usize);
        for i in 0..layout.modules {
            let m = ready.module(i).unwrap();
            assert_eq!(m.source, directory.programs().nth(i).unwrap().unwrap());
            assert_eq!(ready.code(i).unwrap().object(), refs[i].object());
            assert!(m.image_bytes <= layout.scratch_bytes);
        }
        let template_map = owner.map_in(memory::Tier::Ram, 0x4000000000, 1 << 20);
        let windows = modelos_core::gpu::entry::DriverWindows {
            shared: 0x5000000000,
            local: 0x5800000000,
        };
        for i in 0..layout.modules {
            let m = ready.module(i).unwrap();
            if m.source.function_only {
                let name = std::str::from_utf8(m.source.entry).unwrap();
                let cubin = modelos_core::gpu::Cubin::parse(payload.module(m.source)).unwrap();
                assert_eq!(ready.resolve(name), Some(refs[i].virtual_address() + cubin.function_offset(name).unwrap() as u64));
                assert_eq!(ready.code(i).unwrap().object(), refs[i].object());
            } else {
                let mut template = vec![0; m.template_bytes];
                let e = ready
                    .entry(i, &mut template, template_map.virtual_address(), &windows)
                    .unwrap();
                assert_eq!(e.source(), m.source);
                assert_eq!(e.code().unwrap().object(), refs[i].object());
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
