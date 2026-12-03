// SPDX-License-Identifier: MIT
//! Original Flash modules in the shared host MMU fixture. Uploads are
//! emulated; relocation and entry admission use the production libraries.
extern crate std;
use self::std::{vec, vec::Vec};
use super::{flash, Owner};
use flash::program::{Entry, Function};
use modelos_core::gpu::{self, entry::DriverWindows, page_tables::Mapping};
pub struct Modules {
    pub modules: Vec<u32>,
    pub code: Vec<Mapping>,
    pub indices: Vec<u32>,
    pub templates: Vec<Vec<u8>>,
    pub max_local: u32,
}
pub fn modules(model: &flash::Model<'_>, owner: &mut Owner) -> Modules {
    modules_with(model, owner, &[])
}
/// Explicit original entries a new graph slice needs, admitted by the same
/// production module/Entry path as the existing prompt fixtures.
pub fn modules_with(model: &flash::Model<'_>, owner: &mut Owner, extra: &[u32]) -> Modules {
    let prompt = model.prompt();
    let mut indices = vec![
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40,
        41, 42, 43, 44, 45, 46, 47, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71,
    ];
    indices.extend([20, 22, 23, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57]);
    indices.extend([0, 18, 19, 25, 26, 27, 28, 29, 30]);
    indices.extend_from_slice(extra);
    for key in [
        flash::native_qsa::norm_rope_key(true), flash::native_qsa::index_append_key(true),
        flash::native_qsa::kv_append_key(true), flash::native_qsa::SNAPSHOT_KEY,
    ] {
        indices.push((0..prompt.kernels()).find(|&i| prompt.kernel(i).unwrap().is_some_and(|e| e.name.contains(key))).expect("prompt row-table entry"));
    }
    let mut types: Vec<_> = (0..model.experts().layers())
        .flat_map(|layer| {
            let format = model.experts().format(layer).unwrap();
            [format.gu_type, format.down_type]
        })
        .collect();
    if prompt.weights().draft_options().is_some() {
        types.push(8);
        for key in [
            flash::prelude::NATIVE_EMBEDDING,
            flash::prelude::BROADCAST_STREAMS,
            flash::mtp::IOTA,
            flash::mtp::ADD_STREAMS,
            flash::mtp::GROUPED_NORM,
        ] {
            indices.push(
                (0..prompt.kernels())
                    .find(|&i| {
                        prompt
                            .kernel(i)
                            .unwrap()
                            .is_some_and(|e| e.name.ends_with(key))
                    })
                    .expect("original E-9 entry"),
            );
        }
    }
    for i in 0..prompt.mmq_rows() {
        let m = prompt.mmq(i).unwrap();
        if types.contains(&m.kind) {
            indices.extend([m.kernel, m.fixup]);
            indices.extend(prompt.quantize(m.layout).unwrap().into_iter().flatten());
        }
    }
    indices.sort();
    indices.dedup();
    let (a, b) = prompt.symbol_modules();
    let mut modules = vec![a, b];
    for &i in &indices {
        modules.push(prompt.kernel(i).unwrap().unwrap().module);
    }
    modules.sort();
    modules.dedup();
    let mut code = Vec::new();
    let mut va = 0x2000000000;
    for &module in &modules {
        let cubin = gpu::Cubin::parse(prompt.module(module).unwrap()).unwrap();
        let m = owner.map(va, cubin.image_bytes().unwrap() as u64);
        va += (m.bytes() + ((2 << 20) - 1)) & !((2 << 20) - 1);
        code.push(m);
    }
    let map = |module| &code[modules.iter().position(|&n| n == module).unwrap()];
    let mut targets = Vec::new();
    for (module, name) in [
        (a, "vprintf"),
        (a, "__assertfail"),
        (b, "__cuda_syscall_asmFuncs"),
    ] {
        let cubin = gpu::Cubin::parse(prompt.module(module).unwrap()).unwrap();
        targets.push((
            name,
            map(module).virtual_address() + cubin.function_offset(name).unwrap() as u64,
        ));
    }
    for (&module, m) in modules.iter().zip(&code) {
        let cubin = gpu::Cubin::parse(prompt.module(module).unwrap()).unwrap();
        let mut uploaded = vec![0; cubin.image_bytes().unwrap()];
        cubin
            .load_with(&mut uploaded, m.virtual_address(), |name| {
                targets.iter().find(|(n, _)| *n == name).map(|(_, va)| *va)
            })
            .unwrap_or_else(|e| panic!("actual Flash module{module}: {e:?}"));
    }
    let mut templates = Vec::new();
    let mut max_local = 16;
    for &i in &indices {
        let e = prompt.kernel(i).unwrap().unwrap();
        let p = gpu::entry::requirements(
            gpu::Cubin::parse(prompt.module(e.module).unwrap()).unwrap(),
            e.name,
        )
        .unwrap();
        max_local = max_local.max(p.local_bytes.div_ceil(16) * 16);
        templates.push(vec![0; p.constant0_bytes]);
    }
    Modules {
        modules,
        code,
        indices,
        templates,
        max_local,
    }
}
pub fn register<'a, 'image: 'a>(
    model: &'a flash::Model<'image>,
    indices: &[u32],
    modules: &[u32],
    code: &'a [Mapping],
    templates: &'a mut [Vec<u8>],
    frame: u64,
    windows: &DriverWindows,
) -> (Vec<Entry<'a>>, Vec<Function<'a>>) {
    register_payload(
        model,
        indices,
        modules,
        code,
        templates,
        frame,
        windows,
        model.payload().unwrap(),
    )
}
/// The same original ELF admission over a materialized cold catalogue in
/// host memory. This is a compiler fixture, not an installed Image receipt.
pub fn register_payload<'a, 'image: 'a>(
    model: &'a flash::Model<'image>,
    indices: &[u32],
    modules: &[u32],
    code: &'a [Mapping],
    templates: &'a mut [Vec<u8>],
    frame: u64,
    windows: &DriverWindows,
    payload: modelos_core::image::ProgramPayload<'a>,
) -> (Vec<Entry<'a>>, Vec<Function<'a>>) {
    let prompt = model.prompt();
    let (a, b) = prompt.symbol_modules();
    let map = |module| &code[modules.iter().position(|&n| n == module).unwrap()];
    let functions: Vec<_> = [
        (a, "vprintf"),
        (a, "__assertfail"),
        (b, "__cuda_syscall_asmFuncs"),
    ]
    .iter()
    .map(|&(module, name)| {
        unsafe {
            Function::after_module_upload(
                model.import_binding(module, name).unwrap(),
                payload,
                map(module),
            )
        }
        .unwrap()
    })
    .collect();
    let entries: Vec<_> = indices
        .iter()
        .zip(templates.iter_mut())
        .map(|(&i, t)| {
            let e = prompt.kernel(i).unwrap().unwrap();
            unsafe {
                Entry::after_module_upload(
                    model.kernel_binding(i).unwrap().unwrap(),
                    payload,
                    map(e.module),
                    t,
                    frame,
                    windows,
                )
            }
            .unwrap()
        })
        .collect();
    (entries, functions)
}

pub fn with_all(model: &flash::Model<'_>, check: impl FnOnce(flash::program::Registry<'_>)) {
    let mut owner = Owner::new();
    let extra: Vec<_> = (0..model.prompt().kernels()).filter(|&i| model.prompt().kernel(i).unwrap().is_some()).collect();
    let Modules { modules, code, indices, mut templates, .. } = modules_with(model, &mut owner, &extra);
    let mut data = Vec::new();
    for i in 0..model.prompt().modules() {
        let span = model.prompt().module_source(i).unwrap();
        data.resize(data.len().max((span.offset + span.bytes) as usize), 0);
        data[span.offset as usize..(span.offset + span.bytes) as usize].copy_from_slice(model.prompt().module(i).unwrap());
    }
    let payload = modelos_core::image::ProgramPayload::new(modelos_core::image::FileRange {
        offset: model.image().prompt_offset(), bytes: data.len() as u64,
    }, &data).unwrap();
    let (entries, functions) = register_payload(model, &indices, &modules, &code, &mut templates, 0x4000000000,
        &DriverWindows { shared: 0x5000000000, local: 0x5800000000 }, payload);
    check(flash::program::Registry { entries: &entries, functions: &functions });
    drop((entries, functions));
    for mapping in code { owner.retire(mapping); }
}
