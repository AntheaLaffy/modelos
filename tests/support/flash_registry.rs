// SPDX-License-Identifier: MIT
//! Original Flash modules in the shared host MMU fixture. Uploads are
//! emulated; relocation and entry admission use the production libraries.
extern crate std;
use self::std::{vec, vec::Vec};
use super::{flash, Owner};
use flash::program::Entry;
use modelos_core::gpu::{self, entry::DriverWindows, page_tables::Mapping};
pub struct Modules {
    pub modules: Vec<u32>,
    pub code: Vec<Mapping>,
    pub indices: Vec<u32>,
    pub templates: Vec<Vec<u8>>,
    pub max_local: u32,
}
/// Admit every original entry once, in the published Registry order.
pub fn modules(model: &flash::Model<'_>, owner: &mut Owner) -> Modules {
    let prompt = model.prompt();
    let mut indices: Vec<_> = (0..prompt.kernels()).filter(|&i| prompt.kernel(i).unwrap().is_some()).collect();
    indices.sort_by_key(|&i| prompt.program_ordinal(i));
    indices.dedup_by_key(|i| prompt.program_ordinal(*i));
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
        let p = { let c = gpu::Cubin::parse(prompt.module(e.module).unwrap()).unwrap(); gpu::entry::requirements(c, c.kernel(e.name).unwrap(), c.image_bytes().unwrap()) }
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
) -> Vec<Entry<'a>> {
    register_payload(
        model,
        indices,
        modules,
        code,
        templates,
        frame,
        windows,
        model.image().program_payload(),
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
) -> Vec<Entry<'a>> {
    let prompt = model.prompt();
    let map = |module| &code[modules.iter().position(|&n| n == module).unwrap()];
    let entries: Vec<_> = indices
        .iter()
        .zip(templates.iter_mut())
        .map(|(&i, t)| {
            let e = prompt.kernel(i).unwrap().unwrap();
            unsafe {
                Entry::after_module_upload(&super::support::module_info(model.graph_program(e.module, false, e.name.as_bytes()).unwrap(), payload), map(e.module), t, frame, windows)
            }
            .unwrap()
        })
        .collect();
    entries
}

pub fn with_all(model: &flash::Model<'_>, check: impl FnOnce(flash::program::Registry<'_>)) {
    let mut owner = Owner::new();
    let Modules { modules, code, indices, mut templates, .. } = modules(model, &mut owner);
    let mut data = Vec::new();
    let count: u32 = unsafe { modelos_core::image::record(model.image().part(modelos_core::image::Part::Prompt).unwrap().unwrap(), 24) }.unwrap();
    for i in 0..count {
        let span = model.prompt().module_source(i).unwrap();
        data.resize(data.len().max((span.offset + span.bytes) as usize), 0);
        data[span.offset as usize..(span.offset + span.bytes) as usize].copy_from_slice(model.prompt().module(i).unwrap());
    }
    let payload = modelos_core::image::ProgramPayload::new(modelos_core::image::FileRange {
        offset: model.image().prompt_offset(), bytes: data.len() as u64,
    }, &data);
    let entries = register_payload(model, &indices, &modules, &code, &mut templates, 0x4000000000,
        &DriverWindows { shared: 0x5000000000, local: 0x5800000000 }, payload);
    check(flash::program::Registry { entries: &entries });
    drop(entries);
    for mapping in code { owner.retire(mapping); }
}
