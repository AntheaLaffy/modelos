// SPDX-License-Identifier: MIT
//! The runtime's one module relocation path, with a CPU substitute for BAR1.
use super::support::Owner;
use modelos_core::image::modules::upload::{Layout, Uploaded};

pub fn upload<'a, 'image>(
    _: &mut Owner,
    programs: modelos_core::image::Programs<'image>,
    payload: modelos_core::image::ProgramPayload<'image>,
    code: &'a [&'a modelos_core::gpu::page_tables::Mapping],
) -> Uploaded<'a, 'image> {
    let layout = Layout::for_image(&programs, payload).unwrap();
    let mut scratch = vec![0; layout.scratch_bytes];
    let mut writes = 0;
    let uploaded = unsafe {
        Uploaded::load(
            programs,
            payload,
            code,
            layout,
            &mut scratch,
            |mapping, bytes| {
                assert!(bytes.len() as u64 <= mapping.bytes());
                assert!(!bytes.is_empty());
                writes += 1;
                Ok(())
            },
        )
    }
    .unwrap();
    assert_eq!(
        writes,
        (0..layout.modules)
            .filter(|&i| modelos_core::image::modules::upload::owner(&programs, i).unwrap() == i)
            .count()
    );
    let mut templates = 0usize;
    for i in 0..layout.modules {
        let info = uploaded.module(i).unwrap();
        if !info.source.function_only {
            templates = templates.next_multiple_of(256) + info.template_bytes;
        }
    }
    assert_eq!(uploaded.layout().template_bytes, templates);
    uploaded
}
