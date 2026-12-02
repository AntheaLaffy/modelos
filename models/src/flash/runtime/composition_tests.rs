// SPDX-License-Identifier: MIT
//! The composition layout of the workspace Flash model, and the frame
//! `initialize` and `bind_mapping` entry checks.
extern crate std;
use super::*;
use std::{vec, vec::Vec};

fn with_layout(check: impl FnOnce(&CompositionLayout) + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(move || {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let model = Model::parse(&data).unwrap();
            let graph = Graph::parse(model.architecture(0).unwrap()).unwrap();
            check(&CompositionLayout::new(&model, &graph, 170, 512).unwrap());
        })
        .unwrap()
        .join()
        .unwrap();
}
fn disjoint_inside(spans: &[Span], limit: u64) {
    let mut sorted: Vec<Span> = spans.to_vec();
    sorted.sort_by_key(|s| s.offset);
    let mut end = 0;
    for s in sorted {
        assert_eq!(s.offset % 256, 0, "{s:?} is not 256-byte aligned");
        assert!(s.offset >= end, "{s:?} overlaps the span before it");
        end = s.offset + s.bytes;
    }
    assert!(end <= limit, "spans end at {end} past {limit}");
}

#[test]
fn layout_spans_are_aligned_disjoint_and_inside_their_storage() {
    with_layout(|l| {
        disjoint_inside(&l.device, l.arena_bytes);
        disjoint_inside(&l.host, l.frame.size() as u64);
        assert_eq!(l.frame.size() % l.frame.align(), 0);
        assert!(l.capacity >= l.rows && l.layers > 0 && l.experts > 0 && l.top_k > 0);
        assert_eq!(l.device(DeviceBuffer::QuantizedHidden), l.device[0]);
        assert_eq!(l.host(HostBuffer::StateCounts), l.host[HostBuffer::StateCounts as usize]);
    });
}

#[test]
fn frame_initialize_makes_every_state_counter_fresh() {
    with_layout(|l| {
        let mut cpu = vec![0xaau8; l.frame.size()];
        let frame = unsafe { CompositionFrame::initialize(*l, &mut cpu) }.unwrap();
        let span = l.host(HostBuffer::StateCounts);
        assert_eq!(
            frame.state_counts().len(),
            span.bytes as usize / core::mem::size_of::<modelos_core::memory::access::StateCounter>()
        );
        assert_eq!(frame.state_counts().observations().count(), 0);
        // Bytes outside the counters are zeroed.
        let other = l.host(HostBuffer::RouteIds);
        assert!(cpu_zero(&frame, other));
    });
}
fn cpu_zero(frame: &CompositionFrame<'_>, span: Span) -> bool {
    frame.cpu[span.offset as usize..(span.offset + span.bytes) as usize]
        .iter()
        .all(|b| unsafe { *b.get() } == 0)
}

#[test]
fn the_embedding_stage_reads_the_prompt_token_table() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            use modelos_core::model::graph::Operand;
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let model = Model::parse(&data).unwrap();
            let graph = Graph::parse(model.architecture(0).unwrap()).unwrap();
            let stage = (0..graph.stages())
                .map(|i| graph.stage(i).unwrap())
                .find(|s| graph.name(s.op).unwrap() == "embedding")
                .expect("the prompt pass embeds its tokens");
            assert_eq!(
                stage.operands[2],
                Operand::live(crate::flash::vocabulary::PROMPT_TOKENS)
            );
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn the_prelude_span_holds_the_copy_list_flag_and_move() {
    with_layout(|l| {
        let span = l.host(HostBuffer::Prelude);
        assert!(span.bytes >= core::mem::size_of::<super::super::prompt::PreludeCopies>() as u64);
        assert_eq!(span.offset % core::mem::align_of::<super::super::prompt::PreludeCopies>() as u64, 0);
    });
}

#[test]
fn shared_copy_commands_hold_the_full_state_prelude_and_its_release() {
    with_layout(|l| {
        use modelos_core::gpu::dma::{self, DmaCopy};
        let count = crate::flash::runtime::MAX_COPIES;
        let span = l.host(HostBuffer::CopyCommands);
        let mut storage = vec![0xdeadbeefu32; span.bytes as usize / 4];
        let end = storage.len() - 1;
        let words = dma::encode_batch(
            (0..count).map(|i| DmaCopy {
                source: 0x100000 + i as u64 * 4096,
                destination: 0x200000 + i as u64 * 4096,
                release: 0x300000,
                bytes: 4096,
                value: 1,
            }),
            false,
            &mut storage[..end],
        ).unwrap();
        assert_eq!(words, dma::batch_words(count).unwrap());
        assert_eq!(storage[(count - 1) * 11 + 6], 0x200000 + (count as u32 - 1) * 4096);
        assert_eq!(storage[words - 3], 1);
        assert_eq!(storage[end], 0xdeadbeef);
    });
}

#[path = "../../../../tests/support/gpu_program.rs"]
mod support;

#[test]
fn operand_publication_replaces_pool_aliases_and_keeps_the_base_without_deduplication() {
    with_layout(|layout| {
        use modelos_core::memory::{Kind, Range, Tier};
        use std::alloc::{alloc_zeroed, dealloc, Layout};
        let data = crate::flash::runtime::tests::physical_parts().unwrap();
        let model = Model::parse(&data).unwrap();
        let graph = Graph::parse(model.architecture(0).unwrap()).unwrap();
        let allocation = Layout::from_size_align(layout.frame.size().next_multiple_of(4096), 4096).unwrap();
        let cpu = unsafe { alloc_zeroed(allocation) };
        assert!(!cpu.is_null());
        let mut owner = support::Owner::new();
        let physical = Range { address: cpu as u64, bytes: allocation.size() as u64 };
        owner.memory.add_range(Tier::Ram, physical).unwrap();
        let object = owner.memory.import(Kind::Program, Tier::Ram, physical).unwrap();
        let host = owner.map_object(object, 0xd700000000);
        let arena = owner.map(0xd800000000, layout.arena_bytes);
        let pool = owner.map(0xd900000000, 4096);
        let mut frame = unsafe { CompositionFrame::initialize(*layout,
            core::slice::from_raw_parts_mut(cpu, layout.frame.size())) }.unwrap();
        unsafe { frame.bind_mapping(MappedRange::new(&host, 0, layout.frame.size() as u64)) };
        let composition = frame.finish(graph, MappedRange::new(&arena, 0, layout.arena_bytes)).unwrap();
        // Code keeps one Mapping reference for each admitted entry, even when
        // several entries use the same ELF module and Mapping owner.
        let mut programs = Vec::new();
        for index in 0..model.prompt().kernels() {
            if let Some(binding) = model.kernel_binding(index).unwrap() {
                if !programs.contains(&binding) { programs.push(binding); }
            }
        }
        let (printf, asm) = model.prompt().symbol_modules();
        for (module, name) in [(printf, "vprintf"), (printf, "__assertfail"), (asm, "__cuda_syscall_asmFuncs")] {
            programs.push(model.import_binding(module, name).unwrap());
        }
        assert!(programs.len() > model.prompt().modules() as usize);
        let retained = programs.len()
            + model.image().program_aliases() as usize
            + model.image().tensors.maps() as usize
            + model.image().controls().maps() as usize
            + modelos_core::model::activation::CODE_STAGING_MAPS
            + modelos_core::model::activation::RESOURCE_MAPPINGS
            + modelos_core::model::activation::ACCEPTANCE_MAPS;
        let mut base = vec![&host; retained];
        base.push(&arena);
        let capacity = layout.host(HostBuffer::OperandMappings).bytes as usize / core::mem::size_of::<&Mapping>();
        // Refuse to exercise an undersized raw-pointer buffer in this test.
        assert!(capacity >= base.len() + 2, "{capacity} mapping cells for {} admitted references", base.len() + 2);
        unsafe { composition.publish_mappings(&base, &[]) };
        let address = composition.operand_mappings().as_ptr();
        assert_eq!(composition.operand_mappings().len(), base.len());
        let full_pool = vec![&pool; modelos_core::model::MAX_CACHE_CHUNKS + modelos_core::memory::tier::POOL_CHUNKS];
        assert!(capacity >= base.len() + full_pool.len());
        // Growth, a repeated alias, shrink and another publication reuse the
        // same charged storage. Removed pool aliases stop resolving.
        for extra in [&full_pool[..], &[&pool, &arena][..], &[][..], &[&pool][..]] {
            unsafe { composition.publish_mappings(&base, extra) };
            let mappings = composition.operand_mappings();
            assert_eq!(mappings.as_ptr(), address);
            assert_eq!(mappings.len(), base.len() + extra.len());
            for (&actual, &expected) in mappings.iter().zip(base.iter().chain(extra)) {
                assert!(core::ptr::eq(actual, expected));
            }
            assert_eq!(modelos_core::image::retained_range(mappings, pool.virtual_address(), 4).is_ok(), !extra.is_empty());
        }
        drop(composition);
        owner.retire(pool); owner.retire(arena); owner.retire(host);
        unsafe { dealloc(cpu, allocation) };
    });
}
