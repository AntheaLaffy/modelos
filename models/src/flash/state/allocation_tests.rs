// SPDX-License-Identifier: MIT
//! Actual Objects/MMU/Bank/CopyPlan ownership; no emulated tensor arithmetic.
extern crate std;
use super::*;
use modelos_core::{
    gpu::page_tables::Mapping,
    image::{BankBinding, Directory, Graphs, Part, ProgramContext},
    memory::{
        state::transfer::{CopyPlan, Direction},
        Kind, Range, Tier,
    },
    model::{Factory as _, Model as _},
};
use std::{
    alloc::{alloc, dealloc},
    boxed::Box,
    string::ToString,
    vec,
};
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;
fn full(mapping: &Mapping) -> MappedRange<'_> {
    MappedRange::new(mapping, 0, mapping.bytes()).unwrap()
}

fn no_mtp_declaration(g: WeightGeometry, cache_blob: u64) -> std::vec::Vec<u8> {
    let declared = serde_json::json!({"n":g.n,"hc":g.hc,"layers":g.layers,"experts":g.experts,"top_k":g.top_k,
        "heads":g.heads,"kv_heads":g.kv_heads,"head_dim":g.head_dim,"rope_dims":g.rope_dims,
        "idx_heads":g.idx_heads,"idx_dim":g.idx_dim,"idx_top_k":g.idx_top_k});
    let declaration=std::process::Command::new("python3")
        .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap())
        .arg("-c").arg("import json,sys; from models.flash.live import native; sys.stdout.buffer.write(native(json.loads(sys.argv[1]),['--max-context','8192'],cache_blob=int(sys.argv[2])))")
        .arg(declared.to_string()).arg(cache_blob.to_string()).output().unwrap();
    assert!(
        declaration.status.success(),
        "{}",
        std::string::String::from_utf8_lossy(&declaration.stderr)
    );
    declaration.stdout
}

/// The Flash activation context over `input` with its graphs taken away,
/// so its activation hooks take the native state path; `graphs` holds the
/// one ProgramContext `original` captured.
fn native_context<'a>(
    input: &'a [u8],
    original: &Model<'_>,
    graphs: &'a mut std::vec::Vec<u8>,
) -> Box<crate::activation::FlashContext<'a>> {
    let directory = Directory::parse(input).unwrap();
    let mut storage = Box::<crate::activation::FlashContext<'a>>::new_uninit();
    let factory = &crate::activation::FACTORY;
    let layout = factory.graph_layout(&directory).unwrap();
    unsafe {
        let _ = factory
            .bind_graph(
                &directory,
                core::slice::from_raw_parts_mut(storage.as_mut_ptr().cast(), layout.size()),
            )
            .unwrap();
    }
    let mut context = unsafe { storage.assume_init() };
    *graphs = vec![0u8; 16 + size_of::<ProgramContext>()];
    let end = graphs.len() as u32;
    graphs[4..8].copy_from_slice(&end.to_le_bytes());
    graphs[8..12].copy_from_slice(&16u32.to_le_bytes());
    let original_context = original.image().graphs.context().unwrap();
    unsafe {
        core::ptr::copy_nonoverlapping(
            core::ptr::from_ref(&original_context).cast(),
            graphs.as_mut_ptr().add(16),
            size_of::<ProgramContext>(),
        );
    }
    let graphs: &'a [u8] = graphs;
    context.model.image.graphs = Graphs::parse(graphs, 0).unwrap();
    context
}

#[test]
fn a_kv_in_several_extents_initializes_and_maps_across_every_extent() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            let input = crate::flash::runtime::tests::physical_parts().unwrap();
            let original = Model::parse(&input).unwrap();
            let mut graphs = std::vec::Vec::new();
            let mut context = native_context(&input, &original, &mut graphs);
            let layout = StateLayout::for_model(&context.model).unwrap();
            let device = layout.device.size() as u64;
            let pointer = unsafe { alloc(layout.metadata) };
            assert!(!pointer.is_null());
            let mut owner = support::Owner::new();
            let physical = Range {
                address: pointer as u64,
                bytes: layout.metadata.size() as u64,
            };
            owner.memory.add_range(Tier::Ram, physical).unwrap();
            let id = owner
                .memory
                .import(Kind::Program, Tier::Ram, physical)
                .unwrap();
            let source = owner.map_object(id, 0xe100000000);
            let destination = owner.map(0xe200000000, layout.metadata.size() as u64);
            // VRAM free only between other Objects: the KV in three extents,
            // none physically after the one before it, mapped back to back
            // in one VA range from 0xe300000000 (`Space::reserve_run`).
            let piece = (device / 3) & !((2 << 20) - 1);
            assert!(piece >= 2 << 20);
            let mut extents = vec![];
            for bytes in [piece, piece, device - 2 * piece] {
                extents.push(
                    owner
                        .memory
                        .allocate(Kind::KvBlock, Tier::Vram, bytes, 2 << 20)
                        .unwrap(),
                );
                owner
                    .memory
                    .allocate(Kind::Tensor, Tier::Vram, 2 << 20, 2 << 20)
                    .unwrap();
            }
            let first = owner.memory.get(extents[0]).unwrap();
            let second = owner.memory.get(extents[1]).unwrap();
            assert_ne!(
                first.location.address + first.bytes,
                second.location.address
            );
            let mut va = 0xe300000000;
            let mut maps = vec![];
            for &extent in &extents {
                let mapping = owner.map_object(extent, va);
                va += mapping.bytes();
                maps.push(mapping);
            }
            let more = [&maps[1], &maps[2]];
            let kv = MappedRange::over(&maps[0], &more, 0, device).unwrap();
            // The first extent's Mapping alone holds a third of it.
            assert!(MappedRange::new(&maps[0], 0, device).is_err());
            let cpu = unsafe {
                core::slice::from_raw_parts(
                    pointer.cast::<UnsafeCell<u8>>(),
                    layout.metadata.size(),
                )
            };
            assert!(unsafe { context.initialize_metadata(None, full(&destination), kv) }.is_err());
            unsafe { context.initialize_metadata(Some((full(&source), cpu)), full(&destination), kv) }
                .unwrap();
            // Its banks bind over the Mappings as Resources::mappings lists
            // them: the first extent among the roles, the others after them.
            let live = [&maps[0], &destination, &source, &maps[1], &maps[2]];
            let seams = [maps[1].virtual_address(), maps[2].virtual_address()];
            let space = layout.running_space().unwrap();
            let snapshot = owner.map_in(Tier::Ram, 0xe400000000, space.1);
            let mut crossed = 0;
            for selected in 0..layout.banks {
                let schema = context.model.slot_schema(selected).unwrap();
                let bank = unsafe { BankBinding::after_activation(schema, &live) }.unwrap();
                let state = schema.range(0).unwrap();
                for seam in seams {
                    if seam <= state.selected || seam >= state.selected + state.bytes {
                        continue;
                    }
                    // A state operand across the seam reads both extents.
                    let canonical = state.canonical + (seam - state.selected) - 4096;
                    let operand = context.model.bank_operand(&bank, canonical, 8192).unwrap();
                    assert_eq!((operand.address(), operand.bytes()), (seam - 4096, 8192));
                    assert_eq!(
                        operand.mapping().virtual_address() + operand.mapping().bytes(),
                        seam
                    );
                    assert_eq!(operand.more().len(), 1);
                    assert_eq!(operand.more()[0].virtual_address(), seam);
                    crossed += 1;
                }
                if state.selected + state.bytes > seams[0] {
                    // Without the other extents' Mappings it does not bind.
                    assert!(unsafe { BankBinding::after_activation(schema, &live[..3]) }.is_err());
                }
                // The running state's Save plan resolves through the extents.
                let mut regions = vec![super::super::Region::default(); space.0 as usize];
                let plan = context
                    .model
                    .conversation_copy(
                        13,
                        &bank,
                        &mut regions,
                        &live,
                        full(&snapshot),
                        Direction::Save,
                    )
                    .unwrap();
                assert_eq!(plan.copy_count(), space.0 as usize);
            }
            assert!(crossed > 0);
            unsafe { context.retire() };
            assert!(context.model.native_state().is_none());
            drop(context);
            owner.retire(snapshot);
            for mapping in maps {
                owner.retire(mapping);
            }
            owner.retire(destination);
            owner.retire(source);
            unsafe { dealloc(pointer, layout.metadata) };
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn configured_state_uses_charged_objects_and_common_bank_transfers() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            let input = crate::flash::runtime::tests::physical_parts().unwrap();
            let original = Model::parse(&input).unwrap();
            let geometry = original.prompt().weights().geometry().unwrap();
            let block = original.live().shape[6] as u32;
            let page = original.live().shape[8] as u32;
            let declaration = no_mtp_declaration(geometry, original.live().plan.cache_blob);
            for (context, banks, draft) in [
                (19, 2, true),
                (19, 2, false),
                (8192, 1, true),
                (8192, 1, false),
                (262144, 1, true),
            ] {
                let enabled = StateLayout::new(geometry, context, banks, block, page).unwrap();
                let layout =
                    StateLayout::new_with_draft(geometry, context, banks, block, page, draft)
                        .unwrap();
                assert_eq!(
                    layout.running_space().unwrap(),
                    enabled.running_space().unwrap()
                );
                assert_eq!(layout.main_pool.layout, enabled.main_pool.layout);
                if !draft {
                    assert!(layout.device.size() < enabled.device.size());
                    assert!(layout.metadata.size() <= enabled.metadata.size());
                    assert_eq!(
                        layout.access_count().unwrap() + 5,
                        enabled.access_count().unwrap()
                    );
                }
                let pointer = unsafe { alloc(layout.metadata) };
                assert!(!pointer.is_null());
                unsafe { pointer.write(0xa7) };
                let mut owner = support::Owner::new();
                let physical = Range {
                    address: pointer as u64,
                    bytes: layout.metadata.size() as u64,
                };
                owner.memory.add_range(Tier::Ram, physical).unwrap();
                let id = owner
                    .memory
                    .import(Kind::Program, Tier::Ram, physical)
                    .unwrap();
                let source = owner.map_object(id, 0xe100000000);
                let destination = owner.map(0xe200000000, layout.metadata.size() as u64);
                let kv_id = owner
                    .memory
                    .allocate(
                        Kind::KvBlock,
                        Tier::Vram,
                        layout.device.size() as u64,
                        2 << 20,
                    )
                    .unwrap();
                let kv = owner.map_object(kv_id, 0xe300000000);
                let cpu = unsafe {
                    core::slice::from_raw_parts(
                        pointer.cast::<UnsafeCell<u8>>(),
                        layout.metadata.size(),
                    )
                };
                let short = MappedRange::new(&source, 0, source.bytes() - 1).unwrap();
                assert!(unsafe { layout.bind(short, cpu, full(&destination), full(&kv)) }.is_err());
                assert_eq!(
                    unsafe { pointer.read() },
                    0xa7,
                    "rejected storage was not initialized"
                );
                let state =
                    unsafe { layout.bind(full(&source), cpu, full(&destination), full(&kv)) }
                        .unwrap();
                let main = super::super::qsa_layer(state.schema(), 0).unwrap();
                assert_eq!(
                    (
                        main.context,
                        main.pool.logical_pages,
                        main.pool.physical_slots
                    ),
                    (
                        u64::from(context),
                        context.div_ceil(page),
                        context.div_ceil(page)
                    )
                );
                let draft_pool = super::super::draft_pool(state.schema());
                assert_eq!(draft_pool.is_ok(), draft);
                if let Ok(pool) = draft_pool {
                    assert_eq!(pool.logical_pages, main.pool.logical_pages);
                    assert_eq!(pool.pooled, 0);
                }
                let positional_count = layout.qsa + u32::from(draft);
                for layer in 0..positional_count {
                    let q = if layer == layout.qsa {
                        super::super::draft_pool(state.schema()).unwrap()
                    } else {
                        super::super::qsa_layer(state.schema(), layer).unwrap().pool
                    };
                    for index in 0..q.logical_pages {
                        assert_eq!(unsafe { *q.page_table.add(index as usize) }, index as i32);
                    }
                }
                assert_eq!(
                    super::super::access_region_count(state.schema()).unwrap(),
                    layout.access_count().unwrap()
                );
                let space = layout.running_space().unwrap();
                assert_eq!(
                    super::super::running_regions(state.schema(), 0, &mut []).unwrap(),
                    space
                );
                let maps = [&kv, &destination, &source];
                let snapshot = owner.map_in(Tier::Ram, 0xe400000000, space.1);
                // The same canonical schema decoder sizes positional saves
                // and table readback, without a phantom pool when MTP is off.
                let tokens = u64::from(context.min(13));
                let full_space = super::super::schema_workspace(state.schema(), 0, tokens).unwrap();
                assert_eq!(full_space.map_capacity, positional_count);
                let mut scratch = vec![
                    unsafe { core::mem::zeroed::<super::super::Q8>() };
                    positional_count as usize
                ];
                let mut bound = core::mem::MaybeUninit::<super::super::Layout>::uninit();
                unsafe {
                    super::super::schema_bind(
                        state.schema().as_ptr(),
                        state.schema().len() as u64,
                        scratch.as_mut_ptr(),
                        positional_count,
                        bound.as_mut_ptr(),
                    )
                }
                .unwrap();
                let bound = unsafe { bound.assume_init() };
                // The old running-only form still cannot claim a nonzero
                // positional checkpoint; optional MTP does not change it.
                let mut running_only = bound;
                running_only.running.qsa_layers = 0;
                running_only.positional = core::ptr::null();
                running_only.positional_count = 0;
                let (mut invalid_count, mut invalid_bytes) = (0, 0);
                assert!(unsafe {
                    super::super::state_plan(
                        &running_only,
                        1,
                        core::ptr::null_mut(),
                        0,
                        &mut invalid_count,
                        &mut invalid_bytes,
                    )
                }
                .is_err());
                let mut map_regions =
                    vec![super::super::Region::default(); positional_count as usize];
                let (mut count, mut bytes) = (0, 0);
                unsafe {
                    super::super::map_plan(
                        &bound,
                        map_regions.as_mut_ptr(),
                        positional_count,
                        &mut count,
                        &mut bytes,
                    )
                }
                .unwrap();
                assert_eq!((count, bytes), (positional_count, layout.map_bytes as u64));
                assert!(map_regions.iter().all(|r| r.layer < positional_count));
                let mut full_regions =
                    vec![super::super::Region::default(); full_space.region_capacity as usize];
                unsafe {
                    super::super::state_plan(
                        &bound,
                        tokens,
                        full_regions.as_mut_ptr(),
                        full_regions.len() as u32,
                        &mut count,
                        &mut bytes,
                    )
                }
                .unwrap();
                full_regions.truncate(count as usize);
                assert_eq!(bytes, full_space.payload_bytes);
                assert_eq!(full_regions.iter().any(|r| r.layer == layout.qsa), draft);
                let full_snapshot = owner.map_in(Tier::Ram, 0xe600000000, bytes);
                for selected in 0..banks {
                    let schema = state.bank(selected).unwrap();
                    let bank = unsafe { BankBinding::after_activation(schema, &maps) }.unwrap();
                    let range = bank.range(main.pool.key, 1).unwrap();
                    assert_eq!(range.object(), kv_id);
                    assert_eq!(
                        range.address(),
                        main.pool.key + u64::from(selected) * layout.bank_bytes as u64
                    );
                    assert_eq!(
                        bank.range(
                            main.pool.page_table_va,
                            u64::from(main.pool.logical_pages) * 4
                        )
                        .unwrap()
                        .object(),
                        destination.object()
                    );
                    let mut copies = vec![(9, 9, 9); state.reset_copy_count()];
                    let n = state.reset_copies(selected, &mut copies).unwrap();
                    assert!(state.reset_copies(selected, &mut copies[..n - 1]).is_err());
                    if context == 262144 {
                        assert!(n > crate::flash::runtime::MAX_COPIES);
                        assert!(state.reset_copies(selected, &mut copies[..512]).is_err());
                    }
                    let mut first = 0;
                    while first < n {
                        let mut chunk = [(9, 9, 9); 17];
                        let copied = state
                            .reset_copies_from(selected, first, &mut chunk)
                            .unwrap();
                        assert!(copied > 0);
                        assert_eq!(&chunk[..copied], &copies[first..first + copied]);
                        assert!(chunk[copied..].iter().all(|copy| *copy == (9, 9, 9)));
                        first += copied;
                    }
                    assert_eq!(state.reset_copies_from(selected, n, &mut []).unwrap(), 0);
                    assert_eq!(
                        state.reset_copies_from(selected, n + 1, &mut []),
                        Err(Error::Invalid)
                    );
                    assert_eq!(
                        state.reset_copies_from(selected, 0, &mut []),
                        Err(Error::Capacity)
                    );
                    assert!(copies[..n - 1]
                        .iter()
                        .all(|copy| copy.0 == source.virtual_address() + layout.zero.at as u64));
                    assert_eq!(copies[n - 1].2, layout.map_bytes as u64);
                    let zero = unsafe {
                        core::slice::from_raw_parts(pointer.add(layout.zero.at), layout.zero.bytes)
                    };
                    assert!(zero.iter().all(|&byte| byte == 0));
                    let mut regions = vec![super::super::Region::default(); space.0 as usize];
                    super::super::running_regions(
                        state.schema(),
                        u64::from(context.min(13)),
                        &mut regions,
                    )
                    .unwrap();
                    bank.project(&mut regions).unwrap();
                    let plan =
                        CopyPlan::new(&regions, &maps, full(&snapshot), Direction::Save).unwrap();
                    assert_eq!(plan.copy_count(), space.0 as usize);
                    assert!(regions.iter().all(|region| region.address
                        >= kv.virtual_address() + u64::from(selected) * layout.bank_bytes as u64));
                    let mut positional = full_regions.clone();
                    bank.project(&mut positional).unwrap();
                    for direction in [Direction::Save, Direction::Restore] {
                        let plan =
                            CopyPlan::new(&positional, &maps, full(&full_snapshot), direction)
                                .unwrap();
                        assert!(plan.copy_count() >= positional.len());
                    }
                }
                // Exercise the actual activation metadata hook at the Image's
                // declared context. Its old captured state has no Mapping here.
                if context == 8192 {
                    let mut graphs = std::vec::Vec::new();
                    let mut context = native_context(&input, &original, &mut graphs);
                    if !draft {
                        context.model.live = crate::flash::Live::parse(&declaration).unwrap();
                        context.model.slot_data = &declaration;
                    }
                    assert_eq!(context.model.composed_draft_declared().unwrap(), draft);
                    let requested = context.state_layout().unwrap();
                    assert_eq!(requested.kv_bytes, layout.device.size() as u64);
                    assert_eq!(requested.metadata_bytes, layout.metadata.size() as u64);
                    assert_eq!(requested.metadata_source_bytes, requested.metadata_bytes);
                    unsafe {
                        context.initialize_metadata(
                            Some((full(&source), cpu)),
                            full(&destination),
                            full(&kv),
                        )
                    }
                    .unwrap();
                    assert!(unsafe {
                        context.initialize_metadata(
                            Some((full(&source), cpu)),
                            full(&destination),
                            full(&kv),
                        )
                    }
                    .is_err());
                    let raw = context.model.state().unwrap();
                    assert_eq!(super::super::draft_pool(raw).is_ok(), draft);
                    assert_ne!(
                        raw.as_ptr(),
                        original
                            .image()
                            .part(Part::State)
                            .unwrap()
                            .unwrap()
                            .as_ptr()
                    );
                    let active = super::super::qsa_layer(raw, 0).unwrap();
                    assert_eq!(active.pool.key, main.pool.key);
                    let selected = context.model.slot_schema(0).unwrap();
                    let bank = unsafe { BankBinding::after_activation(selected, &maps) }.unwrap();
                    let mut regions = vec![super::super::Region::default(); space.0 as usize];
                    let plan = context
                        .model
                        .conversation_copy(
                            13,
                            &bank,
                            &mut regions,
                            &maps,
                            full(&snapshot),
                            Direction::Save,
                        )
                        .unwrap();
                    assert_eq!(plan.copy_count(), space.0 as usize);
                    let mut descriptors: std::vec::Vec<_> = (0..plan.copy_count())
                        .map(|_| modelos_core::gpu::dma::DmaCopy {
                            source: 0,
                            destination: 0,
                            release: 0,
                            bytes: 0,
                            value: 0,
                        })
                        .collect();
                    let signal = owner.map_in(Tier::Ram, 0xe500000000, 4096);
                    let release = MappedRange::new(&signal, 0, 4).unwrap();
                    plan.descriptors(&mut descriptors, release, 7).unwrap();
                    assert!(descriptors
                        .iter()
                        .all(|copy| copy.source >= kv.virtual_address()));
                    unsafe { context.retire() };
                    assert!(context.model.native_state().is_none());
                    drop(context);
                    owner.retire(signal);
                }
                owner.retire(full_snapshot);
                owner.retire(snapshot);
                owner.retire(kv);
                owner.retire(destination);
                owner.retire(source);
                unsafe { dealloc(pointer, layout.metadata) };
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn configured_rotary_uses_image_bytes_and_actual_reset_transfer() {
    configured_rotary(true);
}
#[test]
fn configured_rotary_without_mtp_keeps_its_actual_binding_and_reset_transfer() {
    configured_rotary(false);
}
fn configured_rotary(draft: bool) {
    std::thread::Builder::new().stack_size(32 << 20).spawn(move || {
        let input = crate::flash::runtime::tests::physical_parts().unwrap();
        let mut model = Model::parse(&input).unwrap();
        // Original host builder, no device context or tensor arithmetic here.
        let output = std::process::Command::new("python3").arg("-c").arg(
            "from kernels.capture.rotary import tables; import struct,sys; r,b=tables(['--max-context','8192'],{'general.architecture':'flash','flash.rope.freq_base':1e7},64); sys.stdout.buffer.write(struct.pack('<6I',*(r[k] for k in ('theta_scale','freq_scale','corr_low','corr_high','ext_factor','attn_factor')))+b)"
        ).current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap()).output().unwrap();
        assert!(output.status.success(), "{}", std::string::String::from_utf8_lossy(&output.stderr));
        let tables = &output.stdout[24..];
        let raw = model.image().part(Part::Prompt).unwrap().unwrap();
        let at = u64::from_le_bytes(raw[80..88].try_into().unwrap()) as usize;
        let old_bytes = u64::from_le_bytes(raw[88..96].try_into().unwrap()) as usize;
        let mut weights = raw[at..at+old_bytes].to_vec();
        let version = u32::from_le_bytes(weights[8..12].try_into().unwrap());
        let flags = u32::from_le_bytes(weights[44..48].try_into().unwrap()) | if version == 4 { 4 } else { 0 };
        weights[8..12].copy_from_slice(&5u32.to_le_bytes());
        weights[44..48].copy_from_slice(&flags.to_le_bytes());
        let state = u32::from_le_bytes(weights[68..72].try_into().unwrap()) as usize;
        weights[state..state+24].copy_from_slice(&output.stdout[..24]);
        weights[state+24..state+28].copy_from_slice(&8192u32.to_le_bytes());
        weights[state+32..state+56].fill(0);
        weights.extend_from_slice(tables);
        let bytes = weights.len() as u64;
        weights[16..24].copy_from_slice(&bytes.to_le_bytes());
        let mut prompt = raw[..at].to_vec();
        prompt.extend_from_slice(&weights);
        let payload = prompt.len() as u32;
        prompt.extend_from_slice(&raw[at+old_bytes..]);
        let module_count = u32::from_le_bytes(raw[24..28].try_into().unwrap()) as usize;
        let module_at = u32::from_le_bytes(raw[40..44].try_into().unwrap()) as usize;
        let delta = (weights.len()-old_bytes) as u64;
        for index in 0..module_count { let m = module_at+index*16; let original = u64::from_le_bytes(raw[m..m+8].try_into().unwrap()); prompt[m..m+8].copy_from_slice(&(original+delta).to_le_bytes()); }
        prompt[60..64].copy_from_slice(&payload.to_le_bytes());
        let bytes = prompt.len() as u64;
        prompt[16..24].copy_from_slice(&bytes.to_le_bytes());
        prompt[88..96].copy_from_slice(&(weights.len() as u64).to_le_bytes());
        model.prompt = crate::flash::Prompt::parse(&prompt).unwrap();
        assert_eq!(model.prompt().weights().rotary_table().unwrap(), tables);
        // Real immutable Context, no captured templates; no nominal rotary VA.
        let mut graphs = vec![0u8; 16 + size_of::<ProgramContext>()];
        let end = graphs.len() as u32;
        graphs[4..8].copy_from_slice(&end.to_le_bytes());
        graphs[8..12].copy_from_slice(&16u32.to_le_bytes());
        let context = model.image().graphs.context().unwrap();
        unsafe { core::ptr::copy_nonoverlapping(core::ptr::from_ref(&context).cast(), graphs.as_mut_ptr().add(16), size_of::<ProgramContext>()) };
        model.image.graphs = Graphs::parse(&graphs,0).unwrap();
        let declaration=no_mtp_declaration(model.prompt().weights().geometry().unwrap(),model.live().plan.cache_blob);
        if !draft {
            model.live=crate::flash::Live::parse(&declaration).unwrap();
            model.slot_data=&declaration;
        }
        assert!(model.rotary().is_err(), "unbound native tables have no device view");
        let layout = StateLayout::for_model(&model).unwrap();
        assert_eq!(layout.draft_pool.is_some(),draft);
        let pointer = unsafe { alloc(layout.metadata) };
        assert!(!pointer.is_null());
        let mut owner = support::Owner::new();
        let physical = Range { address:pointer as u64, bytes:layout.metadata.size() as u64 };
        owner.memory.add_range(Tier::Ram,physical).unwrap();
        let id = owner.memory.import(Kind::Program,Tier::Ram,physical).unwrap();
        let source = owner.map_object(id,0xe100000000);
        let destination = owner.map(0xe200000000,layout.metadata.size() as u64);
        let kv = owner.map(0xe300000000,layout.device.size() as u64);
        let cpu = unsafe { core::slice::from_raw_parts(pointer.cast(),layout.metadata.size()) };
        assert!(unsafe { layout.bind(full(&source),cpu,full(&destination),full(&kv)) }.is_err());
        let frame = unsafe { layout.bind_with_rotary(full(&source),cpu,full(&destination),full(&kv),tables) }.unwrap();
        assert_eq!(unsafe { core::slice::from_raw_parts(pointer.add(layout.rotary.at),layout.rotary.bytes) }, tables);
        unsafe { model.bind_native_state(frame) }.unwrap();
        let config = model.rotary().unwrap();
        assert_eq!(config.cos,destination.virtual_address()+layout.rotary.at as u64);
        assert_eq!(config.sin,config.cos+tables.len() as u64/2);
        assert_eq!(config.mrope,0);
        let r = crate::flash::program::locate(&[&destination],config.cos,tables.len() as u64).unwrap();
        assert_eq!(r.mapping().object(),destination.object());
        let mut copies = [(0,0,0);512];
        let n = frame.reset_copies(0,&mut copies).unwrap();
        assert_eq!(copies[n-1],(source.virtual_address()+layout.rotary.at as u64,config.cos,tables.len() as u64));
        assert!(frame.reset_copies(0,&mut copies[..n-1]).is_err());
        unsafe { model.release_native_state() };
        assert!(model.rotary().is_err());
        drop(model);
        owner.retire(kv); owner.retire(destination); owner.retire(source);
        unsafe { dealloc(pointer,layout.metadata) };
    }).unwrap().join().unwrap();
}
