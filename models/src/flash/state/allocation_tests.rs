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
    vec,
};
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;
fn full(mapping: &Mapping) -> MappedRange<'_> {
    MappedRange::new(mapping, 0, mapping.bytes()).unwrap()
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
            for (context, banks) in [(19, 2), (8192, 1)] {
                let layout = StateLayout::new(geometry, context, banks, block, page).unwrap();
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
                    .allocate(Kind::KvBlock, Tier::Vram, layout.device.size() as u64, 4096)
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
                let draft = super::super::draft_pool(state.schema()).unwrap();
                assert_eq!(draft.logical_pages, main.pool.logical_pages);
                assert_eq!(draft.pooled, 0);
                for layer in 0..=layout.qsa {
                    let q = if layer == layout.qsa {
                        draft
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
                    let mut copies = [(9, 9, 9); 512];
                    let n = state.reset_copies(selected, &mut copies).unwrap();
                    assert!(state.reset_copies(selected, &mut copies[..n - 1]).is_err());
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
                }
                // Exercise the actual activation metadata hook at the Image's
                // declared context. Its old captured state has no Mapping here.
                if context == 8192 {
                    let directory = Directory::parse(&input).unwrap();
                    let mut storage = Box::<crate::activation::FlashContext<'_>>::new_uninit();
                    let factory = &crate::activation::FACTORY;
                    let context_layout = factory.graph_layout(&directory).unwrap();
                    unsafe {
                        let _ = factory
                            .bind_graph(
                                &directory,
                                core::slice::from_raw_parts_mut(
                                    storage.as_mut_ptr().cast(),
                                    context_layout.size(),
                                ),
                            )
                            .unwrap();
                    }
                    let mut context = unsafe { storage.assume_init() };
                    let mut graphs = vec![0u8; 16 + size_of::<ProgramContext>()];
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
                    context.model.image.graphs = Graphs::parse(&graphs, 0).unwrap();
                    let requested = context.state_layout().unwrap();
                    assert_eq!(requested.kv_bytes, layout.device.size() as u64);
                    assert_eq!(requested.metadata_bytes, layout.metadata.size() as u64);
                    unsafe {
                        context.initialize_metadata(full(&source), cpu, full(&destination), &kv)
                    }
                    .unwrap();
                    assert!(unsafe {
                        context.initialize_metadata(full(&source), cpu, full(&destination), &kv)
                    }
                    .is_err());
                    let raw = context.model.state().unwrap();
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
    std::thread::Builder::new().stack_size(32 << 20).spawn(|| {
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
        assert!(model.rotary().is_err(), "unbound native tables have no device view");
        let layout = StateLayout::for_model(&model).unwrap();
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
