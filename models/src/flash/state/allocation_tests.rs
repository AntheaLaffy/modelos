// SPDX-License-Identifier: MIT
//! State declarations use the production Image encoder and actual MMU Objects.
extern crate std;
use super::*;
use modelos_core::{
    gpu::page_tables::Mapping,
    image::BankBinding,
    image::Directory,
    memory::{Kind, Range, Tier},
    model::{Factory as _, Model as _},
};
use std::{
    alloc::{alloc_zeroed, dealloc},
    boxed::Box,
    string::ToString,
    vec,
    vec::Vec,
};
#[path = "../../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;
fn full(mapping: &Mapping) -> MappedRange<'_> {
    MappedRange::new(mapping, 0, mapping.bytes())
}

fn input(context: u32, banks: u32, draft: bool) -> Vec<u8> {
    use std::io::Write;
    let mut input = crate::flash::runtime::tests::physical_parts().unwrap();
    let mut child = std::process::Command::new("python3")
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
        .arg("-c").arg(r#"
import struct,sys
from unittest.mock import patch
from tests.support import flash_image
from models.flash.live import native
from models.flash.weights import GEOMETRY
prompt=sys.stdin.buffer.read();at=struct.unpack_from('<Q',prompt,80)[0]
weights=prompt[at:];g=dict(zip((k for k,_ in GEOMETRY),struct.unpack_from('<20I',weights,struct.unpack_from('<I',weights,48)[0])))
encode=flash_image.directory
def configured(**fields):
 fields['context']=int(sys.argv[1])
 args=['--max-context',sys.argv[1],'--batch',sys.argv[2],'--spec','4','--suffix-draft','0']
 if sys.argv[3]=='1':args+=['--mtp','/model/mtp/rt']
 fields['live']=native(g,args,cache_blob=1<<20)
 return encode(**fields)
with patch.object(flash_image,'directory',configured):
 sys.stdout.buffer.write(flash_image.registered_footer(g,1<<20,mtp=sys.argv[3]=='1',prompt=prompt,head=False))
"#).args([context.to_string(), banks.to_string(), u8::from(draft).to_string()])
        .stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped())
        .spawn().unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(catalogue::relative())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        std::string::String::from_utf8_lossy(&output.stderr)
    );
    input.truncate(u64::from_le_bytes(output.stdout[..8].try_into().unwrap()) as usize);
    input.extend_from_slice(&output.stdout[8..]);
    input
}

fn admitted(input: &[u8]) -> Box<crate::activation::FlashContext<'_>> {
    let directory = Directory::parse(input).unwrap();
    let mut storage = Box::<crate::activation::FlashContext<'_>>::new_uninit();
    let layout = crate::activation::FACTORY.graph_layout(&directory).unwrap();
    unsafe {
        crate::activation::FACTORY
            .bind_graph(
                &directory,
                core::slice::from_raw_parts_mut(storage.as_mut_ptr().cast(), layout.size()),
            )
            .unwrap();
        storage.assume_init()
    }
}

#[test]
fn configured_state_uses_charged_objects_and_common_bank_transfers() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            for (context, banks, draft) in [
                (19, 2, true),
                (19, 2, false),
                (8192, 1, true),
                (8192, 1, false),
                (262144, 8, true),
            ] {
                let input = input(context, banks, draft);
                let activation = admitted(&input);
                let model = &activation.model;
                let layout = StateLayout::for_model(&model).unwrap();
                let pointer = unsafe { alloc_zeroed(layout.metadata) };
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
                let destination = owner.map(0xe200000000, layout.metadata_device_bytes);
                let kv = owner.map(0xe300000000, layout.device.size() as u64);
                let cpu =
                    unsafe { core::slice::from_raw_parts(pointer.cast(), layout.metadata.size()) };
                let requested = activation.state_layout().unwrap();
                assert_eq!(requested.kv_bytes, layout.device.size() as u64);
                assert_eq!((requested.metadata_bytes, requested.metadata_source_bytes), (layout.metadata_device_bytes, layout.metadata.size() as u64));
                unsafe {
                    activation.initialize_metadata(
                        Some((full(&source), cpu)),
                        full(&destination),
                        full(&kv),
                    )
                }
                .unwrap();
                let state = *model.native_state().unwrap();
                let main = state.shape().qsa_layer(0);
                assert_eq!((main.context, main.pool.logical_pages, main.pool.physical_slots),
                    (u64::from(context), context.div_ceil(4), context.div_ceil(4)));
                assert_eq!(state.shape().positional.len(), state.shape().qsa_layers as usize + usize::from(draft));
                assert_eq!(state.shape().visit_access_regions(|_, _| Ok(())).unwrap(), model.access_count);
                assert_eq!(state.shape().checkpoint_regions(13, &mut []).unwrap().0,
                    state
                        .shape()
                        .checkpoint_regions(u64::from(context), &mut [])
                        .unwrap()
                        .0
                );
                if draft {
                    assert_eq!(state.shape().draft_pool().pooled, 0);
                }
                let demand = layout.demand_tail(&model).unwrap();
                if context >= 8192 {
                    assert!(demand.head_bytes() < layout.device.size() as u64);
                    assert!(demand
                        .touch(main.pool.key - kv.virtual_address() + 8192)
                        .is_some());
                }
                for layer in 0..state.shape.positional.len() as u32 {
                    let pool = state.shape.positional_record(layer);
                    for page in 0..pool.logical_pages {
                        assert_eq!(unsafe { *pool.page_table.add(page as usize) }, page as i32);
                    }
                }
                let maps = [&kv, &destination, &source];
                for selected in 0..banks {
                    let schema = model.slot_schema(selected);
                    let binding =
                        unsafe { BankBinding::after_activation(schema, &maps, Some(full(&kv))) };
                    assert_eq!(
                        binding.range(main.pool.key, 1).unwrap().address(),
                        main.pool.key + u64::from(selected) * model.state.storage[0]
                    );
                    let copies: Vec<_> = state.reset(selected).collect::<Result<_>>().unwrap();
                    assert_eq!(copies.len(), model.reset_count);
                    assert!(copies.iter().enumerate().all(|(i, c)|
                        if c.source == source.virtual_address() + layout.zero.offset { u64::from(c.bytes) <= layout.zero.bytes }
                        else if source.virtual_address() <= c.source && c.source + u64::from(c.bytes) <= source.virtual_address() + source.bytes() { true }
                        else {
                            copies[..i].iter().map(|p| (p.destination + u64::from(p.bytes)).min(c.source + u64::from(c.bytes)).saturating_sub(p.destination.max(c.source))).sum::<u64>() == u64::from(c.bytes)
                        }));
                    state
                        .shape
                        .visit_access_regions(|_, region| {
                            let start = schema.address(region.address).unwrap();
                            let end = start + region.bytes;
                            let written: u64 = copies
                                .iter()
                                .map(|copy| {
                                    (copy.destination + u64::from(copy.bytes))
                                        .min(end)
                                        .saturating_sub(copy.destination.max(start))
                                })
                                .sum();
                            if (5..=9).contains(&region.role) {
                                assert_eq!(written, 0);
                            } else {
                                assert!(written >= region.bytes);
                            }
                            if region.role < 5 {
                                let offset = start - kv.virtual_address();
                                assert!((0..demand.planes()).any(|plane| {
                                    let (lo, hi) = demand.head(plane);
                                    offset >= lo && offset + region.bytes <= hi
                                }));
                            }
                            Ok(())
                        })
                        .unwrap();
                    let (count, bytes) = state.shape.checkpoint_regions(13, &mut []).unwrap();
                    let mut regions = vec![super::super::Region::default(); count as usize];
                    state.shape.checkpoint_regions(13, &mut regions).unwrap();
                    binding.project(&mut regions).unwrap();
                    assert!(regions
                        .iter()
                        .all(|region| region.offset + region.bytes <= bytes));
                    assert_eq!(
                        binding
                            .range(
                                main.pool.page_table_va,
                                u64::from(main.pool.logical_pages) * 4
                            )
                            .unwrap()
                            .mapping()
                            .object(),
                        destination.object()
                    );
                }
                unsafe { activation.retire() };
                assert!(model.native_state().is_none());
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
fn a_kv_in_several_extents_initializes_and_maps_across_every_extent() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            let input = input(8192, 2, true);
            let activation = admitted(&input);
            let model = &activation.model;
            let layout = StateLayout::for_model(&model).unwrap();
            let pointer = unsafe { alloc_zeroed(layout.metadata) };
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
            let destination = owner.map(0xe200000000, layout.metadata_device_bytes);
            let device = layout.device.size() as u64;
            let piece = (device / 3) & !((2 << 20) - 1);
            let mut maps = vec![];
            let mut va = 0xe300000000;
            for bytes in [piece, piece, device - 2 * piece] {
                let id = owner
                    .memory
                    .allocate(Kind::KvBlock, Tier::Vram, bytes, 2 << 20)
                    .unwrap();
                owner
                    .memory
                    .allocate(Kind::Tensor, Tier::Vram, 2 << 20, 2 << 20)
                    .unwrap();
                maps.push(owner.map_object(id, va));
                va += bytes;
            }
            let more = [&maps[1], &maps[2]];
            let kv = MappedRange::over(&maps[0], &more, 0, device);
            let cpu =
                unsafe { core::slice::from_raw_parts(pointer.cast(), layout.metadata.size()) };
            assert!(
                unsafe { activation.initialize_metadata(None, full(&destination), kv) }.is_err()
            );
            unsafe {
                activation.initialize_metadata(Some((full(&source), cpu)), full(&destination), kv)
            }
            .unwrap();
            let live = [&maps[0], &destination, &source, &maps[1], &maps[2]];
            let mut crossed = 0;
            for selected in 0..layout.banks {
                let schema = model.slot_schema(selected);
                let bank = unsafe { BankBinding::after_activation(schema, &live, None) };
                let (base, address, bytes) = schema.range(0);
                for seam in [maps[1].virtual_address(), maps[2].virtual_address()] {
                    if seam <= address || seam >= address + bytes {
                        continue;
                    }
                    let operand = bank.range(base + seam - address - 4096, 8192).unwrap();
                    assert_eq!((operand.address(), operand.bytes()), (seam - 4096, 8192));
                    assert_eq!(operand.mappings().count(), 2);
                    crossed += 1;
                    let partial =
                        unsafe { BankBinding::after_activation(schema, &live[..3], None) };
                    assert!(partial.range(base, bytes).is_err());
                }
            }
            assert!(crossed > 0);
            unsafe { activation.retire() };
            assert!(model.native_state().is_none());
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
