// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use modelos_core::gpu::page_tables::Mapping;
use crate::flash;
use crate::flash::state;
use modelos_core::image::{BankBinding, Part};
use modelos_core::memory::state::transfer::{CopyPlan, Direction};
use modelos_core::memory::{Kind, Range, Tier};
use std::{
    alloc::{alloc, dealloc},
    string::ToString,
    vec,
    vec::Vec,
};
use support::Owner;
#[path = "native_banked_commit_tests.rs"]
mod banked_commit;
#[path = "../../../../tests/support/flash_registry.rs"]
mod registry;
#[path = "../../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;
#[path = "../../../../tests/support/preparation.rs"]
mod preparation_support;

fn full(mapping: &Mapping) -> MappedRange<'_> {
    MappedRange::new(mapping, 0, mapping.bytes())
}

#[test]
fn native_context_sized_requests_keep_disjoint_tokens_past_16k_and_reuse_storage() {
    std::thread::Builder::new().stack_size(32 << 20).spawn(|| {
        use modelos_core::model::Runtime as _;
        let mut data=crate::flash::runtime::tests::physical_parts().unwrap();
        let original=Model::parse(&data).unwrap();
        let g=original.prompt().weights().geometry().unwrap();
        let geometry=serde_json::json!({"n":g.n,"hc":g.hc,"layers":g.layers,"experts":g.experts,"top_k":g.top_k,"ff":g.ff,
            "heads":g.heads,"kv_heads":g.kv_heads,"head_dim":g.head_dim,"rope_dims":g.rope_dims,
            "idx_heads":g.idx_heads,"idx_dim":g.idx_dim,"idx_top_k":g.idx_top_k});
        // Existing directory/Live producers declare 256K and two requests.
        // Borrowed immutable modules/weights are not executed by this test.
        let mut child=std::process::Command::new("python3")
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"),"/.."))
            .arg("-c").arg(r#"
import json,sys
from unittest.mock import patch
from tests.support import flash_image
from models.flash.live import native
geometry=json.loads(sys.argv[1]);encode=flash_image.directory
def configured(**fields):
 fields['context']=262144
 fields['live']=native(geometry,['--max-context','262144','--batch','2','--spec','4','--suffix-draft','0'],cache_blob=int(sys.argv[2]))
 return encode(**fields)
prompt=sys.stdin.buffer.read()
with patch.object(flash_image,'directory',configured):
 sys.stdout.buffer.write(flash_image.registered_footer(geometry,int(sys.argv[2]),mtp=False,prompt=prompt,head=False))
"#).arg(geometry.to_string()).arg(original.live().plan.cache_blob.to_string())
            .stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()).spawn().unwrap();
        std::io::Write::write_all(&mut child.stdin.take().unwrap(),catalogue::load()).unwrap();
        let output=child.wait_with_output().unwrap();
        assert!(output.status.success(),"{}",std::string::String::from_utf8_lossy(&output.stderr));
        let payload=u64::from_le_bytes(output.stdout[..8].try_into().unwrap()) as usize;
        drop(original);
        data.truncate(payload);data.extend_from_slice(&output.stdout[8..]);
        let model=Model::parse(&data).unwrap();
        assert_eq!(model.image().description().context,262144);
        assert_eq!(model.live().slots.count,2);
        let graph = Graph::parse(model.architecture(0).unwrap()).unwrap();
        let composition=CompositionLayout::new(&model,&graph,170,2048).unwrap();
        let layout=NativeExecutionLayout::new(&model,composition).unwrap();
        assert_eq!((layout.sequence_capacity,layout.sequences.bytes),(262144,2*262144*4));
        assert!(layout.sequences.offset>=layout.ports_host.offset+layout.ports_host.bytes);
        let allocation=Layout::from_size_align(layout.frame.size().next_multiple_of(4096),layout.frame.align()).unwrap();
        let cpu=unsafe { alloc(allocation) };assert!(!cpu.is_null());
        let mut owner=support::Owner::new();
        let physical=Range { address:cpu as u64,bytes:allocation.size() as u64 };
        owner.memory.add_range(Tier::Ram,physical).unwrap();
        let object=owner.memory.import(Kind::Program,Tier::Ram,physical).unwrap();
        let host=owner.map_object(object,0xb300000000);
        let device=owner.map(0xb400000000,layout.workspace.size() as u64);
        let preparation_layout = NativeExecutionLayout::preparation_layout(layout.composition.staging).unwrap();
        let preparation_map = owner.map(0xc000000000, preparation_support::capacity(preparation_layout));
        let mut preparation_cpu = std::vec![0; preparation_map.bytes() as usize + preparation_support::alignment(preparation_layout)];
        let preparation_pointer = preparation_cpu.as_mut_ptr();
        let (handoff, _, _, _) = unsafe { preparation_support::handoff(preparation_layout, &preparation_map, &mut preparation_cpu) };
        let preparation = crate::activation::preparation::Preparation::new(preparation_map.object(), handoff).unwrap();
        let mut arguments=unsafe { NativeExecutionArguments::initialize(&layout,&model,core::slice::from_raw_parts_mut(cpu,layout.frame.size())) }.unwrap();
        unsafe { arguments.bind_mapping(full(&host)) }.unwrap();
        let (composition,frame)=arguments.finish(graph,full(&device), &preparation).unwrap();
        let frame_owner = std::boxed::Box::into_raw(std::boxed::Box::new(frame));
        let frame = unsafe { &*frame_owner };
        // The sole command slot retains timing in C7 preparation storage.
        // Reports remain disjoint from commands/signal and survive slot reuse.
        for replay in 0..2 {
            let lease = frame.preparation().slots().reserve().unwrap();
            let (storage, _) = unsafe { frame.preparation().slot_recording_storage(&lease,
                gpu::entry::DriverWindows { shared: 0x5000000000, local: 0x5800000000 },
                gpu::launch::LocalStorage { address: 0, bytes: 0, bytes_per_thread: 0, tpc_slots: 0 }) };
            let timing = storage.timing.unwrap();
            if replay == 0 { assert_eq!(unsafe { timing.elapsed_ns_after_fence() }, None); }
            let range = timing.range();
            assert_eq!(range.mapping().object(), preparation_map.object());
            assert_eq!(range.address() % 16, 0);
            assert_eq!(range.bytes(), gpu::program::Timing::BYTES);
            assert_ne!(range.mapping().object(), object);
            assert!(storage.descriptor_source.is_some());
            assert_eq!(lease.storage().rows.bytes(), 0);
            assert_eq!(lease.storage().readback.bytes(), 0);
            for commands in [storage.descriptors, storage.push, storage.signal] {
                assert!(commands.address() + commands.bytes() <= range.address()
                    || range.address() + range.bytes() <= commands.address());
            }
            unsafe {
                let base = preparation_pointer as usize;
                let align = preparation_support::alignment(preparation_layout);
                let reports = ((base + align - 1) & !(align - 1)) as *mut u8;
                let reports = reports.add(range.address() as usize - preparation_map.virtual_address() as usize).cast::<u64>();
                reports.add(1).write(100);
                reports.add(3).write(175);
                assert_eq!(timing.elapsed_ns_after_fence(), Some(75));
            }
        }
        assert!(frame.version(0).is_none() && frame.version(1).is_none());
        let filler = crate::flash::walk::Filler::new();
        let mut slot=super::super::FlashSlot::device_less(&model, &composition, frame, &filler);
        assert_eq!(slot.request_capacity, layout.banks as usize);
        let work=|id| Work { handle:modelos_core::resources::Handle {slot:(id-1)%2 },request:id,position:0,token:17,count:1 };
        let mut first:Vec<_>=(0..32767).map(|i|17+i%97).collect();
        slot.reserve(work(1),&first,1).unwrap();
        let a=slot.requests[0].as_ref().unwrap().prompt.as_ptr();
        assert_eq!(a as usize,unsafe { cpu.add(layout.sequences.offset as usize) } as usize);
        first.fill(29);
        slot.reserve(work(2),&first,1).unwrap();
        let b=slot.requests[1].as_ref().unwrap().prompt.as_ptr();
        assert_eq!(unsafe { a.add(262144) },b);
        assert_eq!(slot.prompt(work(1)).unwrap()[16384],17+16384%97);
        assert_eq!(slot.prompt(work(2)).unwrap()[16384],29);
        assert!(slot.reserve(work(3),&first,1).is_err());
        // A state layout without the native one-row slot contract keeps its
        // shared window budget; C4 divides physical rows among ready Requests.
        {
            use modelos_core::engine::policy::batch::*;
            let works = [work(1), work(2)];
            let mut ready = works.map(|work| ReadyRequest {
                key: RequestKey { session: 1, request: work.request, handle: work.handle },
                ready_tokens: 16, proposals: (MAX_WINDOW - 1) as u32,
            });
            let mut demands = [PassDemand::default(); 4];
            let mut limits = [PassLimit::default(); 2];
            let (count, budget) = slot.program_facts(modelos_core::Phase::Prefill,
                &works, &mut ready, &mut demands, &mut limits).unwrap();
            let mut planner = Planner::new(2, 4).unwrap();
            let intent = planner.plan_next(&ReadySnapshot {
                ready_requests: &ready, pass_demands: &demands[..count],
            }, budget).unwrap();
            assert_eq!(intent.entries.iter().map(|entry| entry.useful_tokens).collect::<Vec<_>>(), [4, 4]);
            for passes in intent.request_passes() { assert_eq!(passes[0].target_rows, 4); }
        }
        // A committed consumed prefix and its retained key extend beyond the
        // old inline limit. No state tensor or GPU completion is emulated.
        let record=unsafe { slot.native_execution.version_record(0) };
        unsafe { modelos_core::memory::state::initialize(record) };
        let inputs:Vec<_>=slot.prompt(work(1)).unwrap()[..16384].iter().map(|&t|t as i32).collect();
        let commit=modelos_core::memory::state::Commit {version:record,tokens:inputs.as_ptr(),keep:16384,position:0};
        unsafe { modelos_core::memory::state::commit_batch(&commit,1) };
        let request=slot.requests[0].as_mut().unwrap();
        request.bank=Some(0);
        let expected=slot.consumed(work(1)).unwrap().to_vec();
        assert_eq!(expected.len(),16384);
        slot.release(work(1)).unwrap();
        slot.reserve(work(3),&[17,18],3).unwrap();
        assert_eq!(slot.requests[0].as_ref().unwrap().prompt.as_ptr(),a);
        assert_eq!(slot.prompt(work(3)).unwrap(), &[17,18]);
        // Only the admitted prefix is observable; reusing a bank leaves its
        // initialized tail alone until a later publication writes that cell.
        assert_eq!(slot.requests[0].as_ref().unwrap().prompt[16384],17+16384%97);
        assert_eq!(slot.prompt(work(2)).unwrap()[32766],29);
        slot.release(work(3)).unwrap();slot.release(work(2)).unwrap();
        slot.reserve(work(4),&first,1).unwrap();
        assert_eq!(slot.prompt(work(4)).unwrap(), &first);
        slot.release(work(4)).unwrap();
        drop(slot);
        let native=frame;
        // Store SAVE/RESTORE still projects each bank into actual transfer
        // regions. Snapshot storage belongs to Store, outside the runtime frame;
        // payload bytes and device completion remain unexecuted here.
        let state_layout=crate::flash::state::allocation::StateLayout::for_model(&model).unwrap();
        let state_cpu=unsafe { alloc(state_layout.metadata) };assert!(!state_cpu.is_null());
        owner.memory.add_range(Tier::Ram,Range {address:state_cpu as u64,bytes:state_layout.metadata.size() as u64}).unwrap();
        let state_object=owner.memory.import(Kind::Program,Tier::Ram,Range {address:state_cpu as u64,bytes:state_layout.metadata.size() as u64}).unwrap();
        let state_host=owner.map_object(state_object,0xb500000000);
        let state_device=owner.map(0xb600000000,state_layout.metadata.size() as u64);
        let state_kv=owner.map(0xb700000000,state_layout.device.size() as u64);
        let state=unsafe { state_layout.bind_with_rotary(
            full(&state_host),core::slice::from_raw_parts(state_cpu.cast(),state_layout.metadata.size()),
            full(&state_device),full(&state_kv), &[]) }.unwrap();
        unsafe { model.bind_native_state(state) };
        // A long-context reset exceeds the old 512-entry batches. Both banks
        // and their one final release fit in the actual charged COPY storage.
        let resets: Vec<_> = (0..2).flat_map(|bank| state.reset(bank)).collect::<Result<_>>().unwrap();
        assert!(state.reset(0).count() > super::super::MAX_COPIES);
        let span = native.layout().composition.host(super::super::HostBuffer::CopyCommands);
        let mut commands = vec![0; span.bytes as usize / 4];
        let words = gpu::dma::encode_batch(resets.iter().map(|copy| modelos_core::gpu::dma::DmaCopy { source: copy.source, destination: copy.destination, bytes: copy.bytes, release: 0x300000, value: 1 }),
            false, &mut commands).unwrap();
        assert_eq!(words, gpu::dma::batch_words(resets.len()).unwrap());

        let maps=[&state_device,&state_kv];
        let banks:Vec<_>=(0..2).map(|bank| unsafe {
            BankBinding::after_activation(model.slot_schema(bank),&maps)
        }).collect();
        let (count,payload)=model.state().unwrap().checkpoint_regions(3,&mut []).unwrap();
        let snapshots:Vec<_>=(0u32..2).map(|bank|
            owner.map((state_kv.virtual_address() + state_kv.bytes()).next_multiple_of(2 << 20)
                + u64::from(bank) * payload.next_multiple_of(4096),payload.next_multiple_of(4096))).collect();
        let mut regions=vec![Region::default();count as usize];
        for (bank,snapshot) in banks.iter().zip(&snapshots) {
            for direction in [Direction::Save,Direction::Restore] {
                let used=model.bank_regions(3,bank,&mut regions).unwrap();
                let count: usize=used.iter().filter(|r| r.bytes != 0)
                    .map(|r| 1 + usize::from(direction==Direction::Restore && r.mirror!=0)).sum();
                let plan=CopyPlan::new(used,full(snapshot),direction).unwrap();
                assert_eq!(plan.copy_count(),count);
                let mut copies:Vec<_>=(0..plan.copy_count()).map(|_|gpu::program::CopyOperands {source:0,destination:0,bytes:0,}).collect();
                plan.descriptors(&mut copies);
                for descriptor in copies {
                    let address=if direction==Direction::Save {descriptor.destination}else{descriptor.source};
                    assert!(snapshot.virtual_address()<=address && address+u64::from(descriptor.bytes)<=snapshot.virtual_address()+payload);
                }
            }
        }
        for snapshot in snapshots { owner.retire(snapshot); }
        let first=unsafe { native.version_record(0).read() };
        let second_record=unsafe { native.version_record(1) };
        unsafe { modelos_core::memory::state::initialize(second_record) };
        assert_eq!(native.version(0),Some(first));
        assert!(native.version(1).is_none(), "an empty initialized bank publishes no prefix");
        banked_commit::exercise(&mut owner,&model,&banks,&maps,&native);
        crate::flash::runtime::prompt::native_batch::tests::exercise(&model,&native,&banks,&maps,&composition,cpu,full(&host),&filler);
        unsafe { drop(std::boxed::Box::from_raw(frame_owner)) };
        drop(banks);unsafe { model.release_native_state(); }
        owner.retire(state_kv);owner.retire(state_device);owner.retire(state_host);
        unsafe { dealloc(state_cpu,state_layout.metadata); }
        owner.retire(device);owner.retire(host);unsafe { dealloc(cpu,allocation); }
    }).unwrap().join().unwrap();
}






