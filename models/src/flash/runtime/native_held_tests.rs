// SPDX-License-Identifier: MIT
//! Request history and committed output queries; no state payload or GPU math.
use super::*;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::memory::{Kind, Range, Tier};
use modelos_core::model::graph::Graph;
use std::{
    alloc::{alloc, dealloc, Layout},
    string::ToString,
    vec::Vec,
};

#[path = "../../../../tests/support/gpu_program.rs"]
mod support;

#[test]
fn eight_charged_requests_deliver_committed_outputs_without_a_step() {
    std::thread::Builder::new().stack_size(32 << 20).spawn(|| {
        let mut data=physical_parts().unwrap();
        let original=Model::parse(&data).unwrap();
        let g=original.prompt().weights().geometry().unwrap();
        let geometry=serde_json::json!({"n":g.n,"hc":g.hc,"layers":g.layers,"experts":g.experts,"top_k":g.top_k,"ff":g.ff,
            "heads":g.heads,"kv_heads":g.kv_heads,"head_dim":g.head_dim,"rope_dims":g.rope_dims,
            "idx_heads":g.idx_heads,"idx_dim":g.idx_dim,"idx_top_k":g.idx_top_k});
        // The existing directory/Live producers declare eight native banks.
        // Immutable retained modules/weights are neither bound nor executed.
        let output=std::process::Command::new("python3")
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"),"/.."))
            .arg("-c").arg(r#"
import json,sys
from unittest.mock import patch
from tests.support import flash_image
from models.flash.live import native
geometry=json.loads(sys.argv[1]);encode=flash_image.directory
def configured(**fields):
 fields['context']=8192
 fields['live']=native(geometry,['--max-context','8192','--batch','8'],cache_blob=int(sys.argv[2]))
 return encode(**fields)
with patch.object(flash_image,'directory',configured):
 sys.stdout.buffer.write(flash_image.registered_footer(geometry,int(sys.argv[2]),mtp=False))
"#).arg(geometry.to_string()).arg(original.live().plan.cache_blob.to_string()).output().unwrap();
        assert!(output.status.success(),"{}",std::string::String::from_utf8_lossy(&output.stderr));
        let payload=u64::from_le_bytes(output.stdout[..8].try_into().unwrap()) as usize;
        drop(original);data.truncate(payload);data.extend_from_slice(&output.stdout[8..]);
        let model=Model::parse(&data).unwrap();
        assert_eq!((model.image().graphs.count(),model.live().slots.count),(0,8));
        let mut graph_bytes=std::vec![0;crate::flash::arch::GRAPH_BYTES];
        let n=crate::flash::arch::prompt_pass(&model,&mut graph_bytes).unwrap();
        let graph=Graph::parse(&graph_bytes[..n]).unwrap();
        let composition=CompositionLayout::new(&model,&graph,170,2048).unwrap();
        let layout=NativeExecutionLayout::new(&model,composition).unwrap();
        assert_eq!(layout.banks,8);
        let allocation=Layout::from_size_align(layout.frame.size().next_multiple_of(2 << 20),2 << 20).unwrap();
        let cpu=unsafe { alloc(allocation) };assert!(!cpu.is_null());
        let mut owner=support::Owner::new();
        let physical=Range {address:cpu as u64,bytes:allocation.size() as u64};
        owner.memory.add_range(Tier::Ram,physical).unwrap();
        let object=owner.memory.import(Kind::Program,Tier::Ram,physical).unwrap();
        let host=owner.map_object(object,0xb500000000);
        let device=owner.map(0xb600000000,layout.workspace.size() as u64);
        fn full(m: &Mapping) -> MappedRange<'_> { MappedRange::new(m,0,m.bytes()).unwrap() }
        let mut arguments=unsafe { NativeExecutionArguments::initialize(layout,&model,core::slice::from_raw_parts_mut(cpu,layout.frame.size())) }.unwrap();
        unsafe { arguments.bind_mapping(MappedRange::new(&host,0,layout.frame.size() as u64).unwrap()) }.unwrap();
        let (_,frame)=arguments.finish(graph,full(&device)).unwrap();
        // The same charged window stages independent Request positions;
        // this writes metadata only, with no state or kernel completion.
        {
            let tokens=[17,18,19];let positions=[30,31,7];
            let window=unsafe {frame.window_rows(&model,&tokens,&positions,false,false)}.unwrap();
            assert_eq!(window.inputs().tokens(),tokens);
            assert_eq!(unsafe {window.inputs().positions()}.unwrap().words().iter().step_by(4).copied().collect::<Vec<_>>(),positions.map(|p|p as i32));
            assert!(!window.self_commits());
        }
        let mut slot=FlashSlot::device_less(6,&model);
        assert_eq!(slot.load(&Image::graph(&model.facts(),0).unwrap()),Err(Error::Capacity));
        slot.bind_native_execution(frame);
        slot.load(&Image::graph(&model.facts(),0).unwrap()).unwrap();
        assert_eq!(slot.request_capacity,8);
        slot.registry=Some(Registry {entries:&[],functions:&[]});
        let batch:[Work;MAX_REQUESTS]=core::array::from_fn(|i| Work {
            position:if i<4 {0} else {3},count:if i<4 {2} else {1},token:if i<4 {5} else {17+i as u32},..work(i as u32+1,i as u32+1)
        });
        for (i,&work) in batch.iter().enumerate() {
            slot.reserve(work,&[5,6,7],5).unwrap();
            let request=slot.requests[i].as_mut().unwrap();
            request.frontier=if i<4 {2} else {4};
            request.prompt[3]=17+i as u32;
            request.prompt[4]=27+i as u32;
            request.bank=Some(i);
            // Exercise the canonical metadata owner only. No tensor payload
            // or hardware completion is inferred from this control fixture.
            let frame=slot.native_execution.as_ref().unwrap();
            let record=unsafe {frame.version_record(i as u32)}.unwrap();
            assert_eq!(unsafe {modelos_core::memory::state::initialize(record)},0);
            let request=slot.requests[i].as_ref().unwrap();
            let commit=modelos_core::memory::state::Commit {
                version:record,tokens:request.prompt.as_ptr().cast(),
                rows:request.frontier,keep:request.frontier,position:0,
            };
            assert_eq!(unsafe {modelos_core::memory::state::commit_batch(&commit,1)},0);
            frame.published(i as u32);
        }
        assert_eq!(slot.reserve(work(99,99),&[5,6,7],5),Err(Error::Capacity));
        let pointers:Vec<_>=slot.requests.iter().flatten().map(|r|r.prompt.as_ptr()).collect();
        assert!(pointers.windows(2).all(|p|unsafe {p[0].add(8192)}==p[1]));
        let mut nodes=[Node {device:0,op:Op::Gpu {program:0,segment:0,bindings:0},after:&[]};1];
        let frontiers:Vec<_>=slot.requests.iter().flatten().map(|r|r.frontier).collect();
        for (i,&work) in batch.iter().enumerate().skip(4) {
            assert_eq!(slot.committed_output(work),Ok(Some(27+i as u32)));
            assert_eq!(slot.committed_output(Work {token:999,..work}),Ok(None));
            assert_eq!(slot.committed_output(Work {count:2,..work}),Ok(None));
            assert_eq!(slot.committed_output(Work {request:99,..work}),Err(Error::Stale));
        }
        let frame=slot.native_execution.as_ref().unwrap();
        frame.resetting(4);
        assert_eq!(slot.committed_output(batch[4]),Ok(None));
        frame.published(4);
        frame.remember(4,frame.version(4).unwrap()).unwrap();
        assert_eq!(slot.committed_output(batch[4]),Ok(None));
        frame.release_saved(4);
        slot.restore_needed=Some(super::super::checkpoints::save::ConversationCheckpoint {slot:0,bank:5,version:frame.version(5).unwrap()});
        assert_eq!(slot.committed_output(batch[4]),Ok(Some(31)));
        slot.restore_needed.as_mut().unwrap().bank=4;
        assert_eq!(slot.committed_output(batch[4]),Ok(None));
        slot.restore_needed=None;
        slot.requests[4].as_mut().unwrap().frontier+=1;
        assert_eq!(slot.committed_output(batch[4]),Err(Error::Stale));
        slot.requests[4].as_mut().unwrap().frontier-=1;
        let frame=slot.native_execution.take();
        assert_eq!(slot.committed_output(batch[4]),Ok(None));
        slot.native_execution=frame;
        let serial=slot.serial;
        assert_eq!(slot.prepare(Phase::Decode,&batch[4..],71,&mut nodes),Err(Error::State));
        assert!(slot.round.is_none() && slot.native.is_none() && slot.program.is_none());
        assert_eq!(slot.serial,serial);
        assert_eq!(slot.prepare(Phase::Prefill,&batch[..4],72,&mut nodes),Err(Error::State));
        for &work in &batch[..4] {
            assert_eq!(slot.committed_output(Work {count:1,token:0,..work}),Ok(Some(6)));
            assert_eq!(slot.committed_output(work),Ok(Some(7)));
            assert_eq!(slot.committed_output(Work {count:3,..work}),Ok(None));
            assert_eq!(slot.committed_output(Work {count:0,..work}),Ok(None));
        }
        assert!(slot.cpu.is_none() && slot.device.is_none());
        assert_eq!(slot.requests.iter().flatten().map(|r|r.frontier).collect::<Vec<_>>(),frontiers);
        assert!(slot.round.is_none() && slot.native.is_none() && slot.program.is_none());
        assert_eq!(slot.alone_windows,0);
        drop(slot);owner.retire(device);owner.retire(host);unsafe {dealloc(cpu,allocation);}
    }).unwrap().join().unwrap();
}
