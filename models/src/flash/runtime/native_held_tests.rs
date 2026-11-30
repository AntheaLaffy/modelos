// SPDX-License-Identifier: MIT
//! Request history and CPU/Step lifetime only; no state payload or GPU math.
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

struct Acknowledge;
impl modelos_core::engine::CpuKernels for Acknowledge {
    fn run(&mut self, kernel: u64, _: u64, _: Rows) -> Result<()> {
        assert_eq!(kernel, crate::flash::walk::HELD);
        Ok(())
    }
}

#[test]
fn eight_charged_native_requests_retire_held_prompt_and_decode_answers_without_gpu_work() {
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
        let mut queue=modelos_core::engine::CpuQueue::<1>::new();
        let (cpu_device,mut worker)=queue.split().unwrap();
        slot.cpu=Some(CpuRings::new(cpu_device));
        slot.registry=Some(Registry {entries:&[],functions:&[]});
        let batch:[Work;MAX_REQUESTS]=core::array::from_fn(|i| Work {
            position:if i<4 {0} else {3},count:if i<4 {2} else {1},..work(i as u32+1,i as u32+1)
        });
        for (i,&work) in batch.iter().enumerate() {
            slot.reserve(work,&[5,6,7],5).unwrap();
            // Prior completed windows are represented by retained Request
            // history. This fixture claims no physical bank Commit/Version.
            let request=slot.requests[i].as_mut().unwrap();
            request.frontier=if i<4 {2} else {4};
            request.prompt[3]=17+i as u32;
            request.prompt[4]=27+i as u32;
        }
        assert_eq!(slot.reserve(work(99,99),&[5,6,7],5),Err(Error::Capacity));
        let pointers:Vec<_>=slot.requests.iter().flatten().map(|r|r.prompt.as_ptr()).collect();
        assert!(pointers.windows(2).all(|p|unsafe {p[0].add(8192)}==p[1]));
        let mut nodes=[Node {device:0,op:Op::Gpu {program:0,segment:0,bindings:0},after:&[]};1];
        // The captured fallback still refuses fresh work wider than four.
        slot.requests[7].as_mut().unwrap().frontier=3;
        assert_eq!(slot.prepare(Phase::Decode,&batch,71,&mut nodes),Err(Error::Invalid));
        assert!(slot.round.is_none());
        slot.requests[7].as_mut().unwrap().frontier=4;
        let frontiers:Vec<_>=slot.requests.iter().flatten().map(|r|r.frontier).collect();
        assert_eq!(slot.prepare(Phase::Decode,&batch,72,&mut nodes),Ok(1));
        assert!(matches!(nodes[0].op,Op::Cpu {kernel,..} if kernel==crate::flash::walk::HELD));
        let mut step=Step::<1>::new(72,&nodes,&batch).unwrap();
        let mut answers=[0;8];
        assert!(unsafe { step.retirement() }.is_none());
        let mut unused_gpu=One {ticket:None};
        assert_eq!(step.post_ready(&mut [&mut unused_gpu,slot.cpu.as_mut().unwrap()]),Ok(1));
        assert!(unused_gpu.ticket.is_none());
        assert!(worker.run_one(&mut Acknowledge));
        step.complete(1,slot.cpu.as_mut().unwrap().poll().unwrap().unwrap()).unwrap();
        assert_eq!(step.status(),Status::Complete);
        assert_eq!(step.batch(),batch);
        slot.retire(unsafe { step.retirement() }.unwrap(), &mut answers)
            .unwrap();
        assert_eq!(answers,[7,7,7,7,31,32,33,34]);
        assert_eq!(slot.requests.iter().flatten().map(|r|r.frontier).collect::<Vec<_>>(),frontiers);
        assert!(slot.round.is_none() && slot.native.is_none() && slot.program.is_none());
        assert_eq!(slot.alone_windows,0);
        drop(slot);owner.retire(device);owner.retire(host);unsafe {dealloc(cpu,allocation);}
    }).unwrap().join().unwrap();
}
