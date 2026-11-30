// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::flash;
use crate::flash::state;
use modelos_core::image::Part;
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
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;

fn full(mapping: &Mapping) -> MappedRange<'_> {
    MappedRange::new(mapping, 0, mapping.bytes()).unwrap()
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
        // Existing directory/Live producers declare 32K and two requests.
        // Borrowed immutable modules/weights are not executed by this test.
        let output=std::process::Command::new("python3")
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"),"/.."))
            .arg("-c").arg(r#"
import json,sys
from unittest.mock import patch
from tests.support import flash_image
from models.flash.live import native
geometry=json.loads(sys.argv[1]);encode=flash_image.directory
def configured(**fields):
 fields['context']=32768
 fields['live']=native(geometry,['--max-context','32768','--batch','2'],cache_blob=int(sys.argv[2]))
 return encode(**fields)
with patch.object(flash_image,'directory',configured):
 sys.stdout.buffer.write(flash_image.registered_footer(geometry,int(sys.argv[2]),mtp=False))
"#).arg(geometry.to_string()).arg(original.live().plan.cache_blob.to_string()).output().unwrap();
        assert!(output.status.success(),"{}",std::string::String::from_utf8_lossy(&output.stderr));
        let payload=u64::from_le_bytes(output.stdout[..8].try_into().unwrap()) as usize;
        drop(original);
        data.truncate(payload);data.extend_from_slice(&output.stdout[8..]);
        let model=Model::parse(&data).unwrap();
        assert_eq!(model.image().description().context,32768);
        assert_eq!(model.live().slots.count,2);
        let mut raw=vec![0;crate::flash::arch::GRAPH_BYTES];
        let n=crate::flash::arch::prompt_pass(&model,&mut raw).unwrap();
        let graph=Graph::parse(&raw[..n]).unwrap();
        let composition=CompositionLayout::new(&model,&graph,170,2048).unwrap();
        let layout=NativeExecutionLayout::new(&model,composition).unwrap();
        assert_eq!((layout.sequence_capacity,layout.sequences.bytes),(32768,2*32768*4));
        assert!(layout.sequences.offset>=layout.ports_host.offset+layout.ports_host.bytes);
        let allocation=Layout::from_size_align(layout.frame.size().next_multiple_of(4096),layout.frame.align()).unwrap();
        let cpu=unsafe { alloc(allocation) };assert!(!cpu.is_null());
        let mut owner=support::Owner::new();
        let physical=Range { address:cpu as u64,bytes:allocation.size() as u64 };
        owner.memory.add_range(Tier::Ram,physical).unwrap();
        let object=owner.memory.import(Kind::Program,Tier::Ram,physical).unwrap();
        let host=owner.map_object(object,0xb300000000);
        let device=owner.map(0xb400000000,layout.workspace.size() as u64);
        let mut arguments=unsafe { NativeExecutionArguments::initialize(layout,core::slice::from_raw_parts_mut(cpu,layout.frame.size())) }.unwrap();
        unsafe { arguments.bind_mapping(full(&host)) }.unwrap();
        let (_,frame)=arguments.finish(graph,full(&device)).unwrap();
        let mut slot=super::super::FlashSlot::device_less(6,&model);
        slot.bind_native_execution(frame);
        slot.load(&modelos_core::Image::graph(&model.facts(),0).unwrap()).unwrap();
        let work=|id| Work { handle:modelos_core::resources::Handle {slot:id,generation:1},request:id,position:0,token:17,count:1 };
        let mut first:Vec<_>=(0..32767).map(|i|17+i%97).collect();
        slot.reserve(work(1),&first,1).unwrap();
        let a=slot.requests[0].as_ref().unwrap().prompt.as_ptr();
        assert_eq!(a as usize,unsafe { cpu.add(layout.sequences.offset as usize) } as usize);
        first.fill(29);
        slot.reserve(work(2),&first,1).unwrap();
        let b=slot.requests[1].as_ref().unwrap().prompt.as_ptr();
        assert_eq!(unsafe { a.add(32768) },b);
        assert_eq!(slot.prompt(work(1)).unwrap()[16384],17+16384%97);
        assert_eq!(slot.prompt(work(2)).unwrap()[16384],29);
        assert!(slot.reserve(work(3),&first,1).is_err());
        // A committed consumed prefix and its retained key extend beyond the
        // old inline limit. No state tensor or GPU completion is emulated.
        let record=unsafe { slot.native_execution().unwrap().version_record(0) }.unwrap();
        assert_eq!(unsafe { modelos_core::memory::state::initialize(record) },0);
        let inputs:Vec<_>=slot.prompt(work(1)).unwrap()[..16384].iter().map(|&t|t as i32).collect();
        let commit=modelos_core::memory::state::Commit {version:record,tokens:inputs.as_ptr(),rows:16384,keep:16384,position:0};
        assert_eq!(unsafe { modelos_core::memory::state::commit_batch(&commit,1) },0);
        slot.native_execution().unwrap().published(0);
        let request=slot.requests[0].as_mut().unwrap();
        request.bank=Some(0);request.frontier=16384;
        assert!(!request.checkpoints.after_chunk(16383));
        assert!(request.checkpoints.after_chunk(16384));
        let expected=slot.consumed(work(1)).unwrap().to_vec();
        assert_eq!(expected.len(),16384);
        slot.release(work(1)).unwrap();
        slot.reserve(work(3),&[17,18],3).unwrap();
        assert_eq!(slot.requests[0].as_ref().unwrap().prompt.as_ptr(),a);
        assert_eq!(slot.requests[0].as_ref().unwrap().prompt[16384],0);
        assert_eq!(slot.prompt(work(2)).unwrap()[32766],29);
        assert_eq!(slot.conversation.as_ref().unwrap().live_version(0).unwrap().position,16384);
        slot.release(work(3)).unwrap();slot.release(work(2)).unwrap();
        assert!(slot.reserve(work(4),&vec![1;32768],1).is_err());
        let mut continuation=expected.clone();continuation.push(31);
        slot.reserve(work(4),&continuation,1).unwrap();
        assert_eq!(slot.resumed(work(4)),16384);
        assert_eq!(slot.consumed(work(4)).unwrap(),expected);
        slot.release(work(4)).unwrap();
        let native=slot.native_execution.take().unwrap();
        drop(slot);
        // Each selected bank has its own real transfer regions and snapshot
        // extent. Payload bytes and device completion remain unexecuted here.
        let state_layout=crate::flash::state::allocation::StateLayout::for_model(&model).unwrap();
        let state_cpu=unsafe { alloc(state_layout.metadata) };assert!(!state_cpu.is_null());
        owner.memory.add_range(Tier::Ram,Range {address:state_cpu as u64,bytes:state_layout.metadata.size() as u64}).unwrap();
        let state_object=owner.memory.import(Kind::Program,Tier::Ram,Range {address:state_cpu as u64,bytes:state_layout.metadata.size() as u64}).unwrap();
        let state_host=owner.map_object(state_object,0xb500000000);
        let state_device=owner.map(0xb600000000,state_layout.metadata.size() as u64);
        let state_kv=owner.map(0xb700000000,state_layout.device.size() as u64);
        let state=unsafe { state_layout.bind(
            full(&state_host),core::slice::from_raw_parts(state_cpu.cast(),state_layout.metadata.size()),
            full(&state_device),full(&state_kv)) }.unwrap();
        unsafe { model.bind_native_state(state) }.unwrap();
        let maps=[&state_device,&state_kv];
        let banks:Vec<_>=(0..2).map(|bank| unsafe {
            BankBinding::after_activation(model.slot_schema(bank).unwrap(),&maps)
        }.unwrap()).collect();
        let snapshots:Vec<_>=(0..2).map(|bank|native.recovery_range_for(bank).unwrap()).collect();
        assert_eq!(native.recovery_range().unwrap().address(),snapshots[0].address());
        assert!(!snapshots[0].overlaps(snapshots[1]));
        assert!(native.recovery_range_for(2).is_err());
        for (bank,snapshot) in banks.iter().zip(&snapshots) {
            assert_eq!(snapshot.bytes(),layout.recovery.bytes);
            for direction in [Direction::Save,Direction::Restore] {
                let plan=unsafe { native.recovery_plan(&model,bank,3,&maps,direction) }.unwrap();
                assert_eq!(plan.copy_count(),if direction==Direction::Save {38}else{50});
                let payload=snapshot.address()+layout.recovery.payload;
                let mut copies:Vec<_>=(0..plan.copy_count()).map(|_|gpu::dma::DmaCopy {source:0,destination:0,release:0,bytes:0,value:0}).collect();
                let release=range(*snapshot,Span {offset:layout.recovery.release,bytes:4}).unwrap();
                plan.descriptors(&mut copies,release,1).unwrap();
                for descriptor in copies {
                    let address=if direction==Direction::Save {descriptor.destination}else{descriptor.source};
                    assert!(payload<=address && address+u64::from(descriptor.bytes)<=payload+layout.recovery.space.payload_bytes);
                }
            }
        }
        let first=unsafe { native.version_record(0).unwrap().read() };
        let second_record=unsafe { native.version_record(1) }.unwrap();
        assert_eq!(unsafe { modelos_core::memory::state::initialize(second_record) },0);
        native.published(1);
        let second=unsafe { second_record.read() };
        assert!(native.remember(2,second).is_err());
        native.remember(0,first).unwrap();native.remember(1,second).unwrap();
        assert!(native.version(0).is_none() && native.version(1).is_none());
        assert_eq!(native.saved_for(0).unwrap().version,first);
        assert_eq!(native.saved_for(1).unwrap().version,second);
        assert!(native.untracked().is_err());
        unsafe { native.restore_version_after_fence(0) }.unwrap();
        assert_eq!(native.version(0),Some(Version {epoch:first.epoch+1,..first}));
        assert!(native.version(1).is_none());
        assert_eq!(native.saved().unwrap().bank,1);
        assert!(unsafe { native.restore_version_after_fence(2) }.is_err());
        unsafe { second_record.write(Version {epoch:u64::MAX,..second}); }
        assert!(unsafe { native.restore_version_after_fence(1) }.is_err());
        assert_eq!(native.saved_for(1).unwrap().version,second);
        assert!(native.version(1).is_none());
        unsafe { second_record.write(second); }
        unsafe { native.restore_version_after_fence(1) }.unwrap();
        assert_eq!(native.version(1),Some(Version {epoch:second.epoch+1,..second}));
        assert!(native.saved().is_none());
        banked_gdn(&mut owner,&model,&banks,&maps);
        banked_qsa(&mut owner,&model,&banks,&maps);
        banked_commit::exercise(&mut owner,&model,&banks,&maps,&native);
        crate::flash::runtime::prompt::native_batch::tests::exercise(&model,native,&banks,&maps,cpu,host.virtual_address());
        drop(banks);unsafe { model.release_native_state(); }
        owner.retire(state_kv);owner.retire(state_device);owner.retire(state_host);
        unsafe { dealloc(state_cpu,state_layout.metadata); }
        owner.retire(device);owner.retire(host);unsafe { dealloc(cpu,allocation); }
    }).unwrap().join().unwrap();
}

// The same real two-bank allocation above also supplies the selected state
// mappings to the original per-slot GDN recipe. This records ABI/ownership;
// it does not execute device arithmetic or simulate completion.
fn banked_gdn(
    owner: &mut support::Owner,
    model: &Model<'_>,
    banks: &[BankBinding<'_>],
    state: &[&Mapping],
) {
    use crate::flash::{
        arch, native_gdn as gdn,
        vocabulary::{self as v, BankGroup, BankGroups},
    };
    use core::cell::{RefCell, UnsafeCell};
    use modelos_core::model::graph::Places;
    use modelos_core::{
        gpu::{entry::DriverWindows, execution::Key, launch::LocalStorage, program::Storage},
        model::graph::{self, Resolved},
    };
    let geometry = model.prompt().weights().geometry().unwrap();
    let groups = [
        BankGroup {
            bank: &banks[0],
            first: 0,
            rows: 1,
        },
        BankGroup {
            bank: &banks[1],
            first: 1,
            rows: 2,
        },
    ];
    let groups = BankGroups::new(&groups, 3).unwrap();
    let mut spans = Vec::new();
    for role in 11..=16 {
        let w = model.prompt().weights().tensor(0, role).unwrap();
        let bytes = u64::from(w.ne0) * u64::from(w.ne1.max(1)) * if w.kind == 0 { 4 } else { 2 };
        spans.push((w.data & !4095, (w.data + bytes).next_multiple_of(4096)));
    }
    spans.sort();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (a, b) in spans {
        if let Some(last) = merged.last_mut().filter(|last| a <= last.1) {
            last.1 = last.1.max(b);
        } else {
            merged.push((a, b));
        }
    }
    let weights: Vec<_> = merged
        .into_iter()
        .map(|(a, b)| owner.map(a, b - a))
        .collect();
    let inputs = owner.map_in(Tier::Ram, 0xb800000000, 4 << 20);
    struct Ports<'a>(&'a Mapping);
    impl Places for Ports<'_> {
        fn weight(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
            unreachable!()
        }
        fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
            unreachable!()
        }
        fn live(&self, _: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
            let (at, n) = match role {
                v::GDN_MIXED => (0, 8 * 2560 * 4),
                v::GDN_QKV => (1 << 20, 8 * 10240 * 4),
                v::GDN_Z => (2 << 20, 8 * 6144 * 4),
                _ => unreachable!(),
            };
            Ok((self.0.virtual_address() + at, n))
        }
    }
    let mut raw = vec![0; arch::GRAPH_BYTES];
    let n = arch::decode_gdn_suffix(model, 0, false, &mut raw).unwrap();
    let graph = Graph::parse(&raw[..n]).unwrap();
    let mut offsets = [0; modelos_core::model::graph::MAX_BUFFERS];
    let bytes = graph.layout(3, &mut offsets).unwrap();
    let arena = owner.map(0xa000000000, bytes);
    struct Trace<'m, 'a, 'image> {
        model: &'m Model<'image>,
        groups: BankGroups<'m, 'a>,
        maps: &'m [&'a Mapping],
        calls: RefCell<Vec<(u32, Vec<u8>, [u32; 3], [u32; 3])>>,
    }
    impl Trace<'_, '_, '_> {
        fn emit(
            &self,
            op: &str,
            layer: u32,
            rows: u32,
            o: &[Resolved],
        ) -> modelos_core::Result<()> {
            assert_eq!(op, "native_gdn");
            let range = |i: usize| {
                crate::flash::program::locate(self.maps, o[i].value, o[i].bytes).unwrap()
            };
            let role = |name| self.model.prompt().kernel_role(name).unwrap().unwrap();
            self.model
                .native_gdn_banked_phase_calls(
                    &gdn::Read {
                        layer,
                        rows,
                        bank: self.groups.groups()[0].bank,
                        mixed: range(0),
                        qkv: range(1),
                        z: range(2),
                        keep: None,
                        convolved: range(4),
                        gate: range(5),
                        beta: range(6),
                        output: range(7),
                    },
                    self.groups,
                    [
                        role(gdn::ab_key(rows).unwrap()),
                        role(gdn::CONV_KEY),
                        role(gdn::step_key(true, false)),
                    ],
                    gdn::Phase::All,
                    &[],
                    self.maps,
                    &mut |c| {
                        self.calls.borrow_mut().push((
                            c.index,
                            c.parameters.to_vec(),
                            c.grid,
                            c.block,
                        ));
                        Ok(())
                    },
                )
                .map_err(|_| modelos_core::Error::Invalid)
        }
    }
    {
        let mut maps = state.to_vec();
        maps.extend(weights.iter());
        maps.extend([&inputs, &arena]);
        let trace = Trace {
            model,
            groups,
            maps: &maps,
            calls: RefCell::new(Vec::new()),
        };
        graph::compose(
            &graph,
            &Ports(&inputs),
            0..1,
            1 << arch::segment::ATTENTION,
            3,
            arena.virtual_address(),
            core::convert::identity,
            |op, layer, rows, operands| trace.emit(op, layer, rows, operands),
        )
        .unwrap();
        let calls = trace.calls.borrow();
        assert_eq!(calls.len(), 5);
        let mut padded = vec![0; gdn::STEP_BYTES];
        padded[..calls[2].1.len()].copy_from_slice(&calls[2].1);
        let ab = crate::flash::record::<gdn::Ab>(&padded, 0).unwrap();
        assert_eq!(
            (ab.mixed, ab.rows, ab.hidden, ab.heads),
            (inputs.virtual_address(), 3, geometry.n, geometry.hv)
        );
        assert_eq!(calls[2].2, [geometry.hv, 1, 1]);
        let (address, bytes) = crate::flash::state::gdn_layer(model.state().unwrap(), 0).unwrap();
        let conv_at = model.prompt().weights().state().unwrap().gdn_conv_offset;
        for (index, group) in groups.groups().iter().enumerate() {
            padded.fill(0);
            padded[..calls[index].1.len()].copy_from_slice(&calls[index].1);
            let conv = crate::flash::record::<gdn::Conv>(&padded, 0).unwrap();
            padded.fill(0);
            padded[..calls[index + 3].1.len()].copy_from_slice(&calls[index + 3].1);
            let step = crate::flash::record::<gdn::Step>(&padded, 0).unwrap();
            let bank = model.bank_operand(group.bank, address, bytes).unwrap();
            let first = u64::from(group.first);
            assert_eq!(conv.history, bank.address() + conv_at);
            assert_eq!(
                conv.qkv,
                inputs.virtual_address() + (1 << 20) + first * 10240 * 4
            );
            assert_eq!(
                conv.output,
                arena.virtual_address() + offsets[0] + first * 10240 * 4
            );
            assert!(!conv.commit);
            assert_eq!(
                (calls[index].2, calls[index].3),
                ([80, group.rows, 1], [128, 1, 1])
            );
            assert_eq!(step.state, bank.address());
            assert_eq!(step.convolved, conv.output);
            assert_eq!(step.gate, ab.gate + first * u64::from(geometry.hv) * 4);
            assert_eq!(step.beta, ab.beta + first * u64::from(geometry.hv) * 4);
            assert_eq!(
                step.z,
                inputs.virtual_address() + (2 << 20) + first * u64::from(geometry.zv) * 4
            );
            assert_eq!(
                step.output,
                arena.virtual_address() + offsets[3] + first * u64::from(geometry.zv) * 4
            );
            assert_eq!(
                (step.rows, step.keep, step.first_output, step.groups.count),
                (group.rows, 0, 0, 0)
            );
        }
    }
    let roles = [
        gdn::ab_key(3).unwrap(),
        gdn::CONV_KEY,
        gdn::step_key(true, false),
    ]
    .map(|name| model.prompt().kernel_role(name).unwrap().unwrap());
    let registry::Modules {
        modules,
        code,
        indices,
        mut templates,
        max_local,
    } = registry::modules_with(model, owner, &roles);
    let command = owner.map_in(Tier::Ram, 0x4000000000, (1 << 20) + 8192);
    let windows = DriverWindows {
        shared: 0x5000000000,
        local: 0x5800000000,
    };
    let (entries, functions) = registry::register(
        model,
        &indices,
        &modules,
        &code,
        &mut templates,
        command.virtual_address(),
        &windows,
    );
    let (_, local_bytes) = LocalStorage::requirements(max_local, 512).unwrap();
    let local_map = owner.map(0x6000000000, local_bytes);
    {
        let mut maps = state.to_vec();
        maps.extend(weights.iter());
        maps.extend(code.iter());
        maps.extend([&inputs, &arena, &command, &local_map]);
        let works = [
            Work {
                handle: modelos_core::Handle {
                    slot: 1,
                    generation: 1,
                },
                request: 1,
                position: 3,
                token: 17,
                count: 1,
            },
            Work {
                handle: modelos_core::Handle {
                    slot: 2,
                    generation: 1,
                },
                request: 2,
                position: 19,
                token: 29,
                count: 2,
            },
        ];
        let mut stage = vec![0; 1 << 20];
        let mut push = vec![0; 1024];
        let signal = UnsafeCell::new(0);
        let program = {
            let table = groups.groups().to_vec();
            model
                .compile_graph(
                    &graph,
                    0..1,
                    1 << arch::segment::ATTENTION,
                    3,
                    arena.virtual_address(),
                    &Ports(&inputs),
                    &[],
                    &[],
                    crate::flash::vocabulary::StateBanks::Groups(BankGroups::new(&table, 3).unwrap()),
                    None,
                    crate::flash::program::Registry {
                        entries: &entries,
                        functions: &functions,
                    },
                    Storage {
                        descriptors: MappedRange::new(&command, 0, 1 << 20).unwrap(),
                        descriptor_source: None,
                        descriptor_bytes: &mut stage,
                        push: MappedRange::new(&command, 1 << 20, 4096).unwrap(),
                        push_words: &mut push,
                        signal: MappedRange::new(&command, (1 << 20) + 4096, 4).unwrap(),
                        signal_cpu: &signal,
                        value: 91,
                        windows: DriverWindows {
                            shared: windows.shared,
                            local: windows.local,
                        },
                        local: LocalStorage {
                            address: local_map.virtual_address(),
                            bytes: local_map.bytes(),
                            bytes_per_thread: max_local,
                            tpc_slots: 512,
                        },
                        timing: None,
                        initialize_context: true,
                    },
                    Key {
                        program: 1,
                        segment: 1,
                        bindings: 1,
                    },
                    &works,
                    &works,
                    &maps,
                    &[],
                    v::MtpRows::all(3),
                )
                .unwrap()
        };
        assert_eq!(program.recording().kernels, 5);
        assert_eq!(program.step(7, 0).unwrap().batch(), &works);
    }
    owner.retire(local_map);
    owner.retire(command);
    for mapping in code {
        owner.retire(mapping);
    }
    owner.retire(arena);
    owner.retire(inputs);
    for mapping in weights {
        owner.retire(mapping);
    }
}

#[test]
fn native_activation_without_a_drafter_charges_no_mtp_frame() {
    std::thread::Builder::new().stack_size(32 << 20).spawn(|| {
        use std::process::Command;
        let data=crate::flash::runtime::tests::physical_parts().unwrap();
        let source=Model::parse(&data).unwrap();
        let g=source.prompt().weights().geometry().unwrap();
        let geometry=serde_json::json!({"n":g.n,"hc":g.hc,"layers":g.layers,"experts":g.experts,"top_k":g.top_k,
            "heads":g.heads,"kv_heads":g.kv_heads,"head_dim":g.head_dim,"rope_dims":g.rope_dims,
            "idx_heads":g.idx_heads,"idx_dim":g.idx_dim,"idx_top_k":g.idx_top_k});
        // The existing producer declares no --mtp/--spec. This is a host
        // configuration fixture over the installed immutable weights.
        let output=Command::new("python3").current_dir(concat!(env!("CARGO_MANIFEST_DIR"),"/.."))
            .arg("-c").arg("import json,sys; from models.flash.live import native; sys.stdout.buffer.write(native(json.loads(sys.argv[1]),['--max-context',sys.argv[2]],cache_blob=int(sys.argv[3])))")
            .arg(geometry.to_string()).arg(source.image().description().context.to_string())
            .arg(source.live().plan.cache_blob.to_string()).output().unwrap();
        assert!(output.status.success(),"{}",std::string::String::from_utf8_lossy(&output.stderr));
        let declaration=output.stdout;
        let mut model=Model::parse(&data).unwrap();
        model.live=crate::flash::Live::parse(&declaration).unwrap();
        model.slot_data=&declaration;
        let mut graphs=vec![0u8;16+size_of::<modelos_core::image::ProgramContext>()];
        let context=source.image().graphs.context().unwrap();
        let graph_bytes=graphs.len() as u32;
        graphs[4..8].copy_from_slice(&graph_bytes.to_le_bytes());
        graphs[8..12].copy_from_slice(&16u32.to_le_bytes());
        unsafe { core::ptr::copy_nonoverlapping(core::ptr::from_ref(&context).cast::<u8>(),graphs.as_mut_ptr().add(16),size_of_val(&context)); }
        model.image.graphs=modelos_core::image::Graphs::parse(&graphs,0).unwrap();
        assert!(!model.composed_draft_declared().unwrap());
        let mut raw_graph=vec![0;crate::flash::arch::GRAPH_BYTES];
        let n=crate::flash::arch::prompt_pass(&model,&mut raw_graph).unwrap();
        let graph=Graph::parse(&raw_graph[..n]).unwrap();
        let composition=CompositionLayout::new(&model,&graph,170,2048).unwrap();
        let layout=NativeExecutionLayout::new(&model,composition).unwrap();
        assert!(layout.mtp.is_none());
        assert_eq!((layout.mtp_host.bytes,layout.mtp_device.bytes),(0,0));
        assert!(layout.ports.is_some());
        let allocation=Layout::from_size_align(layout.frame.size().next_multiple_of(4096),layout.frame.align()).unwrap();
        let cpu=unsafe { alloc(allocation) };assert!(!cpu.is_null());
        let mut owner=support::Owner::new();
        let physical=Range { address:cpu as u64,bytes:allocation.size() as u64 };
        owner.memory.add_range(Tier::Ram,physical).unwrap();
        let object=owner.memory.import(Kind::Program,Tier::Ram,physical).unwrap();
        let host=owner.map_object(object,0xb300000000);
        let device=owner.map(0xb400000000,layout.workspace.size() as u64);
        let mut args=unsafe { NativeExecutionArguments::initialize(layout,core::slice::from_raw_parts_mut(cpu,layout.frame.size())) }.unwrap();
        unsafe { args.bind_mapping(full(&host)) }.unwrap();
        let (_,frame)=args.finish(graph,full(&device)).unwrap();
        let work=Work { handle:modelos_core::resources::Handle {slot:1,generation:1},request:1,position:0,token:17,count:1 };
        assert!(unsafe { frame.mtp(&model,work) }.unwrap().is_none());
        let window=unsafe { frame.window(&model,&[17],0,true,true) }.unwrap();
        assert!(window.self_commits());
        assert_eq!(window.inputs().tokens(),[17]);
        assert!(frame.recovery_range().unwrap().bytes()!=0);
        assert!(unsafe { frame.conversation().tokens(0) }.unwrap().is_empty());
        owner.retire(device);owner.retire(host);unsafe { dealloc(cpu,allocation); }
    }).unwrap().join().unwrap();
}

#[test]
fn native_activation_views_share_charged_objects_without_initializing_state() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let model = Model::parse(&data).unwrap();
            let mut raw_graph = vec![0; crate::flash::arch::GRAPH_BYTES];
            let n = crate::flash::arch::prompt_pass(&model, &mut raw_graph).unwrap();
            let graph = Graph::parse(&raw_graph[..n]).unwrap();
            let composition = CompositionLayout::new(&model, &graph, 170, 2048).unwrap();
            let layout = NativeExecutionLayout::new(&model, composition).unwrap();
            assert_eq!(layout.composition.rows, model.prompt().chunk());
            assert_eq!(layout.window.capacity, 8);
            assert_eq!(
                u64::from(layout.mtp.unwrap().capacity),
                model.image().description().context
            );
            assert!(layout.window_host.offset >= composition.frame.size() as u64);
            assert!(layout.window_device.offset >= composition.arena_bytes);
            assert!(layout.mtp_host.offset >= layout.window_host.offset + layout.window_host.bytes);
            assert!(
                layout.mtp_device.offset
                    >= layout.window_device.offset + layout.window_device.bytes
            );
            assert_eq!(layout.recovery.space.region_capacity, 38);
            assert!(
                layout.conversation_host.offset
                    >= layout.recovery_host.offset + layout.recovery_host.bytes
            );
            assert_eq!(
                layout.conversation_host.bytes,
                layout.conversation.storage.size() as u64
            );
            let allocation = Layout::from_size_align(
                layout.frame.size().next_multiple_of(4096),
                layout.frame.align(),
            )
            .unwrap();
            let cpu = unsafe { alloc(allocation) };
            assert!(!cpu.is_null());
            let sentinel = layout.recovery_host.offset as usize + layout.recovery.payload as usize;
            let conversation_sentinel =
                (layout.conversation_host.offset + layout.conversation_host.bytes - 4096) as usize;
            unsafe {
                cpu.add(sentinel).write(0xa7);
                cpu.add(conversation_sentinel).write(0x3c);
            }
            let mut owner = support::Owner::new();
            let physical = Range {
                address: cpu as u64,
                bytes: allocation.size() as u64,
            };
            owner.memory.add_range(Tier::Ram, physical).unwrap();
            let object = owner
                .memory
                .import(Kind::Program, Tier::Ram, physical)
                .unwrap();
            let host = owner.map_object(object, 0xb300000000);
            let device = owner.map(0xb400000000, layout.workspace.size() as u64);
            let host_range = MappedRange::new(&host, 0, layout.frame.size() as u64).unwrap();
            let mut args = unsafe {
                NativeExecutionArguments::initialize(
                    layout,
                    core::slice::from_raw_parts_mut(cpu, layout.frame.size()),
                )
            }
            .unwrap();
            assert!(args.finish(graph, full(&device)).is_err());
            let short = MappedRange::new(&host, 0, layout.frame.size() as u64 - 1).unwrap();
            assert!(unsafe { args.bind_mapping(short) }.is_err());
            unsafe { args.bind_mapping(host_range) }.unwrap();
            assert!(unsafe { args.bind_mapping(host_range) }.is_err());
            assert!(args.finish(graph, host_range).is_err());
            assert!(args
                .finish(
                    graph,
                    MappedRange::new(&device, 0, layout.workspace.size() as u64 - 1).unwrap()
                )
                .is_err());
            let (composition, native) = args.finish(graph, full(&device)).unwrap();
            assert!(native.port_host(model.live().roles.tok).unwrap().is_none());
            assert_eq!(composition.layout().rows, model.prompt().chunk());
            assert_eq!(unsafe { cpu.add(sentinel).read() }, 0xa7);
            assert_eq!(unsafe { cpu.add(conversation_sentinel).read() }, 0x3c);
            let conversation = native.conversation();
            let recovery = native.recovery_range().unwrap();
            let last_payload = conversation.payload(ConversationLayout::SLOTS - 1).unwrap();
            assert!(
                last_payload.address() <= host.virtual_address() + conversation_sentinel as u64
            );
            assert!(
                host.virtual_address() + (conversation_sentinel as u64)
                    < last_payload.address() + last_payload.bytes()
            );
            let mut payloads = Vec::new();
            for slot in 0..ConversationLayout::SLOTS {
                assert!(unsafe { conversation.tokens(slot) }.unwrap().is_empty());
                let payload = conversation.payload(slot).unwrap();
                assert_eq!(payload.mapping().object(), object);
                assert_eq!(payload.bytes(), layout.recovery.space.payload_bytes);
                assert!(!payload.overlaps(recovery));
                assert!(payloads
                    .iter()
                    .all(|&p| !payload.overlaps(p)));
                payloads.push(payload);
            }
            for bank in 0..layout.banks {
                let record = unsafe { native.version_record(bank) }.unwrap();
                assert_eq!(unsafe { record.read() }, Version::default());
            }
            assert!(unsafe { native.version_record(layout.banks) }.is_err());
            for rows in [1, 3, 8] {
                let tokens: Vec<_> = (17..17 + rows).collect();
                let window =
                    unsafe { native.window(&model, &tokens, 2048, rows == 1, true) }.unwrap();
                assert_eq!(window.inputs().tokens(), tokens);
                assert_eq!(window.inputs().rows(), rows);
                assert_eq!(window.layout().capacity, layout.window.capacity);
                assert_eq!(window.inputs().arena().mapping().object(), device.object());
                let work = Work {
                    handle: modelos_core::resources::Handle {
                        slot: 1,
                        generation: 1,
                    },
                    request: 1,
                    position: 2048,
                    token: 17,
                    count: 1,
                };
                let mtp = unsafe { native.mtp(&model, work) }.unwrap().unwrap();
                assert_eq!(mtp.work(), &[work]);
                assert_eq!(mtp.arena().unwrap().mapping().object(), device.object());
            }
            let raw = model.image().part(Part::State).unwrap().unwrap();
            let mut regions =
                vec![Region::default(); layout.recovery.space.region_capacity as usize];
            state::running_regions(raw, 2048, &mut regions).unwrap();
            let schema = model.slot_schema(0).unwrap();
            let states: Vec<_> = if schema.ranges() != 0 {
                (0..schema.ranges())
                    .map(|i| {
                        let r = schema.range(i).unwrap();
                        owner.map(r.selected, r.bytes)
                    })
                    .collect()
            } else {
                let tensors = &model.image().tensors;
                (0..tensors.maps())
                    .filter_map(|i| {
                        let a = tensors.alias(i).unwrap();
                        let b = tensors.bank(a.bank).unwrap();
                        regions
                            .iter()
                            .any(|r| {
                                [r.address, r.mirror]
                                    .into_iter()
                                    .any(|p| a.va <= p && p < a.va + b.bytes)
                            })
                            .then(|| owner.map(a.va, b.bytes))
                    })
                    .collect()
            };
            let mappings: Vec<_> = states.iter().collect();
            let bank = unsafe { BankBinding::after_activation(schema, &mappings) }.unwrap();
            for slot in [0, ConversationLayout::SLOTS - 1] {
                unsafe { conversation.stage(slot, &vec![7; 2048]) }.unwrap();
                for (direction, count) in [(Direction::Save, 38), (Direction::Restore, 50)] {
                    let plan =
                        unsafe { conversation.plan(&model, slot, &bank, &mappings, direction) }
                            .unwrap();
                    assert_eq!(plan.copy_count(), count);
                    assert_eq!(plan.payload_bytes(), layout.conversation.payload_bytes);
                }
            }
            for (direction, count) in [(Direction::Save, 38), (Direction::Restore, 50)] {
                let plan =
                    unsafe { native.recovery_plan(&model, &bank, 2048, &mappings, direction) }
                        .unwrap();
                assert_eq!(plan.copy_count(), count);
                assert_eq!(plan.payload_bytes(), layout.recovery.space.payload_bytes);
                let mut descriptors: Vec<_> = (0..plan.copy_count())
                    .map(|_| modelos_core::gpu::dma::DmaCopy {
                        source: 0,
                        destination: 0,
                        release: 0,
                        bytes: 0,
                        value: 0,
                    })
                    .collect();
                let recovery = native.recovery_range().unwrap();
                let release = MappedRange::new(
                    &host,
                    recovery.address() - host.virtual_address() + layout.recovery.release,
                    4,
                )
                .unwrap();
                assert_eq!(
                    plan.descriptors(&mut descriptors, release, 1).unwrap(),
                    count
                );
                assert!(descriptors.iter().all(|d| d.bytes != 0));
            }
            assert!(
                unsafe { native.recovery_plan(&model, &bank, 2048, &[], Direction::Save) }.is_err()
            );
            assert_eq!(unsafe { cpu.add(sentinel).read() }, 0xa7);
            assert_eq!(unsafe { cpu.add(conversation_sentinel).read() }, 0x3c);
            let native =
                finished_request_live_key_resumes_only_the_same_idle_committed_bank(&model, native);
            checkpoint_serving(
                &mut owner,
                &model,
                composition,
                native,
                &bank,
                &mappings,
                &host,
                &device,
            );
            drop(bank);
            drop(mappings);
            for state in states {
                owner.retire(state);
            }
            owner.retire(device);
            owner.retire(host);
            unsafe {
                dealloc(cpu, allocation);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

fn finished_request_live_key_resumes_only_the_same_idle_committed_bank<'a>(
    model: &'a Model<'a>,
    native: NativeExecutionFrame<'a>,
) -> NativeExecutionFrame<'a> {
    use modelos_core::{
        memory::state::{self, Commit},
        model::Runtime as _,
    };
    // Host lifecycle/Version fixture: no tensor payload execution is claimed.
    let inputs = [10i32, 11, 12];
    let record = unsafe { native.version_record(0) }.unwrap();
    assert_eq!(unsafe { state::initialize(record) }, 0);
    let commit = Commit {
        version: record,
        tokens: inputs.as_ptr(),
        rows: 3,
        keep: 3,
        position: 0,
    };
    assert_eq!(unsafe { state::commit_batch(&commit, 1) }, 0);
    native.published(0);
    let version = native.version(0).unwrap();
    let mut slot = crate::flash::runtime::FlashSlot::device_less(6, model);
    slot.bind_native_execution(native);
    let work = |request, count| Work {
        handle: modelos_core::Handle {
            slot: 1,
            generation: 1,
        },
        request,
        position: 0,
        token: 10,
        count,
    };
    let first = work(1, 2);
    slot.reserve(first, &[10, 11], 4).unwrap();
    let at = slot.slot(first).unwrap();
    let request = slot.requests[at].as_mut().unwrap();
    // The completed bank consumed a generated input too. The final sampled
    // token at index 3 remains unconsumed and is not part of its reuse key.
    request.prompt[..4].copy_from_slice(&[10, 11, 12, 13]);
    request.frontier = version.position as u32;
    request.bank = Some(0);
    slot.release(first).unwrap();
    assert_eq!(
        slot.conversation.as_ref().unwrap().live_version(0),
        Some(version)
    );
    let next = work(2, 4);
    let prompt = [10, 11, 12, 99];
    slot.reserve(next, &prompt, 2).unwrap();
    assert_eq!(slot.resumed(next), 3);
    assert_eq!(
        slot.requests[slot.slot(next).unwrap()]
            .as_ref()
            .unwrap()
            .bank,
        Some(0)
    );
    let busy = work(3, 4);
    slot.reserve(busy, &prompt, 2).unwrap();
    assert_eq!(slot.resumed(busy), 0, "the live bank is already assigned");
    slot.release(busy).unwrap();
    slot.release(next).unwrap();
    let whole = work(4, 3);
    slot.reserve(whole, &prompt[..3], 2).unwrap();
    assert_eq!(
        slot.resumed(whole),
        0,
        "the last prompt row must still sample"
    );
    slot.release(whole).unwrap();
    let branch = work(5, 4);
    slot.reserve(branch, &[42, 11, 12, 99], 2).unwrap();
    assert_eq!(
        slot.resumed(branch),
        0,
        "the full dependency prefix matters"
    );
    slot.release(branch).unwrap();
    slot.native_untracked().unwrap();
    assert_eq!(slot.conversation.as_ref().unwrap().live_version(0), None);
    assert_eq!(slot.conversation.as_ref().unwrap().retained().count(), 0);
    let stale = work(6, 4);
    slot.reserve(stale, &prompt, 2).unwrap();
    assert_eq!(
        slot.resumed(stale),
        0,
        "untracked state has no canonical live receipt"
    );
    slot.release(stale).unwrap();
    slot.native_execution.take().unwrap()
}

#[path = "checkpoint_serving_tests.rs"]
mod checkpoint_serving_fixture;
use checkpoint_serving_fixture::checkpoint_serving;

// Original QSA recipes over the same real two-bank State allocation above.
fn banked_qsa(owner: &mut Owner, model: &Model<'_>, banks: &[BankBinding<'_>], state: &[&Mapping]) {
    use crate::flash::{
        arch, native_qsa as qsa,
        vocabulary::{self as v, BankGroup, BankGroups},
    };
    use core::cell::{RefCell, UnsafeCell};
    use modelos_core::{
        gpu::{entry::DriverWindows, execution::Key, launch::LocalStorage, program::Storage},
        model::graph::{self, Places, Resolved},
    };
    let g = model.prompt().weights().geometry().unwrap();
    let layer = g.attention_interval - 1;
    let groups = [
        BankGroup {
            bank: &banks[0],
            first: 0,
            rows: 1,
        },
        BankGroup {
            bank: &banks[1],
            first: 1,
            rows: 2,
        },
    ];
    let groups = BankGroups::new(&groups, 3).unwrap();
    let mut spans = Vec::new();
    for role in [22, 25, 26] {
        let w = model.prompt().weights().tensor(layer, role).unwrap();
        spans.push((
            w.data & !4095,
            (w.data + u64::from(w.ne0) * 4).next_multiple_of(4096),
        ));
    }
    let rot = model.rotary().unwrap();
    let bytes = u64::from(rot.max_pos) * u64::from(g.rope_dims / 2) * 4;
    for a in [rot.cos, rot.sin] {
        spans.push((a & !4095, (a + bytes).next_multiple_of(4096)));
    }
    spans.sort();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (a, b) in spans {
        if let Some(last) = merged.last_mut().filter(|last| a <= last.1) {
            last.1 = last.1.max(b);
        } else {
            merged.push((a, b));
        }
    }
    let weights: Vec<_> = merged
        .into_iter()
        .map(|(a, b)| owner.map(a, b - a))
        .collect();
    let input = owner.map_in(Tier::Ram, 0xb800000000, 16 << 20);
    let q = u64::from(g.heads) * u64::from(g.head_dim) * 4;
    let kv = u64::from(g.kv_heads) * u64::from(g.head_dim) * 4;
    let cap = u64::from(g.idx_top_k + 3);
    struct Ports<'a> {
        mapping: &'a Mapping,
        widths: [u64; 11],
    }
    impl Places for Ports<'_> {
        fn weight(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
            unreachable!()
        }
        fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
            unreachable!()
        }
        fn live(&self, _: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
            let i = (role - v::QSA_INDEX_KEY) as usize;
            Ok((
                self.mapping.virtual_address() + ((i as u64) << 20),
                self.widths[i] * 8,
            ))
        }
    }
    let ports = Ports {
        mapping: &input,
        widths: [
            u64::from(g.idx_dim) * 4,
            u64::from(g.idx_heads) * u64::from(g.idx_dim) * 4,
            16,
            u64::from(g.idx_heads) * 4,
            kv,
            kv,
            q * 2,
            u64::from(g.kv_heads) * 4,
            u64::from(g.heads) * 4,
            q,
            cap * 4,
        ],
    };
    struct Trace<'m, 'a, 'image> {
        model: &'m Model<'image>,
        groups: BankGroups<'m, 'a>,
        maps: &'m [&'a Mapping],
        calls: RefCell<Vec<(Vec<u8>, [u32; 3])>>,
    }
    impl Trace<'_, '_, '_> {
        fn emit(
            &self,
            op: &str,
            layer: u32,
            rows: u32,
            o: &[Resolved],
        ) -> modelos_core::Result<()> {
            let range = |i: usize| {
                crate::flash::program::locate(self.maps, o[i].value, o[i].bytes).unwrap()
            };
            let role = |name| self.model.prompt().kernel_role(name).unwrap().unwrap();
            let mut sink = |c: crate::flash::program::Call<'_>| {
                self.calls
                    .borrow_mut()
                    .push((c.parameters.to_vec(), c.grid));
                Ok(())
            };
            let bank = self.groups.groups()[0].bank;
            match op {
                "native_qsa_index" => self.model.native_qsa_banked_index_calls(
                    &qsa::IndexInput {
                        layer,
                        rows,
                        bank,
                        key: range(0),
                        query: range(1),
                        steps: range(2),
                        positions: range(3),
                        snapshot: range(4),
                        scores: range(5),
                        ids: range(6),
                    },
                    self.groups,
                    [
                        role(qsa::SNAPSHOT_KEY),
                        role(qsa::index_append_key(true)),
                        role(qsa::norm_rope_key(true)),
                        role(qsa::SCORES_KEY),
                        role(qsa::TOPK_KEY),
                    ],
                    &[],
                    self.maps,
                    &mut sink,
                ),
                "native_qsa_kv" => self.model.native_qsa_banked_kv_calls(
                    &qsa::KvInput {
                        layer,
                        rows,
                        bank,
                        key: range(0),
                        value: range(1),
                        steps: range(2),
                        positions: range(3),
                    },
                    self.groups,
                    [
                        role(qsa::norm_rope_key(true)),
                        role(qsa::FWHT_KEY),
                        role(qsa::kv_append_key(true)),
                    ],
                    &[],
                    self.maps,
                    &mut sink,
                ),
                "native_qsa_query" => self.model.native_qsa_query_calls(
                    &qsa::QueryInput {
                        layer,
                        rows,
                        query_gate: range(0),
                        positions: range(1),
                        output: range(2),
                    },
                    [role(qsa::norm_rope_key(true)), role(qsa::FWHT_KEY)],
                    &[],
                    self.maps,
                    &mut sink,
                ),
                "native_qsa_attention" => self.model.native_qsa_banked_attention_calls(
                    &qsa::AttentionInput {
                        layer,
                        rows,
                        bank,
                        query: range(0),
                        query_gate: range(1),
                        steps: range(2),
                        ids: range(3),
                        scratch: range(4),
                        attention: range(5),
                        output: range(6),
                    },
                    self.groups,
                    [
                        role(qsa::chunks_key(1).unwrap()),
                        role(qsa::MERGE_KEY),
                        role(qsa::FWHT_KEY),
                        role(qsa::GATE_KEY),
                    ],
                    &[],
                    self.maps,
                    &mut sink,
                ),
                _ => unreachable!(),
            }
            .map_err(|_| modelos_core::Error::Invalid)
        }
    }
    let roles = [
        qsa::SNAPSHOT_KEY,
        qsa::index_append_key(true),
        qsa::norm_rope_key(true),
        qsa::SCORES_KEY,
        qsa::TOPK_KEY,
        qsa::FWHT_KEY,
        qsa::kv_append_key(true),
        qsa::chunks_key(1).unwrap(),
        qsa::MERGE_KEY,
        qsa::GATE_KEY,
    ]
    .map(|name| model.prompt().kernel_role(name).unwrap().unwrap());
    let registry::Modules {
        modules,
        code,
        indices,
        mut templates,
        max_local,
    } = registry::modules_with(model, owner, &roles);
    let command = owner.map_in(Tier::Ram, 0x4000000000, (1 << 20) + 8192);
    let windows = DriverWindows {
        shared: 0x5000000000,
        local: 0x5800000000,
    };
    let (entries, functions) = registry::register(
        model,
        &indices,
        &modules,
        &code,
        &mut templates,
        command.virtual_address(),
        &windows,
    );
    let (_, local_bytes) = LocalStorage::requirements(max_local, 512).unwrap();
    let local = owner.map(0x6000000000, local_bytes);
    let current =
        crate::flash::state::qsa_layer(model.state().unwrap(), layer / g.attention_interval)
            .unwrap();
    let tail = u64::from(current.index_block - 1) * u64::from(current.index_width) * 4;
    let scratch = qsa::attention_scratch_floats(g.heads, g.head_dim, g.idx_top_k + 3).unwrap() * 4;
    for phase in 0..3 {
        let mut raw = vec![0; arch::GRAPH_BYTES];
        let n = match phase {
            0 => arch::decode_qsa_index(model, layer, &mut raw),
            1 => arch::decode_qsa_prepare(model, layer, &mut raw),
            _ => arch::decode_qsa_attention(model, layer, &mut raw),
        }
        .unwrap();
        let graph = Graph::parse(&raw[..n]).unwrap();
        let mut offsets = [0; modelos_core::model::graph::MAX_BUFFERS];
        let bytes = graph.layout(3, &mut offsets).unwrap();
        let arena = owner.map(0xa000000000, bytes);
        {
            let mut maps = state.to_vec();
            maps.extend(weights.iter());
            maps.extend(code.iter());
            maps.extend([&input, &arena, &command, &local]);
            let trace = Trace {
                model,
                groups,
                maps: &maps,
                calls: RefCell::new(Vec::new()),
            };
            graph::compose(
                &graph,
                &ports,
                layer..layer + 1,
                1 << arch::segment::ATTENTION,
                3,
                arena.virtual_address(),
                core::convert::identity,
                |op, layer, rows, operands| trace.emit(op, layer, rows, operands),
            )
            .unwrap();
            let calls = trace.calls.borrow();
            assert_eq!(calls.len(), [10, 10, 8][phase]);
            fn args<T: Copy>(data: &[u8]) -> T {
                let mut padded = [0; 1024];
                padded[..data.len()].copy_from_slice(data);
                crate::flash::record::<T>(&padded, 0).unwrap()
            }
            for (i, group) in groups.groups().iter().enumerate() {
                let first = u64::from(group.first);
                let selected = |a, n| model.bank_operand(group.bank, a, n).unwrap().address();
                if phase == 0 {
                    let snapshot = args::<qsa::Snapshot>(&calls[i * 5].0);
                    let append = args::<qsa::IndexAppend>(&calls[i * 5 + 1].0);
                    assert_eq!(snapshot.input, selected(current.running.tail, tail));
                    assert_eq!(
                        snapshot.output,
                        arena.virtual_address() + offsets[0] + first * tail
                    );
                    assert_eq!(append.tail, snapshot.input);
                    assert_eq!(
                        append.pooled,
                        selected(
                            current.running.pooled,
                            u64::from(current.running.pooled_rows) * u64::from(g.idx_dim) * 4
                        )
                    );
                    assert_eq!(
                        append.input,
                        input.virtual_address() + first * u64::from(g.idx_dim) * 4
                    );
                    assert_eq!(
                        (append.positions, append.steps),
                        (
                            ports.live(layer, v::QSA_INDEX_STEPS).unwrap().0 + first * 16,
                            group.rows
                        )
                    );
                    assert_eq!(calls[i * 5 + 4].1, [8, group.rows, 1]);
                } else if phase == 1 {
                    let append = args::<qsa::KvAppend>(&calls[i * 4 + 3].0);
                    let pool = current.pool;
                    let bytes = u64::from(pool.physical_slots) * u64::from(pool.page_size) * kv / 4;
                    assert_eq!(append.key, selected(pool.key, bytes));
                    assert_eq!(append.value, selected(pool.value, bytes));
                    assert_eq!(append.key_scale, selected(pool.key_scale, bytes / 32));
                    assert_eq!(
                        append.page_table,
                        selected(pool.page_table_va, u64::from(pool.logical_pages) * 4)
                    );
                    assert_eq!(
                        append.current_key,
                        ports.live(layer, v::QSA_KEY).unwrap().0 + first * kv
                    );
                    assert_eq!(
                        append.steps,
                        ports.live(layer, v::QSA_INDEX_STEPS).unwrap().0 + first * 16
                    );
                    assert_eq!(
                        calls[i * 4 + 3].1,
                        [g.kv_heads, g.head_dim / 64, 2 * group.rows]
                    );
                } else {
                    let chunk = args::<qsa::Chunks>(&calls[i * 4].0);
                    let pool = current.pool;
                    let bytes = u64::from(pool.physical_slots) * u64::from(pool.page_size) * kv / 4;
                    assert_eq!(chunk.pools.storage.key_q8, selected(pool.key, bytes));
                    assert_eq!(chunk.pools.storage.value_q8, selected(pool.value, bytes));
                    assert_eq!(
                        chunk.pools.page_table,
                        selected(pool.page_table_va, u64::from(pool.logical_pages) * 4)
                    );
                    assert_eq!(
                        chunk.query,
                        ports.live(layer, v::QSA_QUERY).unwrap().0 + first * q
                    );
                    assert_eq!(
                        chunk.ids,
                        ports.live(layer, v::QSA_IDS).unwrap().0 + first * cap * 4
                    );
                    assert_eq!(
                        chunk.accumulators,
                        arena.virtual_address() + offsets[0] + first * scratch
                    );
                    assert_eq!(calls[i * 4].1[2], group.rows);
                }
            }
            let works = [
                Work {
                    handle: modelos_core::Handle {
                        slot: 1,
                        generation: 1,
                    },
                    request: 1,
                    position: 3,
                    token: 17,
                    count: 1,
                },
                Work {
                    handle: modelos_core::Handle {
                        slot: 2,
                        generation: 1,
                    },
                    request: 2,
                    position: 19,
                    token: 29,
                    count: 2,
                },
            ];
            let mut stage = vec![0; 1 << 20];
            let mut push = vec![0; 1024];
            let signal = UnsafeCell::new(0);
            let program = model
                .compile_graph(
                    &graph,
                    layer..layer + 1,
                    1 << arch::segment::ATTENTION,
                    3,
                    arena.virtual_address(),
                    &ports,
                    &[],
                    &[],
                    crate::flash::vocabulary::StateBanks::Groups(groups),
                    None,
                    crate::flash::program::Registry {
                        entries: &entries,
                        functions: &functions,
                    },
                    Storage {
                        descriptors: MappedRange::new(&command, 0, 1 << 20).unwrap(),
                        descriptor_source: None,
                        descriptor_bytes: &mut stage,
                        push: MappedRange::new(&command, 1 << 20, 4096).unwrap(),
                        push_words: &mut push,
                        signal: MappedRange::new(&command, (1 << 20) + 4096, 4).unwrap(),
                        signal_cpu: &signal,
                        value: 91,
                        windows: DriverWindows {
                            shared: windows.shared,
                            local: windows.local,
                        },
                        local: LocalStorage {
                            address: local.virtual_address(),
                            bytes: local.bytes(),
                            bytes_per_thread: max_local,
                            tpc_slots: 512,
                        },
                        timing: None,
                        initialize_context: true,
                    },
                    Key {
                        program: 1,
                        segment: 1,
                        bindings: 1,
                    },
                    &works,
                    &works,
                    &maps,
                    &[],
                    v::MtpRows::all(3),
                )
                .unwrap();
            assert_eq!(program.recording().kernels, [10, 10, 8][phase] as u32);
            assert_eq!(program.step(7, 0).unwrap().batch(), &works);
        }
        owner.retire(arena);
    }
    owner.retire(local);
    owner.retire(command);
    for m in code {
        owner.retire(m);
    }
    owner.retire(input);
    for m in weights {
        owner.retire(m);
    }
}
