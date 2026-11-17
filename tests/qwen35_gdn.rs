// SPDX-License-Identifier: MIT
//! Source ABI, real Mapping views and original metadata; no GPU arithmetic.
use modelos_core::gpu::{checkpoint::MappedRange, Cubin, Error};
use modelos_models::qwen3_5::gdn::{Buffers, Invocation, Op, Specialization};
#[path = "support/gpu_program.rs"] mod support;

struct Fixture {
    spec: Specialization,
    rows: u32,
    views: Vec<(u64,u64)>,
    launches: Vec<([u32;3],[u32;3],u32,Vec<u8>)>,
}
fn fixture() -> Fixture {
    let mut raw: &[u8] = include_bytes!("fixtures/qwen35-gdn.bin");
    assert_eq!(&raw[..8], b"MOSGDN01"); raw=&raw[8..];
    fn word(raw:&mut &[u8])->u32 {let x=u32::from_le_bytes(raw[..4].try_into().unwrap()); *raw=&raw[4..]; x}
    fn wide(raw:&mut &[u8])->u64 {let x=u64::from_le_bytes(raw[..8].try_into().unwrap()); *raw=&raw[8..]; x}
    let spec=Specialization {
        key_heads:word(&mut raw),value_heads:word(&mut raw),key_dim:word(&mut raw),value_dim:word(&mut raw),
        conv_width:word(&mut raw),state_slots:word(&mut raw),conv_tile:word(&mut raw),recurrent_value_tile:word(&mut raw),
        conv_threads:word(&mut raw),recurrent_threads:word(&mut raw),norm_threads:word(&mut raw),recurrent_shared:word(&mut raw),
        scale_bits:word(&mut raw),epsilon_bits:word(&mut raw),
    };
    let rows=word(&mut raw);
    let views=(0..17).map(|_|(wide(&mut raw),wide(&mut raw))).collect();
    let launches=(0..3).map(|_|{
        let grid=core::array::from_fn(|_|word(&mut raw));
        let block=core::array::from_fn(|_|word(&mut raw));
        let shared=word(&mut raw);let n=word(&mut raw) as usize;
        let data=raw[..n].to_vec();raw=&raw[n..];(grid,block,shared,data)
    }).collect();
    assert!(raw.is_empty());
    Fixture {spec,rows,views,launches}
}
fn buffers<'a>(v: &[MappedRange<'a>]) -> Buffers<'a> {
    Buffers {
        projected_qkvz:v[0],projected_ba:v[1],conv_state:v[2],initial_state:v[3],final_state:v[4],state_indices:v[5],
        conv_weight:v[6],a_log:v[7],dt_bias:v[8],norm_weight:v[9],qkv:v[10],z:v[11],b:v[12],a:v[13],
        value:v[14],normalized:v[15],rstd:v[16],
    }
}
fn captured_maps(owner: &mut support::Owner, views:&[(u64,u64)]) -> Vec<modelos_core::gpu::page_tables::Mapping> {
    let mut ranges:Vec<_>=views.iter().map(|&(va,n)|(va & !4095,(va+n+4095)&!4095)).collect();
    ranges.sort_unstable();
    let mut merged:Vec<(u64,u64)>=Vec::new();
    for (lo,hi) in ranges {
        if let Some(last)=merged.last_mut() {
            if lo<=last.1 {last.1=last.1.max(hi);continue;}
        }
        merged.push((lo,hi));
    }
    merged.into_iter().map(|(lo,hi)|owner.map(lo,hi-lo)).collect()
}
fn capture_views<'a>(maps:&'a [modelos_core::gpu::page_tables::Mapping],views:&[(u64,u64)])->Vec<MappedRange<'a>> {
    views.iter().map(|&(va,n)| {
        let m=maps.iter().find(|m|m.virtual_address()<=va && va+n<=m.virtual_address()+m.bytes()).unwrap();
        MappedRange::new(m,va-m.virtual_address(),n).unwrap()
    }).collect()
}
#[test]
fn original_operand_views_reconstruct_all_three_parameter_banks() {
    let f=fixture();let mut owner=support::Owner::new();let maps=captured_maps(&mut owner,&f.views);
    let views=capture_views(&maps,&f.views);let mut calls=Vec::new();
    f.spec.decode(f.rows,&buffers(&views),|call|{calls.push(call);Ok(())}).unwrap();
    assert_eq!(calls.iter().map(|c|c.op).collect::<Vec<_>>(),[Op::Convolution,Op::Recurrence,Op::GatedNorm]);
    for (c,(grid,block,shared,parameters)) in calls.iter().zip(&f.launches) {
        assert_eq!((&c.grid,&c.block,c.shared), (grid,block,*shared));
        assert_eq!(c.parameters(),parameters);
    }
}
#[test]
fn relocated_b16_uses_separate_version_banks_and_dynamic_row_grids() {
    let f=fixture();let mut owner=support::Owner::new();let map=owner.map(0x400000000,256<<20);
    let mut at=0u64;
    let views:Vec<_>=f.views.iter().enumerate().map(|(i,&(_,n))| {
        // State and weights keep their source dimensions; row buffers grow.
        let bytes=if [0,1,5,10,11,12,13,14,15,16].contains(&i) {n/f.rows as u64*16} else {n};
        let v=MappedRange::new(&map,at,bytes).unwrap();at=(at+bytes+4095)&!4095;v
    }).collect();
    let mut calls:Vec<Invocation>=Vec::new();
    f.spec.decode(16,&buffers(&views),|c|{calls.push(c);Ok(())}).unwrap();
    assert_eq!(calls[0].grid[0],16);
    assert_eq!(calls[1].grid[1],16*f.spec.value_heads);
    assert_eq!(calls[2].grid[0],16*f.spec.value_heads);
    let p=calls[1].parameters();
    let pointer=|at|u64::from_le_bytes(p[at..at+8].try_into().unwrap());
    assert_eq!(pointer(48),views[3].address());assert_eq!(pointer(56),views[4].address());
    assert_ne!(pointer(48),pointer(56));
    assert_eq!(&p[80..96],&[0;16]);
}
#[test]
fn short_final_state_refuses_before_any_program_is_appended() {
    let f=fixture();let mut owner=support::Owner::new();let maps=captured_maps(&mut owner,&f.views);
    let views=capture_views(&maps,&f.views);let mut b=buffers(&views);
    b.final_state=MappedRange::new(b.final_state.mapping(),b.final_state.address()-b.final_state.mapping().virtual_address(),4096).unwrap();
    let mut calls=0;
    assert_eq!(f.spec.decode(f.rows,&b,|_|{calls+=1;Ok(())}),Err(Error::Bounds));assert_eq!(calls,0);
}
#[test]
fn refusal_from_the_common_recorder_is_propagated() {
    let f=fixture();let mut owner=support::Owner::new();let maps=captured_maps(&mut owner,&f.views);
    let views=capture_views(&maps,&f.views);let mut calls=0;
    assert_eq!(f.spec.decode(f.rows,&buffers(&views),|_|{calls+=1;Err(Error::NoSpace)}),Err(Error::NoSpace));assert_eq!(calls,1);
}
#[test]
#[ignore = "original cubins: set MODELOS_GDN_CAPTURE and run with --include-ignored"]
fn original_elf_admits_the_recorded_abi_boundaries() {
    let dir=std::path::PathBuf::from(std::env::var_os("MODELOS_GDN_CAPTURE").expect("original capture directory"));
    let fixture=fixture();
    for ((file,name),(_,_,_,parameters)) in include_str!("fixtures/qwen35-gdn-modules.txt").lines()
        .map(|line|line.split_once('\t').unwrap()).zip(&fixture.launches) {
        let module=std::fs::read(dir.join(file)).unwrap();let cubin=Cubin::parse(&module).unwrap();let kernel=cubin.kernel(name).unwrap();
        assert_eq!(kernel.parameter_bytes as usize,parameters.len());
        let expected:Vec<_>=kernel.parameters().map(|p|p.unwrap()).collect();
        assert_eq!(expected.len(),match name {"_fused_qkvzba_causal_conv1d_update_contiguous_kernel"=>11,"fused_recurrent_gated_delta_rule_packed_decode_kernel"=>12,_=>14});
    }
}
