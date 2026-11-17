// SPDX-License-Identifier: MIT
//! Source quantizer packets and real Mapping bounds; no device arithmetic.
use modelos_models::qwen3_5::{quantization::{Quantization,SiluQuantization,ScaleLayout,Launch},Invocation};
use modelos_core::gpu::{checkpoint::MappedRange,Error,Result};
#[path="support/gpu_program.rs"] mod support;
#[path="support/capture_views.rs"] mod views;
#[derive(Clone)]
struct Fixture {kind:u32,b:u32,m:u32,k:u32,pk:u32,layout:u32,silu:bool,experts:u32,launch:Launch,
    shared:u32,views:Vec<(u64,u64)>,parameters:Vec<u8>}
fn word(p:&mut &[u8])->u32 {let v=u32::from_le_bytes(p[..4].try_into().unwrap());*p=&p[4..];v}
fn wide(p:&mut &[u8])->u64 {let v=u64::from_le_bytes(p[..8].try_into().unwrap());*p=&p[8..];v}
fn fixture(mut p:&[u8])->Fixture {
    let kind=word(&mut p);let b=word(&mut p);let m=word(&mut p);let k=word(&mut p);let pk=word(&mut p);
    let layout=word(&mut p);let silu=word(&mut p)!=0;let experts=word(&mut p);
    let grid=core::array::from_fn(|_|word(&mut p));let block=core::array::from_fn(|_|word(&mut p));
    let shared=word(&mut p);let bytes=word(&mut p) as usize;
    let views=(0..5).map(|_|(wide(&mut p),wide(&mut p))).collect();assert_eq!(p.len(),bytes);
    Fixture {kind,b,m,k,pk,layout,silu,experts,launch:Launch {grid,block},shared,views,parameters:p.to_vec()}
}
fn bank()->Vec<Fixture> {
    let data=std::fs::read(std::env::var_os("MODELOS_FP4_QUANTIZATION").expect("original FP4 quantizer bank")).unwrap();
    assert_eq!(&data[..8],b"MOSFP4Q1");let mut p=&data[8..];let count=word(&mut p);
    let f=(0..count).map(|_|{let n=word(&mut p) as usize;let f=fixture(&p[..n]);p=&p[n..];f}).collect();assert!(p.is_empty());f
}
impl Fixture {
    fn build(&self,v:&[MappedRange<'_>])->Result<Invocation> {
        let scale=if self.views[1].1==0 {None}else {Some(v[1])};
        if self.kind==0 {
            let layout=match self.layout {0=>ScaleLayout::Swizzled128x4,1=>ScaleLayout::Swizzled8x4,2=>ScaleLayout::Linear,_=>panic!("source scale layout")};
            Quantization {batches:self.b,rows:self.m,columns:self.k,padded_columns:self.pk,layout,launch:self.launch}.build(v[0],scale,v[2],v[3])
        }else {
            SiluQuantization {rows:self.m,columns:self.k,experts:self.experts,silu:self.silu,launch:self.launch}.build(v[0],scale,v[2],v[3],v[4])
        }
    }
    fn mapped_views(&self)->Vec<(u64,u64)> {
        // Null source arguments still need no runtime mapping; a harmless
        // fixture-only view lets fixed indices address the present operands.
        self.views.iter().enumerate().map(|(i,&(a,n))|if n==0 {(0x700000000+i as u64*4096,4)}else {(a,n)}).collect()
    }
}
#[test]
#[ignore="set MODELOS_FP4_QUANTIZATION to the original source bank; run with --include-ignored"]
fn all_original_quantizers_match_parameter_bytes_and_launch_dimensions() {
    let f=bank();assert!(!f.is_empty());let mut bytes=0;
    for f in &f {
        let mut owner=support::Owner::new();let rv=f.mapped_views();let maps=views::captured_maps(&mut owner,&rv);let v=views::capture_views(&maps,&rv);
        let call=f.build(&v).unwrap();assert_eq!(call.parameters(),f.parameters);assert_eq!(call.grid,f.launch.grid);
        assert_eq!(call.block,f.launch.block);assert_eq!(call.shared,f.shared);bytes+=call.parameters().len();
    }
    println!("original FP4 quantizers={} parameter_bytes={bytes} differences=0",f.len());
}
#[test]
#[ignore="set MODELOS_FP4_QUANTIZATION to the original source bank; run with --include-ignored"]
fn sixteen_rows_require_the_full_packed_output_and_padded_scale_bank() {
    let mut f=bank().into_iter().find(|f|f.kind==0).unwrap();f.m=16;
    // Force distinct source and padded column extents. Padding-only scale
    // rows stay physical, while packed output has precisely 16 real rows.
    f.pk=f.k+16;
    let sizes=[16*f.k as u64*2,4,16*f.pk as u64/2,128*((f.pk as u64+63)/64*4),4];
    let rv:Vec<_>=sizes.iter().enumerate().map(|(i,&n)|(0x400000000+i as u64*(1<<30),n)).collect();
    let mut owner=support::Owner::new();let maps=views::captured_maps(&mut owner,&rv);let mut v=views::capture_views(&maps,&rv);
    let call=f.build(&v).unwrap();assert_eq!(u32::from_le_bytes(call.parameters()[4..8].try_into().unwrap()),16);
    v[3]=MappedRange::new(v[3].mapping(),0,16*(f.pk as u64/16)).unwrap();
    assert!(matches!(f.build(&v),Err(Error::Bounds)));
    let mut v=views::capture_views(&maps,&rv);v[2]=MappedRange::new(v[2].mapping(),0,16*f.k as u64/2).unwrap();
    assert!(matches!(f.build(&v),Err(Error::Bounds)));
}
#[test]
#[ignore="set MODELOS_FP4_QUANTIZATION to the original source bank; run with --include-ignored"]
fn fused_activation_retains_two_inputs_and_each_experts_mask_and_scale() {
    let mut f=bank().into_iter().find(|f|f.kind==1).unwrap();assert!(f.silu);f.m=32;f.experts=2;
    let sizes=[32*f.k as u64*4,8,32*f.k as u64/2,2*128*((f.k as u64+63)/64*4),8];
    let rv:Vec<_>=sizes.iter().enumerate().map(|(i,&n)|(0x400000000+i as u64*(1<<30),n)).collect();
    let mut owner=support::Owner::new();let maps=views::captured_maps(&mut owner,&rv);let v=views::capture_views(&maps,&rv);
    assert!(f.build(&v).is_ok());
    for (i,n) in [(0,32*f.k as u64*2),(1,4),(4,4)] {
        let mut short=views::capture_views(&maps,&rv);short[i]=MappedRange::new(short[i].mapping(),0,n).unwrap();
        assert!(matches!(f.build(&short),Err(Error::Bounds)));
    }
    f.m=31;assert!(matches!(f.build(&v),Err(Error::Invalid)));
}
