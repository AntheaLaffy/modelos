// SPDX-License-Identifier: MIT
//! C owner metadata staging, CPU-only. No GPU transfer, allocation or Commit.
use core::{mem::{align_of,size_of,MaybeUninit},slice};
use crate::{vllm_attention::Shape,vllm_metadata::{Layout,Metadata,Sequence},
    vllm_ffi::{range,overlap,StepV1}};
#[repr(C)]
pub struct SequenceV1 {pub token_id:u32,pub length:u32,pub pages:*const u32,pub page_count:usize}
#[repr(C)]
pub struct MetadataV1 {
    pub version:u32,pub structure_bytes:u32,pub phase:u32,pub rows:u32,
    pub cache_blocks:u32,pub reserved:u32,
    pub sequences:*const SequenceV1,pub sequence_count:usize,
    pub prefill_tokens:*const u32,pub prefill_count:usize,
    pub staging:*mut u8,pub staging_bytes:usize,
    pub gpu_base:u64,pub gpu_bytes:u64,pub generation:u64,
}
#[repr(C)]
#[derive(Clone,Copy)]
pub struct MetadataViewsV1 {
    pub version:u32,pub structure_bytes:u32,pub phase:u32,pub rows:u32,
    pub cache_blocks:u32,pub metadata_bytes:u32,pub gpu_base:u64,pub generation:u64,
    pub ids_i32:u64,pub positions_i64:u64,pub slots_i64:u64,pub query_cu:u64,
    pub key_cu:u64,pub used_key:u64,pub block_table:u64,
}
fn shape(phase:u32,rows:u32)->Option<Shape>{match(phase,rows){
    (0,1|16)=>Some(Shape::Decode{sequences:rows}),(1,1..=2048)=>Some(Shape::Prefill{tokens:rows}),_=>None}}
fn gpu_range(base:u64,bytes:u64)->bool{base!=0 && base&15==0 && base.checked_add(bytes).is_some_and(|end|end<=1<<57)}
fn views(c:&MetadataV1,l:Layout)->MetadataViewsV1 {
    MetadataViewsV1{version:1,structure_bytes:size_of::<MetadataViewsV1>()as u32,
        phase:c.phase,rows:c.rows,cache_blocks:c.cache_blocks,metadata_bytes:l.bytes,gpu_base:c.gpu_base,generation:c.generation,
        ids_i32:c.gpu_base+u64::from(l.ids),positions_i64:c.gpu_base+u64::from(l.positions),
        slots_i64:c.gpu_base+u64::from(l.slots),query_cu:if c.phase==1{c.gpu_base+u64::from(l.query_cu)}else{0},
        key_cu:c.gpu_base+u64::from(l.key_cu),used_key:c.gpu_base+u64::from(l.used_key),
        block_table:c.gpu_base+u64::from(l.block_table)}
}
/// # Safety
/// Owner supplies stable readable input/SequenceV1/page/token arrays with ALL
/// declared elements initialized, exclusive private staging and output views.
/// Writable regions must be disjoint from each other and every input; readonly
/// page arrays may overlap. RAM inputs are CPU pointers, GPU base a separate
/// owner-held mapped allocation. No byte/view changes on any rejected input.
/// Owner retains COW/page leases and orders RAM visibility/transfer before GPU
/// compute. Success prepares bytes/views only, never transfers or commits KV.
#[no_mangle]
pub unsafe extern "C" fn mos_native_vllm8b_prepare_metadata_v1(input:*const MetadataV1,out:*mut MetadataViewsV1)->i32 {
    let Some(input_region)=range(input as usize,size_of::<MetadataV1>(),align_of::<MetadataV1>())else{return -22;};
    let Some(output_region)=range(out as usize,size_of::<MetadataViewsV1>(),align_of::<MetadataViewsV1>())else{return -22;};
    let c=unsafe{&*input};
    if c.version!=1 || c.structure_bytes as usize!=size_of::<MetadataV1>() || c.reserved!=0
        || c.cache_blocks==0 || c.cache_blocks>i32::MAX as u32{return -22;}
    let Some(shape)=shape(c.phase,c.rows)else{return -22;};
    let Ok(layout)=Layout::for_shape(shape)else{return -22;};
    if c.sequence_count!=layout.sequences as usize || c.staging_bytes<layout.bytes as usize
        || c.gpu_bytes<u64::from(layout.bytes) || !gpu_range(c.gpu_base,c.gpu_bytes){return -22;}
    let Some(sequence_region)=range(c.sequences as usize,c.sequence_count*size_of::<SequenceV1>(),align_of::<SequenceV1>())else{return -22;};
    let Some(staging_region)=range(c.staging as usize,layout.bytes as usize,1)else{return -22;};
    if overlap(staging_region,output_region){return -22;}
    let mut reads=[(0usize,0usize);19];reads[0]=input_region;reads[1]=sequence_region;let mut nreads=2;
    let tokens=if c.phase==1 {
        if c.prefill_count!=c.rows as usize{return -22;}
        let Some(r)=range(c.prefill_tokens as usize,c.prefill_count*4,4)else{return -22;};
        reads[nreads]=r;nreads+=1;
        // No mutable output borrow exists until every read region is checked.
        unsafe{slice::from_raw_parts(c.prefill_tokens,c.prefill_count)}
    }else{if c.prefill_count!=0{return -22;}&[]};
    let input_sequences=unsafe{slice::from_raw_parts(c.sequences,c.sequence_count)};
    let mut sequence_storage:[MaybeUninit<Sequence<'_>>;16]=core::array::from_fn(|_|MaybeUninit::uninit());
    for(i,s)in input_sequences.iter().enumerate(){
        if s.length==0 || s.length>8192 || s.page_count<s.length.div_ceil(16)as usize || s.page_count>512{return -22;}
        let Some(r)=range(s.pages as usize,s.page_count*4,4)else{return -22;};reads[nreads]=r;nreads+=1;
        sequence_storage[i].write(Sequence{token_id:s.token_id,length:s.length,
            pages:unsafe{slice::from_raw_parts(s.pages,s.page_count)}});
    }
    if reads[..nreads].iter().any(|&r|overlap(r,staging_region)||overlap(r,output_region)){return -22;}
    let sequences=unsafe{slice::from_raw_parts(sequence_storage.as_ptr().cast::<Sequence<'_>>(),c.sequence_count)};
    let data=unsafe{slice::from_raw_parts_mut(c.staging,layout.bytes as usize)};
    match(Metadata{shape,cache_blocks:c.cache_blocks,sequences,prefill_tokens:tokens}).write(data){
        Ok(_)=>{unsafe{out.write(views(c,layout));};0},Err(_)=>-22}
}

/// # Safety
/// Stable readable views and exclusive StepV1 are separate complete CPU objects.
/// Views must originate from the preparation above; owner keeps their actual
/// payload/mapping/leases live. This patches only metadata VAs, not execution.
#[no_mangle]
pub unsafe extern "C" fn mos_native_vllm8b_bind_metadata_v1(step:*mut StepV1,metadata:*const MetadataViewsV1,expected_generation:u64)->i32 {
    let Some(a)=range(step as usize,size_of::<StepV1>(),align_of::<StepV1>())else{return -22;};
    let Some(b)=range(metadata as usize,size_of::<MetadataViewsV1>(),align_of::<MetadataViewsV1>())else{return -22;};
    if overlap(a,b){return -22;}
    let c=unsafe{&mut*step};let m=unsafe{&*metadata};
    if c.version!=1 || c.structure_bytes as usize!=size_of::<StepV1>() || c.reserved!=[0;2]
        || m.version!=1 || m.structure_bytes as usize!=size_of::<MetadataViewsV1>()
        || (c.phase,c.rows,c.cache_blocks)!=(m.phase,m.rows,m.cache_blocks)
        || m.generation!=expected_generation{return -22;}
    let Some(shape)=shape(m.phase,m.rows)else{return -22;};let Ok(l)=Layout::for_shape(shape)else{return -22;};
    if m.cache_blocks==0 || m.cache_blocks>i32::MAX as u32 || m.metadata_bytes!=l.bytes
        || !gpu_range(m.gpu_base,u64::from(l.bytes)){return -22;}
    let expected=[m.gpu_base+u64::from(l.ids),m.gpu_base+u64::from(l.positions),m.gpu_base+u64::from(l.slots),
        if m.phase==1{m.gpu_base+u64::from(l.query_cu)}else{0},m.gpu_base+u64::from(l.key_cu),
        m.gpu_base+u64::from(l.used_key),m.gpu_base+u64::from(l.block_table)];
    if expected!=[m.ids_i32,m.positions_i64,m.slots_i64,m.query_cu,m.key_cu,m.used_key,m.block_table]{return -22;}
    // All rejects precede every Step field write.
    c.ids_i32=m.ids_i32;c.positions_i64=m.positions_i64;c.slots_i64=m.slots_i64;
    c.query_cu=m.query_cu;c.key_cu=m.key_cu;c.used_key=m.used_key;c.block_table=m.block_table;0
}
