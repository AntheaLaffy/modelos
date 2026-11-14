// SPDX-License-Identifier: MIT
//! Versioned C owner bridge, CPU composition only. No default-family routing.
use core::{ffi::c_void,mem::{align_of,size_of,MaybeUninit}};
use crate::gpu::{vllm_attention::{Attention,Buffers,Shape},vllm_embedding::EmbeddingRms,
    vllm_forward::{Forward,Layer,Weights,Workspace,State,Destination},
    vllm_linear::Dimensions,
    vllm_output::{Greedy,Selection,Step,PackedStep},Error};
const LAYERS:usize=36;
#[repr(C)]
#[derive(Clone,Copy)]
pub struct LayerV1 {
    pub input_norm:u64,pub qkv_weight:u64,pub q_norm:u64,pub k_norm:u64,
    pub output_weight:u64,pub post_norm:u64,pub gate_up_weight:u64,pub down_weight:u64,
    /// BF16 [blocks,16,8,2,128], NOT the old separate K/V regions.
    pub cache:u64,
}
#[repr(C)]
pub struct StepV1 {
    pub version:u32,pub structure_bytes:u32,pub phase:u32,pub rows:u32,
    pub device_sms:u32,pub cache_blocks:u32,pub reserved:[u32;2],
    pub ids_i32:u64,pub embedding:u64,pub positions_i64:u64,pub rope:u64,pub slots_i64:u64,
    pub k_scale:u64,pub v_scale:u64,pub query_cu:u64,pub key_cu:u64,pub used_key:u64,pub block_table:u64,
    pub residual_a:u64,pub residual_b:u64,pub normalized:u64,
    pub qkv:u64,pub query:u64,pub key:u64,pub attention:u64,pub projected:u64,
    pub mlp_normalized:u64,pub gate_up:u64,pub activated:u64,pub down:u64,
    pub group_query:u64,pub group_output:u64,pub lse:u64,pub partial_output:u64,pub partial_lse:u64,
    pub final_norm:u64,pub head:u64,pub logits:u64,pub logits_f32:u64,pub tokens:u64,
    pub reduce_workspace:u64,pub counters:u64,pub counter_zero:u64,
    pub layers:*const LayerV1,pub layer_count:usize,pub arena:*mut c_void,pub arena_bytes:usize,
    pub dimensions:Dimensions,
}
#[repr(C)]
pub struct CallV2 {
    pub version:u32,pub structure_bytes:u32,pub grid:[u32;3],pub block:[u32;3],
    pub dynamic_shared:u32,pub parameter_bytes:u32,pub origin_bytes:u32,pub entry_bytes:u32,
    pub origin:*const u8,pub entry:*const u8,pub parameters:*const u8,
}
pub type EmitV2=unsafe extern "C" fn(*mut c_void,*const CallV2)->i32;

#[no_mangle]
pub extern "C" fn mos_native_vllm8b_arena_bytes_v1()->usize{size_of::<Layer>()*LAYERS}
#[no_mangle]
pub extern "C" fn mos_native_vllm8b_arena_align_v1()->usize{align_of::<Layer>()}
pub(super) fn range(pointer:usize,bytes:usize,alignment:usize)->Option<(usize,usize)> {
    if pointer==0 || pointer%alignment!=0 || bytes>isize::MAX as usize{return None;}
    Some((pointer,pointer.checked_add(bytes)?))
}
pub(super) fn overlap(a:(usize,usize),b:(usize,usize))->bool{a.0<b.1 && b.0<a.1}
pub(super) fn step_shape(version:u32,phase:u32,rows:u32,reserved:[u32;2])->Option<Shape> {
    match(version,phase,rows,reserved) {
        (1,0,1|16,[0,0])=>Some(Shape::Decode{sequences:rows}),
        (1,1,1..=2048,[0,0])=>Some(Shape::Prefill{tokens:rows}),
        (3,1,1..=2048,[0,0])=>Some(Shape::ChunkedPrefill{tokens:rows}),
        (2,1,16..=2048,[16,0]) if rows%16==0=>Some(Shape::PackedPrefill{tokens_per_sequence:rows/16}),
        _=>None,
    }
}

/// # Safety
/// C owner supplies readable stable StepV1+36 LayerV1s, exclusive aligned arena
/// and writable disjoint token_destination. All GPU addresses denote complete
/// owner-held objects. Owner validates actual token/page/length/position data,
/// zero contents and leases. Callbacks copy borrowed identities/arguments into
/// a PRIVATE Program and bind BOTH original module origin and entry; no role-name fallback.
/// Arena is scratch and may change on failure; output remains unchanged and
/// deep validation errors expose no calls. Callback rejection discards ALL
/// private staging. No GPU work/fence/Request Commit is performed by this API.
#[no_mangle]
pub unsafe extern "C" fn mos_native_vllm8b_compose_step_v2(input:*const StepV1,
    token_destination:*mut u64,context:*mut c_void,emit:Option<EmitV2>)->i32 {
    let Some(emit)=emit else{return -22;};
    let Some(input_range)=range(input as usize,size_of::<StepV1>(),align_of::<StepV1>())else{return -22;};
    let Some(out_range)=range(token_destination as usize,8,8)else{return -22;};
    let c=unsafe{&*input};
    if c.structure_bytes as usize!=size_of::<StepV1>()
        || c.layer_count!=LAYERS || c.cache_blocks==0 || c.arena_bytes<mos_native_vllm8b_arena_bytes_v1(){return -22;}
    let Some(shape)=step_shape(c.version,c.phase,c.rows,c.reserved)else{return -22;};
    let Some(layer_range)=range(c.layers as usize,size_of::<LayerV1>()*LAYERS,align_of::<LayerV1>())else{return -22;};
    let Some(arena_range)=range(c.arena as usize,mos_native_vllm8b_arena_bytes_v1(),align_of::<Layer>())else{return -22;};
    let regions=[input_range,layer_range,arena_range,out_range];
    for(i,&a)in regions.iter().enumerate(){if regions[..i].iter().any(|&b|overlap(a,b)){return -22;}}
    let source=unsafe{core::slice::from_raw_parts(c.layers,LAYERS)};
    let arena=c.arena.cast::<MaybeUninit<Layer>>();
    // One small descriptor at a time, in an OWNER arena. Never put the36-Layer
    // Rust table (~10KiB) on the kernel stack or transmute untrusted enum tags.
    for(i,w)in source.iter().enumerate(){
        let layer=Layer{weights:Weights{input_norm:w.input_norm,qkv:w.qkv_weight,
            q_norm:w.q_norm,k_norm:w.k_norm,output:w.output_weight,post_norm:w.post_norm,
            gate_up:w.gate_up_weight,down:w.down_weight},
            workspace:Workspace{qkv:c.qkv,query:c.query,key:c.key,attention:c.attention,
                projected:c.projected,mlp_normalized:c.mlp_normalized,gate_up:c.gate_up,activated:c.activated,down:c.down},
            destination:if i+1==LAYERS{Destination::Final}else{Destination::Next(State{
                normalized:c.normalized,residual:if i%2==0{c.residual_b}else{c.residual_a}})},
            attention:Attention{shape,device_sms:c.device_sms,buffers:Buffers{
                query:if c.phase==0 && c.rows==16{c.group_query}else{c.query},cache:w.cache,
                cache_blocks:c.cache_blocks,output:if c.phase==0 && c.rows==16{c.group_output}else{c.attention},
                lse:c.lse,partial_output:if c.phase==0{c.partial_output}else{0},
                partial_lse:if c.phase==0{c.partial_lse}else{0},query_cu_lengths:if c.phase==1{c.query_cu}else{0},
                key_cu_lengths:c.key_cu,used_key_lengths:c.used_key,block_table:c.block_table}},
            slots:c.slots_i64,k_scale:c.k_scale,v_scale:c.v_scale};
        unsafe{arena.add(i).write(MaybeUninit::new(layer));}
    }
    let layers=unsafe{core::slice::from_raw_parts(arena.cast::<Layer>(),LAYERS)};
    let forward=Forward{dimensions:c.dimensions,embedding:EmbeddingRms{hidden:c.dimensions.hidden,vocabulary:c.dimensions.vocabulary,rows:c.rows,token_ids_i32:c.ids_i32,
        embedding_weight:c.embedding,norm_weight:source[0].input_norm,
        raw_embedding:c.residual_a,normalized:c.normalized},layers,
        positions_i64:c.positions_i64,cos_sin:c.rope,final_norm:c.final_norm};
    let packed=matches!(shape,Shape::PackedPrefill{..});
    let output=Greedy{dimensions:c.dimensions,device_sms:c.device_sms,selection:Selection{hidden:if packed{c.group_query}else{c.down},hidden_rows:if packed{16}else{c.rows},
        first_row:if c.phase==1&&!packed{c.rows-1}else{0},outputs:if packed{16}else if c.phase==1{1}else{c.rows}},
        head_weight:c.head,logits_bf16:c.logits,logits_f32:c.logits_f32,tokens_i64:c.tokens,
        reduction_workspace:c.reduce_workspace,counters:c.counters,counter_zero:c.counter_zero};
    let mut callback_error=0;
    let mut callback=|call:crate::gpu::vllm_stage::Call<'_>|{
        let record=CallV2{version:2,structure_bytes:size_of::<CallV2>()as u32,grid:call.grid,block:call.block,
            dynamic_shared:call.dynamic_shared,parameter_bytes:call.parameters.len()as u32,
            origin_bytes:call.module_origin.len()as u32,entry_bytes:call.entry.len()as u32,
            origin:call.module_origin.as_ptr(),entry:call.entry.as_ptr(),parameters:call.parameters.as_ptr()};
        let status=unsafe{emit(context,&record)};
        if status!=0{callback_error=status;Err(Error::Busy)}else{Ok(())}
    };
    let result=if packed{PackedStep{forward:&forward,output:&output,tokens_per_sequence:c.rows/16}.build(&mut callback)}
        else{Step{forward:&forward,output:&output}.build(&mut callback)};
    if callback_error!=0{return callback_error;}
    match result{Ok(destination)=>{unsafe{token_destination.write(destination);};0},
        Err(Error::Unsupported)=>-95,Err(_)=>-22}
}
