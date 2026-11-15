#[path="support/native_dimensions.rs"]
mod dimensions;
// SPDX-License-Identifier: MIT
// CPU integration: state dependencies, original call identities and layouts.
use modelos_gpu_native::{vllm_attention::{Attention,Buffers,Shape},
    vllm_embedding::EmbeddingRms,vllm_forward::*,vllm_residual::Variant,Error};
fn ptr(i:u64)->u64 {0x100000000+i*0x10000000}
fn layer(rows:u32,index:u64)->Layer {
    let n=100+index*40;
    let w=Workspace{qkv:ptr(n+8),query:ptr(n+9),key:ptr(n+10),attention:ptr(n+11),
        projected:ptr(n+12),mlp_normalized:ptr(n+13),gate_up:ptr(n+14),activated:ptr(n+15),down:ptr(n+16)};
    let shape=if rows==2048 || rows==128 {Shape::Prefill{tokens:rows}}else{Shape::Decode{sequences:rows}};
    let b=Buffers{query:if rows==16{ptr(n+19)}else{w.query},cache:ptr(n+24),cache_blocks:512,
        output:if rows==16{ptr(n+20)}else{w.attention},lse:ptr(n+21),
        partial_output:if rows<=16{ptr(n+22)}else{0},partial_lse:if rows<=16{ptr(n+23)}else{0},
        query_cu_lengths:if rows>16{ptr(n+25)}else{0},key_cu_lengths:ptr(n+26),
        used_key_lengths:ptr(n+27),block_table:ptr(n+28)};
    Layer{weights:Weights{input_norm:ptr(n),qkv:ptr(n+1),q_norm:ptr(n+2),k_norm:ptr(n+3),
        output:ptr(n+4),post_norm:ptr(n+5),gate_up:ptr(n+6),down:ptr(n+7)},workspace:w,
        destination:if index==35{Destination::Final}else{Destination::Next(State{normalized:ptr(n+17),residual:ptr(n+18)})},
        attention:Attention{shape,device_sms:170,buffers:b},slots:ptr(n+29),k_scale:ptr(n+30),v_scale:ptr(n+31)}
}
fn graph<'a>(rows:u32,layers:&'a[Layer])->Forward<'a> {
    Forward{layer_count:36,dimensions:dimensions::original(),embedding:EmbeddingRms{hidden:4096,vocabulary:151936,rows,token_ids_i32:ptr(2),embedding_weight:0x100000000000,
        norm_weight:ptr(100),raw_embedding:ptr(0),normalized:ptr(1)},layers,
        positions_i64:ptr(3),cos_sin:ptr(4),final_norm:ptr(5)}
}
fn wide(p:&[u8],at:usize)->u64 {u64::from_le_bytes(p[at..at+8].try_into().unwrap())}
struct Saved {origin:&'static str,name:&'static str,p:Vec<u8>}
fn linear_fields(rows:u32)->(usize,usize,usize){match rows{1=>(16,0,32),16=>(280,288,304),128|2048=>(344,352,368),_=>panic!()}}
#[test]
fn whole_forward_preserves_producer_state_and_layout_contracts() {
    for(rows,total,substage)in[(1,397,3),(16,469,5),(128,361,2),(2048,361,2)] {
        let layers=(0..36).map(|i|layer(rows,i)).collect::<Vec<_>>();let g=graph(rows,&layers);
        let mut calls=Vec::new();let out=g.build(|c|{calls.push(Saved{origin:c.module_origin,name:c.entry,p:c.parameters.to_vec()});Ok(())}).unwrap();
        assert_eq!(calls.len(),total);assert_eq!(out,layers[35].workspace.down);
        assert_eq!(calls[0].name,modelos_gpu_native::vllm_embedding::ENTRY);
        assert_eq!(wide(&calls[0].p,0),ptr(2));assert_eq!(wide(&calls[0].p,16),layers[0].weights.input_norm);
        let mut incoming=State{normalized:ptr(1),residual:ptr(0)};let count=substage+8;
        let(a,w,o)=linear_fields(rows);
        for(i,l)in layers.iter().enumerate(){
            let b=&l.workspace;let c=&calls[1+i*count..1+(i+1)*count];
            assert_eq!((wide(&c[0].p,a),wide(&c[0].p,w),wide(&c[0].p,o)),(incoming.normalized,l.weights.qkv,b.qkv));
            assert_eq!(c[1].origin,modelos_gpu_native::vllm_qk_rope::CUBIN_ORIGIN);
            assert_eq!((wide(&c[1].p,0),wide(&c[1].p,8),wide(&c[1].p,32)),(b.qkv,l.weights.q_norm,l.weights.k_norm));
            assert_eq!((wide(&c[1].p,16),wide(&c[1].p,24)),(g.positions_i64,g.cos_sin));
            assert_eq!((wide(&c[1].p,40),wide(&c[1].p,48)),(b.query,b.key));
            assert!(c[2].name.contains("reshape_and_cache"));
            assert_eq!((wide(&c[2].p,0),wide(&c[2].p,8)),(b.key,b.qkv+10240));
            assert_eq!((wide(&c[2].p,64),wide(&c[2].p,72)),(1024,6144));
            if rows==16 {
                assert!(c[3].name.contains("direct_copy"));assert!(c[4].name.contains("flash_fwd_splitkv"));
                assert!(c[5].name.contains("combine"));assert!(c[6].name.contains("direct_copy"));
            }else{assert!(c[3].name.contains("flash_fwd_splitkv"));}
            let projected=&c[2+substage];
            assert_eq!((wide(&projected.p,a),wide(&projected.p,w),wide(&projected.p,o)),(b.attention,l.weights.output,b.projected));
            let rms=&c[3+substage];assert_eq!(rms.p.len(),56);
            assert_eq!(rms.name,modelos_gpu_native::vllm::RMS0_ENTRY);
            assert_eq!((wide(&rms.p,0),wide(&rms.p,8),wide(&rms.p,16),wide(&rms.p,24)),
                (b.projected,incoming.residual,l.weights.post_norm,b.mlp_normalized));
            let gate=&c[4+substage];assert_eq!((wide(&gate.p,a),wide(&gate.p,w),wide(&gate.p,o)),(b.mlp_normalized,l.weights.gate_up,b.gate_up));
            let silu=&c[5+substage];assert_eq!(silu.p.len(),40);
            assert_eq!((wide(&silu.p,0),wide(&silu.p,8)),(b.gate_up,b.activated));
            let down=&c[6+substage];assert_eq!((wide(&down.p,a),wide(&down.p,w),wide(&down.p,o)),(b.activated,l.weights.down,b.down));
            let res=&c[7+substage];
            assert_eq!((wide(&res.p,0),wide(&res.p,8),wide(&res.p,16)),(b.down,b.projected,incoming.residual));
            let norm=if i==35{g.final_norm}else{layers[i+1].weights.input_norm};assert_eq!(wide(&res.p,24),norm);
            if let Destination::Next(next)=l.destination {
                assert_eq!(res.p.len(),72);assert_eq!(res.origin,Variant::Separate256.origin());
                assert_eq!((wide(&res.p,32),wide(&res.p,40)),(next.residual,next.normalized));incoming=next;
            }else{assert_eq!(res.p.len(),56);assert_eq!(res.origin,Variant::Final256.origin());}
        }
        // Same immutable bindings produce identical complete Program inputs.
        let mut n=0;let start=std::time::Instant::now();
        g.build(|c|{assert_eq!(c.parameters,calls[n].p);assert_eq!(c.entry,calls[n].name);n+=1;Ok(())}).unwrap();
        eprintln!("ONE CPU immutable36-block plan rows={} calls={} ns={} (includes validation and test comparisons, not GPU/request timing)",rows,total,start.elapsed().as_nanos());
        assert_eq!(n,total);
    }
}
#[test]
fn invalid_final_block_wrong_state_and_incomplete_graph_expose_no_calls() {
    for kind in 0..7 {
        let mut layers=(0..36).map(|i|layer(1,i)).collect::<Vec<_>>();
        match kind {
            0=>layers[35].weights.down=0, // after hundreds of valid constructors
            1=>layers[35].destination=Destination::Next(State{normalized:ptr(50),residual:ptr(51)}),
            2=>layers[5].destination=Destination::Final,
            3=>layers[18].destination=Destination::Next(State{normalized:ptr(50),residual:ptr(50)}),
            4=>layers[35].attention.device_sms=169,
            5=>layers[35].attention.shape=Shape::Decode{sequences:16},
            _=>{layers.pop();},
        }
        let mut n=0;assert!(graph(1,&layers).build(|_|{n+=1;Ok(())}).is_err());assert_eq!(n,0);
    }
    let layers=(0..36).map(|i|layer(1,i)).collect::<Vec<_>>();let mut g=graph(1,&layers);g.embedding.norm_weight+=16;
    let mut n=0;assert!(g.build(|_|{n+=1;Ok(())}).is_err());assert_eq!(n,0);
    let empty=graph(1,&[]);assert!(empty.build(|_|panic!("invalid empty graph exposed")).is_err());
}
#[test]
fn unsupported_shape_and_private_sink_failure_do_not_continue() {
    let layers=(0..36).map(|i|layer(64,i)).collect::<Vec<_>>();let g=graph(64,&layers);
    let mut n=0;assert_eq!(g.build(|_|{n+=1;Ok(())}),Err(Error::Unsupported));assert_eq!(n,0);
    let layers=(0..36).map(|i|layer(16,i)).collect::<Vec<_>>();let g=graph(16,&layers);
    let mut n=0;assert_eq!(g.build(|_|{n+=1;if n==100{Err(Error::Busy)}else{Ok(())}}),Err(Error::Busy));
    assert_eq!(n,100); // owner must discard its partial, still-private Program
}

#[test]
fn complete_greedy_step_checks_the_tail_before_exposing_any_forward_call() {
    use modelos_gpu_native::vllm_output::{Greedy,Selection,Step};
    for rows in [1,16,128,2048] {
        let layers=(0..36).map(|i|layer(rows,i)).collect::<Vec<_>>();let forward=graph(rows,&layers);
        let mut output=Greedy{dimensions:dimensions::original(),device_sms:170,selection:Selection{hidden:layers[35].workspace.down,hidden_rows:rows,
            first_row:if rows>16{rows-1}else{0},outputs:if rows>16{1}else{rows}},
            head_weight:0x200000000000,logits_bf16:0x300000000000,logits_f32:0x400000000000,
            tokens_i64:0x500000000000,reduction_workspace:0x600000000000,counters:0x700000000000,counter_zero:0x800000000000};
        let mut n=0;let start=std::time::Instant::now();
        assert_eq!(Step{forward:&forward,output:&output}.build(|_|{n+=1;Ok(())}).unwrap(),output.tokens_i64);
        assert_eq!(n,if rows==1{401}else if rows==16{473}else{365});
        eprintln!("ONE CPU forward+head+greedy plan rows={} calls={} ns={} (no GPU/owner publication)",rows,n,start.elapsed().as_nanos());
        output.counter_zero=output.counters;let mut n=0;
        assert!(Step{forward:&forward,output:&output}.build(|_|{n+=1;Ok(())}).is_err());assert_eq!(n,0);
        output.counter_zero=0x800000000000;output.selection.hidden+=16;
        assert!(Step{forward:&forward,output:&output}.build(|_|panic!("foreign hidden state exposed")).is_err());
    }
}

#[test]
fn packed_forward_gathers_only_each_last_row_then_one_original_head16() {
    use modelos_gpu_native::vllm_output::{Greedy,Selection,PackedStep,RESET_ENTRY};
    let mut layers=(0..36).map(|i|layer(2048,i)).collect::<Vec<_>>();
    for l in &mut layers{l.attention.shape=Shape::PackedPrefill{tokens_per_sequence:128};}
    let forward=graph(2048,&layers);
    let mut output=Greedy{dimensions:dimensions::original(),device_sms:170,selection:Selection{hidden:0x900000000000,hidden_rows:16,first_row:0,outputs:16},
        head_weight:0x200000000000,logits_bf16:0x300000000000,logits_f32:0x400000000000,
        tokens_i64:0x500000000000,reduction_workspace:0x600000000000,counters:0x700000000000,counter_zero:0x800000000000};
    let mut calls=Vec::new();
    assert_eq!(PackedStep{forward:&forward,output:&output,tokens_per_sequence:128}.build(|c|{
        calls.push((c.entry,c.parameters.to_vec()));Ok(())}).unwrap(),output.tokens_i64);
    assert_eq!(calls.len(),381);
    let hidden=layers[35].workspace.down;
    for i in 0..16usize{
        let(name,p)=&calls[361+i];assert_eq!(*name,RESET_ENTRY);
        assert_eq!(wide(p,0),hidden+(((i+1)*128-1)*8192)as u64);
        assert_eq!(wide(p,24),output.selection.hidden+(i*8192)as u64);
        assert_eq!(u32::from_le_bytes(p[48..52].try_into().unwrap()),1024);
    }
    output.counter_zero=output.counters;
    let mut n=0;assert!(PackedStep{forward:&forward,output:&output,tokens_per_sequence:128}.build(|_|{n+=1;Ok(())}).is_err());assert_eq!(n,0);
    output.counter_zero=0x800000000000;output.selection.hidden=hidden;
    assert!(PackedStep{forward:&forward,output:&output,tokens_per_sequence:128}.build(|_|panic!("aliased gather exposed")).is_err());
}

#[test]
fn complete_layer_count_comes_from_the_image_not_the_kernel_build() {
    for count in [1,3,28,36] {
        let mut layers=(0..count).map(|i|layer(1,i)).collect::<Vec<_>>();
        for (i,l) in layers.iter_mut().enumerate() {
            l.destination=if i+1==count as usize {Destination::Final}
                else {Destination::Next(State{normalized:ptr(117+i as u64*40),residual:ptr(118+i as u64*40)})};
        }
        let mut g=graph(1,&layers);g.layer_count=count as u32;
        let mut calls=0;let out=g.build(|_|{calls+=1;Ok(())}).unwrap();
        assert_eq!(out,layers[count as usize-1].workspace.down);
        assert_eq!(calls,1+11*count);
        g.layer_count+=1;assert!(g.build(|_|panic!("truncated Image exposed work")).is_err());
    }
}
