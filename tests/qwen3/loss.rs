use modelos_core::models::qwen3::native as native;
use native::{loss::LossGradient,model::Role,Error};
fn input() -> LossGradient {LossGradient{logits:0x10000000,labels:0x20000000,
    gradient:0x30000000,workspace:0x40000000}}
#[test]
fn source_loss_chain_binds_current_operands_with_cuda_alignment() {
    let f=input();let mut calls=Vec::new();
    f.build(|k|{calls.push((k.role,k.parameters.to_vec(),k.grid,k.block,k.shared));Ok(())}).unwrap();
    assert_eq!(calls.len(),3);
    for (i,(role,n,grid,threads,shared)) in [(Role::LossPartial,48,640,256,32),
        (Role::LossReduce,56,64,64,0),(Role::LossGradient,64,9496,128,0)].into_iter().enumerate(){
        assert_eq!(calls[i].0,role);assert_eq!(calls[i].1.len(),n);
        assert_eq!(calls[i].2,[grid,1,1]);assert_eq!(calls[i].3,[threads,1,1]);
        assert_eq!(calls[i].4,shared);assert!(calls[i].1[n-16..].iter().all(|b|*b==0));
    }
    let u64at=|i:usize,at:usize|u64::from_le_bytes(calls[i].1[at..at+8].try_into().unwrap());
    assert_eq!(u64at(0,0),f.logits);assert_eq!(u64at(0,8),f.workspace);
    assert_eq!(u64at(1,0),u64at(0,8));assert_eq!(u64at(1,8),u64at(0,16));
    assert_eq!(u64at(2,8),u64at(1,16));assert_eq!(u64at(2,16),u64at(1,24));
    assert_eq!(u64at(2,24),f.labels);assert_eq!(u64at(2,32),f.gradient);
    assert_eq!(u32::from_le_bytes(calls[2].1[40..44].try_into().unwrap()),9723904);
}
#[test]
fn loss_rejects_aliases_and_bad_extents_before_staging() {
    for variant in 0..4 {let mut f=input();match variant {
        0=>f.gradient=f.logits+16,1=>f.labels=f.workspace+16,
        2=>f.workspace=(1<<57)-16,_=>f.logits+=1};
        let mut calls=0;assert!(f.build(|_|{calls+=1;Ok(())}).is_err());assert_eq!(calls,0);
    }
}
#[test]
fn loss_propagates_sink_failure_without_emitting_consumers() {
    let mut calls=0;assert_eq!(input().build(|_|{calls+=1;Err(Error::Busy)}),Err(Error::Busy));assert_eq!(calls,1);
}

#[test]
fn head_uses_current_object_bindings_and_propagates_owner_rejection() {
    use native::loss::HeadGradient;
    let head = HeadGradient {loss_gradient:0x21000000,head_weight:0x32000000,hidden_gradient:0x43000000};
    let mut calls=0;
    head.build(|kernel| {
        calls+=1;
        assert_eq!(kernel.role,Role::HeadGradient);
        assert_eq!((kernel.grid,kernel.block,kernel.shared),([64,1,1],[64,1,1],2048));
        let values: Vec<u64> = kernel.parameters.chunks_exact(8)
            .map(|v|u64::from_le_bytes(v.try_into().unwrap())).collect();
        assert_eq!(values,[head.loss_gradient,head.head_weight,head.hidden_gradient,0,0]);
        Ok(())
    }).unwrap();
    assert_eq!(calls,1);
    assert_eq!(head.build(|_|Err(Error::Busy)),Err(Error::Busy));
}

#[test]
fn final_norm_binds_both_unrounded_sum_inputs_and_actual_head_gradient() {
    use native::loss::FinalNormGradient;
    let norm=FinalNormGradient {hidden_gradient:0x21000000,inputs:0x32000000,
        norm_weight:0x43000000,gradient:0x54000000};
    norm.build(|k| {
        assert_eq!(k.role,Role::FinalNormGradient);
        assert_eq!((k.grid,k.block,k.shared),([64,1,1],[256,1,1],32));
        let values:Vec<u64>=k.parameters[..40].chunks_exact(8)
            .map(|v|u64::from_le_bytes(v.try_into().unwrap())).collect();
        assert_eq!(values,[norm.inputs,norm.inputs+131072,norm.hidden_gradient,norm.norm_weight,norm.gradient]);
        assert_eq!(u32::from_le_bytes(k.parameters[40..44].try_into().unwrap()),64);
        assert_eq!(u32::from_le_bytes(k.parameters[44..48].try_into().unwrap()),1024);
        assert!(k.parameters[48..].iter().all(|v|*v==0));Ok(())
    }).unwrap();
    assert_eq!(norm.build(|_|Err(Error::Busy)),Err(Error::Busy));
}

#[test]
fn mlp_down_binds_actual_norm_gradient_and_current_frozen_weight() {
    use native::loss::MlpDownGradient;
    let down=MlpDownGradient {upstream:0x21000000,weight:0x32000000,gradient:0x43000000};
    down.build(|k| {
        assert_eq!(k.role,Role::MlpDownGradient);
        assert_eq!((k.grid,k.block,k.shared),([192,1,1],[64,1,1],2048));
        let values:Vec<u64>=k.parameters.chunks_exact(8)
            .map(|v|u64::from_le_bytes(v.try_into().unwrap())).collect();
        assert_eq!(values,[down.upstream,down.weight,down.gradient,0,0]);Ok(())
    }).unwrap();
    assert_eq!(down.build(|_|Err(Error::Busy)),Err(Error::Busy));
}
