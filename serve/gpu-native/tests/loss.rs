use modelos_gpu_native::{loss::LossGradient,model::Role,Error};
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
