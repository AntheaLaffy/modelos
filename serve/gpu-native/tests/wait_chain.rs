// SPDX-License-Identifier: MIT
// Metadata-only fixtures; no GPU instructions or mocked GPU kernel.
use modelos_gpu_native::{wait_chain::{apply,Cut},ffi::mos_native_wait_chain_ranked};

fn setup() -> (Vec<u8>,Vec<u32>,Vec<u8>,Cut) {
    let mut q=vec![0u8;3*512];
    for i in 0..3 {put(&mut q,i,14,5<<20);}
    put(&mut q,0,10,1<<16|1<<17);
    put(&mut q,0,12,(0x10000+512)>>8);
    put(&mut q,1,10,1<<16|1<<17);
    put(&mut q,1,12,(0x10000+1024)>>8);
    let mut p=vec![0xcccccccc;64];
    p[..9].copy_from_slice(&[0x200120ad,0x100,0x200120b0,7,0x200426c0,0,0x90000,17,4]);
    (q,p,vec![0xaa;32],Cut{producer:0,consumer:1,flag:0x400000000040,value:48,mode:0})
}
fn put(q:&mut[u8],i:usize,k:usize,v:u32) {q[i*512+k*4..i*512+k*4+4].copy_from_slice(&v.to_le_bytes());}
fn get(q:&[u8],i:usize,k:usize)->u32 {u32::from_le_bytes(q[i*512+k*4..i*512+k*4+4].try_into().unwrap())}

#[test]
fn predecessor_and_external_flag_continue_without_launching_the_wait() {
    let (mut q,mut p,mut signals,cut)=setup();
    let before=q.clone();let prefix=p[..4].to_vec();let tail=p[4..9].to_vec();
    assert_eq!(apply(&mut q,3,0x10000,&mut p,9,&mut signals,0x80000,&[0,1,2],&[cut]),Ok(43));
    assert_eq!(q[512..],before[512..]);
    assert_eq!(&p[..4],prefix);assert_eq!(&p[38..43],tail);
    assert_eq!(&p[4..10],&[0x20050017,0x80000,0,1,0,0]);
    assert_eq!(&p[10..16],&[0x20050017,0x40,0x4000,48,0,3|1<<12]);
    assert_eq!(&p[16..24],&[0x20018000,0xcab5,0x20038090,0,0x80010,1,0x200180c0,(1<<26)|(1<<2)|(2<<3)]);
    assert_eq!(&p[24..30],&[0x20050017,0x80010,0,1,0,3|1<<12]);
    assert_eq!(&p[30..38],&[0x20012000,0xcec0,0x20012087,0x1011,0x200120ad,0x104,0x200120b0,9]);
    assert_eq!(get(&q,0,9),0x90000);assert_eq!(get(&q,0,24),0x80000);
    assert_eq!(get(&q,0,26),1);assert_eq!(get(&q,0,10)&0x10000,0);
    assert_eq!(signals,vec![0u8;32]);
}

#[test]
fn backward_addresses_require_a_valid_causal_order_certificate() {
    for bad in 0..4 {
        let (_,mut p,mut signals,mut cut)=setup();
        let mut q=vec![0u8;3*512];
        for i in 0..3 {put(&mut q,i,14,5<<20);}
        for i in [1,2] {put(&mut q,i,10,1<<16|1<<17);put(&mut q,i,12,(0x10000+(i as u32-1)*512)>>8);}
        cut.producer=2;cut.consumer=1;p[1]=0x104;
        let ranks=match bad {1=>vec![0,1,2],2=>vec![2,1],3=>vec![3,1,0],_=>vec![2,1,0]};
        let before=(q.clone(),p.clone(),signals.clone());
        let result=apply(&mut q,3,0x10000,&mut p,9,&mut signals,0x80000,&ranks,&[cut]);
        if bad!=0 {assert!(result.is_err());assert_eq!((q,p,signals),before);continue;}
        assert_eq!(result,Ok(43));assert_eq!(&q[..1024],&before.0[..1024]);
        assert_eq!(p[35],0x100);assert_eq!(get(&q,2,10)&0x10000,0);
    }
}

#[test]
fn gates_follow_causal_rank_even_when_consumer_addresses_decrease() {
    let (_,_,_,base)=setup();let mut q=vec![0u8;5*512];
    for i in 0..5 {put(&mut q,i,14,5<<20);}
    for i in [1,3] {put(&mut q,i,10,1<<16|1<<17);put(&mut q,i,12,(0x10000+(i as u32-1)*512)>>8);}
    // 3 -> wait2 -> 1 -> wait0 -> 4, in decreasing address order.
    put(&mut q,2,10,1<<16|1<<17);put(&mut q,2,12,0x102);
    put(&mut q,0,10,1<<16|1<<17);put(&mut q,0,12,0x108);
    let cuts=[Cut{producer:3,consumer:2,value:1,..base},Cut{producer:1,consumer:0,value:2,..base}];
    let mut p=vec![0u32;192];let mut signals=vec![0u8;64];
    p[..13].copy_from_slice(&[0x200120ad,0x106,0x200120b0,7,0x200120ad,0x102,0x200120b0,7,0x200426c0,0,0x90000,17,4]);
    let before=(q.clone(),p.clone(),signals.clone());
    assert!(apply(&mut q,5,0x10000,&mut p,13,&mut signals,0x80000,&[3,2,1,0,4],&[cuts[1],cuts[0]]).is_err());
    assert_eq!((&q,&p,&signals),(&before.0,&before.1,&before.2));
    assert_eq!(apply(&mut q,5,0x10000,&mut p,13,&mut signals,0x80000,&[3,2,1,0,4],&cuts),Ok(81));
    assert_eq!(p[39],0x102);assert_eq!(p[73],0x108);
    assert_eq!(&q[..512],&before.0[..512]);assert_eq!(&q[1024..1536],&before.0[1024..1536]);
}

#[test]
fn original_inline_384_control_is_preserved_and_bad_size_rejected() {
    let (mut q,_,mut signals,cut)=setup();
    let mut p=vec![0u32;192];
    p[..3].copy_from_slice(&[0x206220c6,1<<30,0x104]);
    for k in 0..96 {p[3+k]=get(&q,2,k);}
    p[99..104].copy_from_slice(&[0x200426c0,0,0x90000,17,4]);
    let before=p.clone();p[1]=0;
    assert!(apply(&mut q,3,0x10000,&mut p,104,&mut signals,0x80000,&[0,1,2],&[cut]).is_err());
    p=before.clone();
    assert_eq!(apply(&mut q,3,0x10000,&mut p,104,&mut signals,0x80000,&[0,1,2],&[cut]),Ok(138));
    assert_eq!(&p[..99],&before[..99]);
}

#[test]
fn an_extra_forward_arrival_is_rejected_before_any_write() {
    let (_,mut p,mut signals,mut cut)=setup();
    let mut q=vec![0u8;5*512];
    for i in 0..5 {put(&mut q,i,14,5<<20);}
    for i in [0,1] {
        put(&mut q,i,10,1<<16|1<<17);
        put(&mut q,i,12,(0x10000+3*512)>>8);
    }
    cut.consumer=3;
    let before=(q.clone(),p.clone(),signals.clone());
    assert!(apply(&mut q,5,0x10000,&mut p,9,&mut signals,0x80000,&[0,1,2,3,4],&[cut]).is_err());
    assert_eq!((q,p,signals),before);
}

#[test]
fn wait_join_folds_both_arrivals_into_fe_order_and_continues_the_child() {
    for bad in 0..5 {
        let (mut q,_,mut signals,mut cut)=setup();cut.mode=1;
        put(&mut q,0,10,1<<16|4<<17);put(&mut q,1,4,2);put(&mut q,1,6,2);
        let mut p=vec![0u32;64];
        p[..13].copy_from_slice(&[0x200120ad,0x100,0x200120b0,7,
            0x200120ad,0x102,0x200120b0,7,0x200426c0,0,0x90000,17,4]);
        let mut used=13;
        match bad {
            1=>put(&mut q,1,6,1), // Missing second hardware arrival.
            2=>p[5]=0x100, // Original publication never decrements the join.
            3=>{p.copy_within(4..13,8);used=17;}, // A third arrival would run early.
            4=>p[7]=9, // Scheduling bypasses the original counter.
            _=>{},
        }
        let before=(q.clone(),p.clone(),signals.clone());
        let result=apply(&mut q,3,0x10000,&mut p,used,&mut signals,0x80000,&[0,1,2],&[cut]);
        if bad!=0 {
            assert!(result.is_err());assert_eq!((q,p,signals),before);continue;
        }
        assert_eq!(result,Ok(47));
        assert_eq!(&q[512..],&before.0[512..]);
        assert_eq!(&p[..4],&before.1[..4]);assert_eq!(&p[4..8],&[0;4]);
        assert_eq!(&p[42..47],&before.1[8..13]);
        assert_eq!(p[39],0x104);assert_eq!(p[41],9);assert_eq!(get(&q,1,4),2);assert_eq!(get(&q,1,6),2);
    }
}

#[test]
fn unsupported_edges_waits_and_overlaps_leave_staging_unchanged() {
    for mode in 0..13 {
        let(mut q,mut p,mut s,mut cut)=setup();
        match mode {
            0=>put(&mut q,0,10,1<<16|4<<17),
            1=>put(&mut q,1,4,2),
            2=>put(&mut q,0,9,1<<16),
            3=>cut.value=1<<31,
            4=>p[0]=0x20012044, // WAIT_FOR_IDLE is not an admitted prefix.
            5=>cut.flag=0,
            6=>cut.mode=2,
            7=>p[1]=0x102, // An original root cannot bypass its new gate.
            8=>put(&mut q,1,9,1), // A release is a side effect, not a pure wait.
            9=>put(&mut q,1,9,1<<16),
            10=>put(&mut q,1,10,1<<16|2<<17),
            11=>put(&mut q,1,10,1<<16|1<<17|1<<24),
            _=>put(&mut q,1,10,0),
        }
        let before=(q.clone(),p.clone(),s.clone());
        assert!(apply(&mut q,3,0x10000,&mut p,9,&mut s,0x80000,&[0,1,2],&[cut]).is_err());
        assert_eq!((q,p,s),before);
    }
    let(mut q,mut p,mut s,cut)=setup();let mut words=999usize;let ranks=[0u32,1,2];
    let before=q.clone();
    unsafe {
        assert_ne!(mos_native_wait_chain_ranked(q.as_mut_ptr(),3,0x10000,p.as_mut_ptr(),9,p.len(),
            s.as_mut_ptr(),s.len(),0x80000,q.as_ptr() as *const u32,&cut,1,&mut words),0);
        assert_eq!(words,999);
        assert_ne!(mos_native_wait_chain_ranked(q.as_mut_ptr(),3,0x10000,p.as_mut_ptr(),9,p.len(),
            s.as_mut_ptr(),s.len(),0x80000,ranks.as_ptr(),&cut,1,q.as_mut_ptr() as *mut usize),0);
        assert_eq!(mos_native_wait_chain_ranked(q.as_mut_ptr(),3,0x10000,p.as_mut_ptr(),9,p.len(),
            s.as_mut_ptr(),s.len(),0x80000,ranks.as_ptr(),&cut,1,&mut words),0);
    }
    assert_ne!(q,before);assert_eq!(words,43);
}

#[test]
fn continuation_preserves_the_childs_decrement_instead_of_scheduling_it() {
    let (mut q,mut p,mut signals,cut)=setup();
    put(&mut q,1,10,1<<16|4<<17);
    put(&mut q,2,4,2);put(&mut q,2,6,2);
    let before=q.clone();
    assert_eq!(apply(&mut q,3,0x10000,&mut p,9,&mut signals,0x80000,&[0,1,2],&[cut]),Ok(43));
    assert_eq!(&q[512..],&before[512..]);
    assert_eq!(p[35],0x104);assert_eq!(p[37],7);
}

#[test]
fn paired_record_and_end_fence_capacity_are_validated_before_staging() {
    for short in [true,false] {
        let (mut q,mut p,mut signals,cut)=setup();
        if short { signals.truncate(31); } else { p.truncate(42); }
        let before=(q.clone(),p.clone(),signals.clone());
        assert!(apply(&mut q,3,0x10000,&mut p,9,&mut signals,0x80000,&[0,1,2],&[cut]).is_err());
        assert_eq!((q,p,signals),before);
    }
}

#[test]
fn wait_arrival_removal_keeps_intervening_context_methods() {
    let (mut q,_,mut signals,mut cut)=setup();cut.mode=1;
    put(&mut q,0,10,1<<16|4<<17);put(&mut q,1,4,2);put(&mut q,1,6,2);
    let mut p=vec![0u32;64];
    p[..16].copy_from_slice(&[0x200120ad,0x100,0x200120b0,7,
        0x200120ad,0x102,0x20022062,123,456,0x200120b0,7,
        0x200426c0,0,0x90000,17,4]);
    let original=p.clone();
    assert_eq!(apply(&mut q,3,0x10000,&mut p,16,&mut signals,0x80000,&[0,1,2],&[cut]),Ok(50));
    assert_eq!(&p[..4],&original[..4]);
    assert_eq!(&p[4..6],&[0;2]);assert_eq!(&p[9..11],&[0;2]);
    assert_eq!(&p[6..9],&original[6..9]);
    assert_eq!(&p[45..50],&original[11..16]);
}
