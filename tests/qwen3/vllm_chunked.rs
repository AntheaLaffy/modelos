use modelos_core::models::qwen3::native as native;
use native::paged_attention::{Attention,Buffers,Entry,Shape};
use native::paged_metadata::{Layout,Metadata,Sequence};
fn word(p:&[u8],at:u32)->u32{u32::from_le_bytes(p[at as usize..at as usize+4].try_into().unwrap())}
fn wide(p:&[u8],at:u32)->u64{u64::from_le_bytes(p[at as usize..at as usize+8].try_into().unwrap())}
fn buffers()->Buffers{Buffers{query:0x10000000,cache:0x20000000,cache_blocks:2048,output:0x30000000,
 lse:0x40000000,partial_output:0,partial_lse:0,query_cu_lengths:0x50000000,key_cu_lengths:0x50001000,
 used_key_lengths:0x50002000,block_table:0x50003000}}
#[test]
fn same_original_prefill_entry_uses_real_query_rows_and_bounded_paged_history(){
 for rows in [1,7,43,129,2048]{
  let a=Attention{shape:Shape::ChunkedPrefill{tokens:rows},device_sms:170,buffers:buffers()}.build().unwrap();
  let b=Attention{shape:Shape::Prefill{tokens:rows},device_sms:170,buffers:buffers()}.build().unwrap();
  assert_eq!(a.forward.entry,Entry::Prefill);assert_eq!(a.forward.grid,[rows.div_ceil(64),1,32]);
  assert_eq!(a.forward.block,b.forward.block);assert_eq!(a.forward.dynamic_shared,b.forward.dynamic_shared);
  assert!(a.combine.is_none());assert_eq!(word(&a.parameters,180),rows);
  assert_eq!(word(&a.parameters,184),8192);assert_eq!(word(&a.parameters,212),rows);
  assert_eq!(a.parameters[441],1);assert_eq!(word(&a.parameters,392),0);
  let mut expected=b.parameters;
  for at in [184,200,388]{expected[at..at+4].copy_from_slice(&8192u32.to_le_bytes());}
  assert_eq!(a.parameters,expected,"only maximum key bound/window changes; original472byteABI");
 }
}
#[test]
fn chunk_metadata_retains_history_but_writes_only_current_absolute_positions(){
 for(prefix,rows)in[(128u32,43u32),(2048,2048),(8189,3)]{
  let length=prefix+rows;let pages=(0..length.div_ceil(16)).map(|i|1023-i).collect::<Vec<_>>();
  let seq=[Sequence{token_id:0,length,pages:&pages}];let tokens=(100..100+rows).collect::<Vec<_>>();
  let shape=Shape::ChunkedPrefill{tokens:rows};let l=Layout::for_shape(shape).unwrap();
  let mut out=vec![0xa5;l.bytes as usize+16];
  Metadata{vocabulary:151936,context:8192,shape,cache_blocks:2048,sequences:&seq,prefill_tokens:&tokens}.write(&mut out).unwrap();
  assert_eq!(word(&out,l.query_cu),0);assert_eq!(word(&out,l.query_cu+4),rows);
  assert_eq!(word(&out,l.used_key),length);assert_eq!(word(&out,l.key_cu),0);
  for i in 0..rows{
   let position=prefix+i;
   assert_eq!(word(&out,l.ids+i*4),tokens[i as usize]);
   assert_eq!(wide(&out,l.positions+i*8),position as u64);
   assert_eq!(wide(&out,l.slots+i*8),(pages[(position/16)as usize]*16+position%16)as u64);
  }
  for i in 0..length.div_ceil(16){assert_eq!(word(&out,l.block_table+i*4),pages[i as usize]);}
  assert_eq!(&out[l.bytes as usize..],&[0xa5;16]);
 }
}
#[test]
fn invalid_chunk_or_old_fresh_contract_cannot_publish_partial_metadata(){
 let pages=(0..512).collect::<Vec<_>>();let tokens=vec![1u32;2048];
 for(rows,length)in[(43,42),(43,8193),(0,128),(2049,4096)]{
  let seq=[Sequence{token_id:0,length,pages:&pages}];let mut out=vec![0xa5;65536];let old=out.clone();
  assert!(Metadata{vocabulary:151936,context:8192,shape:Shape::ChunkedPrefill{tokens:rows},cache_blocks:2048,sequences:&seq,
   prefill_tokens:&tokens[..rows.min(2048)as usize]}.write(&mut out).is_err());assert_eq!(out,old);
 }
 let seq=[Sequence{token_id:0,length:171,pages:&pages}];let mut out=vec![0xa5;65536];let old=out.clone();
 assert!(Metadata{vocabulary:151936,context:8192,shape:Shape::Prefill{tokens:43},cache_blocks:2048,sequences:&seq,prefill_tokens:&tokens[..43]}.write(&mut out).is_err());
 assert_eq!(out,old);
}
