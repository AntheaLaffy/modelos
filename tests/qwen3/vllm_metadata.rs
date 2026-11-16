// SPDX-License-Identifier: MIT
use modelos_core::models::qwen3::native as native;
use native::{paged_metadata::*,paged_attention::Shape};
fn word(p:&[u8],at:u32)->u32{u32::from_le_bytes(p[at as usize..at as usize+4].try_into().unwrap())}
fn wide(p:&[u8],at:u32)->u64{u64::from_le_bytes(p[at as usize..at as usize+8].try_into().unwrap())}
#[test]
fn fresh_prefill_maps_actual_tokens_positions_and_paged_slots(){
    for rows in [1u32,7,43,128,2048] {
        let pages=(0..rows.div_ceil(16)).map(|i|(i*3+7)%512).collect::<Vec<_>>();let tokens=(0..rows).map(|i|(i*17)%151936).collect::<Vec<_>>();
        let seq=[Sequence{token_id:0,length:rows,pages:&pages}];
        let m=Metadata{vocabulary:151936,context:8192,shape:Shape::Prefill{tokens:rows},cache_blocks:512,sequences:&seq,prefill_tokens:&tokens};
        let expected=Layout::for_shape(m.shape).unwrap();let mut out=vec![0xa5;expected.bytes as usize+16];
        let start=std::time::Instant::now();let l=m.write(&mut out).unwrap();eprintln!("ONE CPUmetadata rows={} bytes={} ns={} (not GPU/request time)",rows,l.bytes,start.elapsed().as_nanos());
        assert_eq!(l,expected);assert_eq!(word(&out,l.query_cu),0);assert_eq!(word(&out,l.query_cu+4),rows);
        assert_eq!(word(&out,l.used_key),rows);assert_eq!(word(&out,l.key_cu),0);assert_eq!(word(&out,l.key_cu+4),0);
        for row in 0..rows{assert_eq!(word(&out,l.ids+row*4),tokens[row as usize]);assert_eq!(wide(&out,l.positions+row*8),row as u64);
            assert_eq!(wide(&out,l.slots+row*8),(pages[(row/16)as usize]*16+row%16)as u64);}
        for i in 0..512{assert_eq!(word(&out,l.block_table+i*4),pages.get(i as usize).copied().unwrap_or(0));}
        assert_eq!(&out[l.bytes as usize..],&[0xa5;16]);
    }
}
#[test]
fn decode_lengths_include_current_row_and_allow_shared_readonly_prefixes(){
    for rows in [1,16] {
        let tables=(0..rows).map(|i|vec![0,i+1]).collect::<Vec<_>>(); // shared old page, distinct writable page
        let seq=tables.iter().enumerate().map(|(i,p)|Sequence{token_id:i as u32,length:17,pages:p}).collect::<Vec<_>>();
        let m=Metadata{vocabulary:151936,context:8192,shape:Shape::Decode{sequences:rows},cache_blocks:512,sequences:&seq,prefill_tokens:&[]};
        let l=Layout::for_shape(m.shape).unwrap();let mut out=vec![0xa5;l.bytes as usize];let start=std::time::Instant::now();m.write(&mut out).unwrap();
        eprintln!("ONE CPUmetadata rows={} bytes={} ns={} (not GPU/request time)",rows,l.bytes,start.elapsed().as_nanos());
        for row in 0..rows{assert_eq!(word(&out,l.ids+row*4),row);assert_eq!(wide(&out,l.positions+row*8),16);
            assert_eq!(wide(&out,l.slots+row*8),(row as u64+1)*16);assert_eq!(word(&out,l.used_key+row*4),17);
            assert_eq!(word(&out,l.block_table+row*512*4),0);assert_eq!(word(&out,l.block_table+(row*512+1)*4),row+1);}
        assert!(out[l.query_cu as usize..l.used_key as usize].iter().all(|&x|x==0));
    }
}
#[test]
fn invalid_data_and_aliasing_writes_leave_all_staging_unchanged(){
    let shape=Shape::Decode{sequences:1};let mut out=vec![0xa5;65536];let original=out.clone();
    for(token,length,pages,blocks)in[(151936,1,vec![0],512),(0,0,vec![0],512),
        (0,8193,vec![0;513],512),(0,17,vec![0],512),(0,1,vec![512],512),(0,1,vec![0],0)] {
        let seq=[Sequence{token_id:token,length,pages:&pages}];
        assert!(Metadata{vocabulary:151936,context:8192,shape,cache_blocks:blocks,sequences:&seq,prefill_tokens:&[]}.write(&mut out).is_err());assert_eq!(out,original);
    }
    let pages=(0..8).collect::<Vec<_>>();let seq=[Sequence{token_id:0,length:128,pages:&pages}];let tokens=vec![0;128];
    let valid=Metadata{vocabulary:151936,context:8192,shape:Shape::Prefill{tokens:128},cache_blocks:512,sequences:&seq,prefill_tokens:&tokens};
    let mut small=vec![0xa5;Layout::for_shape(valid.shape).unwrap().bytes as usize-1];let before=small.clone();
    assert!(valid.write(&mut small).is_err());assert_eq!(small,before);
    let duplicate=vec![0;8];let badseq=[Sequence{token_id:0,length:128,pages:&duplicate}];
    assert!(Metadata{sequences:&badseq,..valid}.write(&mut out).is_err());assert_eq!(out,original);
    let pages=[0];let collision=(0..16).map(|_|Sequence{token_id:0,length:1,pages:&pages}).collect::<Vec<_>>();
    assert!(Metadata{vocabulary:151936,context:8192,shape:Shape::Decode{sequences:16},cache_blocks:512,sequences:&collision,prefill_tokens:&[]}.write(&mut out).is_err());assert_eq!(out,original);
    // One2048-token prefill never means sixteen independent128-token prompts.
    assert!(Metadata{vocabulary:151936,context:8192,shape:Shape::Prefill{tokens:2048},cache_blocks:512,sequences:&collision,prefill_tokens:&tokens}.write(&mut out).is_err());assert_eq!(out,original);
}

#[test]
fn packed_metadata_resets_positions_and_isolates_all_writable_pages() {
    for rows in [1u32,43,128] {
        let pages=(0..16).map(|i|(0..rows.div_ceil(16)).map(|j|i*16+j).collect::<Vec<_>>()).collect::<Vec<_>>();
        let seq=pages.iter().map(|p|Sequence{token_id:0,length:rows,pages:p}).collect::<Vec<_>>();
        let tokens=(0..16).flat_map(|i|vec![100+i;rows as usize]).collect::<Vec<_>>();
        let m=Metadata{vocabulary:151936,context:8192,shape:Shape::PackedPrefill{tokens_per_sequence:rows},cache_blocks:512,sequences:&seq,prefill_tokens:&tokens};
        let l=Layout::for_shape(m.shape).unwrap();let mut out=vec![0xa5;l.bytes as usize+16];m.write(&mut out).unwrap();
        assert!(l.bytes<=131072);assert_eq!(l.sequences,16);
        for i in 0..16u32 {
            assert_eq!(word(&out,l.query_cu+i*4),i*rows);assert_eq!(word(&out,l.used_key+i*4),rows);
            for j in 0..rows {
                let index=i*rows+j;
                assert_eq!(word(&out,l.ids+index*4),100+i);assert_eq!(wide(&out,l.positions+index*8),j as u64);
                assert_eq!(wide(&out,l.slots+index*8),(pages[i as usize][(j/16)as usize]*16+j%16)as u64);
            }
        }
        assert_eq!(word(&out,l.query_cu+16*4),rows*16);assert_eq!(&out[l.bytes as usize..],&[0xa5;16]);
        let shared=seq.iter().map(|_|Sequence{token_id:0,length:rows,pages:&pages[0]}).collect::<Vec<_>>();
        let old=out.clone();assert!(Metadata{sequences:&shared,..m}.write(&mut out).is_err());assert_eq!(out,old);
    }
}

#[test]
fn image_vocabulary_and_context_control_admission_before_any_staging_write(){
    let pages=[0u32];let sequences=[Sequence{token_id:32767,length:1,pages:&pages}];
    let metadata=Metadata{vocabulary:32768,context:16,shape:Shape::Decode{sequences:1},cache_blocks:1,sequences:&sequences,prefill_tokens:&[]};
    let l=Layout::for_shape(metadata.shape).unwrap();let mut staging=vec![0xa5;l.bytes as usize];
    metadata.write(&mut staging).unwrap();let before=staging.clone();
    assert!(Metadata{vocabulary:32767,..metadata}.write(&mut staging).is_err());assert_eq!(staging,before);
    let long=[Sequence{token_id:1,length:17,pages:&pages}];
    assert!(Metadata{sequences:&long,..metadata}.write(&mut staging).is_err());assert_eq!(staging,before);
    assert!(Metadata{vocabulary:0,..metadata}.write(&mut staging).is_err());assert_eq!(staging,before);
    assert!(Metadata{context:0,..metadata}.write(&mut staging).is_err());assert_eq!(staging,before);
    // This compiler Program family has a finite page-table stride. A larger
    // model is refused here until a matching Program/layout is selected.
    assert_eq!(Metadata{context:8193,..metadata}.write(&mut staging),Err(native::Error::Unsupported));
    assert_eq!(staging,before);
}
