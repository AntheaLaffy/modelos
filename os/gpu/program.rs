// SPDX-License-Identifier: MIT
//! Owner-built Programs from original entry templates and live argument data.
//! Staging is unpublished until LIST upload and the final native channel fence.
mod kernel;
pub use kernel::KernelBinding;
mod storage;
pub use storage::Storage;
pub(crate) use storage::overlap;
mod flag;
pub use flag::CoherentFlag;
mod sequence;
pub use sequence::{Sequence,Recording};

use super::{cubin::align, entry::{self, DriverWindows, Prepared}, launch, Error, Result};

/// One retained descriptor arena and one hardware-bounded pushbuffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagingLayout {
    pub descriptors: usize,
    pub push_words: usize,
    pub kernels: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct List {
    pub used: u64,
    pub root: u64,
    pub count: u32,
    last: Option<u64>,
}
impl Default for List {
    fn default() -> Self { Self { used:0,root:0,count:0,last:None } }
}

/// Grid, block and
/// parameters are data for this invocation, not model constants in the kernel.
#[repr(C)]
pub struct Append {
    pub parameter_used: u32,
    pub grid: [u32;3],
    pub block: [u32;3],
    pub dynamic_shared: u32,
    pub windows: DriverWindows,
    pub local: launch::LocalStorage,
    pub release_address: u64,
    pub release_value: u32,
    pub first_root: u32,
}

fn read_qmd(bytes: &[u8]) -> [u32;96] {
    let mut q=[0;96];
    for (word,raw) in q.iter_mut().zip(bytes.chunks_exact(4)) {
        *word=u32::from_le_bytes(raw.try_into().unwrap());
    }
    q
}
fn write_qmd(bytes: &mut [u8], qmd: &[u32;96]) {
    for (raw,word) in bytes.chunks_exact_mut(4).zip(qmd) {
        raw.copy_from_slice(&word.to_le_bytes());
    }
}

/// Append one original kernel and its CB0 data. Existing chain/state remain
/// unchanged on error; unused unpublished scratch may have been written.
/// The caller retains module/template/parameter targets and local backing
/// through actual final retirement. No allocation, upload or post occurs here.
#[allow(clippy::too_many_arguments)]
pub fn append(list: &mut List, stage: &mut [u8], device_va: u64,
              prototype: &Prepared, template: &[u8], parameters: &[u8],
              op: &Append) -> Result<()> {
    if device_va==0 || device_va&255!=0 || stage.as_ptr() as usize&3!=0
        || op.first_root>1
        || op.parameter_used>prototype.parameter_bytes
        || prototype.parameter_bytes as usize>parameters.len()
        || prototype.constant0_bytes>template.len() {
        return Err(Error::Invalid);
    }
    let used=usize::try_from(list.used).map_err(|_|Error::Bounds)?;
    let bank=align(used,256)?;
    let qmd=align(bank.checked_add(prototype.constant0_bytes).ok_or(Error::Bounds)?,256)?;
    let end=qmd.checked_add(384).ok_or(Error::Bounds)?;
    let qmd_va=device_va.checked_add(qmd as u64).ok_or(Error::Bounds)?;
    let bank_va=device_va.checked_add(bank as u64).ok_or(Error::Bounds)?;
    let count=list.count.checked_add(1).ok_or(Error::Bounds)?;
    if used>stage.len() || end>stage.len() || qmd_va>=1<<40 {
        return Err(Error::Bounds);
    }
    let previous=if list.count==0 {
        if list.last.is_some() || list.root!=0 { return Err(Error::Invalid); }
        None
    } else {
        let offset=usize::try_from(list.last.ok_or(Error::Invalid)?).map_err(|_|Error::Invalid)?;
        let root_offset=list.root.checked_sub(device_va).ok_or(Error::Invalid)?;
        if offset&255!=0 || offset.checked_add(384).is_none_or(|n|n>used)
            || root_offset&255!=0 || root_offset>=used as u64 {
            return Err(Error::Invalid);
        }
        Some(offset)
    };
    stage[bank..bank+prototype.constant0_bytes].copy_from_slice(&template[..prototype.constant0_bytes]);
    let entry=entry::rebind(prototype,bank_va,&mut stage[bank..qmd],
        &parameters[..prototype.parameter_bytes as usize],&op.windows)?;
    let config=launch::Launch {
        program:entry.program,code_bytes:entry.code_bytes,registers:entry.registers,
        shared_bytes:entry.shared_section_bytes.checked_add(op.dynamic_shared).ok_or(Error::Bounds)?,
        local_bytes:entry.local_bytes,grid:op.grid,block:op.block,constants:entry.constants,
        release_address:op.release_address,release_value:op.release_value,
    };
    let mut words=launch::qmd_with_local(&config,&op.local)?;
    launch::constant_geometry(&mut stage[bank..qmd],&config)?;
    stage[bank+0x37c..bank+0x380].copy_from_slice(&(config.local_bytes.div_ceil(16)*16).to_le_bytes());
    if let Some(offset)=previous {
        let mut parent=read_qmd(&stage[offset..offset+384]);
        launch::chain_dependent(&mut parent,qmd_va,&mut words,false)?;
        write_qmd(&mut stage[offset..offset+384],&parent);
    } else if op.first_root==0 {
        launch::immutable_inputs(&mut words,false)?;
    }
    write_qmd(&mut stage[qmd..end],&words);
    list.used=end as u64;
    if previous.is_none() { list.root=qmd_va; }
    list.count=count;
    list.last=Some(qmd as u64);
    Ok(())
}

/// Publish a root for already uploaded immutable descriptors. The first root
/// keeps global instruction/constant/data refresh; later roots keep data.
pub fn root(address:u64, first:bool) -> Result<[u32;8]> {
    let mut words=launch::pushbuffer(address)?;
    if !first { words[3]&=!((1<<0)|(1<<12)); }
    Ok(words)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::launch::{ConstantBank,LocalStorage};
    #[repr(align(256))]
    struct Stage([u8;8192]);
    fn prototype() -> Prepared {
        let mut constants=[ConstantBank::default();8];
        constants[0]=ConstantBank {address:64,bytes:0x380+1144};
        Prepared {program:0x400008000,image_bytes:8192,constant0_bytes:0x380+1144,
            code_bytes:8192,registers:32,shared_section_bytes:16384,local_bytes:0,
            parameter_base:0x380,parameter_bytes:1144,constants}
    }
    fn op() -> Append {
        Append {parameter_used:1144,
            grid:[120,2,1],block:[256,1,1],dynamic_shared:0,
            windows:DriverWindows {shared:0x5000000000,local:0x6000000000},
            local:LocalStorage {address:0x700000000,bytes:LocalStorage::requirements(256,512).unwrap().1,
                bytes_per_thread:256,tpc_slots:512},
            release_address:0x60000a000,release_value:91,first_root:1}
    }
    #[test]
    fn original_sized_arguments_chain_and_new_segment_refresh() {
        let mut stage=Stage([0xcc;8192]);let mut list=List::default();
        let mut op=op();let prototype=prototype();let template=[0;0x380+1144];
        let parameters=[0xa5;1144];let base=0x500000000;
        append(&mut list,&mut stage.0,base,&prototype,&template,&parameters,&op).unwrap();
        assert_eq!(&stage.0[0x380..0x380+1144],&parameters);
        assert_eq!(list.root,base+2048);assert_eq!(list.used,2432);
        let mut first=read_qmd(&stage.0[2048..2432]);
        assert_eq!(first[14]&(63<<24),63<<24);assert_eq!(first[19]>>16&3,1);
        crate::gpu::dma::secondary_release(&mut first,0x60000b170,123,false).unwrap();
        write_qmd(&mut stage.0[2048..2432],&first);
        append(&mut list,&mut stage.0,base,&prototype,&template,&parameters,&op).unwrap();
        let parent=read_qmd(&stage.0[2048..2432]);let child=read_qmd(&stage.0[4608..4992]);
        assert_eq!(list.count,2);assert_eq!(list.root,base+2048);
        assert_eq!(parent[9]&1,0);assert_eq!(child[9]&1,1);
        assert_eq!(&parent[24..28],&first[24..28]);
        assert_eq!(parent[12],((base+4608)>>8) as u32);
        assert_eq!(child[14]&(63<<24),15<<24);assert_eq!(child[19]>>16&3,3);
        list.count=0;list.root=0;list.last=None;
        op.first_root=0;op.release_value=92;
        append(&mut list,&mut stage.0,base,&prototype,&template,&parameters,&op).unwrap();
        let later=read_qmd(&stage.0[7168..7552]);
        assert_eq!(later[14]&(63<<24),15<<24);assert_eq!(later[19]>>16&3,3);
        assert_eq!(later[17],92);assert_eq!(root(list.root,true).unwrap()[3],0x1011);
        assert_eq!(root(list.root,false).unwrap()[3],0x10);
        let before=stage.0;let state=list;
        assert!(append(&mut list,&mut stage.0,base,&prototype,&template,&parameters,&op).is_err());
        assert_eq!(list,state);assert_eq!(stage.0,before);
    }
    #[test]
    fn compute_copy_compute_is_one_recording_with_no_early_final_release() {
        let mut stage=Stage([0;8192]);let mut push=[0u32;128];let p=prototype();let op=op();
        let template=[0;0x380+1144];let parameters=[0;1144];let base=0x500000000;
        let mut sequence=Sequence::new(&mut stage.0,base,&mut push,&op.windows,&op.local,op.release_address,91,true).unwrap();
        sequence.kernel(&p,&template,&parameters,op.grid,op.block,op.dynamic_shared).unwrap();
        sequence.copy(0x600020000,0x600030000,4096).unwrap();
        sequence.kernel(&p,&template,&parameters,op.grid,op.block,op.dynamic_shared).unwrap();
        let done=sequence.finish().unwrap();
        assert_eq!((done.kernels,done.roots,done.copies,done.words),(2,2,1,58));
        assert_eq!(read_qmd(&stage.0[2048..2432])[17],1);
        assert_eq!(read_qmd(&stage.0[4608..4992])[17],91);
        assert_eq!(&push[21..27],&launch::acquire_pushbuffer(op.release_address,1).unwrap());
        assert_eq!(&push[44..50],&launch::acquire_pushbuffer(op.release_address,2).unwrap());
        assert_eq!(&push[50..58],&root(base+4608,true).unwrap());
        // A caller may choose 1 as the final ticket value. Intermediate
        // producers must skip it (and its initialized complement).
        let mut seq=Sequence::new(&mut stage.0,base,&mut push,&op.windows,&op.local,op.release_address,1,true).unwrap();
        seq.kernel(&p,&template,&parameters,op.grid,op.block,op.dynamic_shared).unwrap();
        seq.copy(0x600020000,0x600030000,4096).unwrap();
        seq.kernel(&p,&template,&parameters,op.grid,op.block,op.dynamic_shared).unwrap();
        seq.finish().unwrap();
        assert_eq!(read_qmd(&stage.0[2048..2432])[17],2);
        assert_eq!(read_qmd(&stage.0[4608..4992])[17],1);
        assert_eq!(&push[21..27],&launch::acquire_pushbuffer(op.release_address,2).unwrap());
        // An ignored invalid transfer must not publish an incomplete plan.
        let mut seq=Sequence::new(&mut stage.0,base,&mut push,&op.windows,&op.local,op.release_address,91,false).unwrap();
        seq.kernel(&p,&template,&parameters,op.grid,op.block,op.dynamic_shared).unwrap();
        assert!(seq.copy(0x600020000,0x600020000,4096).is_err());assert!(seq.finish().is_err());
    }
    #[test]
    fn invalid_abi_or_chain_never_advances_or_rewrites_existing_entries() {
        let mut stage=Stage([0;8192]);let mut list=List::default();let mut op=op();
        let prototype=prototype();let template=[0;0x380+1144];let parameters=[0;1144];
        let base=0x500000000;
        assert!(append(&mut list,&mut stage.0,base,&prototype,&template,&parameters[..1024],&op).is_err());
        append(&mut list,&mut stage.0,base,&prototype,&template,&parameters,&op).unwrap();
        let used=list.used as usize;let state=list;
        let mut old=read_qmd(&stage.0[2048..2432]);old[10]|=1<<16;
        write_qmd(&mut stage.0[2048..2432],&old);let saved=stage.0;
        assert!(append(&mut list,&mut stage.0,base,&prototype,&template,&parameters,&op).is_err());
        assert_eq!(list,state);assert_eq!(&stage.0[..used],&saved[..used]);
    }
}