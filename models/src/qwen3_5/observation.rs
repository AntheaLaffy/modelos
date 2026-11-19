// SPDX-License-Identifier: MIT
//! Optional diagnostic copies, retained by the original scratch/Step owner.
//! Normal builds reserve no observation bytes and emit none of these copies.
use modelos_core::gpu::{Error,Result};
use super::image::Schema;

pub const FIRST:usize=9;
pub const ATTENTION_VIEWS:usize=9;
#[derive(Clone,Copy)]
pub struct Geometry {pub layers:u32,pub hidden:u32,pub intermediate:u32,pub packed:u32,pub gates:u32,pub value:u32,pub query:u32,pub key:u32}
impl Geometry {
    pub fn of(schema:&Schema<'_>)->Result<Self>{
        let f=schema.facts();let [kh,vh,kd,vd,_]=schema.linear_geometry()?;
        Ok(Self{layers:f.layers,hidden:f.hidden,intermediate:f.intermediate,
            packed:2*(kh.checked_mul(kd).ok_or(Error::Bounds)?+vh.checked_mul(vd).ok_or(Error::Bounds)?),
            gates:2*vh,value:vh.checked_mul(vd).ok_or(Error::Bounds)?,
            query:f.query_heads.checked_mul(f.head_dim).ok_or(Error::Bounds)?,key:f.kv_heads.checked_mul(f.head_dim).ok_or(Error::Bounds)?})
    }
    pub fn attention_start(&self)->usize{FIRST+self.layers as usize*2}
    pub fn count(&self)->usize{self.attention_start()+if self.layers>3{ATTENTION_VIEWS}else{0}}
    pub fn view(&self,index:usize)->Result<(u64,u64)>{
        if index>=self.count(){return Err(Error::Bounds);}
        let mut offset=0u64;
        for i in 0..=index {
            let columns=if i>=self.attention_start(){match i-self.attention_start(){
                1=>2*(self.query+self.key),2|3|4=>self.query,7=>2*self.intermediate,8=>self.intermediate,_=>self.hidden,
            }}else{match i {4=>self.packed,5=>self.gates,6|7=>self.value,8=>2*self.intermediate,_=>self.hidden}};
            let bytes=columns as u64*2;
            offset=offset.checked_add(255).ok_or(Error::Bounds)?&!255;
            if i==index{return Ok((offset,bytes));}
            offset=offset.checked_add(bytes).ok_or(Error::Bounds)?;
        }
        Err(Error::Bounds)
    }
    pub fn bytes(&self)->Result<u64>{let(at,n)=self.view(self.count()-1)?;Ok((at+n+255)&!255)}
}

#[cfg(modelos_observe_stages)]
#[used]
#[no_mangle]
pub static MODELOS_QWEN35_STAGE_OBSERVATION:u8=1;
#[cfg(modelos_observe_stages)]
#[used]
#[no_mangle]
pub static MODELOS_QWEN35_ATTENTION_OBSERVATION:u8=1;

#[cfg(modelos_observe_stages)]
pub(super) fn copy(s:&super::layers::Scratch<'_>,schema:&Schema<'_>,index:usize,buffer:super::workspace::Buffer,row:u32,sink:&mut impl FnMut(super::commands::Command<'_>)->Result<()>)->Result<()>{
    let(at,bytes)=Geometry::of(schema)?.view(index)?;
    let source=s.get(buffer)?;let destination=s.get(super::workspace::Buffer::Observation)?;
    let stride=source.bytes()/s.rows() as u64;
    if row>=s.rows()||bytes>stride||at+bytes>destination.bytes(){return Err(Error::Bounds);}
    sink(super::commands::Command::Copy{source:source.address()+row as u64*stride,destination:destination.address()+at,bytes:u32::try_from(bytes).map_err(|_|Error::Bounds)?})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fixed_tail_views_do_not_overlap_and_cover_the_same_geometry(){
        let g=Geometry{layers:64,hidden:5120,intermediate:17408,packed:16384,gates:96,value:6144,query:6144,key:1024};
        let mut end=0;
        for i in 0..g.count(){let(at,n)=g.view(i).unwrap();assert!(at>=end);assert_eq!(at%256,0);end=at+n;}
        assert_eq!(g.attention_start(),137);assert_eq!(g.count(),146);assert_eq!(g.view(4).unwrap().1,32768);assert_eq!(g.view(5).unwrap().1,192);
        assert_eq!(g.view(136).unwrap().1,10240);assert_eq!(g.view(138).unwrap().1,28672);
        assert_eq!(g.view(139).unwrap().1,12288);assert_eq!(g.view(144).unwrap().1,69632);
        assert_eq!(g.view(145).unwrap().1,34816);assert_eq!(g.bytes().unwrap(),1679616);
        assert!(g.bytes().unwrap()>=end);assert!(g.view(146).is_err());
    }
}
