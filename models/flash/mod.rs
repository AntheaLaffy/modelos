// SPDX-License-Identifier: MIT
//! Flash architecture metadata. Device modules are opaque original bytes.
mod decision;
mod prompt;
pub use prompt::{Prompt,PromptEntry,PromptMmq,PromptModule};

mod weights;
pub use weights::{
    Block as WeightBlock, Geometry as WeightGeometry, Rotary, StateOperands, Weight, WeightSource, Weights,
};

fn record<T: Copy>(data: &[u8], at: u64) -> Result<T, i32> {
    let at = usize::try_from(at).map_err(|_| -22)?;
    let end = at.checked_add(core::mem::size_of::<T>()).ok_or(-22)?;
    let bytes = data.get(at..end).ok_or(-22)?;
    Ok(unsafe { core::ptr::read_unaligned(bytes.as_ptr().cast()) })
}

mod live;
pub use live::{Live,Role,Draft,Plan,Residency};
mod slots;
mod tier;
pub use tier::{Experts,Format,Initial};

/// Checked immutable architecture input, retained through Instance retirement.
/// Constructing it acquires no resources and publishes no initialized state.
pub struct Model<'a> {
    image:crate::image::Directory<'a>,
    prompt:Prompt<'a>, live:Live, experts:Experts<'a>, slot_data:&'a [u8],
}
impl<'a> Model<'a> {
    pub fn parse(data:&'a [u8])->Result<Self,i32> {
        use crate::image::{Directory,Part};
        let image=Directory::parse(data)?;
        let prompt=Prompt::parse(image.part(Part::Prompt)?.ok_or(-22)?)?;
        let slot_data=image.part(Part::Live)?.ok_or(-22)?;
        let live=live::parse(slot_data)?;
        let experts=Experts::parse(image.part(Part::Experts)?.ok_or(-22)?)?;
        let g=prompt.weights().geometry()?;
        if g.layers!=experts.layers() || g.layers!=live.residency.layers
            || g.experts!=experts.experts() || g.experts!=live.residency.experts
            || g.top_k!=live.top_k {return Err(-22);}
        Ok(Self {image,prompt,live,experts,slot_data})
    }
    pub fn image(&self)->&crate::image::Directory<'a> {&self.image}
    pub fn prompt(&self)->&Prompt<'a> {&self.prompt}
    pub fn live(&self)->&Live {&self.live}
    pub fn experts(&self)->&Experts<'a> {&self.experts}
    pub fn slot_address(&self,slot:u32,address:u64)->Result<u64,i32> {
        slots::address(self.slot_data,&self.live,slot,address)
    }
}
