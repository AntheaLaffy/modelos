// SPDX-License-Identifier: MIT
//! Expert owner storage charged from the admitted Image, independent of capture tables.
use core::{ffi::c_void, slice};
#[repr(C)]
#[derive(Clone,Copy)]
pub struct Abi {pub residency:u32,pub entry:u32,pub layer:u32,pub object:u32,pub backing:u32,pub move_item:u32,pub placement_pair:u32,pub copy:u32,pub policy_pair:u32,pub observation:u32,pub policy_row:u32,pub format:u32}
#[repr(C)]
pub struct Workspace {pub bytes:u64,pub count:u32,pub layer_count:u32,pub residency:u64,pub selected:u64,pub entries:u64,pub layers:u64,pub expert_ram:u64,pub expert_backing:u64,pub expert_spare:u64,pub expert_keys:u64,pub expert_targets:u64,pub expert_layers:u64,pub expert_profile:u64,pub expert_offsets:u64,pub gpu_layer_slots:u64,pub placement_items:u64,pub placement_pairs:u64,pub placement_copies:u64,pub priorities:u64,pub strata_candidates:u64,pub strata_candidate_indices:u64,pub strata_victims:u64,pub strata_order:u64,pub strata_pairs:u64,pub strata_chosen:u64,pub observations:u64,pub policy_rows:u64,pub formats:u64}
fn layout(l:&super::live::Live,base:u64,a:Abi)->Result<Workspace,i32> {
    let layer_count=u64::from(l.residency.layers);
    let count=layer_count.checked_mul(u64::from(l.residency.experts)).ok_or(-22)?;
    if count>u32::MAX as u64 {return Err(-22);}
    let twice=layer_count.checked_mul(2).ok_or(-22)?;
    for stride in [a.residency,a.entry,a.layer,a.object,a.backing,a.move_item,a.placement_pair,a.copy,a.policy_pair,a.observation,a.policy_row,a.format] {
        if stride==0 || stride&3!=0 {return Err(-22);}
    }
    let mut end=base;
    let mut take=|n:u64,stride:u64|->Result<u64,i32>{
        let at=end.checked_add(7).ok_or(-22)? & !7;
        end=at.checked_add(n.checked_mul(stride).ok_or(-22)?).ok_or(-22)?;Ok(at)
    };
    let residency=take(count,u64::from(a.residency))?;
    let selected=take(count,4)?;
    let entries=take(count,u64::from(a.entry))?;
    let layers=take(layer_count,u64::from(a.layer))?;
    let expert_ram=take(count,u64::from(a.object))?;
    let expert_backing=take(count,u64::from(a.backing))?;
    let expert_spare=take(layer_count,u64::from(a.backing))?;
    let expert_keys=take(count,4)?;
    let expert_targets=take(count,4)?;
    let expert_layers=take(count,4)?;
    let expert_profile=take(count,4)?;
    let expert_offsets=take(count,8)?;
    let gpu_layer_slots=take(layer_count,4)?;
    let placement_items=take(twice,u64::from(a.move_item))?;
    let placement_pairs=take(layer_count,u64::from(a.placement_pair))?;
    let placement_copies=take(twice,u64::from(a.copy))?;
    let priorities=take(count,8)?;
    let strata_candidates=take(count,4)?;
    let strata_candidate_indices=take(count,4)?;
    let strata_victims=take(count,4)?;
    let strata_order=take(count,4)?;
    let strata_pairs=take(count,u64::from(a.policy_pair))?;
    let strata_chosen=take(count,u64::from(a.policy_pair))?;
    let observations=take(count,u64::from(a.observation))?;
    let policy_rows=take(layer_count,u64::from(a.policy_row))?;
    let formats=take(layer_count,u64::from(a.format))?;
    Ok(Workspace{bytes:end,count:count as u32,layer_count:layer_count as u32,residency,selected,entries,layers,expert_ram,expert_backing,expert_spare,expert_keys,expert_targets,expert_layers,expert_profile,expert_offsets,gpu_layer_slots,placement_items,placement_pairs,placement_copies,priorities,strata_candidates,strata_candidate_indices,strata_victims,strata_order,strata_pairs,strata_chosen,observations,policy_rows,formats})
}
/// # Safety
/// raw borrows the admitted immutable Live extent. ABI and out are disjoint.
/// Invalid input leaves the complete workspace output untouched.
#[no_mangle]
pub unsafe extern "C" fn mos_model_flash_expert_layout(raw:*const c_void,bytes:u64,base:u64,abi:*const Abi,out:*mut Workspace)->i32 {
    if raw.is_null() || abi.is_null() || out.is_null() || bytes>isize::MAX as u64 {return -22;}
    let live=match super::live::layout(slice::from_raw_parts(raw.cast(),bytes as usize),0) {Ok(l)=>l,Err(e)=>return e};
    match layout(&*live.source,base,abi.read()) {Ok(w)=>{out.write(w);0},Err(e)=>e}
}
