// SPDX-License-Identifier: MIT
//! Request execution, post/poll Steps and fixed-core CPU work.
//! This root exports the engine contract; mechanisms live in memory/devices.
pub mod owner_loop;
pub mod objects;
pub mod step;
#[cfg(feature = "kernel")]
pub mod boot;
pub mod training;
pub mod prompt;
pub mod worker;
pub mod cpu;

pub mod policy;

pub use step::{Completion, Device, Frame, Node, Op, Posted, Rows, Status, Step, Ticket};
pub use worker::{CpuDevice, CpuPool, CpuQueue, CpuKernels, Worker};
#[cfg(target_arch = "x86_64")]
pub use worker::enable_role_fpu;

/// The Step engine a registered Instance drives.
pub mod owner;

pub use owner::ModelGpu;
/// The serving owner's pass and the registered Instances it advances, as the
/// one interface a server uses: the modules above stay open for the engine's
/// own code, and a caller outside the engine names these, not their paths.
pub use owner::{first_instance, instance_by_id, instance_next, instance_name, instance_id_by_name, ack_for, manage, stop_for, instance_destroy, sources, SourceRow, SOURCE_ROWS, Management, flush_all_prefixes};
pub use owner_loop::{pass_once, admit, Live as OwnerLive, EVENTS as OWNER_EVENTS};
pub use owner::loading::{post_image_copy,load_image,load_operation,Operation as LoadOperation,Select as ImageSelect};
pub use objects::{Admission, Engine as EnginePort, Event as EngineEvent, Handle, Instance as PortInstance};
pub use objects::{Policy, POLICY_KNOBS, POLICY_KNOB_NAMES, POLICY_KNOB_READ};

/// Image lifecycle ownership and exact resource-binding publication.
#[cfg(feature = "kernel")]
mod images;
#[cfg(feature = "kernel")]
pub use images::{Completed, Retained, bind_image};


/// Refresh the serving owner's buffered state demand for every registered
/// Instance. This records data only and reserves no memory or Request.
/// # Safety
/// The one owner serializes registry access; the callback borrows only its
/// connection metadata and must not reenter an Instance or registry.
pub unsafe fn update_state_demand(mut tokens_for:impl FnMut(u64)->u64)->crate::Result<()>{
    let mut after=0;
    while let Some(info)=owner::registry::next(after)?{
        after=info.id;
        if let Ok(instance)=owner::registry::get(info.id){instance.set_pending_state_tokens(tokens_for(info.id));}
    }
    Ok(())
}

/// Original radix and Image-owned snapshot transfer service.
pub(crate) mod prefix;
