// SPDX-License-Identifier: MIT
//! Request execution, post/poll Steps and fixed-core CPU work.
//! This root exports the engine contract; mechanisms live in memory/devices.
#[cfg(feature = "kernel")]
pub mod boot;
pub mod cpu;
#[cfg(feature = "kernel")]
pub(crate) mod image_activation;
pub mod objects;
pub mod owner_loop;
pub mod prompt;
pub mod step;
pub mod training;
pub mod worker;

pub mod policy;

pub use step::{Completion, Device, Frame, Node, Op, Posted, Rows, Status, Step, Ticket};
#[cfg(target_arch = "x86_64")]
pub use worker::enable_role_fpu;
pub use worker::{CpuDevice, CpuKernels, CpuPool, CpuQueue, Worker};

/// The Step engine a registered Instance drives.
pub mod owner;

pub use objects::Policy;
pub use objects::{
    Admission, Engine as EnginePort, Event as EngineEvent, Handle, Instance as PortInstance,
};
pub use owner::loading::{
    load_image, load_operation, post_image_copy, post_image_copy_classified,
    post_image_copy_configured, Operation as LoadOperation, Select as ImageSelect,
};
pub use owner::ModelGpu;
/// The serving owner's pass and the registered Instances it advances, as the
/// one interface a server uses: the modules above stay open for the engine's
/// own code, and a caller outside the engine names these, not their paths.
pub use owner::{
    ack_for, attach_policy, cancel_session_for, first_instance, flush_all_prefixes, instance_by_id,
    instance_class, instance_destroy, instance_id_by_name, instance_name, instance_next,
    instance_vram_share, manage, set_instance_class, set_instance_vram_share, sources, stop_for,
    Management, SourceRow, SOURCE_ROWS,
};
pub use owner_loop::{admit, admit_paced, pass_once, Live as OwnerLive, EVENTS as OWNER_EVENTS};

/// Refresh the serving owner's buffered state demand for every registered
/// Instance. This records data only and reserves no memory or Request.
/// # Safety
/// The one owner serializes registry access; the callback borrows only its
/// connection metadata and must not reenter an Instance or registry.
/// `tokens_for` gives an Instance's waiting demand and its largest single
/// request's.
pub unsafe fn update_state_demand(
    mut tokens_for: impl FnMut(u64) -> (u64, u64),
) -> crate::Result<()> {
    let mut after = 0;
    while let Some(info) = owner::registry::next(after)? {
        after = info.id;
        if let Ok(instance) = owner::registry::get(info.id) {
            let (pending, largest) = tokens_for(info.id);
            instance.set_pending_state_tokens(pending);
            instance.set_largest_pending_state_tokens(largest);
        }
    }
    Ok(())
}
