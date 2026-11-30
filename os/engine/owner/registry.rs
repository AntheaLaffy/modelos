// SPDX-License-Identifier: MIT
//! Instance-lifetime metadata in ObjectMemory, serialized by the model owner.
use super::Gpu;
use crate::{
    memory::ObjectId, Engine, Error, Image, Instance, InstanceState, InstanceWorkspace,
    InstanceWorkspaceLayout, Policy, Result,
};
use core::{
    mem::{align_of, size_of, MaybeUninit},
    ptr::{addr_of, addr_of_mut, null_mut},
};
/// One allocation port, the typed Rust `ObjectMemory`, in the guest and in a
/// host test alike. A test adds its own RAM range and gets the same object
/// numbers, failures and direct-map alias the boot does.
unsafe fn allocate(bytes: u64, alignment: u64) -> Result<ObjectId> {
    crate::platform::objects::ram_alloc(4, bytes, alignment).map_err(|_| Error::Engine)
}
unsafe fn free_object(id: ObjectId) -> Result<()> {
    crate::platform::objects::object_free(id).map_err(|_| Error::Engine)
}
// The pool stores a PHYSICAL address; writes go through the validated
// direct-map CPU alias, which is what the boot's own caller uses.
unsafe fn cpu_address(id: ObjectId, bytes: u64) -> *mut u8 {
    crate::platform::objects::ram_cpu_address(id, bytes)
}
struct Entry {
    owner: ObjectId,
    workspace_owner: ObjectId,
    workspace_bytes: u64,
    id: u64,
    image: u64,
    publishes_prefix: bool,
    /// Whether the boot made this Instance in its own catalogue order, or a
    /// `copies/post` made it from a source the catalogue already published.
    /// A copy is reported as `native-copy-<id>`, which is the row a scene
    /// that asked for one waits on: a copy carries no model name of its own.
    copy: bool,
    class: crate::engine::policy::schedule::Class,
    /// This Instance's VRAM share, the table a policy writes (0: none).
    vram_share: u64,
    /// Whether the operator set `vram_share`, through creation or the
    /// control route: then the policy (`write_policy_vram_share`) leaves it.
    vram_share_set: bool,
    /// C7's current borrowed readiness facts, copied only while their unique
    /// Resources owner remains live. The activation owner clears this before
    /// changing or retiring that grant; this registry does not advance it.
    #[cfg(feature = "kernel")]
    resource_facts: Option<crate::image::activation::resources::ReadyFacts>,
    next: *mut Entry,
    ready: bool,
    // Public model identity belongs to the logical Instance, including its
    // Retired state. It must not borrow the unloaded backend's directory.
    name: [u8; 256],
    failed: MaybeUninit<Gpu>,
    instance: MaybeUninit<Instance<Gpu>>,
}
static mut HEAD: *mut Entry = null_mut();
static mut NEXT: u64 = 0;
/// One Instance's identity and live accounting, as management reads it.
#[repr(C)]
pub struct Info {
    pub id: u64,
    pub image: u64,
    pub state: u64,
    pub live: u64,
    /// A `copies/post` Instance rather than one the boot registered.
    pub copy: bool,
}
/// The numeric state code the management ABI reports for `state`.
pub fn state_code(state: InstanceState) -> u64 {
    match state {
        InstanceState::Retired => 0,
        InstanceState::Ready => 1,
        InstanceState::Quiescing => 2,
        InstanceState::Drained => 3,
        InstanceState::Failed => 4,
        InstanceState::Retained => 5,
        InstanceState::Restoring => 6,
        InstanceState::Parking => 7,
        InstanceState::Activating => 8,
    }
}
unsafe fn find(id: u64) -> Result<*mut Entry> {
    if id == 0 {
        return Err(Error::Stale);
    }
    let mut p = *addr_of!(HEAD);
    while !p.is_null() {
        if (*p).id == id {
            return Ok(p);
        }
        p = (*p).next;
    }
    Err(Error::Stale)
}
/// The registered Instance `id` names; `Quarantined` if it is not ready.
pub unsafe fn get(id: u64) -> Result<&'static mut Instance<Gpu>> {
    let p = find(id)?;
    if !(*p).ready {
        return Err(Error::Quarantined);
    }
    Ok((*p).instance.assume_init_mut())
}
/// Original logical Instance metadata Object, retained through park/rebind.
/// # Safety
/// The single registry owner excludes concurrent retirement of this entry.
pub(crate) unsafe fn object(id: u64) -> Result<ObjectId> {
    Ok((*find(id)?).owner)
}
/// Borrowed NUL-terminated model name, owned by the registry entry.
pub unsafe fn model_name(id: u64) -> Result<*const core::ffi::c_char> {
    let p = find(id)?;
    if !(*p).ready {
        return Err(Error::Quarantined);
    }
    Ok(core::ptr::addr_of!((*p).name).cast())
}
/// The Image key the Instance was loaded from.
pub unsafe fn image_key(id: u64) -> Result<u64> {
    let p = find(id)?;
    if !(*p).ready {
        return Err(Error::Quarantined);
    }
    Ok((*p).image)
}

/// Whether `id` is a `copies/post` Instance. `false` for an absent id: a
/// stale number is not a copy, and the caller's own lookup reports it.
/// # Safety
/// The single registry owner excludes concurrent retirement of the entry.
pub unsafe fn is_copy(id: u64) -> bool {
    match find(id) {
        Ok(p) => (*p).copy,
        Err(_) => false,
    }
}
/// Explicit intent for this logical Instance's next newly assigned channel.
/// The caller is the same serialized registry owner; no channel is replaced.
pub unsafe fn workload_class(id: u64) -> Result<crate::engine::policy::schedule::Class> {
    Ok((*find(id)?).class)
}
pub unsafe fn set_workload_class(
    id: u64,
    class: crate::engine::policy::schedule::Class,
) -> Result<()> {
    (*find(id)?).class = class;
    Ok(())
}
/// This Instance's VRAM share (design.md 6, quote 186: each Instance has its
/// own VRAM budget), the table a policy writes; 0 names none. Graph
/// residency reads it before each placement beyond the activation's demand.
pub unsafe fn vram_share(id: u64) -> Result<u64> {
    Ok((*find(id)?).vram_share)
}
/// The operator's share, set through creation or the control route; it
/// stays his, and the policy never writes over it.
pub unsafe fn set_vram_share(id: u64, bytes: u64) -> Result<()> {
    let p = find(id)?;
    (*p).vram_share = bytes;
    (*p).vram_share_set = true;
    Ok(())
}
/// The share the operator set, if he set one (an explicit 0, no cap,
/// included); `None` while the policy writes it.
#[cfg_attr(not(feature = "kernel"), allow(dead_code))]
pub unsafe fn explicit_vram_share(id: u64) -> Result<Option<u64>> {
    let p = find(id)?;
    Ok((*p).vram_share_set.then_some((*p).vram_share))
}
/// The VRAM budget's share (`policy::budget::divide`), written unless the
/// operator set one; whether it was written.
#[cfg_attr(not(feature = "kernel"), allow(dead_code))]
pub unsafe fn write_policy_vram_share(id: u64, bytes: u64) -> Result<bool> {
    let p = find(id)?;
    if (*p).vram_share_set {
        return Ok(false);
    }
    (*p).vram_share = bytes;
    Ok(true)
}
/// Publish or clear C7's current resource facts for one logical Instance.
///
/// This is a metadata slot only. It neither makes an Instance ready nor
/// retains the Resources owner named by the facts. The serialized owner must
/// clear it before that owner changes grant, parks, restores or retires.
#[cfg(feature = "kernel")]
pub unsafe fn publish_resource_facts(
    id: u64,
    facts: Option<crate::image::activation::resources::ReadyFacts>,
) -> Result<()> {
    let p = find(id)?;
    if let Some(facts) = facts {
        if facts.instance != id || facts.instance_generation != id {
            return Err(Error::Stale);
        }
    }
    (*p).resource_facts = facts;
    Ok(())
}
/// Read the resource facts most recently published by C7's live owner.
#[cfg(feature = "kernel")]
pub unsafe fn resource_facts(
    id: u64,
) -> Result<Option<crate::image::activation::resources::ReadyFacts>> {
    Ok((*find(id)?).resource_facts)
}
unsafe fn workspace(entry: *mut Entry, image: &Image) -> Result<InstanceWorkspace> {
    let layout = InstanceWorkspaceLayout::for_image(image)?;
    let id = allocate(layout.bytes as u64, 8)?;
    // Publish ownership before inspecting the address. Failed admission still
    // has the original registry Entry, never an unreachable accepted Object.
    (*entry).workspace_owner = id;
    (*entry).workspace_bytes = layout.bytes as u64;
    let raw = cpu_address(id, layout.bytes as u64);
    InstanceWorkspace::bind(image, raw, layout.bytes)
}
unsafe fn free_workspace(p: *mut Entry) -> Result<()> {
    if (*p).workspace_bytes != 0 {
        free_object((*p).workspace_owner)?;
        (*p).workspace_bytes = 0;
    }
    Ok(())
}
/// Allocate and publish one Instance: metadata, GPU engine and workspace.
pub unsafe fn prepare(
    image_hint: u64,
    policy: Policy,
    prepare: impl FnOnce(&mut Gpu) -> Result<(u64, Image)>,
) -> Result<u64> {
    prepare_flagged(image_hint, policy, false, prepare)
}
/// `prepare`, marking the Instance a copy of a published source. The flag
/// only decides the name the snapshot reports, so a scene can find the copy
/// it asked for: a copy binds the same Image, and the Image's own name is
/// already the row of the Instance the boot made from it.
pub unsafe fn copy_instance(
    image_hint: u64,
    policy: Policy,
    prepare: impl FnOnce(&mut Gpu) -> Result<(u64, Image)>,
) -> Result<u64> {
    prepare_flagged(image_hint, policy, true, prepare)
}
unsafe fn prepare_flagged(
    image_hint: u64,
    policy: Policy,
    copy: bool,
    prepare: impl FnOnce(&mut Gpu) -> Result<(u64, Image)>,
) -> Result<u64> {
    let id = (*addr_of!(NEXT)).checked_add(1).ok_or(Error::Capacity)?;
    let owner = allocate(size_of::<Entry>() as u64, align_of::<Entry>() as u64)?;
    let p = cpu_address(owner, size_of::<Entry>() as u64).cast::<Entry>();
    if p.is_null() {
        let _ = free_object(owner);
        return Err(Error::Engine);
    }
    addr_of_mut!((*p).owner).write(owner);
    addr_of_mut!((*p).id).write(id);
    addr_of_mut!((*p).workspace_owner).write(ObjectId {
        namespace: 0,
        slot: 0,
        generation: 0,
    });
    addr_of_mut!((*p).workspace_bytes).write(0);
    addr_of_mut!((*p).publishes_prefix).write(true);
    addr_of_mut!((*p).image).write(image_hint);
    addr_of_mut!((*p).next).write(*addr_of!(HEAD));
    addr_of_mut!((*p).copy).write(copy);
    addr_of_mut!((*p).class).write(crate::engine::policy::schedule::Class::default());
    addr_of_mut!((*p).vram_share).write(0);
    addr_of_mut!((*p).vram_share_set).write(false);
    #[cfg(feature = "kernel")]
    addr_of_mut!((*p).resource_facts).write(None);
    addr_of_mut!((*p).ready).write(false);
    addr_of_mut!(NEXT).write(id);
    let mut engine = Gpu::new();
    let prepared = prepare(&mut engine).and_then(|(key, image)| {
        // The prefix fact and the name are the Image's own; nothing is asked
        // of a context.
        let publishes_prefix = image.publishes_prefix();
        let name = image.name();
        engine.publishes_prefix = publishes_prefix;
        // One Step carries ready prompts and ready decode rows together on a
        // native device; the C answered exactly "not Graph and a GPU exists".
        // Without a device there is no joint Step to carry them.
        engine.mixed = engine.native.as_ref().is_some_and(|native| native.mixed());
        let storage = workspace(p, &image)?;
        Ok((key, image, name, publishes_prefix, storage))
    });
    let (image_key, image, name, publishes_prefix, storage) = match prepared {
        Ok(prepared) => prepared,
        Err(error) => {
            if free_workspace(p).is_ok() && free_object(owner).is_ok() {
                return Err(error);
            }
            // Accepted/uncertain hardware still has an explicit owner even though
            // no usable Instance was published. Management can see and retire it.
            addr_of_mut!((*p).failed).write(MaybeUninit::new(engine));
            addr_of_mut!(HEAD).write(p);
            return Err(Error::Quarantined);
        }
    };
    addr_of_mut!((*p).publishes_prefix).write(publishes_prefix);
    addr_of_mut!((*p).image).write(image_key);
    addr_of_mut!((*p).name).write(name);
    Instance::loaded_into(
        (*p).instance.as_mut_ptr(),
        id,
        image,
        engine,
        policy,
        storage,
    );
    addr_of_mut!((*p).ready).write(true);
    addr_of_mut!(HEAD).write(p);
    Ok(id)
}
/// The Instance whose model name is exactly `name`; `Stale` when there is
/// none. A scene names its Instance by model (`/modelos/control/park/<name>`)
/// because the number is the registry's, not the scene's.
/// # Safety
/// The single registry owner excludes concurrent retirement of each entry.
pub unsafe fn id_by_name(name: &[u8]) -> Result<u64> {
    let mut p = *addr_of!(HEAD);
    while !p.is_null() {
        let at = (*p).next;
        if (*p).ready {
            if (*p).copy {
                if let Some(digits) = name.strip_prefix(b"native-copy-") {
                    let parsed = digits.iter().try_fold(0u64, |id, byte| {
                        if !byte.is_ascii_digit() {
                            return None;
                        }
                        id.checked_mul(10)?.checked_add(u64::from(*byte - b'0'))
                    });
                    if !digits.is_empty() && parsed == Some((*p).id) {
                        return Ok((*p).id);
                    }
                }
            }
            let stored = &(*p).name;
            let end = stored.iter().position(|b| *b == 0).unwrap_or(stored.len());
            if &stored[..end] == name {
                return Ok((*p).id);
            }
        }
        p = at;
    }
    Err(Error::Stale)
}
/// The entry after `after` in registry order; `None` at the end of the list.
pub unsafe fn next(after: u64) -> Result<Option<Info>> {
    let p = if after == 0 {
        *addr_of!(HEAD)
    } else {
        (*find(after)?).next
    };
    if p.is_null() {
        return Ok(None);
    }
    let (state, live) = if (*p).ready {
        let s = (*p).instance.assume_init_ref();
        (state_code(s.state()), s.accounting().live)
    } else {
        (4, 0)
    };
    Ok(Some(Info {
        id: (*p).id,
        image: (*p).image,
        state,
        live,
        copy: (*p).copy,
    }))
}
/// Retire and free a retired Instance's workspace and its registry entry.
pub unsafe fn destroy(id: u64) -> Result<()> {
    let p = find(id)?;
    if (*p).ready {
        if (*p).instance.assume_init_ref().state() != InstanceState::Retired {
            return Err(Error::State);
        }
    } else {
        (*p).failed.assume_init_mut().unload()?;
    }
    free_workspace(p)?;
    // The workspace may now be gone even if freeing the Entry is refused.
    // Reject get/reload rather than exposing retired tables that no longer
    // have backing. Retry destruction keeps this metadata-only owner reachable.
    (*p).ready = false;
    (*p).failed = MaybeUninit::new(Gpu::new());
    let mut previous = null_mut::<Entry>();
    let mut at = *addr_of!(HEAD);
    while at != p {
        previous = at;
        at = (*at).next;
    }
    let next = (*p).next;
    let owner = (*p).owner;
    // A rejected free keeps the entry reachable, including its quarantine.
    free_object(owner)?;
    if previous.is_null() {
        addr_of_mut!(HEAD).write(next);
    } else {
        (*previous).next = next;
    }
    Ok(())
}

/// Host fixtures may leave an unexecuted placement ticket; it is not a GPU
/// binding or accepted work. Retire their real Entry/workspace before releasing
/// SERIAL, so a later test sees its original registry, including on unwind.
#[cfg(test)]
pub(crate) unsafe fn discard_unbound_fixture(id: u64) -> Result<()> {
    let p = find(id)?;
    if (*p).ready {
        let instance = (*p).instance.assume_init_ref();
        if instance.engine.native.is_some()
            || instance.step_in_flight()
            || instance.accounting().live != 0
        {
            return Err(Error::State);
        }
        core::ptr::drop_in_place((*p).instance.as_mut_ptr());
        (*p).ready = false;
        (*p).failed = MaybeUninit::new(Gpu::new());
    }
    destroy(id)
}

#[cfg(test)]
#[path = "registry_tests.rs"]
mod tests;
