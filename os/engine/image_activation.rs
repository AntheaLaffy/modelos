// SPDX-License-Identifier: MIT
//! Engine consumes Image outcomes; registry and text publication stay here.
use crate::{Error, Policy, Result};
use super::owner::loading::{self, QUEUE};
/// Retained stage owners, park/wake and exact fenced binding publication:
/// the Instance placement lifecycle over an Image's stages.
mod lifecycle;
/// The Image stages' one owner, driven by the owner pass: it opens and
/// activates Images through `image::activation` and registers their
/// Instances, so it is the engine's, and `os/image` never names the
/// registry.
pub(crate) mod owner;
/// Two Instances over one ObjectMemory, the shared scene without a GPU.
use crate::image::activation::registration::Registration;
pub use lifecycle::{Resident, Retained};
pub(super) use owner::PrefixCache;

/// # Safety
/// The one engine pass; all views borrow Image's retained pinned metadata.
/// The returned identity is still Activating until its real binding fences.
pub(crate) unsafe fn register(registration: &Registration) -> Result<u64> {
    let key = registration.description.key;
    (&mut *core::ptr::addr_of_mut!(QUEUE)).publish(registration.source, key, registration.name)?;
    if let Some(instance) = registration.instance {
        return Ok(instance);
    }
    if registration.operation.is_none() {
        crate::server::register_text(registration.tokenizer, key)?;
        if registration.native {
            crate::log::note(b"ROLE_NATIVE_TEXT ready", &[(b" binding=", key)]);
        }
    }
    match registration.operation {
        Some(operation) => (&mut *core::ptr::addr_of_mut!(QUEUE)).register(
            operation,
            &registration.description,
            registration.native,
            registration.name,
            registration.weights,
            Policy::RoundRobin,
        ),
        None => super::owner::create_from_image(
            &registration.description,
            registration.native,
            registration.name,
            registration.weights,
            Policy::RoundRobin,
            false,
        ),
    }
}

/// The actual registered request of a parked Instance, or the one its
/// suspended pipeline kept.
unsafe fn request(images: &owner::Owner, id: u64) -> Option<crate::step::PlacementRequest> {
    super::owner::registry::get(id)
        .ok()?
        .placement_request()
        .or_else(|| images.retained_activations.as_ref()?.suspended_wake(id).map(|r| r.request))
}
/// The registered waiting facts shared by wake and reclaim.
unsafe fn waiting(id: u64) -> Option<crate::engine::policy::budget::Waiting> {
    let instance = super::owner::registry::get(id).ok()?;
    (instance.state() != crate::InstanceState::Retired).then_some(crate::engine::policy::budget::Waiting {
        instance: id,
        posted: instance.placement_order(),
        deadline: instance.waiting_deadline(),
    })
}
unsafe fn fail_placement(instance: u64, error: Error) {
    if let Ok(owner) = super::owner::registry::get(instance) {
        owner.fail_model_placement(error);
    }
}
/// Engine alone selects/starts queued creation. Image only accepts that one
/// source/operation input; a failed owner continues holding accepted device work.
pub(crate) unsafe fn service_creation(images: &mut owner::Owner) -> bool {
    use crate::image::activation::registration::CreationState;
    match images.creation_state() {
        CreationState::Catalogue => return false,
        CreationState::Occupied(current) => {
            if images.retain_failed_native().unwrap_or(false) {
                return true;
            }
            if current.is_some_and(|id| {
                loading::load_operation(id).is_ok_and(|op| op.state == loading::State::Failed)
            }) {
                if let Some(next) = (&*core::ptr::addr_of!(QUEUE)).next() {
                    let _ = (&mut *core::ptr::addr_of_mut!(QUEUE)).fail(next.operation, Error::Engine);
                    return true;
                }
            }
            return false;
        }
        CreationState::Vacant => (),
    }
    // A wake precedes new copies, using the actual registered Instance
    // request. Image only returns its original retained owners. Of several
    // waiting, the VRAM budget wakes in-share Instances first, then by
    // deadline, posted order and id, in the same order as reclaim.
    let mut next = images.retained_activations.as_ref().and_then(|retained| {
        retained.wake_next_within(retained.parked().filter_map(|r| {
            request(images, r.instance)?.resident.then_some(r.instance)
        }).filter_map(|id| waiting(id)))
    });
    // A pre-Body RAM wait must not monopolize the vacant pipeline either.
    // Keep reclaiming for the selected head, then let a wake whose retained
    // Body needs no additional RAM (notably a growth park) use this turn.
    if let Some(head) = next {
        let need = images.retained_activations.as_ref().unwrap().parked()
            .find(|r| r.instance == head.instance).unwrap().wake_ram;
        let free = crate::platform::objects::free_bytes();
        if need > free {
            use crate::engine::policy::budget::{admit_ram, RamAdmission};
            let admission = admit_ram(need, free, || images.retained_activations.as_mut().unwrap().request_room(crate::memory::Tier::Ram, head.instance));
            if admission == RamAdmission::Refuse
                && super::owner::registry::get(head.instance)
                    .is_ok_and(|i| i.placement_request().is_some())
            {
                if let Err(error) = images.retained_activations.as_mut().unwrap().refuse_wake(head.instance, need, free) {
                    fail_placement(head.instance, error);
                }
            }
            let free = crate::platform::objects::free_bytes();
            let retained = images.retained_activations.as_ref().unwrap();
            next = retained.wake_next_within(retained.parked().filter_map(|r| {
                (r.instance != head.instance && r.wake_ram <= free
                    && request(images, r.instance)?.resident).then_some(r.instance)
            }).filter_map(|id| waiting(id)));
            if next.is_none() {
                return true;
            }
        }
    }
    if let Some((instance, request)) = next.and_then(|w| Some((w.instance, request(images, w.instance)?))) {
        // The RAM its wake needs back (its hold) is admitted first: past the
        // free RAM, lower-value RAM is reclaimed for it while it waits, and
        // only when nothing is reclaimable is it refused, the Instance
        // staying Retained and wakeable (`policy::budget::admit_ram`).
        use crate::engine::policy::budget::{admit_ram, RamAdmission};
        let need = images.retained_activations.as_ref().unwrap().parked().find(|r| r.instance == instance).unwrap().wake_ram;
        let free = crate::platform::objects::free_bytes();
        let result = match admit_ram(need, free, || images.retained_activations.as_mut().unwrap().request_room(crate::memory::Tier::Ram, instance)) {
            RamAdmission::Start => images.wake(instance, request),
            RamAdmission::Wait => Ok(()),
            RamAdmission::Refuse => images.retained_activations.as_mut().unwrap().refuse_wake(instance, need, free),
        };
        if let Err(error) = result {
            fail_placement(instance, error);
        }
        return true;
    }
    let Some(operation) = (&*core::ptr::addr_of!(QUEUE)).next() else {
        return false;
    };
    if (&mut *core::ptr::addr_of_mut!(QUEUE)).begin(operation.operation).is_err() {
        return false;
    }
    if let Err(error) = images.create(operation.source, operation.operation) {
        let _ = (&mut *core::ptr::addr_of_mut!(QUEUE)).fail(operation.operation, error);
    }
    true
}
/// Consume Image results in the same original engine turn, before another
/// Request can observe their control state. No extra queue or owner is created.
pub(crate) unsafe fn consume(images: &mut owner::Owner) -> bool {
    let mut changed = false;
    if let Some(source) = images.source_publication() {
        super::owner::publish_source(source);
        changed = true;
    }
    if let Some(registration) = images.registration() {
        let result = registration.and_then(|facts| register(&facts));
        images.registered(result);
        changed = true;
    }
    if let Some((instance, prepared)) = images.prepared_binding() {
        let result = prepared.and_then(|prepared| bind(prepared));
        if let Err(error) = images.binding_completed(instance, result) {
            fail_placement(instance, error);
        }
        changed = true;
    }
    if let Some(operation) = images.completed_creation() {
        let result = (&mut *core::ptr::addr_of_mut!(QUEUE)).complete(operation);
        if let Err(error) = result {
            let _ = (&mut *core::ptr::addr_of_mut!(QUEUE)).fail(operation, error);
        }
        images.creation_completed(result);
        changed = true;
    }
    if let Some(failure) = images.creation_failure() {
        if let Some(operation) = failure.operation {
            let _ = (&mut *core::ptr::addr_of_mut!(QUEUE)).fail(operation, failure.error);
        } else if let Some(instance) = failure.instance {
            if let Ok(owner) = super::owner::registry::get(instance) {
                owner.fail_model_placement(failure.error);
            }
        }
        changed = true;
    }
    changed
}

/// The registered Engine consumes the same prepared Binding for first load and
/// wake. Refusal returns it to Acceptance, with every original mapping intact.
pub(crate) fn bind_to(
    instance: &mut crate::Instance<'static>,
    prepared: crate::image::activation::registration::PreparedBinding<'_>,
) -> Result<()> {
    let acceptance = prepared.acceptance;
    // A fresh Image replaces the owner's previous prefix state here. Waking
    // the same retained Image preserves its saved prefixes.
    if prepared.reactivation.is_none() {
        instance.engine.prefix.invalidate()?;
    }
    let binding = acceptance.take_binding()?;
    let result = match prepared.reactivation {
        Some(_) => instance.bind_model_reactivation(binding, prepared.step),
        None => {
            instance.bind_model_activation(binding);
            Ok(())
        }
    };
    match result {
        Ok(()) => Ok(()),
        Err((error, binding)) => {
            acceptance.refuse_binding(error, binding);
            Err(error)
        }
    }
}
unsafe fn bind(
    prepared: crate::image::activation::registration::PreparedBinding<'_>,
) -> Result<()> {
    let id = prepared.acceptance.instance();
    let instance = super::owner::registry::get(id)?;
    bind_to(instance, prepared)?;
    // Publish prefixes at the real binding handoff, before first admission.
    // A model without a state codec declines every save and restore.
    let owner = super::owner::registry::object(id)?;
    instance.engine.prefix.enable(owner, instance.image().key());
    Ok(())
}
