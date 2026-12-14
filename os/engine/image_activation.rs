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
        crate::server::text_binding::init(registration.tokenizer, key)?;
        if registration.native {
            crate::log::note(b"ROLE_NATIVE_TEXT ready", &[(b" binding=", key)]);
        }
    }
    match registration.operation {
        Some(operation) => (&mut *core::ptr::addr_of_mut!(QUEUE)).register(
            operation,
            &registration.description,
            registration.name,
            registration.weights,
            Policy::Deadline,
        ),
        None => super::owner::create_from_image(
            &registration.description,
            registration.name,
            registration.weights,
            Policy::Deadline,
            false,
        ),
    }
}

/// The registered placement, or the request kept by this suspended owner.
unsafe fn request(owner: &Resident) -> Option<crate::step::PlacementRequest> {
    super::owner::registry::get(owner.instance).ok()?.placement_request()
        .or_else(|| owner.suspended.as_ref().map(|_| owner.request))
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
unsafe fn fail_placement(instance: u64) {
    if let Ok(owner) = super::owner::registry::get(instance) {
        owner.engine.discard_step();
        owner.refuse_wake();
    }
}
/// Engine alone selects/starts queued creation. Image only accepts that one
/// source/operation input; a failed owner continues holding accepted device work.
pub(crate) unsafe fn service_creation(images: &mut owner::Owner) -> bool {
    use crate::image::activation::registration::CreationState;
    match images.creation_state() {
        CreationState::Catalogue => return false,
        CreationState::Occupied(current) => {
            if images.retain_failed_wake().unwrap_or(false) { return true; }
            let queue = &mut *core::ptr::addr_of_mut!(QUEUE);
            return current.filter(|&id| queue.get(id).is_ok_and(|op| op.state == loading::State::Failed))
                .and_then(|_| queue.next())
                .is_some_and(|next| { let _ = queue.fail(next.operation, Error::Engine); true });
        }
        CreationState::Vacant => (),
    }
    let next = if let Some(retained) = images.retained_activations.as_mut() {
        let eligible = |r: &Resident| request(r)?.resident.then(|| waiting(r.instance)).flatten();
        let mut next = retained.wake_next_within(retained.parked().filter_map(eligible));
        if let Some(head) = next {
            let need = retained.slots.iter().find(|r| r.instance == head.instance).unwrap().wake_ram;
            let free = || crate::platform::objects::with_memory(|m| m.stats(crate::memory::Tier::Ram).free_bytes);
            if need > free() {
                retained.request_room(crate::memory::Tier::Ram, head.instance);
                let room = free();
                next = retained.wake_next_within(retained.parked()
                    .filter(|r| r.instance != head.instance && r.wake_ram <= room).filter_map(eligible));
                if next.is_none() { return true; }
            }
        }
        next.and_then(|w| Some((w.instance, request(retained.slots.iter().find(|r| r.instance == w.instance)?)?)))
    } else { None };
    if let Some((instance, request)) = next {
        if images.wake(instance, request).is_err() { fail_placement(instance); }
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
        (&mut *core::ptr::addr_of_mut!(QUEUE)).images.iter_mut()
            .find(|image| image.source == source.slot + 1).unwrap().geometry = Some(source);
        changed = true;
    }
    if let Some(registration) = images.registration() {
        let result = registration.and_then(|facts| register(&facts));
        images.registered(result);
        changed = true;
    }
    if let Some((instance, prepared)) = images.prepared_binding() {
        // Consume the first-load/wake binding here; refusal returns its original mappings.
        let result = prepared.and_then(|prepared| {
            let id = prepared.acceptance.instance;
            let instance = super::owner::registry::get(id)?;
            let acceptance = prepared.acceptance;
            // A fresh Image replaces the owner's previous prefix state here. Waking
            // the same retained Image preserves its saved prefixes.
            if prepared.reactivation.is_none() {
                instance.engine.prefix.invalidate();
            }
            let binding = acceptance.binding.take().ok_or(Error::State)?;
            let result = match prepared.reactivation {
                Some(_) => instance.bind_model_reactivation(binding, prepared.step),
                None => instance.bind_model_activation(binding),
            };
            if let Err((error, binding)) = result {
                acceptance.binding = Some(binding);
                return Err(error);
            }
            // Publish prefixes at the real binding handoff, before first admission.
            // A model without a state codec declines every save and restore.
            let owner = super::owner::registry::object(id)?;
            instance.engine.prefix.enable(owner, instance.image().key());
            Ok(())
        });
        let operation = images.runtime_operation;
        let result = images.binding_completed(instance, result);
        if let Some(operation) = operation {
            let queue = &mut *core::ptr::addr_of_mut!(QUEUE);
            let _ = match result {
                Ok(()) => queue.complete(operation),
                Err(error) => queue.fail(operation, error),
            };
        }
        if result.is_err() {
            fail_placement(instance);
        }
        changed = true;
    }
    if let Some(failure) = images.creation_failure() {
        if let Some(operation) = failure.operation {
            let _ = (&mut *core::ptr::addr_of_mut!(QUEUE)).fail(operation, failure.error);
        } else if let Some(instance) = failure.instance {
            fail_placement(instance);
        }
        changed = true;
    }
    changed
}
