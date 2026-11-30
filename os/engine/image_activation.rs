// SPDX-License-Identifier: MIT
//! Engine consumes Image outcomes; registry and text publication stay here.
use crate::{Error, Policy, Result};
/// Retained stage owners, park/wake and exact fenced binding publication:
/// the Instance placement lifecycle over an Image's stages.
mod lifecycle;
/// The Image stages' one owner, driven by the owner pass: it opens and
/// activates Images through `image::activation` and registers their
/// Instances, so it is the engine's, and `os/image` never names the
/// registry.
pub(crate) mod owner;
/// Two Instances over one ObjectMemory, the shared scene without a GPU.
#[cfg(test)]
mod shared_memory_tests;
use crate::image::activation::registration::{Description, Registration};
pub(crate) use lifecycle::GraphMemory;
pub use lifecycle::{Completed, Retained};
pub(super) use owner::PrefixCache;

/// # Safety
/// The one engine pass; all views borrow Image's retained pinned metadata.
/// The returned identity is still Activating until its real binding fences.
pub(crate) unsafe fn register(registration: &Registration) -> Result<u64> {
    let key = registration.description.key();
    super::owner::loading::publish(registration.source, key, registration.name)?;
    if let Some(instance) = registration.instance {
        return Ok(instance);
    }
    if registration.operation.is_none() {
        crate::server::register_text(
            registration.tokenizer,
            key,
            registration.name,
            registration.description.native(),
        )?;
    }
    let header = match &registration.description {
        Description::Native(header) => super::owner::Header::Native(header),
        Description::Graph(header) => super::owner::Header::Graph(header),
    };
    match registration.operation {
        Some(operation) => super::owner::loading::register(
            operation,
            header,
            registration.name,
            registration.weights,
            Policy::RoundRobin,
        ),
        None => super::owner::create_from_image(
            header,
            registration.name,
            registration.weights,
            Policy::RoundRobin,
        ),
    }
    .and_then(|instance| {
        if instance == 0 {
            Err(Error::State)
        } else {
            Ok(instance)
        }
    })
}

/// Engine alone selects/starts queued creation. Image only accepts that one
/// source/operation input; a failed owner continues holding accepted device work.
pub(crate) unsafe fn service_creation(images: &mut owner::Owner) -> bool {
    use super::owner::loading;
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
                if let Some(next) = loading::next() {
                    loading::fail(next.operation, Error::Quarantined);
                    return true;
                }
            }
            return false;
        }
        CreationState::Vacant => (),
    }
    // A wake precedes new copies, using the actual registered Instance
    // request. Image only returns its original retained owners. Of several
    // waiting, the VRAM budget wakes the one whose waiting request is due
    // first, then the oldest request across models
    // (`policy::budget::wake_next`), not the first retained slot.
    let next =
        crate::engine::policy::budget::wake_next(images.parked_instances().filter_map(|id| {
            let instance = super::owner::registry::get(id).ok()?;
            let request = instance
                .placement_request()
                .or_else(|| images.suspended_request(id))?;
            request
                .resident
                .then_some(crate::engine::policy::budget::Waiting {
                    instance: id,
                    posted: instance.placement_order(),
                    deadline: instance.waiting_deadline(),
                })
        }));
    // A pre-Body RAM wait must not monopolize the vacant pipeline either.
    // Keep reclaiming for the deadline head, then let a wake whose retained
    // Body needs no additional RAM (notably a growth park) use this turn.
    images.note_blocked_wake();
    let mut next = next;
    if let Some(head) = next {
        let need = images.wake_need(head.instance);
        let free = crate::platform::objects::free_bytes();
        if need > free {
            use crate::engine::policy::budget::{admit_ram, RamAdmission};
            let admission = admit_ram(need, free, || images.request_room_ram(head.instance));
            images.note_wake_wait(head.instance, need, free, admission == RamAdmission::Wait);
            if admission == RamAdmission::Refuse {
                if let Some(request) = super::owner::registry::get(head.instance)
                    .ok()
                    .and_then(|i| i.placement_request())
                {
                    if let Err(error) = images.refuse_wake(head.instance, request, need, free) {
                        if let Ok(owner) = super::owner::registry::get(head.instance) {
                            owner.fail_model_placement(error);
                        }
                    }
                }
            }
            let free = crate::platform::objects::free_bytes();
            next = crate::engine::policy::budget::wake_next(images.parked_instances().filter_map(
                |id| {
                    if id == head.instance || images.wake_need(id) > free {
                        return None;
                    }
                    let i = super::owner::registry::get(id).ok()?;
                    let r = i
                        .placement_request()
                        .or_else(|| images.suspended_request(id))?;
                    r.resident
                        .then_some(crate::engine::policy::budget::Waiting {
                            instance: id,
                            posted: i.placement_order(),
                            deadline: i.waiting_deadline(),
                        })
                },
            ));
            if next.is_none() {
                return true;
            }
        } else {
            images.clear_wake_wait();
        }
    }
    let cold = next.and_then(|w| {
        let request = super::owner::registry::get(w.instance)
            .ok()?
            .placement_request()
            .or_else(|| images.suspended_request(w.instance))?;
        Some((w.instance, request))
    });
    if let Some((instance, request)) = cold {
        // The RAM its wake needs back (its hold) is admitted first: past the
        // free RAM, lower-value RAM is reclaimed for it while it waits, and
        // only when nothing is reclaimable is it refused, the Instance
        // staying Retained and wakeable (`policy::budget::admit_ram`).
        use crate::engine::policy::budget::{admit_ram, RamAdmission};
        let need = images.wake_need(instance);
        let free = crate::platform::objects::free_bytes();
        match admit_ram(need, free, || images.request_room_ram(instance)) {
            RamAdmission::Start => {
                if let Err(error) = images.wake(instance, request) {
                    if let Ok(owner) = super::owner::registry::get(instance) {
                        owner.fail_model_placement(error);
                    }
                }
            }
            RamAdmission::Wait => {}
            RamAdmission::Refuse => {
                if let Err(error) = images.refuse_wake(instance, request, need, free) {
                    if let Ok(owner) = super::owner::registry::get(instance) {
                        owner.fail_model_placement(error);
                    }
                }
            }
        }
        return true;
    }
    let Some(operation) = loading::next() else {
        return false;
    };
    if loading::begin(operation.operation).is_err() {
        return false;
    }
    if let Err(error) = images.create(operation.source, operation.operation) {
        loading::fail(operation.operation, error);
    }
    true
}
/// Consume Image results in the same original engine turn, before another
/// Request can observe their control state. No extra queue or owner is created.
pub(crate) unsafe fn consume(images: &mut owner::Owner) -> bool {
    let mut changed = false;
    if let Some(source) = images.source_publication() {
        super::owner::publish_source(source.slot, source.device, source.bytes);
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
            if let Ok(owner) = super::owner::registry::get(instance) {
                owner.fail_model_placement(error);
            }
        }
        changed = true;
    }
    if let Some(operation) = images.completed_creation() {
        let result = super::owner::loading::complete(operation);
        if let Err(error) = result {
            super::owner::loading::fail(operation, error);
        }
        images.creation_completed(result);
        changed = true;
    }
    if let Some(failure) = images.creation_failure() {
        if let Some(operation) = failure.operation {
            super::owner::loading::fail(operation, failure.error);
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
    instance: &mut crate::Instance<super::ModelGpu<'static>>,
    prepared: crate::image::activation::registration::PreparedBinding<'_>,
) -> Result<()> {
    use crate::engine::policy::batch::PlannerEpoch;
    let facts = prepared.resource_facts;
    let acceptance = prepared.acceptance;
    if facts.instance != acceptance.instance() || facts.instance_generation != facts.instance
        || facts.activation_generation != prepared.step.activation_id()
    {
        return Err(crate::Error::Stale);
    }
    let requirements = facts.grant.ok_or(crate::Error::State)?.requirements;
    let grant = PlannerEpoch::from_ready_facts(&facts, &requirements)?;
    let binding = acceptance.take_binding()?;
    let result = match prepared.reactivation {
        Some(ticket) => instance.bind_model_reactivation(binding, prepared.step, ticket),
        None => instance.bind_model_activation(binding, prepared.step),
    };
    match result {
        Ok(()) => {
            instance.engine.program_grant = Some(grant);
            Ok(())
        }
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
    // Graph running-state banks do not publish native KV prefixes.
    if instance.engine.publishes_prefix {
        let owner = super::owner::registry::object(id)?;
        if let Err(error) = instance.engine.prefix.enable(
            owner,
            instance.engine.image_key,
            instance.image().identity(),
        ) {
            instance.engine.program_grant = None;
            return Err(error);
        }
    }
    Ok(())
}
