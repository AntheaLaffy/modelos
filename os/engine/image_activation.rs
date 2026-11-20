// SPDX-License-Identifier: MIT
//! Engine consumes Image outcomes; registry and text publication stay here.
use crate::{Error, Result, Policy};
use crate::image::activation::registration::{Description, Registration};

/// # Safety
/// The one engine pass; all views borrow Image's retained pinned metadata.
/// The returned identity is still Activating until its real binding fences.
pub(crate) unsafe fn register(registration: &Registration) -> Result<u64> {
    let key = registration.description.key();
    super::owner::loading::publish(registration.source, key, registration.name)?;
    if let Some(instance) = registration.instance { return Ok(instance); }
    if registration.operation.is_none() {
        crate::server::register_text(registration.tokenizer, key, registration.name,
            registration.description.native())?;
    }
    let header = match &registration.description {
        Description::Native(header) => super::owner::Header::Native(header),
        Description::Graph(header) => super::owner::Header::Graph(header),
    };
    match registration.operation {
        Some(operation) => super::owner::loading::register(operation, header,
            registration.name, registration.weights, Policy::RoundRobin),
        None => super::owner::create_from_image(header, registration.name,
            registration.weights, Policy::RoundRobin),
    }.and_then(|instance| if instance==0 { Err(Error::State) } else { Ok(instance) })
}


/// Engine alone selects/starts queued creation. Image only accepts that one
/// source/operation input; a failed owner continues holding accepted device work.
pub(crate) unsafe fn service_creation(images: &mut crate::image::activation::owner::Owner) -> bool {
    use crate::image::activation::registration::CreationState;
    use super::owner::loading;
    match images.creation_state() {
        CreationState::Catalogue => return false,
        CreationState::Occupied(current) => {
            if current.is_some_and(|id|loading::load_operation(id)
                .is_ok_and(|op|op.state==loading::State::Failed)) {
                if let Some(next)=loading::next() { loading::fail(next.operation,Error::Quarantined); return true; }
            }
            return false;
        }
        CreationState::Vacant => (),
    }
    let Some(operation)=loading::next() else { return false; };
    if loading::begin(operation.operation).is_err() { return false; }
    if let Err(error)=images.create(operation.source,operation.operation) {
        loading::fail(operation.operation,error);
    }
    true
}
/// Consume Image results in the same original engine turn, before another
/// Request can observe their control state. No extra queue or owner is created.
pub(crate) unsafe fn consume(images: &mut crate::image::activation::owner::Owner) -> bool {
    let mut changed=false;
    if let Some(source)=images.source_publication() {
        super::owner::publish_source(source.slot,source.device,source.bytes); changed=true;
    }
    if let Some(registration)=images.registration() {
        let result=registration.and_then(|facts|register(&facts));
        images.registered(result); changed=true;
    }
    if let Some(operation)=images.completed_creation() {
        let result=super::owner::loading::complete(operation);
        if let Err(error)=result { super::owner::loading::fail(operation,error); }
        images.creation_completed(result); changed=true;
    }
    if let Some(failure)=images.creation_failure() {
        if let Some(operation)=failure.operation { super::owner::loading::fail(operation,failure.error); }
        else if let Some(instance)=failure.instance {
            if let Ok(owner)=super::owner::registry::get(instance) { owner.fail_model_placement(failure.error); }
        }
        changed=true;
    }
    changed
}
