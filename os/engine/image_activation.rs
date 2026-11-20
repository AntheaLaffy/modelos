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
