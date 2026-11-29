// SPDX-License-Identifier: MIT
//! Admit a decoded `/generate` body into an Instance.
//!
//! `body::decode` turns the request body into Requests and
//! `engine::owner_loop::admit` admits one of them through the policy's own plan.
//! This is only the loop between them, so there is one admission path and the
//! server adds no second idea of what a Request's deadline means.
//!
//! A body is admitted in its own order, and a refusal is reported with the
//! Request that hit it: the ones already admitted still run rather than being
//! rolled back.

use crate::engine::{Handle, PortInstance as Instance};
use crate::server::body::Request;
use crate::{Error, Result};

/// Admit every Request in `requests`, in the body's order, for one connection.
///
/// Returns `(admitted, failure)`: the number of Requests admitted, which is
/// the prefix of `handles` that holds their handles, and the first Request
/// the Instance refused with its index. `deadline` is the body's own
/// (`X-Deadline-Ms`, on the owner clock), which each of its Requests starts
/// with; None leaves the engine's default.
pub fn admit<E>(
    instance: &mut Instance<E>,
    session: u64,
    now: u64,
    deadline: Option<u64>,
    requests: &[Request<'_>],
    handles: &mut [Handle],
) -> Result<(usize, Option<(usize, Error)>)>
where
    E: crate::engine::EnginePort,
{
    admit_paced(instance, session, now, deadline, None, requests, handles)
}

/// `admit` with the body's token interval (`X-Token-Interval-Ms`, in ns),
/// which each of its Requests' later tokens are due by; None leaves the
/// engine's default.
pub fn admit_paced<E>(
    instance: &mut Instance<E>,
    session: u64,
    now: u64,
    deadline: Option<u64>,
    interval: Option<u64>,
    requests: &[Request<'_>],
    handles: &mut [Handle],
) -> Result<(usize, Option<(usize, Error)>)>
where
    E: crate::engine::EnginePort,
{
    if handles.len() < requests.len() {
        return Err(Error::Capacity);
    }
    let queue = instance.queue();
    let mut admitted = 0;
    for (index, request) in requests.iter().enumerate() {
        match crate::engine::admit_paced(
            instance,
            session,
            request.id,
            request.prompt,
            request.budget,
            &queue,
            now,
            deadline,
            interval,
        ) {
            Ok(handle) => {
                crate::log::defer_note(
                    b"ROLE_REQUEST_ADMITTED session=",
                    &[
                        (b"", session),
                        (b" request=", u64::from(request.id)),
                        (b" handle=", u64::from(handle.slot)),
                        (b" generation=", u64::from(handle.generation)),
                        (b" prompt=", request.prompt.len() as u64),
                        (b" output=", u64::from(request.budget)),
                        (b" now_ns=", now),
                        (b" image_layout=", instance.image().identity().layout),
                    ],
                );
                handles[admitted] = handle;
                admitted += 1;
            }
            // The body was validated before this call, so a refusal is the
            // Instance's answer about its own capacity or state. Stay
            // fail-closed: the caller learns which Request, and the ones
            // already admitted still run.
            Err(error) => return Ok((admitted, Some((index, error)))),
        }
    }
    Ok((admitted, None))
}

#[cfg(test)]
#[path = "admit_tests.rs"]
mod tests;
