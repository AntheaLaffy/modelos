// SPDX-License-Identifier: MIT
//! Admit a decoded `/generate` body into an Instance.
//!
//! `body::decode` turns the request body into Requests; `Instance::admit`
//! takes them in. Nothing in between decides anything - this names the words a
//! served Request needs that a body does not carry (its connection, its
//! sharing scope, its deadlines) and admits in the body's own order.
//!
//! A body is admitted whole or reported per Request: one Request refused for
//! capacity does not silently vanish, so the caller can answer it while the
//! others run.

use crate::engine::objects::{Admission, Handle, Instance};
use crate::server::body::Request;
use crate::{Error, Result};

/// How long a served Request may hold for a co-arriving prompt before the
/// owner posts it alone, as the Image declares it. Zero posts at once.
pub const fn gather(window_ns: u64) -> u64 {
    window_ns
}

/// The words a body does not carry, supplied by the connection serving it.
#[derive(Clone, Copy, Debug)]
pub struct Served {
    /// This connection's session. Two connections never share one.
    pub session: u64,
    /// The prefix-sharing scope the connection was admitted under; zero when
    /// the connection shares nothing.
    pub sharing_scope: u64,
    /// When this Request's first token is due. A request with no deadline
    /// runs in the order it arrived.
    pub deadline_ns: u64,
    /// Interval between output tokens after the first, in nanoseconds.
    pub token_interval: u64,
}

/// Admit every Request in `requests`, in the body's order.
///
/// Returns the handles written, so the caller can name each Request when its
/// tokens leave. The `admitted` count is the prefix of `handles` that
/// succeeded; `failure` is set for the first Request the Instance refused.
pub fn admit<E>(
    instance: &mut Instance<E>,
    served: Served,
    requests: &[Request<'_>],
    handles: &mut [Handle],
) -> Result<(usize, Option<(usize, Error)>)>
where
    E: crate::engine::objects::Engine,
{
    if handles.len() < requests.len() {
        return Err(Error::Capacity);
    }
    let mut admitted = 0;
    for (index, request) in requests.iter().enumerate() {
        let admission = Admission {
            session: served.session,
            sharing_scope: served.sharing_scope,
            request: request.id,
            output: request.budget,
            first_deadline: served.deadline_ns,
            token_interval: served.token_interval,
        };
        match instance.admit(admission, request.prompt) {
            Ok(handle) => {
                handles[admitted] = handle;
                admitted += 1;
            }
            // The body was validated before this call, so a refusal here is
            // the Instance's answer about its own capacity or state. Stay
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
