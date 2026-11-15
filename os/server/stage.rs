// SPDX-License-Identifier: MIT
//! The owner loop's serving stage: accept, read, admit, then frame what a
//! pass produced. It lives with the server it drives, not with the engine,
//! so the engine owns the work and this owns the wire.
//!
//! The transport is the NIC in the kernel build and absent in the lib, where
//! `server::serve` is tested through its own transport. One implementation,
//! so a boot and a test run the same code.
use crate::engine::owner_loop::{Connection, Phase};

/// Write what the pass produced, on the one transport. A kernel-feature test
/// build has no device, so it takes the lib's version below, like the plain
/// lib build does.
#[cfg(all(feature = "kernel", not(test)))]
pub fn drain(
    connections: &mut [Connection],
    events: &[Option<crate::engine::objects::Event>],
    output: &mut [u8],
    now: u64,
) -> bool {
    let mut net = crate::net::Net {
        now,
        _marker: core::marker::PhantomData,
    };
    let drained =
        crate::server::serve::drain(&mut net, connections, events, output, |_, _| Some(0));
    drained.map(|written| written > 0).unwrap_or(false)
}

/// The lib build, and a kernel-feature test build, have no device, so
/// nothing drains.
#[cfg(any(not(feature = "kernel"), test))]
pub fn drain(
    _connections: &mut [Connection],
    _events: &[Option<crate::engine::objects::Event>],
    _output: &mut [u8],
    _now: u64,
) -> bool {
    false
}

/// Connections one owner keeps, and the bytes one read may hold: a head plus
/// the largest body it names.
pub const CONNECTIONS: usize = crate::engine::owner_loop::MIN_CONNECTIONS;
pub const INPUT_BYTES: usize = crate::server::http::HEAD_BYTES + crate::server::http::BODY_BYTES;
pub const OUTPUT_BYTES: usize = 8 << 10;

/// The serving stage: accept, read, admit. Returns whether anything moved.
///
/// The transport is the NIC in the kernel build and absent in the lib, where
/// the serving stage is tested through `server::serve`'s own transport. One
/// implementation, so a boot and a test run the same code.
#[cfg(all(feature = "kernel", not(test)))]
pub fn serve(
    connections: &mut [Connection],
    input: &mut [u8],
    requests: &mut [crate::server::body::Request<'static>],
    words: &mut [u32],
    handles: &mut [crate::Handle],
    output: &mut [u8],
    session: &mut u64,
    now: u64,
) -> bool {
    // The device and the stack come up on the first pass, because only then
    // is the object pool ready and the clock known.
    static mut UP: bool = false;
    // Safety: one owner core, which is the rule for every static here.
    unsafe {
        if !*core::ptr::addr_of!(UP) {
            let status = crate::net::bring_up(connections.len() as u32, now);
            if status != 0 {
                crate::platform::envelope::write_str(
                    c"ROLE_NET_INIT_ERROR code=\n".as_ptr().cast(),
                );
                crate::platform::envelope::role_hex((-status) as u64);
                crate::platform::envelope::write_str(c"\n".as_ptr().cast());
            }
            *core::ptr::addr_of_mut!(UP) = true;
        }
    }
    let mut net = crate::net::Net {
        now,
        _marker: core::marker::PhantomData,
    };
    // Poll is a status-only operation. A successful zero must reach accept
    // even when no connection has ever been admitted.
    if net.poll().is_err() {
        return false;
    }
    let mut moved = 0;
    if let Ok(accepted) = crate::server::serve::accept(&mut net, connections, now, *session) {
        *session = session.wrapping_add(accepted as u64);
        moved += accepted;
    }
    if let Ok(read) = crate::server::serve::read(&mut net, connections, input, now) {
        moved += read;
    }
    moved += crate::server::serve::control_reply(&mut net, connections, output).unwrap_or(0);
    moved += admit_ready(connections, input, requests, words, handles, now);
    moved != 0
}

/// Admit every `/generate` whose whole body has arrived.
///
/// Split from the transport so the lib build tests the same admission the
/// kernel runs. A route other than `/generate` completes without a body being
/// admitted; an Instance the registry does not have leaves the connection
/// where it is rather than losing its body.
pub fn admit_ready(
    connections: &mut [Connection],
    input: &[u8],
    requests: &mut [crate::server::body::Request<'static>],
    words: &mut [u32],
    handles: &mut [crate::Handle],
    now: u64,
) -> usize {
    let mut moved = 0;
    for index in 0..connections.len() {
        if connections[index].phase != Phase::Body
            || connections[index].have != connections[index].body
            || !connections[index].used
        {
            continue;
        }
        // The head's bytes are not in `have`: `read` records the body's
        // length, and the body follows the head in the same buffer.
        let id = match connections[index].route {
            // `/generate` with no ordinal serves the first registered
            // Instance, which is the Image the boot built.
            crate::server::http::Route::Generate(ordinal) => {
                if ordinal==0 {
                    match unsafe { crate::engine::owner::registry::next(0) } {
                        Ok(Some(info)) => info.id,
                        _ => break,
                    }
                } else { ordinal }
            }
            // Not a serving route: no body to admit.
            _ => continue,
        };
        // Safety: the registry is the same `'static` set `pass` borrows, and
        // this borrow ends before `pass` runs.
        let Ok(instance) = (unsafe { crate::engine::owner::registry::get(id) }) else {
            continue;
        };
        let session = connections[index].session;
        if let Ok((admitted, _)) = crate::server::serve::admit_body(
            instance,
            session,
            now,
            &mut connections[index],
            input,
            requests,
            words,
            handles,
        ) {
            moved += admitted;
        }
    }
    moved
}


#[cfg(any(not(feature = "kernel"), test))]
pub fn serve(
    _connections: &mut [Connection],
    _input: &mut [u8],
    _requests: &mut [crate::server::body::Request<'static>],
    _words: &mut [u32],
    _handles: &mut [crate::Handle],
    _output: &mut [u8],
    _session: &mut u64,
    _now: u64,
) -> bool {
    // The lib has no NIC; `server::serve` is exercised through its own
    // transport in its tests.
    false
}
