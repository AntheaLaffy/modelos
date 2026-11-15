// SPDX-License-Identifier: MIT
//! The one HTTP server inside the Image: connection framing, the routes the
//! owner answers, and the SSE frames `/generate` writes.
pub mod admit;
pub mod body;
pub mod event;
pub mod http;
pub mod serve;
/// The owner loop's serving stage: accept, read, admit, drain.
pub mod stage;

#[cfg(test)]
#[path = "http_tests.rs"]
mod http_tests;


