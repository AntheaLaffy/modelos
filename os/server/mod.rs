// SPDX-License-Identifier: MIT
//! The one HTTP server inside the Image: connection framing, the routes the
//! owner answers, and the SSE frames `/generate` writes.
pub mod admit;
pub mod body;
pub mod event;
pub mod http;
pub mod serve;

#[cfg(test)]
#[path = "http_tests.rs"]
mod http_tests;


