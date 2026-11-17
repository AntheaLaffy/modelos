// SPDX-License-Identifier: MIT
//! A graph Image's body, now in the one `body` module: it reads the same
//! `Loads` plan a native header produces. These paths stay until the last
//! caller moves.
pub use super::body::{GraphBody, WeightReader};
