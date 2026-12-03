// SPDX-License-Identifier: MIT
//! Live parallel GDN prompt dimensions, shared by table staging and lowering.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub tokens: u32,
    pub sequences: u32,
    pub chunks: u32,
    pub maximum: u32,
}
