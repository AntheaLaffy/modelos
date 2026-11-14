// SPDX-License-Identifier: MIT
//! Value identity shared by Images, mappings and the object table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct ObjectId {
    pub namespace: u64,
    pub slot: u32,
    pub generation: u32,
}
