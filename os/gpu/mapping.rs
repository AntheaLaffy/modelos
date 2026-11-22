// SPDX-License-Identifier: MIT
//! Value returned only for the retained ticket of a fenced live GPU mapping.
//! It describes actual Object identity, not an Image's nominal alias table.
use crate::resources::ObjectId;
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MappingView {
    pub object: ObjectId,
    pub va: u64,
    pub bytes: u64,
    pub granule: u64,
    pub ticket: u64,
}
