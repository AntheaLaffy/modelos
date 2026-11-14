// SPDX-License-Identifier: MIT
//! Shared state-provider value ABI. Types only: one definition, no transport,
//! allocator, codec, state transition or duplicated runtime implementation.
//! Native CE and the Memory provider share these exact repr(C) values.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Version {
    pub epoch: u64,
    pub position: u64,
    pub history: [i32; 2],
    pub valid: u32,
    pub reserved: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct SchemaWorkspace {
    pub q8: u64,
    pub regions: u64,
    pub bytes: u64,
    pub region_capacity: u32,
    pub positional_capacity: u32,
    pub map_bytes: u64,
    pub payload_bytes: u64,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameLayout {
    pub space: SchemaWorkspace,
    pub maps: u64, pub copies: u64, pub commands: u64,
    pub release: u64, pub payload: u64, pub bytes: u64,
    pub copy_capacity: u32, pub command_capacity: u32,
}
