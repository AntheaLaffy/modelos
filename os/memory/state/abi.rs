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
    /// Start of opaque model records; their end is `regions`.
    pub records: u64,
    pub regions: u64,
    pub bytes: u64,
    pub region_capacity: u32,
    /// Number of model-declared page-map regions.
    pub map_capacity: u32,
    pub map_bytes: u64,
    pub payload_bytes: u64,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameLayout {
    pub space: SchemaWorkspace,
    pub maps: u64,
    pub copies: u64,
    pub commands: u64,
    pub release: u64,
    pub payload: u64,
    pub bytes: u64,
    pub copy_capacity: u32,
    pub command_capacity: u32,
}

/// A model-declared state extent. Memory and copy engines treat its role and
/// layer as opaque labels; only the model interprets its state geometry.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Region {
    pub address: u64,
    pub bytes: u64,
    pub offset: u64,
    pub mirror: u64,
    pub role: u32,
    pub layer: u32,
}
