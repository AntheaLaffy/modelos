// SPDX-License-Identifier: MIT
// Bounded metadata, not a placement policy or a claim of available memory.
// Every RAM/VRAM byte still comes from E820 or an actual producer reservation.
// 4096 private 4-KiB tables cover native objects and one bounded 2-GiB
// relocation alias. Larger mappings still fail admission transactionally.
pub const OBJECTS: usize = 4096;
pub const RANGES: usize = 8192;
pub const TABLES: usize = 4096;
// A mapping retains an ObjectMemory backing. Match its metadata capacity
// rather than sizing the owner for one model's serving views. Physical memory,
// page tables and VA leases still admit every mapping independently.
pub const MAPPINGS: usize = OBJECTS;
