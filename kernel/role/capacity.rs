// SPDX-License-Identifier: MIT
// Bounded metadata, not a placement policy or a claim of available memory.
// Every RAM/VRAM byte still comes from E820 or an actual producer reservation.
// 4096 private 4-KiB tables cover native objects and one bounded 2-GiB
// relocation alias. Larger mappings still fail admission transactionally.
pub const OBJECTS: usize = 4096;
pub const RANGES: usize = 8192;
pub const TABLES: usize = 4096;
//389 fresh Flash views +20 program banks + serving/private objects.
//Metadata only; actual RAM, VRAM, page tables and VA leases still admit each object.
pub const MAPPINGS: usize = 512;
