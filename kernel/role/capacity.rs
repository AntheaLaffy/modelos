// SPDX-License-Identifier: MIT
// Bounded metadata, not a placement policy or a claim of available memory.
// Every RAM/VRAM byte still comes from E820 or an actual producer reservation.
// 2048 private 4-KiB tables cover the native weights plus active parity-shape
// KV. Larger live mappings still fail admission transactionally at this bound.
pub const OBJECTS: usize = 4096;
pub const RANGES: usize = 8192;
pub const TABLES: usize = 2048;
pub const MAPPINGS: usize = 128;
