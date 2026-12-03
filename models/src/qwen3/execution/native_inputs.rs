// SPDX-License-Identifier: MIT
//! Same-owner publication from coherent RAM to mapped GPU operands.
//! Uses the original metadata serializer and Memory KV reservations.
use super::*;
/// Per-round data borrowed through this Instance's accepted Step drainage.
/// This is a payload port, not an input allocator or another execution loop.
pub struct NativeInputs<'a> {
    pub(super) range: MappedRange<'a>,
    /// The KV's one range over every extent (`Model::initialize_metadata`).
    pub(super) kv: MappedRange<'a>,
    pub(super) zeros: MappedRange<'a>,
}
impl<'a> NativeInputs<'a> {
    /// Bind the device metadata destination, whole KV range and immutable zero page.
    /// Each retained Program supplies its own charged coherent source slot.
    pub fn new(range: MappedRange<'a>, kv: MappedRange<'a>, zeros: MappedRange<'a>) -> Self {
        Self { range, kv, zeros }
    }
}
