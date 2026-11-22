// SPDX-License-Identifier: MIT
//! Original captured tensor views over the shared real Mapping fixture.
use modelos_core::memory::state::transfer::MappedRange;
pub fn captured_maps(
    owner: &mut super::support::Owner,
    views: &[(u64, u64)],
) -> Vec<modelos_core::gpu::page_tables::Mapping> {
    let mut ranges: Vec<_> = views
        .iter()
        .map(|&(va, n)| (va & !4095, (va + n + 4095) & !4095))
        .collect();
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (lo, hi) in ranges {
        if let Some(last) = merged.last_mut() {
            if lo <= last.1 {
                last.1 = last.1.max(hi);
                continue;
            }
        }
        merged.push((lo, hi));
    }
    merged
        .into_iter()
        .map(|(lo, hi)| owner.map(lo, hi - lo))
        .collect()
}
pub fn capture_views<'a>(
    maps: &'a [modelos_core::gpu::page_tables::Mapping],
    views: &[(u64, u64)],
) -> Vec<MappedRange<'a>> {
    views
        .iter()
        .map(|&(va, n)| {
            let m = maps
                .iter()
                .find(|m| m.virtual_address() <= va && va + n <= m.virtual_address() + m.bytes())
                .unwrap();
            MappedRange::new(m, va - m.virtual_address(), n).unwrap()
        })
        .collect()
}
