// SPDX-License-Identifier: MIT
//! Physical parts of one immutable weight VA range. The mapper supplies its
//! real page geometry; Model constants and free-memory guesses are absent.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightPlan {
    pub bytes: u64,
    pub granule: u64,
    pub span: u64,
    pub parts: u32,
    reserved: u32,
    pub metadata_bytes: u64,
}
#[no_mangle]
pub unsafe extern "C" fn mos_image_weight_plan(
    bytes: u64,
    granule: u64,
    span: u64,
    record: u32,
    out: *mut WeightPlan,
) -> i32 {
    if out.is_null()
        || bytes == 0
        || !granule.is_power_of_two()
        || span == 0
        || span % granule != 0
        || record == 0
    {
        return -22;
    }
    let bytes = match bytes.checked_add(granule - 1) {
        Some(n) => n & !(granule - 1),
        None => return -22,
    };
    let parts = bytes / span + u64::from(bytes % span != 0);
    let metadata = match (parts - 1).checked_mul(u64::from(record)) {
        Some(n) => n,
        None => return -22,
    };
    if parts > u32::MAX as u64 || metadata > isize::MAX as u64 {
        return -22;
    }
    out.write(WeightPlan {
        bytes,
        granule,
        span,
        parts: parts as u32,
        reserved: 0,
        metadata_bytes: metadata,
    });
    0
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn real_large_weight_extent_has_bounded_parts_and_checked_tail() {
        unsafe {
            let mut p: WeightPlan = core::mem::zeroed();
            assert_eq!(
                mos_image_weight_plan(16393437184, 2 << 20, 512 << 20, 256, &mut p),
                0
            );
            assert_eq!(p.parts, 31);
            assert_eq!(p.metadata_bytes, 30 * 256);
            let sum = (0..p.parts)
                .map(|i| (p.bytes - u64::from(i) * p.span).min(p.span))
                .sum::<u64>();
            assert_eq!(sum, p.bytes);
            let old = p;
            assert_eq!(
                mos_image_weight_plan(u64::MAX, 2 << 20, 512 << 20, 256, &mut p),
                -22
            );
            assert_eq!(p, old);
            assert_eq!(mos_image_weight_plan(1, 4096, 4097, 256, &mut p), -22);
            assert_eq!(p, old);
        }
    }
}
