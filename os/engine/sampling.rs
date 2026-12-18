// SPDX-License-Identifier: MIT
//! Per-Request sampling contract and the FP32 logit sampler.
//! `no_std`: fixed 2 KiB candidate buffer, no allocation, no libm.

/// Sampling parameters carried by an admission. `seed == 0` mixes in the
/// timestamp counter; any other seed makes the draw reproducible per `step`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
}
impl Sampling {
    pub const GREEDY: Self = Self { temperature: 0.0, top_p: 1.0, seed: 0 };
    pub fn is_greedy(&self) -> bool {
        self.temperature == 0.0
    }
    pub fn is_valid(&self) -> bool {
        self.temperature >= 0.0
            && self.temperature.is_finite()
            && self.top_p > 0.0
            && self.top_p <= 1.0
    }
}
impl Default for Sampling {
    fn default() -> Self {
        Self::GREEDY
    }
}

/// Candidates kept for nucleus selection. When the nucleus is wider than this
/// the draw is made among these highest-probability tokens, renormalized.
const CANDIDATES: usize = 256;

/// e^x for x <= 0 (clamped), accurate to ~1e-6 relative: 2^k * poly(f).
fn exp_neg(x: f32) -> f32 {
    let t = x.max(-87.0) * core::f32::consts::LOG2_E;
    let k = t as i32 - (t < t as i32 as f32) as i32;
    let f = (t - k as f32) * core::f32::consts::LN_2;
    let p = 1.0 + f * (1.0 + f * (0.5 + f * (1.0 / 6.0 + f * (1.0 / 24.0 + f * (1.0 / 120.0 + f / 720.0)))));
    p * f32::from_bits(((k + 127) as u32) << 23)
}

fn uniform(seed: u64, step: u64) -> f32 {
    #[cfg(target_arch = "x86_64")]
    let seed = if seed == 0 { unsafe { core::arch::x86_64::_rdtsc() } } else { seed };
    let mut z = seed ^ step.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 40) as f32 / (1u32 << 24) as f32
}

/// Pick the next token from `logits`. Greedy is the exact argmax (lowest index
/// wins ties, NaN never wins); otherwise temperature softmax with top-p
/// nucleus sampling. `None` for empty, all-NaN/masked logits or invalid parameters.
pub fn sample_logits_f32(logits: &[f32], sampling: Sampling, step: u64) -> Option<u32> {
    if !sampling.is_valid() {
        return None;
    }
    let mut best: Option<(f32, u32)> = None;
    for (i, &l) in logits.iter().enumerate() {
        if !l.is_nan() && best.map_or(true, |b| l > b.0) {
            best = Some((l, i as u32));
        }
    }
    let (max, argmax) = best?;
    if max == f32::NEG_INFINITY {
        return None;
    }
    if sampling.is_greedy() {
        return Some(argmax);
    }
    // Divide directly: a valid subnormal temperature can have an infinite reciprocal.
    // Infinite maxima share the mass; masked and NaN logits have no mass.
    let weight = |l: f32| {
        if l == max { 1.0 }
        else if !l.is_finite() || max == f32::INFINITY { 0.0 }
        else { exp_neg((l - max) / sampling.temperature) }
    };
    let mut total = 0.0f32;
    let mut top = [(f32::NEG_INFINITY, 0u32); CANDIDATES];
    for (i, &l) in logits.iter().enumerate() {
        total += weight(l);
        if l > top[CANDIDATES - 1].0 {
            let mut at = CANDIDATES - 1;
            while at > 0 && top[at - 1].0 < l {
                top[at] = top[at - 1];
                at -= 1;
            }
            top[at] = (l, i as u32);
        }
    }
    let (mut kept, mut mass) = (0, 0.0f32);
    while kept < CANDIDATES && top[kept].0 > f32::NEG_INFINITY && mass < sampling.top_p * total {
        mass += weight(top[kept].0);
        kept += 1;
    }
    let mut pick = uniform(sampling.seed, step) * mass;
    for &(l, token) in &top[..kept] {
        pick -= weight(l);
        if pick < 0.0 {
            return Some(token);
        }
    }
    Some(top[kept.saturating_sub(1)].1)
}

#[cfg(test)]
#[test]
fn greedy_is_argmax_and_nucleus_is_seeded() {
    let logits = [1.0, 5.0, 5.0, f32::NAN, 0.0];
    assert_eq!(sample_logits_f32(&logits, Sampling::GREEDY, 0), Some(1));
    for logits in [&[][..], &[f32::NAN, f32::NEG_INFINITY][..]] { for temperature in [0.0, 1.0] { assert_eq!(sample_logits_f32(logits, Sampling { temperature, ..Sampling::GREEDY }, 0), None); } }
    let s = |top_p, seed| Sampling { temperature: 1.0, top_p, seed };
    assert_eq!(sample_logits_f32(&logits, s(0.0, 1), 0), None);
    for other in [0.0, f32::INFINITY] { assert!((0..64).all(|n| sample_logits_f32(&[0.0, f32::INFINITY, other, f32::NAN], s(1.0, 7), n).is_some_and(|i| i == 1 || (i == 2 && other.is_infinite())))); }
    let wide = [0.0f32; 1000];
    let draws: std::vec::Vec<_> = (0..64).map(|n| sample_logits_f32(&wide, s(1.0, 7), n)).collect();
    assert_eq!(draws, (0..64).map(|n| sample_logits_f32(&wide, s(1.0, 7), n)).collect::<std::vec::Vec<_>>());
    assert!(draws.iter().any(|d| *d != draws[0]) && draws.iter().all(|d| d.unwrap() < 256));
    let sharp = [0.0, 10.0, 0.0];
    assert!([0.5, f32::from_bits(1)].into_iter().all(|t| (0..32).all(|n| sample_logits_f32(&sharp, Sampling { temperature: t, ..s(1.0, 3) }, n) == Some(1))));
}
