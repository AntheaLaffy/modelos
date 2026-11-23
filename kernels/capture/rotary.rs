// SPDX-License-Identifier: MIT
//! Original Strata host table builder and scaling methods. No CUDA context.
use std::io::Write;
#[repr(C)]
struct Scaling {
    kind: i32,
    base: f64,
    factor: f64,
    frequency: f64,
    original: f64,
    extrapolation: f64,
    magnitude: f64,
    fast: f64,
    slow: f64,
}
#[repr(C)]
struct Arguments {
    frequency: f32,
    low: f32,
    high: f32,
    extrapolation: f32,
    magnitude: f32,
}
include!(env!("MODELOS_ROTARY_ABI"));
fn main() {
    let mut args = std::env::args().skip(1);
    let dims: i32 = args.next().unwrap().parse().unwrap();
    let positions: i32 = args.next().unwrap().parse().unwrap();
    let kind: i32 = args.next().unwrap().parse().unwrap();
    let values: Vec<f64> = args.map(|s| s.parse().unwrap()).collect();
    assert!(dims > 0 && dims % 2 == 0 && positions > 0 && (0..=2).contains(&kind));
    let [base, factor, frequency, original, extrapolation, magnitude, fast, slow]: [f64; 8] =
        values.try_into().unwrap();
    let scaling = Scaling {
        kind,
        base,
        factor,
        frequency,
        original,
        extrapolation,
        magnitude,
        fast,
        slow,
    };
    let why = unsafe { invalid(&scaling) };
    if !why.is_null() {
        panic!(
            "{}",
            unsafe { std::ffi::CStr::from_ptr(why) }.to_string_lossy()
        );
    }
    let count = (positions as usize).checked_mul(dims as usize / 2).unwrap();
    let mut cos = vec![0f32; count];
    let mut sin = vec![0f32; count];
    unsafe {
        build(
            dims,
            &scaling,
            positions,
            cos.as_mut_ptr(),
            sin.as_mut_ptr(),
        )
    };
    let a = unsafe { kernel_args(&scaling, dims) };
    // native_rope.cu's float32 powf, through the standard host math library.
    let theta = (base as f32).powf(-2.0f32 / dims as f32);
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for value in [
        theta,
        a.frequency,
        a.low,
        a.high,
        a.extrapolation,
        a.magnitude,
    ] {
        out.write_all(&value.to_le_bytes()).unwrap();
    }
    for value in cos.into_iter().chain(sin) {
        out.write_all(&value.to_le_bytes()).unwrap();
    }
    out.flush().unwrap();
}
