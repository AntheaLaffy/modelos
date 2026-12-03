// SPDX-License-Identifier: MIT
//! Host control using the role's exact Rust backend and vendor object.
use modelos_core::engine::cpu::{Expert, Format};
use std::{
    alloc::{alloc_zeroed, dealloc, Layout},
    fs,
    path::PathBuf,
};
struct Aligned {
    ptr: *mut u8,
    layout: Layout,
}
impl Aligned {
    fn new(bytes: usize, alignment: usize) -> Self {
        let layout = Layout::from_size_align(bytes.max(1), alignment).unwrap();
        let ptr = unsafe { alloc_zeroed(layout) };
        assert!(!ptr.is_null());
        Self { ptr, layout }
    }
    fn bytes(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }
}
impl Drop for Aligned {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr, self.layout) }
    }
}
fn floats(raw: &[u8]) -> Vec<f32> {
    assert_eq!(raw.len() % 4, 0);
    raw.chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}
fn raw(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|f| f.to_le_bytes()).collect()
}
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert_eq!(
        args.len(),
        8,
        "blob input reference input_width hidden_width gu_type down_type output_dir"
    );
    let format = Format {
        input: args[3].parse().unwrap(),
        hidden: args[4].parse().unwrap(),
        gate_up: args[5].parse().unwrap(),
        down: args[6].parse().unwrap(),
    };
    assert!(modelos_core::engine::cpu::available());
    let l = format.layout().unwrap();
    let source = fs::read(&args[0]).unwrap();
    assert_eq!(source.len(), l.blob_bytes);
    let mut blob = Aligned::new(source.len(), 64);
    blob.bytes().copy_from_slice(&source);
    let input_raw = fs::read(&args[1]).unwrap();
    let input = floats(&input_raw);
    assert_eq!(input.len() % format.input, 0);
    let tokens = input.len() / format.input;
    let expected = fs::read(&args[2]).unwrap();
    assert_eq!(expected.len(), input_raw.len());
    let mut activation = Aligned::new(l.activation_bytes * tokens, l.activation_alignment);
    let mut hidden_q = Aligned::new(l.hidden_bytes * tokens, l.hidden_alignment);
    let mut hidden = vec![0.; format.hidden * tokens];
    let mut output = vec![0.; format.input * tokens];
    let rows: Vec<_> = (0..tokens).map(|token| (token, token)).collect();
    unsafe { Expert::new(
        format, l, blob.bytes(), input.as_ptr(), output.as_mut_ptr(), &rows, false,
        activation.bytes(), hidden_q.bytes(), &mut hidden,
    ) }.run();
    let observed = raw(&output);
    let out = PathBuf::from(&args[7]);
    fs::create_dir_all(&out).unwrap();
    fs::write(
        out.join("layout.json"),
        format!(
            "{{\"activation_bytes\":{},\"hidden_bytes\":{}}}\n",
            l.activation_bytes, l.hidden_bytes
        ),
    )
    .unwrap();
    fs::write(out.join("output.bin"), &observed).unwrap();
    fs::write(out.join("hidden.bin"), raw(&hidden)).unwrap();
    let mismatches = observed
        .chunks_exact(4)
        .zip(expected.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(
        mismatches, 0,
        "production Expert output differs from retained reference"
    );
    // Reverse traversal and scatter into alternating rows, preserving gaps.
    let mut scattered = vec![f32::NAN; format.input * tokens * 2];
    let rows: Vec<_> = (0..tokens).rev().map(|token| (token, token * 2 + 1)).collect();
    for partition in rows.chunks(tokens.div_ceil(2).max(1)) {
        unsafe { Expert::new(
            format, l, blob.bytes(), input.as_ptr(), scattered.as_mut_ptr(), partition, false,
            activation.bytes(), hidden_q.bytes(), &mut hidden,
        ) }.run();
    }
    for token in 0..tokens {
        let first = token * 2 * format.input;
        assert!(scattered[first..first + format.input].iter().all(|x| x.is_nan()));
        assert_eq!(raw(&scattered[first + format.input..first + 2 * format.input]),
            expected[token * format.input * 4..(token + 1) * format.input * 4]);
    }
    println!("CPU_EXPERT_PASS tokens={tokens} hidden={} output={} mismatched_floats={mismatches} routed_partitions=true", format.hidden, format.input);
}
