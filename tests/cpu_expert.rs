// SPDX-License-Identifier: MIT
//! Host control using the role's exact Rust backend and vendor object.
use modelos_core::{
    engine::{
        cpu::{Expert, Format, Kernel, ProductionKernels},
        worker::{CpuKernels, CpuQueue},
    },
    step::{Device, Op, Posted, Producer, Release, Rows, Ticket},
};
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
    let l = format.layout().unwrap();
    let source = fs::read(&args[0]).unwrap();
    let mut blob = Aligned::new(source.len(), 64);
    blob.bytes().copy_from_slice(&source);
    let input_raw = fs::read(&args[1]).unwrap();
    let input = floats(&input_raw);
    let tokens = input.len() / format.input;
    let expected = fs::read(&args[2]).unwrap();
    assert_eq!(expected.len(), input_raw.len());
    let mut activation = Aligned::new(l.activation_bytes * tokens, l.activation_alignment);
    let mut hidden_q = Aligned::new(l.hidden_bytes * tokens, l.hidden_alignment);
    let mut hidden = vec![0.; format.hidden * tokens];
    let mut output = vec![0.; format.input * tokens];
    let mut jobs = [Expert::new(
        format,
        blob.bytes(),
        &input,
        &mut output,
        activation.bytes(),
        hidden_q.bytes(),
        &mut hidden,
    )
    .unwrap()];
    let mut queue = CpuQueue::<1>::new();
    let (mut owner, mut worker) = queue.split().unwrap();
    let op = Op::Cpu {
        kernel: Kernel::Expert as u64,
        args: 0,
        rows: Rows {
            first: 0,
            count: tokens.try_into().unwrap(),
        },
        producer: Producer::NONE,
        release: Release::NONE,
    };
    let ticket = Ticket { step: 1, op: 0 };
    assert_eq!(owner.post(ticket, &op, &[]).unwrap(), Posted::Accepted);
    let mut kernels = ProductionKernels::new(&mut jobs);
    assert!(worker.run_one(&mut kernels));
    let done = owner.poll().unwrap().unwrap();
    assert_eq!(done.ticket, ticket);
    done.result.unwrap();
    drop(kernels);
    drop(jobs);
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
    let full_hidden = raw(&hidden);
    // Row partitions must leave the original math unchanged. Quantization
    // boundaries remain whole token rows and projection partitions do not.
    output.fill(f32::NAN);
    hidden.fill(f32::NAN);
    let mut jobs = [Expert::new(
        format,
        blob.bytes(),
        &input,
        &mut output,
        activation.bytes(),
        hidden_q.bytes(),
        &mut hidden,
    )
    .unwrap()];
    let mut kernels = ProductionKernels::new(&mut jobs);
    let mut partitions = 0u16;
    let mut submit = |kernel: Kernel, rows: Rows| {
        let ticket = Ticket {
            step: 2,
            op: partitions,
        };
        let op = Op::Cpu {
            kernel: kernel as u64,
            args: 0,
            rows,
            producer: Producer::NONE,
            release: Release::NONE,
        };
        assert_eq!(owner.post(ticket, &op, &[]).unwrap(), Posted::Accepted);
        assert!(worker.run_one(&mut kernels));
        let done = owner.poll().unwrap().unwrap();
        assert_eq!(done.ticket, ticket);
        done.result.unwrap();
        assert!(owner.poll().unwrap().is_none());
        partitions += 1;
    };
    submit(
        Kernel::QuantizeInput,
        Rows {
            first: 0,
            count: tokens.try_into().unwrap(),
        },
    );
    let split = format.hidden as u32 / 3;
    for (first, count) in [(0, split), (split, format.hidden as u32 - split)] {
        submit(Kernel::GateUp, Rows { first, count });
    }
    submit(
        Kernel::QuantizeHidden,
        Rows {
            first: 0,
            count: tokens.try_into().unwrap(),
        },
    );
    let split = format.input as u32 / 3;
    for (first, count) in [(0, split), (split, format.input as u32 - split)] {
        submit(Kernel::Down, Rows { first, count });
    }
    drop(submit);
    assert_eq!(partitions, 6);
    let refused = kernels.run(Kernel::Down as u64, 1, Rows { first: 0, count: 1 });
    assert!(matches!(refused, core::task::Poll::Ready(Err(_))));
    let refused = kernels.run(
        Kernel::Down as u64,
        0,
        Rows {
            first: format.input as u32,
            count: 1,
        },
    );
    assert!(matches!(refused, core::task::Poll::Ready(Err(_))));
    drop(kernels);
    drop(jobs);
    assert_eq!(raw(&hidden), full_hidden, "gate/up row partition");
    assert_eq!(raw(&output), expected, "down row partition");
    println!("CPU_EXPERT_PASS tokens={tokens} hidden={} output={} mismatched_floats={mismatches} queue=true row_partitions=true queued_partitions={partitions}",format.hidden,format.input);
}
