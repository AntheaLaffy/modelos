// SPDX-License-Identifier: MIT
//! Real original routed CPU pairs through Flash Layer and ProductionKernels.
use modelos_core::{
    engine::{
        cpu::{Expert, Format, ProductionKernels},
        worker::CpuQueue,
    },
    models::flash::cpu_layer::{Binding, Layer, Placement},
    step::{Device, Posted, Ticket},
};
use std::{
    alloc::{alloc_zeroed, dealloc, Layout},
    fs,
    path::PathBuf,
};
struct Aligned {
    pointer: *mut u8,
    layout: Layout,
}
impl Aligned {
    fn new(bytes: usize, align: usize) -> Self {
        let layout = Layout::from_size_align(bytes.max(1), align).unwrap();
        let pointer = unsafe { alloc_zeroed(layout) };
        assert!(!pointer.is_null());
        Self { pointer, layout }
    }
    fn bytes(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.pointer, self.layout.size()) }
    }
}
impl Drop for Aligned {
    fn drop(&mut self) {
        unsafe { dealloc(self.pointer, self.layout) }
    }
}
struct Buffers {
    blob: Aligned,
    activation: Aligned,
    quantized: Aligned,
    hidden: Vec<f32>,
    output: Vec<f32>,
}
fn floats(raw: &[u8]) -> Vec<f32> {
    assert_eq!(raw.len() % 4, 0);
    raw.chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}
fn integers(raw: &[u8]) -> Vec<u32> {
    assert_eq!(raw.len() % 4, 0);
    raw.chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(
        args.len() >= 11,
        "input_dir output_dir n h gu down tokens k experts cpu_rows expert=blob..."
    );
    let input_dir = PathBuf::from(&args[0]);
    let output_dir = PathBuf::from(&args[1]);
    fs::create_dir_all(&output_dir).unwrap();
    let number = |i: usize| args[i].parse::<usize>().unwrap();
    let format = Format {
        input: number(2),
        hidden: number(3),
        gate_up: number(4) as u32,
        down: number(5) as u32,
    };
    let tokens = number(6);
    let k = number(7);
    let experts = number(8);
    let geometry = format.layout().unwrap();
    let expected_pairs: Vec<usize> = args[9]
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect();
    let input = floats(&fs::read(input_dir.join("input.bin")).unwrap());
    assert_eq!(input.len(), tokens * format.input);
    let ids = integers(&fs::read(input_dir.join("ids.bin")).unwrap());
    let weights = floats(&fs::read(input_dir.join("weights.bin")).unwrap());
    let reference = fs::read(input_dir.join("reference.bin")).unwrap();
    assert_eq!(reference.len(), tokens * k * format.input * 4);
    let mut placements = vec![Placement::Gpu; experts];
    let mut bindings = Vec::new();
    let mut buffers = Vec::new();
    for source in &args[10..] {
        let (id, path) = source.split_once('=').unwrap();
        let id = id.parse::<u32>().unwrap();
        let bytes = fs::read(path).unwrap();
        assert_eq!(bytes.len(), geometry.blob_bytes);
        let mut blob = Aligned::new(bytes.len(), 64);
        blob.bytes().copy_from_slice(&bytes);
        placements[id as usize] = Placement::Cpu;
        bindings.push(Binding {
            expert: id,
            argument: buffers.len() as u64,
        });
        buffers.push(Buffers {
            blob,
            activation: Aligned::new(
                geometry.activation_bytes * tokens,
                geometry.activation_alignment,
            ),
            quantized: Aligned::new(geometry.hidden_bytes * tokens, geometry.hidden_alignment),
            hidden: vec![f32::NAN; tokens * format.hidden],
            output: vec![f32::NAN; tokens * format.input],
        });
    }
    let layer = Layer::new(
        tokens as u32,
        k as u32,
        &ids,
        &weights,
        &placements,
        &bindings,
    )
    .unwrap();
    let mut jobs: Vec<_> = buffers
        .iter_mut()
        .zip(&bindings)
        .map(|(b, binding)| {
            Expert::new(
                format,
                b.blob.bytes(),
                &input,
                &mut b.output,
                b.activation.bytes(),
                b.quantized.bytes(),
                &mut b.hidden,
            )
            .unwrap()
            .with_routed_tokens(layer.routed_tokens(binding.expert).unwrap())
            .unwrap()
        })
        .collect();
    let mut kernels = ProductionKernels::new(&mut jobs);
    let mut queue = CpuQueue::<2>::new();
    let (mut owner, mut worker) = queue.split().unwrap();
    let mut observed_pairs = Vec::new();
    for index in 0..layer.pairs() {
        let Some(route) = layer.route(index).unwrap() else {
            continue;
        };
        let ticket = Ticket {
            step: 1,
            op: index.try_into().unwrap(),
        };
        assert_eq!(
            owner.post(ticket, &route.op(), &[]).unwrap(),
            Posted::Accepted
        );
        assert!(owner.poll().unwrap().is_none());
        assert!(worker.run_one(&mut kernels));
        let completed = owner.poll().unwrap().unwrap();
        assert_eq!(completed.ticket, ticket);
        completed.result.unwrap();
        assert!(owner.poll().unwrap().is_none());
        observed_pairs.push(index);
    }
    drop(kernels);
    drop(jobs);
    assert_eq!(
        observed_pairs, expected_pairs,
        "CPU selection differs from original GPU group complement"
    );
    let mut output = vec![f32::NAN; tokens * k * format.input];
    let mut mismatches = 0;
    let mut compared = 0;
    let mut max_absolute = 0f64;
    for index in observed_pairs.iter().copied() {
        let route = layer.route(index).unwrap().unwrap();
        let values = &buffers[route.argument as usize].output
            [route.token as usize * format.input..][..format.input];
        output[index * format.input..][..format.input].copy_from_slice(values);
        for (column, value) in values.iter().enumerate() {
            let offset = (index * format.input + column) * 4;
            let expected = f32::from_le_bytes(reference[offset..offset + 4].try_into().unwrap());
            compared += 1;
            if value.to_bits() != expected.to_bits() {
                if mismatches < 8 {
                    eprintln!("mismatch pair={index} expert={} token={} col={column} expected={expected:?} observed={value:?}",route.expert,route.token);
                }
                mismatches += 1;
            }
            max_absolute = max_absolute.max((f64::from(*value) - f64::from(expected)).abs());
        }
    }
    for (binding, b) in bindings.iter().zip(&buffers) {
        for token in 0..tokens {
            let scheduled = observed_pairs
                .iter()
                .any(|i| ids[*i] == binding.expert && *i / k == token);
            if !scheduled {
                assert!(
                    b.output[token * format.input..][..format.input]
                        .iter()
                        .all(|v| v.is_nan()),
                    "an unscheduled token row changed"
                );
            }
        }
    }
    fs::write(
        output_dir.join("output.bin"),
        output
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let result=format!("{{\"tokens\":{tokens},\"top_k\":{k},\"registered_experts\":{},\"cpu_pairs\":{},\"compared_floats\":{compared},\"mismatches\":{mismatches},\"max_absolute\":{max_absolute},\"queue\":true,\"gpu\":false}}\n",bindings.len(),observed_pairs.len());
    fs::write(output_dir.join("result.json"), &result).unwrap();
    print!("{result}");
    if mismatches != 0 {
        std::process::exit(1)
    }
}
