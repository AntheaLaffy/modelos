// SPDX-License-Identifier: MIT
//! Real original routed CPU pairs through Flash Layer and ProductionKernels.
use modelos_core::{
    engine::{
        cpu::{Expert, Format, ProductionKernels},
        worker::CpuQueue,
    },
    models::flash::cpu_layer::{Binding, Placement},
    step::{Device, Status, Step},
};
use std::{
    alloc::{alloc_zeroed, dealloc, Layout},
    fs,
    io::{Read, Seek, SeekFrom},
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
    fn view(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.pointer, self.layout.size()) }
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
#[path = "flash_cpu_workers.rs"]
mod workers;
fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let worker_count = if args.first().is_some_and(|a| a == "--workers") {
        let count = args[1].parse::<usize>().unwrap();
        args.drain(..2);
        count
    } else { 0 };
    assert!(
        args.len() >= 13,
        "input_dir output_dir n h gu down tokens k experts cpu_rows model_image layer expert=blob..."
    );
    let input_dir = PathBuf::from(&args[0]);
    let output_dir = PathBuf::from(&args[1]);
    fs::create_dir_all(&output_dir).unwrap();
    let number = |i: usize| args[i].parse::<usize>().unwrap();
    let declared_format = Format {
        input: number(2),
        hidden: number(3),
        gate_up: number(4) as u32,
        down: number(5) as u32,
    };
    let mut image = fs::File::open(&args[10]).unwrap();
    let mut header = [0u8; 512];
    image.read_exact(&mut header).unwrap();
    let word = |at| u64::from_le_bytes(header[at..at + 8].try_into().unwrap());
    let mut metadata = vec![0; word(56) as usize];
    image.seek(SeekFrom::Start(word(48))).unwrap();
    image.read_exact(&mut metadata).unwrap();
    let model = modelos_core::models::flash::Model::parse(&metadata).unwrap();
    let layer_id = number(11) as u32;
    let format = model.cpu_format(layer_id).unwrap();
    assert_eq!((format.input, format.hidden, format.gate_up, format.down),
        (declared_format.input, declared_format.hidden, declared_format.gate_up, declared_format.down));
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
    for source in &args[12..] {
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
    let layer = model.cpu_layer(
        layer_id,
        tokens as u32,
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
    layer.run(&mut jobs).unwrap();
    let mut serial_compared = 0;
    for index in 0..layer.pairs() {
        let Some(route) = layer.route(index).unwrap() else { continue; };
        let values = &jobs[route.argument as usize].output()
            [route.token as usize * format.input..][..format.input];
        for (column, value) in values.iter().enumerate() {
            let offset = (index * format.input + column) * 4;
            assert_eq!(value.to_le_bytes(), reference[offset..offset + 4], "serial owner pair={index} col={column}");
            serial_compared += 1;
        }
    }
    let mut kernels = ProductionKernels::new(&mut jobs);
    let mut queue = CpuQueue::<2>::new();
    let (mut owner, mut worker) = queue.split().unwrap();
    let observed_pairs: Vec<_> = (0..layer.pairs())
        .filter(|&i| layer.route(i).unwrap().is_some()).collect();
    let nodes: Vec<_> = observed_pairs.iter()
        .map(|&i| layer.route(i).unwrap().unwrap().node(0)).collect();
    // Fixed storage is a host-control resource budget, not a model limit.
    let mut step = Step::<256>::new(1, &nodes, &[]).unwrap();
    let mut completed_pairs = Vec::new();
    while step.status() != Status::Complete {
        assert!(matches!(step.status(), Status::Ready | Status::Running));
        step.post_ready(&mut [&mut owner]).unwrap();
        assert!(worker.run_one(&mut kernels));
        while let Some(completed) = owner.poll().unwrap() {
            completed.result.unwrap();
            completed_pairs.push(observed_pairs[completed.ticket.op as usize]);
            step.complete(0, completed).unwrap();
        }
    }
    assert_eq!(completed_pairs, observed_pairs);
    assert!(owner.poll().unwrap().is_none());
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
    assert_eq!(serial_compared, compared);
    if worker_count != 0 {
        workers::check(&layer, format, &input, &buffers, &reference, worker_count, &output_dir);
    }
    let result=format!("{{\"tokens\":{tokens},\"top_k\":{k},\"registered_experts\":{},\"cpu_pairs\":{},\"compared_floats\":{compared},\"mismatches\":{mismatches},\"max_absolute\":{max_absolute},\"queue\":true,\"gpu\":false}}\n",bindings.len(),observed_pairs.len());
    fs::write(output_dir.join("result.json"), &result).unwrap();
    print!("{result}");
    if mismatches != 0 {
        std::process::exit(1)
    }
}
