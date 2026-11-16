// SPDX-License-Identifier: MIT
//! Host thread control for the same typed AP assignments, never a guest result.
use super::{Aligned, Buffers};
use modelos_core::{engine::{cpu::{dispatch::{self, Assignment}, Expert, Format}, CpuQueue}};
use modelos_models::{flash::cpu_layer::Layer};
use std::{fs, path::Path};

pub fn check(layer: &Layer<'_>, format: Format, input: &[f32], source: &[Buffers],
    reference: &[u8], count: usize, output: &Path) {
    assert!(count > 0 && count < modelos_core::platform::processor::MAX_CPUS);
    let tokens = layer.rows() as usize;
    let geometry = format.layout().unwrap();
    let mut storage: Vec<Vec<Buffers>> = (0..count).map(|_| source.iter().map(|_| Buffers {
        blob: Aligned::new(0, 64),
        activation: Aligned::new(geometry.activation_bytes*tokens, geometry.activation_alignment),
        quantized: Aligned::new(geometry.hidden_bytes*tokens, geometry.hidden_alignment),
        hidden: vec![f32::NAN; tokens*format.hidden],
        output: vec![f32::NAN; tokens*format.input],
    }).collect()).collect();
    let mut tables: Vec<Vec<Expert<'_>>> = storage.iter_mut().map(|per_worker|
        per_worker.iter_mut().zip(source).map(|(b, original)| Expert::new(format,
            original.blob.view(), input, &mut b.output, b.activation.bytes(),
            b.quantized.bytes(), &mut b.hidden).unwrap()).collect()).collect();
    for table in &mut tables { layer.prepare(table).unwrap(); }
    let mut queues: Vec<_> = (0..count).map(|_| CpuQueue::<1>::new()).collect();
    let mut devices = Vec::new();
    let mut assignments = Vec::new();
    for (queue, table) in queues.iter_mut().zip(&mut tables) {
        let (device, assignment) = Assignment::new(queue, table).unwrap();
        devices.push(device); assignments.push(assignment);
    }
    std::thread::scope(|scope| {
        let mut threads = Vec::new();
        for (i, assignment) in assignments.iter().enumerate() {
            let core = (i+1) as u32;
            unsafe { assignment.publish(core).unwrap(); }
            threads.push(scope.spawn(move || {
                while !assignment.is_stopped() { unsafe { dispatch::poll(core); } }
            }));
        }
        layer.run_workers(&mut devices).unwrap();
        for assignment in &assignments { unsafe { assignment.stop().unwrap(); } }
        for thread in threads { thread.join().unwrap(); }
    });
    let completed: Vec<_> = assignments.iter().map(|a| a.completed()).collect();
    let mut pairs = 0;
    for i in 0..layer.pairs() { if layer.route(i).unwrap().is_some() { pairs += 1; } }
    assert_eq!(completed.iter().sum::<usize>(), pairs);
    for (index, assignment) in assignments.iter().enumerate() {
        if assignment.completed() != 0 { assert_eq!(assignment.observed_core(), Some((index+1) as u32)); }
    }
    if pairs >= count { assert!(completed.iter().all(|&n| n != 0)); }
    drop(assignments); drop(devices); drop(tables);
    let mut compared = 0;
    for i in 0..layer.pairs() {
        let Some(route) = layer.route(i).unwrap() else { continue; };
        let at = route.token as usize*format.input;
        let mut writers = 0;
        for per_worker in &storage {
            let values = &per_worker[route.argument as usize].output[at..at+format.input];
            if values.iter().all(|v| v.is_nan()) { continue; }
            writers += 1;
            let serial = &source[route.argument as usize].output[at..at+format.input];
            for (column, value) in values.iter().enumerate() {
                assert_eq!(value.to_bits(), serial[column].to_bits(), "worker/serial pair={i} col={column}");
                let offset = (i*format.input+column)*4;
                assert_eq!(value.to_le_bytes(), reference[offset..offset+4], "worker/reference pair={i} col={column}");
                compared += 1;
            }
        }
        assert_eq!(writers, 1, "each original routed pair has exactly one worker");
    }
    assert_eq!(compared, pairs*format.input);
    fs::write(output.join("host-workers.json"), format!(
        "{{\"workers\":{count},\"completed\":{completed:?},\"pairs\":{pairs},\"compared_floats\":{compared},\"mismatches\":0,\"host_threads\":true,\"guest\":false}}\n")).unwrap();
}
