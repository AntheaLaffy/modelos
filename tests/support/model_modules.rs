// SPDX-License-Identifier: MIT
//! Exercise the runtime's one module-load/CE/Step path. Real ObjectMemory,
//! Mapping and original CUBIN relocation; physical uploads/aliases/tails mock.
use super::support::Owner;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{
        channel::{Aliases, Channel, Pending},
        execution::{Flight, GpuDevice, Key},
    },
    image::modules::upload::{Layout, Prepared, UploadStorage, Uploaded},
    memory,
    step::{Device, Node, Op, Producer, Release, Rows, Step},
    Error,
};
use std::{cell::UnsafeCell, println, vec, vec::Vec};
fn cpu_only(id: u64) -> Step<'static, 1> {
    struct Count(u32);
    impl modelos_core::engine::CpuKernels for Count {
        fn run(&mut self, k: u64, a: u64, r: Rows) -> core::task::Poll<modelos_core::Result<()>> {
            assert_eq!((k, a, r.count), (19, 11, 1));
            self.0 += 1;
            core::task::Poll::Ready(Ok(()))
        }
    }
    let mut step = Step::new(
        id,
        &[Node {
            device: 0,
            op: Op::Cpu {
                kernel: 19,
                args: 11,
                rows: Rows { first: 0, count: 1 },
                producer: Producer::NONE,
                release: Release::NONE,
            },
            after: &[],
        }],
        &[],
    )
    .unwrap();
    let mut q = modelos_core::engine::CpuQueue::<1>::new();
    let (mut device, mut worker) = q.split().unwrap();
    step.post_ready(&mut [&mut device]).unwrap();
    let mut count = Count(0);
    worker.run_one(&mut count);
    assert_eq!(count.0, 1);
    step.complete(0, device.poll().unwrap().unwrap()).unwrap();
    step
}
fn execute(
    upload: &Prepared<'_, '_, '_>,
    id: u64,
    signal: &UnsafeCell<u32>,
    value: u32,
    cancel: bool,
) -> Step<'static, 1> {
    let submissions = [upload.submission().unwrap()];
    let mut fifo = [0u64; 4];
    let mut userd = [0u32; 36];
    let mut bell = [0u32; 37];
    let mut pending = [Pending::FREE; 3];
    let mut flights = [Flight::FREE; 3];
    let channel = unsafe {
        Channel::inherit_fenced(
            Aliases {
                fifo: fifo.as_mut_ptr(),
                entries: 4,
                userd: userd.as_mut_ptr(),
                userd_bytes: 144,
                doorbell: bell.as_mut_ptr(),
                doorbell_bytes: 148,
                token: 9,
            },
            memory::table::Table::from_raw_parts(pending.as_mut_ptr(), 3),
        )
    }
    .unwrap();
    let mut device = GpuDevice::new(channel, &submissions, &mut flights)
        .ok()
        .unwrap();
    let mut step: Step<'static, 1> = Step::new(id, &[upload.node(0, &[])], &[]).unwrap();
    assert_eq!(step.post_ready(&mut [&mut device]), Ok(1));
    assert_eq!(userd[35], 1);
    if cancel {
        step.cancel();
        assert_eq!(step.status(), modelos_core::step::Status::Draining);
    }
    assert_eq!(device.poll(), Ok(None));
    assert!(!step.is_drained());
    assert_ne!(unsafe { std::ptr::read_volatile(signal.get()) }, value);
    // Explicit simulated actual final SYS release; no CUDA arithmetic or GPU
    // code copy is performed by this CPU fixture.
    unsafe { std::ptr::write_volatile(signal.get(), value) };
    step.complete(0, device.poll().unwrap().unwrap()).unwrap();
    assert!(step.is_drained());
    assert!(device.into_channel().is_ok());
    drop(submissions);
    step
}
pub fn upload<'a, 'image>(owner: &mut Owner, programs: modelos_core::image::Programs<'image>, payload: modelos_core::image::ProgramPayload<'image>, code: &'a [&'a modelos_core::gpu::page_tables::Mapping]) -> Uploaded<'a, 'image> {
    let layout = Layout::for_image(&programs, payload).unwrap();
    let source_bytes = layout.staging_bytes;
    let push_offset = (source_bytes + 255) & !255;
    let signal_offset = push_offset + layout.push_words * 4;
    let frame = owner.map_in(memory::Tier::Ram, 0xe800000000, (signal_offset + 4) as u64);
    let mut source = vec![0u64; source_bytes.div_ceil(8)];
    let mut push = vec![0u32; layout.push_words];
    let signal = UnsafeCell::new(0u32);
    let mut retained = code.to_vec();
    retained.push(&frame);
    let source_cpu =
        unsafe { std::slice::from_raw_parts_mut(source.as_mut_ptr().cast::<u8>(), source_bytes) };
    let storage = UploadStorage {
        source: MappedRange::new(&frame, 0, source_bytes as u64).unwrap(),
        source_bytes: source_cpu,
        push: MappedRange::new(&frame, push_offset as u64, layout.push_words as u64 * 4).unwrap(),
        push_words: &mut push,
        signal: MappedRange::new(&frame, signal_offset as u64, 4).unwrap(),
        signal_cpu: &signal,
        value: 91,
    };
    let mut key = Key {
        program: programs.key(),
        segment: 0xffff_ff01,
        bindings: 9017,
    };
    // These CPU aliases, initial data and MMU visibility are EMULATED. All
    // Object/pin and module relocation work above/below is the actual Rust path.
    let upload = unsafe { Prepared::new(programs, payload, code, layout, storage, &retained, key) }.unwrap();
    assert_eq!(upload.commands().len(), layout.push_words);
    assert_eq!(
        (layout.copies * 11 + 6, upload.commands()[1]),
        (layout.push_words, 0xcab5)
    );
    let empty = Step::<0>::new(key.bindings, &[], &[]).unwrap();
    let (error, upload) = upload.finish(&empty, 0, 0).err().unwrap();
    // finish checks one completed node; an empty Step has no such receipt.
    assert_eq!(error, Error::State);
    let (error, upload) = upload.finish(&cpu_only(key.bindings), 0, 0).err().unwrap();
    assert_eq!(error, Error::Invalid);
    let pending = Step::<1>::new(key.bindings, &[upload.node(0, &[])], &[]).unwrap();
    let (error, upload) = upload.finish(&pending, 0, 0).err().unwrap();
    assert_eq!(error, Error::State);
    let (error, upload) = upload.discard(&pending, 0, 0).err().unwrap();
    assert_eq!(error, Error::State);
    let cancelled = execute(&upload, key.bindings, &signal, 91, true);
    let (error, upload) = upload.finish(&cancelled, 0, 0).err().unwrap();
    assert_eq!(error, Error::State);
    let storage = upload.discard(&cancelled, 0, 0).ok().unwrap();
    key.bindings += 1;
    let upload = unsafe { Prepared::new(programs, payload, code, layout, storage, &retained, key) }.unwrap();
    let completed = execute(&upload, key.bindings, &signal, 91, false);
    let (error, upload) = upload.finish(&cancelled, 0, 0).err().unwrap();
    assert_eq!(error, Error::State);
    let (error, upload) = upload.finish(&completed, 0, 1).err().unwrap();
    assert_eq!(error, Error::Invalid);
    let (error, upload) = upload.finish(&completed, 1, 0).err().unwrap();
    assert_eq!(error, Error::State);
    let (uploaded, storage) = upload.finish(&completed, 0, 0).ok().unwrap();
    // Actual original CUBIN/entry inspection, including shared modules and
    // callable-only entries, must agree with the one-time charged RAM total.
    let inspected_at = std::time::Instant::now();
    let mut templates = 0usize;
    for i in 0..layout.modules {
        let info = uploaded.module(i).unwrap();
        if !info.source.function_only {
            templates = (templates.checked_add(255).unwrap() & !255)
                .checked_add(info.template_bytes)
                .unwrap();
        }
    }
    let inspect_ns = inspected_at.elapsed().as_nanos();
    let cached_at = std::time::Instant::now();
    let cached = std::hint::black_box(&uploaded).layout().template_bytes;
    let cached_ns = cached_at.elapsed().as_nanos();
    assert_eq!(
        cached, templates,
        "original per-entry template alignment, including shared CUBINs"
    );
    assert_eq!(cached, layout.template_bytes);
    println!("module template RAM bytes={cached} original_inspect_ns={inspect_ns} cached_layout_ns={cached_ns}; host durations are observations, not timing gates");
    drop(storage);
    println!("module activation CPU: {} modules/{} kernels/{} functions, {} charged staging bytes/{} words/{} copies; one original CE post, simulated tail",layout.modules,layout.entries,layout.functions,layout.staging_bytes,layout.push_words,layout.copies);
    drop(retained);
    owner.retire(frame);
    uploaded
}
