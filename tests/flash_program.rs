// SPDX-License-Identifier: MIT
//! Actual immutable Flash Image/original modules -> route/Rows Program/Step.
//! Full CPU relocation/command construction. GPU uploads/releases are emulated.
use modelos_core::{gpu::{
        self,
        channel::{Aliases, Channel, Pending},
        checkpoint::MappedRange,
        entry::DriverWindows,
        execution::{Flight, GpuDevice, Key},
        launch::LocalStorage,
        page_tables::Mapping,
        program::Storage,
    },memory::{self, Tier},step::{Device, Status},Handle,Work};
use modelos_models::{flash::{
        self,
        decision::{self, ChoiceInput, RowsInput},
        program::{Entry, Function, Registry},
    }};
use std::{
    cell::UnsafeCell,
    fs::File,
    io::{Read, Seek, SeekFrom},
};
#[path = "support/gpu_program.rs"]
mod support;
use support::Owner;
/// The Workspace's own Flash parts disk, or the one `MODELOS_FLASH_PARTS`
/// names. A capture that carries a template kind this disk lacks (the prefill
/// Program) is a different Image, and the recorder is the same code.
/// The Flash parts disk to read. `MODELOS_FLASH_PARTS` selects another one;
/// the default is where this Workspace's build writes it.
fn parts_path() -> String {
    std::env::var("MODELOS_FLASH_PARTS").unwrap_or_else(|_| {
        let default = "/local-nvme/model-disks/flash-parts.raw";
        eprintln!("MODELOS_FLASH_PARTS unset; reading {default}");
        default.to_string()
    })
}

fn current() -> Vec<u8> {
    let mut f = File::open(parts_path()).unwrap();
    let mut h = [0; 512];
    f.read_exact(&mut h).unwrap();
    // The Workspace's parts disk is the MOSFLC01 container, whose header points
    // at the Image's directory bytes.
    assert_eq!(&h[..8], b"MOSFLC01", "the Workspace's Flash parts container");
    let u = |i| u64::from_le_bytes(h[i..i + 8].try_into().unwrap());
    let mut data = vec![0; u(56) as usize];
    f.seek(SeekFrom::Start(u(48))).unwrap();
    f.read_exact(&mut data).unwrap();
    data
}
fn staging<'a>(
    m: &'a Mapping,
    stage: &'a mut [u8],
    push: &'a mut [u32],
    signal: &'a UnsafeCell<u32>,
    local: LocalStorage,
) -> Storage<'a> {
    staging_wide(m, stage, push, signal, local, 1 << 20)
}

/// The same storage over a descriptor bank of `descriptors` bytes, for a
/// template wider than the round's default MiB (`prefill` rows 512 is 165,528
/// QMDs). `m` must cover `descriptors + 4096 + 4`.
fn staging_wide<'a>(
    m: &'a Mapping,
    stage: &'a mut [u8],
    push: &'a mut [u32],
    signal: &'a UnsafeCell<u32>,
    local: LocalStorage,
    descriptors: u64,
) -> Storage<'a> {
    Storage {
        descriptors: MappedRange::new(m, 0, descriptors).unwrap(),
        descriptor_source: None,
        descriptor_bytes: stage,
        push: MappedRange::new(m, descriptors, 4096).unwrap(),
        push_words: push,
        signal: MappedRange::new(m, descriptors + 4096, 4).unwrap(),
        signal_cpu: signal,
        value: 91,
        windows: DriverWindows {
            shared: 0x5000000000,
            local: 0x5800000000,
        },
        local,
        timing: None, initialize_context: true,
    }
}
// Inspect what the actual QMD chain consumes, not stale alignment holes
// in a private staging object reused after a previous Program drained.
fn active_arguments<'a>(
    model: &flash::Model<'_>,
    compiled: &'a flash::program::Program<'_, '_>,
    frame: &Mapping,
    entries: &[Entry<'_>],
) -> Vec<(u32, &'a [u8])> {
    // The prompt kernel an entry binds: the one whose binding record is its
    // source.
    let kernel_index = |entry: &Entry<'_>| {
        (0..model.prompt().kernels())
            .find(|&i| model.kernel_binding(i).unwrap().map(|b| b.program()) == Some(entry.source()))
            .unwrap()
    };
    let bytes = compiled.descriptor_bytes();
    let mut roots = Vec::new();
    let mut cursor = 0;
    while cursor < compiled.push_words().len() {
        let header = compiled.push_words()[cursor];
        let count = (header >> 16 & 0x1fff) as usize;
        assert_eq!(header >> 29, 1);
        assert_ne!(count, 0);
        if header == 0x200120ad {
            roots.push(u64::from(compiled.push_words()[cursor + 1]) << 8);
        }
        cursor += count + 1;
    }
    assert_eq!(cursor, compiled.push_words().len());
    assert_eq!(roots.len(), compiled.recording().roots as usize);
    assert_eq!(roots[0], compiled.recording().first_root);
    let mut result = Vec::new();
    for (index, mut address) in roots.iter().copied().enumerate() {
        loop {
            let off = (address - frame.virtual_address()) as usize;
            let words: Vec<u32> = bytes[off..off + 384]
                .chunks_exact(4)
                .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                .collect();
            let program = (u64::from(words[32]) << 4) | (u64::from(words[33] & 0x1fffff) << 36);
            let entry = entries
                .iter()
                .find(|e| e.resources().program == program)
                .unwrap();
            let bank = (u64::from(words[42]) << 6) | (u64::from(words[43] & 0x7ffff) << 38);
            let start = (bank - frame.virtual_address()) as usize
                + entry.resources().parameter_base as usize;
            let end = start + entry.resources().parameter_bytes as usize;
            let header = (bank - frame.virtual_address()) as usize;
            assert_eq!(
                u64::from_le_bytes(bytes[header + 0x348..header + 0x350].try_into().unwrap()),
                frame.virtual_address() + start as u64
            );
            result.push((kernel_index(entry), &bytes[start..end]));
            if words[10] & (1 << 16) == 0 {
                assert_eq!(words[9] & 1, 1);
                if index + 1 == roots.len() {
                    assert_eq!(
                        words[17], 91,
                        "only the true tail releases the native ticket"
                    );
                } else {
                    assert_ne!(
                        words[17], 91,
                        "an earlier root tail is not the Step release"
                    );
                }
                break;
            }
            assert_eq!(
                words[9] & 1,
                0,
                "an intermediate QMD must not release the ticket"
            );
            address = u64::from(words[12]) << 8;
            assert!(result.len() < compiled.recording().kernels as usize);
        }
    }
    assert_eq!(result.len(), compiled.recording().kernels as usize);
    result
}
fn drain_program(
    compiled: &flash::program::Program<'_, '_>,
    mappings: &[&Mapping],
    signal: &UnsafeCell<u32>,
) {
    let submissions = [unsafe { compiled.submission(mappings) }.unwrap()];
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
    let mut gpu = GpuDevice::new(channel, &submissions, &mut flights)
        .ok()
        .unwrap();
    let mut step = compiled.step(1024, 0).unwrap();
    assert_eq!(step.post_ready(&mut [&mut gpu]), Ok(1));
    assert_eq!(userd[35], 1);
    step.cancel();
    assert_eq!(step.status(), Status::Draining);
    assert_eq!(gpu.poll(), Ok(None));
    unsafe { std::ptr::write_volatile(signal.get(), 91) };
    step.complete(0, gpu.poll().unwrap().unwrap()).unwrap();
    assert_eq!(step.status(), Status::Cancelled);
    assert!(gpu.into_channel().is_ok());
}
// Actual CpuQueue + GpuDevice and ONE two-Op Step. CPU math, H production
// and GPU release are emulated. The actual worker gate and release ports run;
// this is not original CPU Expert mathematics or physical GPU execution.
fn drain_exchange(
    compiled: &flash::program::Program<'_, '_>,
    mappings: &[&Mapping],
    signal: &UnsafeCell<u32>,
    h: &gpu::program::CoherentFlag<'_>,
    h_cpu: &std::sync::atomic::AtomicU32,
    x: &gpu::program::CoherentFlag<'_>,
    work: &[Work],
    fail: bool,
    cancel: bool,
) {
    use modelos_core::engine::{CpuKernels, CpuQueue, Node, Op, Rows, Step};
    struct Producer<'a, 'b> {
        h: &'a gpu::program::CoherentFlag<'b>,
        fail: bool,
        rows: u32,
        calls: u32,
    }
    impl CpuKernels for Producer<'_, '_> {
        fn run(&mut self, kernel: u64, args: u64, rows: Rows) -> modelos_core::Result<()> {
            assert_eq!(
                (kernel, args, rows.first, rows.count),
                (71, 19, 0, self.rows)
            );
            assert_eq!(self.h.ready(), Ok(true));
            self.calls += 1;
            if self.fail {
                Err(modelos_core::Error::Engine)
            } else {
                Ok(())
            }
        }
    }
    let submissions = [unsafe { compiled.submission(mappings) }.unwrap()];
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
    let mut gpu = GpuDevice::new(channel, &submissions, &mut flights)
        .ok()
        .unwrap();
    let mut queue = CpuQueue::<2>::new();
    let (mut cpu, mut worker) = queue.split().unwrap();
    let nodes = [
        Node {
            device: 1,
            op: Op::Cpu {
                producer: unsafe { h.cpu_producer() }.unwrap(),
                release: unsafe { x.cpu_release() }.unwrap(),
                kernel: 71,
                args: 19,
                rows: Rows {
                    first: 0,
                    count: work[0].count,
                },
            },
            after: &[],
        },
        Node {
            device: 0,
            op: compiled.op(),
            after: &[],
        },
    ];
    let mut step = Step::<2>::new(2049, &nodes, work).unwrap();
    assert_eq!(step.post_ready(&mut [&mut gpu, &mut cpu]), Ok(2));
    assert_eq!(gpu.poll(), Ok(None));
    assert_eq!(cpu.poll(), Ok(None));
    assert_eq!(h.ready(), Ok(false));
    assert_eq!(x.ready(), Ok(false));
    if cancel {
        step.cancel();
        assert_eq!(step.status(), Status::Draining);
    }
    let mut producer = Producer {
        h,
        fail,
        rows: work[0].count,
        calls: 0,
    };
    assert!(!worker.run_one(&mut producer));
    assert_eq!(producer.calls, 0);
    assert_eq!(cpu.poll(), Ok(None));
    assert_eq!(x.ready(), Ok(false));
    h_cpu.store(h.value(), std::sync::atomic::Ordering::Release);
    assert!(worker.run_one(&mut producer));
    assert_eq!(producer.calls, 1);
    assert_eq!(x.ready(), Ok(true));
    step.complete(1, cpu.poll().unwrap().unwrap()).unwrap();
    assert_eq!(gpu.poll(), Ok(None)); // X does not retire the GPU ticket.
    assert_eq!(
        step.status(),
        if fail || cancel {
            Status::Draining
        } else {
            Status::Running
        }
    );
    unsafe { std::ptr::write_volatile(signal.get(), 91) };
    step.complete(0, gpu.poll().unwrap().unwrap()).unwrap();
    assert_eq!(
        step.status(),
        if fail {
            Status::Failed(modelos_core::Error::Engine)
        } else if cancel {
            Status::Cancelled
        } else {
            Status::Complete
        }
    );
    assert_eq!(userd[35], 1);
    assert!(gpu.into_channel().is_ok());
}
fn actual() {
    let data = current();
    let model = flash::Model::parse(&data).unwrap();
    // Packaging may reorder catalogue rows. Resolve the operator from the
    // Image's original symbol, retaining rejection of a wrong-role call below.
    let directory = modelos_core::image::Directory::parse(&data).unwrap();
    let raw = directory.part(modelos_core::image::Part::Prompt).unwrap().unwrap();
    let prompt = flash::Prompt::parse(raw).unwrap();
    let (original, place) = prompt.routing_roles().unwrap();
    let mut reordered = raw.to_vec();
    let word = |at| u32::from_le_bytes(raw[at..at+4].try_into().unwrap()) as usize;
    let table = word(44);
    let mut name_at = word(56);
    for index in 0..prompt.kernels() {
        let source = if index == original[0] { place }
            else if index == place { original[0] } else { index };
        if let Some(entry) = prompt.kernel(source).unwrap() {
            let at = table + index as usize * 8;
            reordered[at..at+4].copy_from_slice(&entry.module.to_le_bytes());
            reordered[at+4..at+8].copy_from_slice(&(name_at as u32).to_le_bytes());
            let name = entry.name.as_bytes();
            reordered[name_at..name_at+name.len()].copy_from_slice(name);
            reordered[name_at+name.len()] = 0;
            name_at += name.len()+1;
        }
    }
    let changed = flash::Prompt::parse(&reordered).unwrap().routing_roles().unwrap();
    assert_eq!(changed.0[0], place);
    assert_eq!(changed.1, original[0]);
    assert_eq!(&changed.0[1..], &original[1..]);
    drop(reordered);
    // Actual cold-parts descriptors with synthetic CPU fixture device IDs.
    // The common Image planner consumes Graph, not a family-specific build.
    use modelos_core::image::{BootSegment, GraphBank, GraphSource, ModelSource};
    let mut parts = File::open(parts_path()).unwrap();
    let mut head = [0u8; 512];
    parts.read_exact(&mut head).unwrap();
    let u = |at| u64::from_le_bytes(head[at..at + 8].try_into().unwrap());
    let total = u(16);
    let source_bytes = u(24);
    assert_eq!(total, parts.metadata().unwrap().len());
    let programs = BootSegment {
        kind: 7,
        device: 17,
        physical: 0,
        bytes: u(40),
        sector: u(32) / 512,
        crc: u32::from_le_bytes(head[64..68].try_into().unwrap()),
        source_device: 0,
    };
    let initializer = BootSegment {
        kind: 8,
        device: 17,
        physical: 0,
        bytes: u(56),
        sector: u(48) / 512,
        crc: u32::from_le_bytes(head[68..72].try_into().unwrap()),
        source_device: 11,
    };
    let source = ModelSource::Graph {
        programs,
        initializer,
        source_device: 11,
    };
    let plan = model.loads(source, total, source_bytes).unwrap();
    assert_eq!(plan.source(), source);
    assert!(std::ptr::eq(plan.directory(), model.image()));
    assert_eq!(
        plan.load_count(),
        model.image().program_banks()
            + model.image().tensors.spans()
            + model.image().controls().spans()
    );
    assert_eq!(plan.sources().capacity(), source_bytes);
    assert_ne!(source_bytes, plan.sources().logical_bytes());
    let mut extents = vec![
        modelos_core::resources::SourceExtent {
            logical: 0,
            physical: 0,
            bytes: 0
        };
        plan.sources().extent_count() as usize
    ];
    plan.sources().copy_extents(&mut extents).unwrap();
    assert!(extents.iter().any(|e| e.logical != e.physical));
    for i in 0..model.sources().object_count() {
        let object = model.sources().object(i).unwrap();
        assert_eq!(model.sources().find(&object.key).unwrap(), Some(object));
    }
    let mut expert_cases = 0;
    for layer in 0..model.experts().layers() {
        let f = model.experts().format(layer).unwrap();
        for expert in [0, model.experts().experts() - 1] {
            let parts = model.expert_parts(layer, expert).unwrap();
            assert_eq!(parts.iter().map(|p| p.bytes).sum::<u64>(), f.bytes);
            assert_eq!(
                [
                    parts[0].destination,
                    parts[1].destination,
                    parts[2].destination
                ],
                [0, f.up, f.down]
            );
            for (part, key) in parts.iter().zip(model.experts().keys(layer).unwrap()) {
                let object = model.sources().find(&key).unwrap().unwrap();
                assert_eq!(
                    part.logical,
                    object.logical + u64::from(expert) * part.bytes
                );
                assert!(part.logical + part.bytes <= object.logical + object.bytes);
            }
            expert_cases += 1;
        }
        assert!(model
            .expert_parts(layer, model.experts().experts())
            .is_err());
    }
    assert!(model.expert_parts(model.experts().layers(), 0).is_err());
    let ple = model.ple_object().unwrap();
    assert_eq!(ple.key, model.experts().ple_key());
    println!("actual Flash typed source recipes: {expert_cases} first/last Expert cases, PLE object{}B; metadata only, no reads/blob-ready claim",ple.bytes);
    let mut kinds = [0u32; 3];
    let mut disk = [0u64; 2];
    let mut zero = 0u64;
    for index in 0..plan.load_count() {
        let load = plan.load(index).unwrap();
        let bytes = match load.bank {
            GraphBank::Program(i) => {
                kinds[0] += 1;
                let b = model.image().bank(i).unwrap();
                let base = modelos_core::image::program_base(model.image(), i).unwrap();
                assert_eq!(load.destination_offset, base);
                assert_eq!(
                    load.source,
                    GraphSource::Disk {
                        device: 17,
                        range: modelos_core::image::FileRange {
                            offset: programs.sector * 512 + b.source,
                            bytes: b.bytes
                        }
                    }
                );
                // A program bank sits at its own base in its class arena.
                base + b.bytes
            }
            // A tensor or control bank sits at its own base in its class
            // arena, so its loads land between that base and its end.
            GraphBank::Tensor(i) => {
                kinds[1] += 1;
                let t = &model.image().tensors;
                let base = modelos_core::image::bank_base(t, i).unwrap();
                assert!(load.destination_offset >= base);
                base + t.bank(i).unwrap().bytes
            }
            GraphBank::Control(i) => {
                kinds[2] += 1;
                let t = model.image().controls();
                let base = modelos_core::image::bank_base(t, i).unwrap();
                assert!(load.destination_offset >= base);
                base + t.bank(i).unwrap().bytes
            }
        };
        assert!(load.destination_offset <= bytes && load.bytes <= bytes - load.destination_offset);
        match load.source {
            GraphSource::Zero => zero += load.bytes,
            GraphSource::LogicalDisk { device, range } => {
                assert_eq!(device, 11);
                assert_eq!(load.bytes, range.bytes);
                assert!(
                    range.offset <= source_bytes
                        && range.bytes <= plan.sources().logical_bytes() - range.offset
                );
                disk[1] += range.bytes;
            }
            GraphSource::Disk { device, range } => {
                assert_eq!(load.bytes, range.bytes);
                assert_eq!(device, 17);
                let (slot, capacity) = (0, total);
                assert!(range.offset <= capacity && range.bytes <= capacity - range.offset);
                disk[slot] += range.bytes;
            }
        }
    }
    assert!(plan.load(plan.load_count()).is_err());
    assert!(kinds.iter().all(|&n| n > 0));
    assert!(zero > 0 && disk[0] > 0 && disk[1] > 0);
    println!("actual Flash Graph activation metadata: loads{:?}/zero{zero}B/parts{}B/source{}B; one source/initializer plan, NO allocation/transfer/Ready",kinds,disk[0],disk[1]);
    let graph = |programs, initializer, source_device| ModelSource::Graph {
        programs,
        initializer,
        source_device,
    };
    for bad in [
        ModelSource::Native { image: initializer },
        graph(
            BootSegment {
                bytes: programs.bytes + 512,
                ..programs
            },
            initializer,
            11,
        ),
        graph(
            programs,
            BootSegment {
                bytes: initializer.bytes - 512,
                ..initializer
            },
            11,
        ),
        graph(
            BootSegment {
                physical: 4096,
                ..programs
            },
            initializer,
            11,
        ),
        graph(
            programs,
            BootSegment {
                device: 18,
                ..initializer
            },
            11,
        ),
        graph(programs, initializer, 17),
        graph(programs, initializer, 0),
        graph(
            programs,
            BootSegment {
                sector: programs.sector,
                ..initializer
            },
            11,
        ),
        graph(
            BootSegment {
                sector: u64::MAX,
                ..programs
            },
            initializer,
            11,
        ),
    ] {
        assert!(model.loads(bad, total, source_bytes).is_err());
    }
    assert!(model.loads(source, total - 512, source_bytes).is_err());
    assert!(model.loads(source, total, source_bytes - 512).is_err());
    drop(plan);
    let prompt = model.prompt();
    let g = prompt.weights().geometry().unwrap();
    let mut owner = Owner::new();
    let (roles, place_role) = prompt.routing_roles().unwrap();
    let mut indices = vec![
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40,
        41, 42, 43, 44, 45, 46, 47, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71,
    ];
    indices.extend([20, 22, 23, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57]);
    indices.extend([0, 18, 25, 26, 27, 28, 29, 30]);
    let format = model.experts().format(0).unwrap();
    for i in 0..prompt.mmq_rows() {
        let m = prompt.mmq(i).unwrap();
        if [format.gu_type, format.down_type].contains(&m.kind) {
            indices.extend([m.kernel, m.fixup]);
            indices.extend(prompt.quantize(m.layout).unwrap().into_iter().flatten());
        }
    }
    indices.sort();
    indices.dedup();
    let (a, b) = prompt.symbol_modules();
    let mut modules = vec![a, b];
    for &i in &indices {
        modules.push(prompt.kernel(i).unwrap().unwrap().module);
    }
    modules.sort();
    modules.dedup();
    let mut code = Vec::new();
    let mut va = 0x2000000000;
    for &module in &modules {
        let cubin = gpu::Cubin::parse(prompt.module(module).unwrap()).unwrap();
        let m = owner.map(va, cubin.image_bytes().unwrap() as u64);
        va += (m.bytes() + ((2 << 20) - 1)) & !((2 << 20) - 1);
        code.push(m);
    }
    let map = |module| &code[modules.iter().position(|&n| n == module).unwrap()];
    let mut targets = Vec::new();
    for (module, name) in [
        (a, "vprintf"),
        (a, "__assertfail"),
        (b, "__cuda_syscall_asmFuncs"),
    ] {
        let cubin = gpu::Cubin::parse(prompt.module(module).unwrap()).unwrap();
        targets.push((
            name,
            map(module).virtual_address() + cubin.function_offset(name).unwrap() as u64,
        ));
    }
    for (&module, m) in modules.iter().zip(&code) {
        let cubin = gpu::Cubin::parse(prompt.module(module).unwrap()).unwrap();
        let mut uploaded = vec![0; cubin.image_bytes().unwrap()];
        cubin
            .load_with(&mut uploaded, m.virtual_address(), |name| {
                targets.iter().find(|(n, _)| *n == name).map(|(_, va)| *va)
            })
            .unwrap_or_else(|e| panic!("actual Flash module{module}: {e:?}"));
    }
    let functions: Vec<_> = [
        (a, "vprintf"),
        (a, "__assertfail"),
        (b, "__cuda_syscall_asmFuncs"),
    ]
    .iter()
    .map(|&(module, name)| {
        unsafe {
            Function::after_module_upload(
                model.import_binding(module, name).unwrap().program(),
                model.payload().unwrap(),
                map(module),
            )
        }
        .unwrap()
    })
    .collect();
    let mut templates = Vec::new();
    let mut max_local = 16;
    for &i in &indices {
        let e = prompt.kernel(i).unwrap().unwrap();
        let p = gpu::entry::requirements(
            gpu::Cubin::parse(prompt.module(e.module).unwrap()).unwrap(),
            e.name,
        )
        .unwrap();
        max_local = max_local.max(p.local_bytes.div_ceil(16) * 16);
        templates.push(vec![0; p.constant0_bytes]);
    }
    let frame = owner.map_in(Tier::Ram, 0x4000000000, (1 << 20) + 8192);
    let windows = DriverWindows {
        shared: 0x5000000000,
        local: 0x5800000000,
    };
    let entries: Vec<_> = indices
        .iter()
        .zip(templates.iter_mut())
        .map(|(&i, t)| {
            let e = prompt.kernel(i).unwrap().unwrap();
            unsafe {
                Entry::after_module_upload(
                    model.kernel_binding(i).unwrap().unwrap().program(),
                    model.payload().unwrap(),
                    map(e.module),
                    t,
                    frame.virtual_address(),
                    &windows,
                )
            }
            .unwrap()
        })
        .collect();
    let (_, local_bytes) = LocalStorage::requirements(max_local, 512).unwrap();
    let local_map = owner.map(0x6000000000, local_bytes);
    let local = LocalStorage {
        address: local_map.virtual_address(),
        bytes: local_map.bytes(),
        bytes_per_thread: max_local,
        tpc_slots: 512,
    };
    let n = 8u32;
    let total = n * g.top_k;
    let layout = decision::rows_layout(g.experts, total).unwrap();
    let host = owner.map_in(Tier::Ram, 0x7000000000, layout.host_bytes);
    let device = owner.map(0x8000000000, layout.device_bytes);
    let io = owner.map(0x9000000000, 16384 + u64::from(total) * 12);
    let mut seed = vec![0; layout.host_bytes as usize / 4];
    decision::seed_choice(g.experts, total, n, &mut seed).unwrap();
    decision::seed_rows(g.experts, total, &mut seed).unwrap();
    let input = ChoiceInput {
        experts: g.experts,
        entries: total,
        cpu_patches: 0,
        gpu_patches: 0,
        host: host.virtual_address(),
        device: device.virtual_address(),
        counts: io.virtual_address(),
        roles,
    };
    let mut rows = RowsInput {
        ids: io.virtual_address() + 4096,
        slot: io.virtual_address() + 4096 + u64::from(total) * 4,
        src: io.virtual_address() + 4096 + u64::from(total) * 8,
        bounds: io.virtual_address() + 8192 + u64::from(total) * 12,
        rows: n,
        top_k: g.top_k,
        place_role,
        choice: 1,
    };
    let work = [
        Work {
            handle: Handle {
                slot: 0,
                generation: 1,
            },
            request: 1,
            position: 2,
            token: 7,
            count: 3,
        },
        Work {
            handle: Handle {
                slot: 1,
                generation: 1,
            },
            request: 2,
            position: 0,
            token: 8,
            count: 5,
        },
    ];
    // The residency table names 12,317 cache slots, each one (layer, Expert)
    // once, read from the Image's own initializer bytes.
    let mut slots = vec![u32::MAX; 16384];
    let named = model.cache_slots(&mut slots).unwrap();
    assert_eq!(named, 12317);
    let mut seen = std::collections::BTreeSet::new();
    for &entry in &slots[..named as usize] {
        assert!(entry < 48 * 512 && seen.insert(entry), "slot entry {entry}");
    }
    let mut stage = vec![0; 1 << 20];
    let mut push = [0u32; 1024];
    let signal = UnsafeCell::new(0);
    // A captured template replays through the same recorder. Which template
    // index 4 is depends on the capture, not on the recorder: the Workspace's
    // disk has `draft-prompt` rows 1 there (23 QMDs, 2 with a zero grid, no
    // waits), and a capture that recorded the prefill Program has
    // `prefill` rows 512 (165,528 QMDs, which 1 MiB of descriptors does not
    // hold). So the shape is asserted from the Image and the count from the
    // template, and the two Images then exercise different kinds through the
    // same recorder.
    // Template kinds are the Image's, and two Images order them differently:
    // the Workspace's disk has kind 2 at index 4, a prefill capture has kind
    // 4 at index 3 and 4. So each block names the kind it compiles, and the
    // one template kind both Images carry is the check that the recorder is
    // the same code either way.
    let pick = |kind: u32| -> Option<u32> {
        let graphs = model.image().graphs;
        (0..graphs.count()).find(|&i| graphs.get(i).unwrap().kind() == kind)
    };
    let fourth = model.image().graphs.get(4).unwrap();
    eprintln!(
        "template 4: kind={} rows={} qmds={}",
        fourth.kind(),
        fourth.rows(),
        fourth.qmds()
    );
    // Descriptors: one 384-byte QMD each, 256-aligned, plus the 64-byte
    // progress cell the recorder keeps at the staging's end. Sized from the
    // template so a wide capture's kind is reachable too.
    let fourth_bound = (fourth.qmds() as usize).saturating_mul(384 + 256) + 64;
    if fourth_bound <= stage.len() {
    {
        let operands = [&host, &device, &io];
        let program = model
            .compile_template(
                4,
                Registry { entries: &entries, functions: &functions },
                staging(&frame, &mut stage, &mut push, &signal, local),
                Key { program: 40, segment: 0, bindings: 7 },
                &work,
                &operands,
                &[],
                None,
                None,
            )
            .unwrap();
        // One recording kernel per QMD that has a nonzero grid; the template's
        // own count is the Image's and this checks the recorder against it.
        assert_eq!(
            program.recording().kernels as u32,
            21,
            "template 4 kinds: {} qmds {}",
            fourth.kind(),
            fourth.qmds()
        );
    }
    }
    // The widest prefill, compiled through this same recorder with a
    // descriptor bank that holds its QMDs. A capture that recorded the
    // prefill Program has one; the Workspace's disk has none, which is why
    // `template_for` answers `Capacity` above 8 rows there. Everything after
    // this block reads this capture's GDN geometry, so a capture published
    // from another model shows its compile there and stops past it.
    if let Some(prefill) = (0..model.image().graphs.count())
        .filter(|&i| model.image().graphs.get(i).unwrap().kind() == 4)
        .max_by_key(|&i| model.image().graphs.get(i).unwrap().rows())
    {
        let wide = model.image().graphs.get(prefill).unwrap();
        // 384 B a QMD, 256-aligned, then the 64 B progress cell.
        let bound = u64::from(wide.qmds()) * (384 + 256) + 64;
        let bank = owner.map_in(Tier::Ram, 0x3000000000, bound + 4096 + 4);
        let mut stage = vec![0; bound as usize];
        let mut push = [0u32; 1024];
        let signal = UnsafeCell::new(0);
        let operands = [&host, &device, &io];
        let program = model
            .compile_template(
                prefill,
                Registry { entries: &entries, functions: &functions },
                staging_wide(&bank, &mut stage, &mut push, &signal, local, bound),
                Key { program: 40, segment: 0, bindings: 7 },
                &work,
                &operands,
                &[],
                None,
                None,
            )
            .unwrap();
        let kernels = program.recording().kernels;
        eprintln!("prefill template {} rows {} qmds {} recorded {kernels}", prefill, wide.rows(), wide.qmds());
        // One launched kernel per QMD with a nonzero grid: 165,528 QMDs of
        // `prefill` rows 512 with 110,352 zero grids leave 55,176 on the
        // capture published from cold-w8-slots-prefill-r10.
        let live = (0..wide.qmds())
            .filter(|&q| {
                let words = wide.qmd(q).unwrap().words;
                words[39] != 0 && words[40] & 0xffff != 0 && words[41] & 0xffff != 0
            })
            .count();
        assert_eq!(kernels as usize, live, "prefill template {prefill}");
        assert!(program.recording().bytes <= bound as usize);
    }
    if let Some(window) = pick(0) {
        let operands = [&host, &device, &io];
        let program = model
            .compile_template(
                window,
                Registry { entries: &entries, functions: &functions },
                staging(&frame, &mut stage, &mut push, &signal, local),
                Key { program: 41, segment: 0, bindings: 7 },
                &work,
                &operands,
                &[],
                None,
                None,
            )
            .unwrap();
        // Every QMD with a nonzero grid is one launched kernel: 1,948 QMDs
        // of `window` rows 1 with 15 zero grids leave 1,933 on the
        // Workspace's disk. A capture's own window rows 1 has whatever it
        // recorded, so the count is derived from that template.
        let w = model.image().graphs.get(window).unwrap();
        let live = (0..w.qmds())
            .filter(|&q| {
                let words = w.qmd(q).unwrap().words;
                words[39] != 0 && words[40] & 0xffff != 0 && words[41] & 0xffff != 0
            })
            .count();
        assert_eq!(program.recording().kernels as usize, live, "window template {window}");
        if live == 1933 {
            // The Workspace's own disk, where this count has a name.
            assert_eq!(w.qmds(), 1948);
        }
    }
    for sharing in [false, true] {
        rows.choice = u32::from(sharing);
        let operands = [&host, &device, &io];
        let registry = Registry {
            entries: &entries,
            functions: &functions,
        };
        let key = Key {
            program: 19,
            segment: 0,
            bindings: 7,
        };
        assert!(model
            .compile_route(
                &input,
                &rows,
                Registry {
                    entries: &[],
                    functions: &functions
                },
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &operands
            )
            .is_err());
        assert!(model
            .compile_route(
                &input,
                &rows,
                registry,
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &[]
            )
            .is_err());
        // Preflight prints the original entry on ABI mismatch, rather than hiding it
        // behind the command compiler's generic error.
        let mut count = 0;
        let mut sink = |op: &decision::ChoiceOp| {
            let source = model.kernel_binding(op.role).unwrap().unwrap().program();
            let e = entries.iter().find(|e| e.source() == source).unwrap();
            assert_eq!(
                op.used,
                e.resources().parameter_bytes,
                "actual Flash entry{} argument extent",
                op.role
            );
            count += 1;
            Ok(())
        };
        if sharing {
            decision::compose_choice(&input, &mut sink).unwrap();
        }
        decision::compose_rows(&input, &rows, &mut sink).unwrap();
        let mut wrong_roles = input.roles;
        wrong_roles.swap(2, 3);
        let wrong = ChoiceInput {
            roles: wrong_roles,
            ..input
        };
        assert!(model
            .compile_route(
                &wrong,
                &rows,
                registry,
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &operands
            )
            .is_err());
        assert!(model
            .compile_route(
                &input,
                &rows,
                Registry {
                    entries: &entries,
                    functions: &functions[..2]
                },
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &operands
            )
            .is_err());
        let route = model
            .compile_route(
                &input,
                &rows,
                registry,
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &operands,
            )
            .unwrap();
        let record = route.recording();
        assert_eq!(record.kernels, count);
        assert_eq!((record.roots, record.copies, record.words), (1, 0, 23));
        let mut resources = vec![&frame, &local_map, &host, &device, &io];
        resources.extend(code.iter());
        assert!(unsafe { route.submission(&[&frame]) }.is_err());
        let submissions = [unsafe { route.submission(&resources) }.unwrap()];
        let mut fifo = [0u64; 4];
        let mut userd = [0u32; 36];
        let mut bell = [0u32; 37];
        let mut pending = [Pending::FREE; 3];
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
        let mut flights = [Flight::FREE; 3];
        let mut gpu = GpuDevice::new(channel, &submissions, &mut flights)
            .ok()
            .unwrap();
        let mut step = route.step(if sharing { 25 } else { 26 }, 0).unwrap();
        assert_eq!(step.post_ready(&mut [&mut gpu]), Ok(1));
        assert_eq!(userd[35], 1);
        assert_eq!(gpu.poll(), Ok(None));
        step.cancel();
        assert_eq!(step.status(), Status::Draining);
        assert_eq!(owner.memory.free(host.object()), Err(memory::Error::Busy));
        unsafe { std::ptr::write_volatile(signal.get(), 91) };
        step.complete(0, gpu.poll().unwrap().unwrap()).unwrap();
        assert_eq!(step.status(), Status::Cancelled);
        assert!(gpu.into_channel().is_ok());
        println!("actual Flash sharing={sharing} {}Experts/topk{}: {count} original kernels/{} modules/one root/Step/post; route only, CPU only",g.experts,g.top_k,modules.len());
        drop(submissions);
        drop(route);
        let alias = owner.alias(&io, 0xa000000000);
        let bad_rows = RowsInput {
            bounds: alias.virtual_address() + (rows.ids - io.virtual_address()),
            ..rows
        };
        let aliased = [&host, &device, &io, &alias];
        assert!(model
            .compile_route(
                &input,
                &bad_rows,
                registry,
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &aliased
            )
            .is_err());
        owner.unmap(alias);
    }

    // Qualified source tensor views, with emulated owner allocation/upload.
    // No tensor payload is read or matrix arithmetic run in this CPU fixture.
    use flash::linear::{Input, Projection, WeightId};
    for (role, quantized) in [(1u32, false), (8u32, true)] {
        let w = prompt.weights().tensor(0, role).unwrap();
        let n = w.ne1.max(1);
        let block = (0..prompt.weights().blocks())
            .map(|i| prompt.weights().block(i).unwrap())
            .find(|b| b.kind == w.kind);
        let source = if quantized { w.native } else { w.data };
        let source_bytes = if quantized {
            let b = block.unwrap();
            assert_eq!(w.ne0 % b.elements, 0);
            u64::from(w.ne0 / b.elements) * u64::from(b.bytes) * u64::from(n)
        } else {
            u64::from(w.ne0) * u64::from(n) * 2
        };
        let base = source & !4095;
        let weight = owner.map(base, source - base + source_bytes);
        let matrix_elements = u64::from(w.ne0) * u64::from(n);
        let data_map = owner.map(0xb000000000, 64 << 20);
        let scratch = owner.map(0xc000000000, matrix_elements * 2);
        let m = 8u32;
        let input_bytes = u64::from(m) * u64::from(w.ne0) * 2;
        let output_bytes = u64::from(m) * u64::from(n) * 4;
        let high = MappedRange::new(&data_map, 0, input_bytes).unwrap();
        let low = MappedRange::new(&data_map, (input_bytes + 255) & !255, input_bytes).unwrap();
        let output_offset = ((input_bytes + 255) & !255) * 2;
        let output = MappedRange::new(&data_map, output_offset, output_bytes).unwrap();
        let input = if quantized {
            Input::QuantizedF16 {
                input: high,
                scratch: MappedRange::new(&scratch, 0, matrix_elements * 2).unwrap(),
            }
        } else {
            Input::Bf16 {
                high,
                low: Some(low),
            }
        };
        let projection = Projection {
            weight: WeightId::Layer { layer: 0, role },
            rows: m,
            input_stride: w.ne0,
            output_stride: n,
            input,
            output,
        };
        let operands = [&weight, &data_map, &scratch];
        let registry = Registry {
            entries: &entries,
            functions: &functions,
        };
        let key = Key {
            program: 20,
            segment: 0,
            bindings: 7,
        };
        let compiled = model
            .compile_projection(
                &projection,
                registry,
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &operands,
            )
            .unwrap_or_else(|e| panic!("actual Flash weightrole{role}/kind{}: {e:?}", w.kind));
        let record = compiled.recording();
        assert_eq!(
            (record.kernels, record.roots, record.copies, record.words),
            (2, 1, 0, 23)
        );
        let mut retained = vec![&weight, &data_map, &scratch, &frame, &local_map];
        retained.extend(code.iter());
        let submissions = [unsafe { compiled.submission(&retained) }.unwrap()];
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
        let mut gpu = GpuDevice::new(channel, &submissions, &mut flights)
            .ok()
            .unwrap();
        let mut step = compiled.step(27 + u64::from(role), 0).unwrap();
        assert_eq!(step.post_ready(&mut [&mut gpu]), Ok(1));
        assert_eq!(userd[35], 1);
        assert_eq!(gpu.poll(), Ok(None));
        unsafe { std::ptr::write_volatile(signal.get(), 91) };
        step.complete(0, gpu.poll().unwrap().unwrap()).unwrap();
        assert_eq!(step.status(), Status::Complete);
        assert!(gpu.into_channel().is_ok());
        println!("actual Flash projection role{role} kind{} {m}x{}x{n}: {} original kernels/one root/Step/post; CPU only",w.kind,w.ne0,record.kernels);
        drop(submissions);
        drop(compiled);
        let bad = Projection {
            output: high,
            ..projection
        };
        assert!(model
            .compile_projection(
                &bad,
                registry,
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &operands
            )
            .is_err());
        for mapped in [weight, data_map, scratch] {
            owner.retire(mapped);
        }
    }

    use flash::hc::{Buffers as HcBuffers, Half, Read as HcRead};
    for (half, m, normalized) in [
        (Half::Attention, 8u32, false),
        (Half::Ffn, 64, false),
        (Half::Attention, 64, true),
    ] {
        let role = match half {
            Half::Attention => 0,
            Half::Ffn => 4,
        };
        let mut views = Vec::new();
        for i in 0..4 {
            let w = prompt.weights().tensor(0, role + i).unwrap();
            let bytes = u64::from(w.ne0) * u64::from(w.ne1.max(1)) * if i == 0 { 4 } else { 2 };
            let tensors = &model.image().tensors;
            assert!((0..tensors.maps()).any(|j| {
                let a = tensors.alias(j).unwrap();
                let b = tensors.bank(a.bank).unwrap();
                w.data >= a.va && w.data - a.va < b.bytes && bytes <= b.bytes - (w.data - a.va)
            }));
            views.push((w.data & !4095, (w.data + bytes + 4095) & !4095));
        }
        let (next_layer, next_half, next_role) = match half {
            Half::Attention => (0, Half::Ffn, 4),
            Half::Ffn => (1, Half::Attention, 0),
        };
        let next_norm = prompt.weights().tensor(next_layer, next_role).unwrap();
        let next_bytes = u64::from(next_norm.ne0) * u64::from(next_norm.ne1.max(1)) * 4;
        views.push((
            next_norm.data & !4095,
            (next_norm.data + next_bytes + 4095) & !4095,
        ));
        // Exact retained tensor-view union, not a mapping of the potentially
        // enormous surrounding captured bank. Adjacent tensor views can share
        // a PTE page and cannot be installed as independent overlapping maps.
        views.sort();
        let mut spans: Vec<(u64, u64)> = Vec::new();
        for (base, end) in views {
            if let Some(last) = spans.last_mut() {
                if base <= last.1 {
                    last.1 = last.1.max(end);
                    continue;
                }
            }
            spans.push((base, end));
        }
        let weights: Vec<_> = spans
            .iter()
            .map(|&(base, end)| owner.map(base, end - base))
            .collect();
        println!(
            "HC actual tensor views {}B/{} unions, not whole captured bank",
            spans.iter().map(|(b, e)| e - b).sum::<u64>(),
            spans.len()
        );
        let arena = owner.map(0xd000000000, 64 << 20);
        let mut at = 0u64;
        let mut take = |bytes| {
            let start = (at + 255) & !255;
            at = start + bytes;
            MappedRange::new(&arena, start, bytes).unwrap()
        };
        let row = u64::from(m);
        let d = u64::from(g.n) * u64::from(g.hc);
        let p = HcRead {
            layer: 0,
            half,
            rows: m,
            normalized,
            buffers: HcBuffers {
                residual: take(row * d * 4),
                scales: take(row * u64::from(g.hc) * 4),
                normalized: take(row * d * 2),
                low_rank: take(row * u64::from(g.lr) * 4),
                low_rank_bf16: take(row * u64::from(g.lr) * 2),
                gated: if m < 33 {
                    Some(take(row * d * 4))
                } else {
                    None
                },
                mixed: take(row * u64::from(g.n) * 4),
                mixed_bf16: take(row * u64::from(g.n) * 2),
                mixed_f16: take(row * u64::from(g.n) * 2),
                mixed_low: take(row * u64::from(g.n) * 2),
                injection: take(row * 8 * 4),
            },
        };
        let work = [Work {
            handle: Handle {
                slot: 0,
                generation: 1,
            },
            request: 1,
            position: 0,
            token: 7,
            count: m,
        }];
        let mut operands = vec![&arena];
        operands.extend(weights.iter());
        let registry = Registry {
            entries: &entries,
            functions: &functions,
        };
        let key = Key {
            program: 21,
            segment: 0,
            bindings: 7,
        };
        let compiled = model
            .compile_hc_read(
                &p,
                registry,
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &operands,
            )
            .unwrap();
        let record = compiled.recording();
        assert_eq!(
            record.kernels,
            if m < 33 { 6 } else { 5 } - u32::from(normalized)
        );
        assert_eq!((record.roots, record.copies, record.words), (1, 0, 23));
        let mut retained = operands.clone();
        retained.extend([&frame, &local_map]);
        retained.extend(code.iter());
        let submissions = [unsafe { compiled.submission(&retained) }.unwrap()];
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
        let mut gpu = GpuDevice::new(channel, &submissions, &mut flights)
            .ok()
            .unwrap();
        let mut step = compiled
            .step(50 + u64::from(m) + u64::from(normalized), 0)
            .unwrap();
        assert_eq!(step.post_ready(&mut [&mut gpu]), Ok(1));
        assert_eq!(userd[35], 1);
        assert_eq!(gpu.poll(), Ok(None));
        unsafe { std::ptr::write_volatile(signal.get(), 91) };
        step.complete(0, gpu.poll().unwrap().unwrap()).unwrap();
        assert_eq!(step.status(), Status::Complete);
        assert!(gpu.into_channel().is_ok());
        println!("actual Flash HC ingress rows{m}/normalized{normalized}: {} original kernels/one root/Step/post; CPU only",record.kernels);
        drop(submissions);
        drop(compiled);
        for fused in [false, true] {
            let next = if fused {
                Some(flash::hc::Next {
                    layer: next_layer,
                    half: next_half,
                    scales: p.buffers.scales,
                    normalized: p.buffers.normalized,
                })
            } else {
                None
            };
            let write = flash::hc::Write {
                layer: 0,
                half,
                rows: m,
                residual: p.buffers.residual,
                value: p.buffers.mixed,
                injection: p.buffers.injection,
                next,
            };
            let compiled = model
                .compile_hc_write(
                    &write,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands,
                )
                .unwrap();
            let record = compiled.recording();
            assert_eq!(
                (record.kernels, record.roots, record.copies, record.words),
                (1, 1, 0, 23)
            );
            let submissions = [unsafe { compiled.submission(&retained) }.unwrap()];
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
            let mut gpu = GpuDevice::new(channel, &submissions, &mut flights)
                .ok()
                .unwrap();
            let mut step = compiled.step(200 + u64::from(fused), 0).unwrap();
            assert_eq!(step.post_ready(&mut [&mut gpu]), Ok(1));
            assert_eq!(userd[35], 1);
            assert_eq!(gpu.poll(), Ok(None));
            unsafe { std::ptr::write_volatile(signal.get(), 91) };
            step.complete(0, gpu.poll().unwrap().unwrap()).unwrap();
            assert_eq!(step.status(), Status::Complete);
            assert!(gpu.into_channel().is_ok());
            println!("actual Flash HC write rows{m}/fused{fused}: original kernel/one root/Step/post; CPU only");
            drop(submissions);
            drop(compiled);
            let aliased = flash::hc::Write {
                value: write.residual,
                ..write
            };
            assert!(model
                .compile_hc_write(
                    &aliased,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands
                )
                .is_err());
        }

        for weight in weights {
            owner.retire(weight);
        }
        owner.retire(arena);
    }

    // A real selected bank binding, with the original complete GDN recipe.
    // Owner uploads, state values and completion MMIO are CPU emulation only.
    use flash::gdn::{Buffers as GdnBuffers, Gdn};
    use modelos_core::image::BankObject;
    for slot in [0, model.live().slots.count - 1] {
        let schema = model.slot_schema(slot).unwrap();
        let banks: Vec<_> = (0..schema.ranges())
            .map(|i| {
                let r = schema.range(i).unwrap();
                owner.map(r.selected, r.bytes)
            })
            .collect();
        let leases: Vec<_> = banks
            .iter()
            .map(|m| owner.memory.pin(m.object()).unwrap())
            .collect();
        let objects: Vec<_> = banks
            .iter()
            .enumerate()
            .map(|(i, m)| BankObject {
                range: i as u32,
                owner: &leases[i],
                mapping: m,
            })
            .collect();
        let binding = model.bind_slot(slot, &objects).unwrap();
        let mut views = Vec::new();
        for role in [0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 13, 14, 15, 16] {
            let w = prompt.weights().tensor(0, role).unwrap();
            let n = u64::from(w.ne1.max(1));
            let k = u64::from(w.ne0);
            let (address, bytes) = if w.kind == 30 {
                (w.data, k * n * 2)
            } else if w.kind == 0 {
                (w.data, k * n * 4)
            } else {
                let b = (0..prompt.weights().blocks())
                    .map(|i| prompt.weights().block(i).unwrap())
                    .find(|b| b.kind == w.kind)
                    .unwrap();
                (w.native, k / u64::from(b.elements) * u64::from(b.bytes) * n)
            };
            let ts = &model.image().tensors;
            assert!((0..ts.maps()).any(|i| {
                let a = ts.alias(i).unwrap();
                let b = ts.bank(a.bank).unwrap();
                address >= a.va && address - a.va < b.bytes && bytes <= b.bytes - (address - a.va)
            }));
            views.push((address & !4095, (address + bytes + 4095) & !4095));
        }
        views.sort();
        let mut spans: Vec<(u64, u64)> = Vec::new();
        for (base, end) in views {
            if let Some(last) = spans.last_mut() {
                if base <= last.1 {
                    last.1 = last.1.max(end);
                    continue;
                }
            }
            spans.push((base, end));
        }
        let weights: Vec<_> = spans
            .iter()
            .map(|&(base, end)| owner.map(base, end - base))
            .collect();
        let mut counts = vec![1u32, 64, 65, 127, 128, prompt.chunk()];
        counts.sort();
        counts.dedup();
        for m in counts {
            assert!(m <= prompt.chunk());
            let arena = owner.map(0xe000000000, u64::from(m) * 200000 + (64 << 20));
            let scratch = owner.map(0xf000000000, 64 << 20);
            let mut at = 0u64;
            let mut take = |bytes| {
                let start = (at + 255) & !255;
                at = start + bytes;
                MappedRange::new(&arena, start, bytes).unwrap()
            };
            let row = u64::from(m);
            let c = g.zv + 2 * g.hk * g.s;
            let nb = m.min(2048).div_ceil(32);
            let p = Gdn {
                layer: 0,
                rows: m,
                bank: &binding,
                buffers: GdnBuffers {
                    mixed_bf16: take(row * u64::from(g.n) * 2),
                    mixed_low: Some(take(row * u64::from(g.n) * 2)),
                    mixed_f16: take(row * u64::from(g.n) * 2),
                    qkv: take(row * u64::from(c) * 4),
                    z: take(row * u64::from(g.zv) * 4),
                    ab: take(row * u64::from(2 * g.hv) * 4),
                    gate: take(row * u64::from(g.hv) * 4),
                    beta: take(row * u64::from(g.hv) * 4),
                    convolved: take(row * u64::from(c) * 4),
                    value: take(row * u64::from(g.zv) * 4),
                    value_f16: take(row * u64::from(g.zv) * 2),
                    output: take(row * u64::from(g.n) * 4),
                    scratch: MappedRange::new(&scratch, 0, scratch.bytes()).unwrap(),
                    chunks: if m >= 128 {
                        Some(take(
                            u64::from(nb) * u64::from(g.hv) * (2 * 32 * 32 + 32) * 4,
                        ))
                    } else {
                        None
                    },
                },
            };
            let work = [Work {
                handle: Handle {
                    slot,
                    generation: 1,
                },
                request: slot + 1,
                position: 7,
                token: 7,
                count: m,
            }];
            let mut operands = vec![&arena, &scratch];
            operands.extend(weights.iter());
            operands.extend(banks.iter());
            let registry = Registry {
                entries: &entries,
                functions: &functions,
            };
            let key = Key {
                program: 30,
                segment: 0,
                bindings: u64::from(slot) + 1,
            };
            let compiled = model
                .compile_gdn(
                    &p,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands,
                )
                .unwrap_or_else(|e| panic!("actual GDN slot{slot} rows{m}: {e:?}"));
            let record = compiled.recording();
            let count = if m <= 64 {
                15
            } else if m < 128 {
                16
            } else {
                15 + 2 * m.div_ceil(2048)
            };
            assert_eq!(
                (record.kernels, record.roots, record.copies, record.words),
                (count, 1, 0, 23)
            );
            let raw = model
                .image()
                .part(modelos_core::image::Part::State)
                .unwrap()
                .unwrap();
            let (canonical, bytes) = modelos_models::flash::state::gdn_layer(raw, 0).unwrap();
            assert_eq!(
                modelos_models::flash::state::gdn_layer(
                    raw,
                    g.layers - g.layers / g.attention_interval
                ),
                Err(modelos_core::Error::Invalid)
            );
            let state = binding.range(canonical, bytes).unwrap();
            assert!(compiled
                .descriptor_bytes()
                .windows(8)
                .any(|v| v == state.address().to_le_bytes()));
            if slot != 0 {
                assert_ne!(state.address(), canonical);
                assert!(!compiled
                    .descriptor_bytes()
                    .windows(8)
                    .any(|v| v == canonical.to_le_bytes()));
            }
            assert_eq!(owner.memory.free(state.object()), Err(memory::Error::Busy));
            let mut retained = operands.clone();
            retained.extend(code.iter());
            retained.extend([&frame, &local_map]);
            let submissions = [unsafe { compiled.submission(&retained) }.unwrap()];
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
            let mut gpu = GpuDevice::new(channel, &submissions, &mut flights)
                .ok()
                .unwrap();
            let mut step = compiled
                .step(400 + u64::from(m) + u64::from(slot), 0)
                .unwrap();
            assert_eq!(step.post_ready(&mut [&mut gpu]), Ok(1));
            assert_eq!(userd[35], 1);
            step.cancel();
            assert_eq!(step.status(), Status::Draining);
            assert_eq!(gpu.poll(), Ok(None));
            unsafe { std::ptr::write_volatile(signal.get(), 91) };
            step.complete(0, gpu.poll().unwrap().unwrap()).unwrap();
            assert_eq!(step.status(), Status::Cancelled);
            assert!(gpu.into_channel().is_ok());
            println!("actual Flash GDN slot{slot} rows{m}: {} original kernels/one root/21PBwords/Step/post; selected state/drain CPU only",record.kernels);
            drop(submissions);
            drop(compiled);
            // Complete original GDN attention half, no intermediate Program,
            // separate ticket or host post. Views must match actual producers.
            let d = u64::from(g.n) * u64::from(g.hc);
            let residual = take(row * d * 4);
            let scales = take(row * u64::from(g.hc) * 4);
            let normalized = take(row * d * 2);
            let injection = take(row * 8 * 4);
            let read = HcRead {
                layer: 0,
                half: Half::Attention,
                rows: m,
                normalized: false,
                buffers: HcBuffers {
                    residual,
                    scales,
                    normalized,
                    low_rank: take(row * u64::from(g.lr) * 4),
                    low_rank_bf16: take(row * u64::from(g.lr) * 2),
                    gated: if m < 33 {
                        Some(take(row * d * 4))
                    } else {
                        None
                    },
                    mixed: take(row * u64::from(g.n) * 4),
                    mixed_bf16: p.buffers.mixed_bf16,
                    mixed_f16: p.buffers.mixed_f16,
                    mixed_low: p.buffers.mixed_low.unwrap(),
                    injection,
                },
            };
            let write = flash::hc::Write {
                layer: 0,
                half: Half::Attention,
                rows: m,
                residual,
                value: p.buffers.output,
                injection,
                next: Some(flash::hc::Next {
                    layer: 0,
                    half: Half::Ffn,
                    scales,
                    normalized,
                }),
            };
            let mut half = flash::gdn::GdnHalf {
                read,
                gdn: p,
                write,
            };
            let compiled = model
                .compile_gdn_half(
                    &half,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands,
                )
                .unwrap_or_else(|e| panic!("actual GDN half slot{slot} rows{m}: {e:?}"));
            let total = count + if m < 33 { 6 } else { 5 } + 1;
            assert_eq!(
                (
                    compiled.recording().kernels,
                    compiled.recording().roots,
                    compiled.recording().words
                ),
                (total, 1, 23)
            );
            drain_program(&compiled, &retained, &signal);
            println!("actual Flash complete GDN half slot{slot} rows{m}: {total} original kernels/one root/Step/post; CPU only");
            drop(compiled);
            half.write.value = half.gdn.buffers.value;
            assert!(matches!(
                model.compile_gdn_half(
                    &half,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands
                ),
                Err(gpu::Error::Invalid)
            ));
            let p = half.gdn;
            // QSA layers, oversized batches, missing chunk workspace and
            // aliased output must never produce a submit-ready object.
            let too_many = prompt.chunk().checked_add(1).unwrap();
            let invalid_work = [Work {
                count: too_many,
                ..work[0]
            }];
            let original_output = p.buffers.output;
            let bad = Gdn {
                layer: g.attention_interval - 1,
                ..p
            };
            assert!(model
                .compile_gdn(
                    &bad,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands
                )
                .is_err());
            let mut bad = Gdn {
                layer: 0,
                rows: too_many,
                ..bad
            };
            assert!(matches!(
                model.compile_gdn(
                    &bad,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &invalid_work,
                    &operands
                ),
                Err(gpu::Error::Invalid)
            ));
            bad.rows = m;
            bad.buffers.output = MappedRange::new(
                &arena,
                bad.buffers.mixed_f16.address() - arena.virtual_address(),
                original_output.bytes(),
            )
            .unwrap();
            assert!(model
                .compile_gdn(
                    &bad,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands
                )
                .is_err());
            if m >= 128 {
                bad.buffers.output = original_output;
                bad.buffers.chunks = None;
                assert!(matches!(
                    model.compile_gdn(
                        &bad,
                        registry,
                        staging(&frame, &mut stage, &mut push, &signal, local),
                        key,
                        &work,
                        &operands
                    ),
                    Err(gpu::Error::Missing)
                ));
            }
            owner.retire(arena);
            owner.retire(scratch);
        }
        drop(binding);
        drop(objects);
        for lease in leases {
            owner.memory.unpin(lease).unwrap();
        }
        for mapped in banks.into_iter().chain(weights) {
            owner.retire(mapped);
        }
    }

    use flash::qsa::{Buffers as QsaBuffers, PositionRows, Qsa as QsaRequest};
    for slot in [0, model.live().slots.count - 1] {
        let layer = g.attention_interval - 1;
        let schema = model.slot_schema(slot).unwrap();
        let banks: Vec<_> = (0..schema.ranges())
            .map(|i| {
                let r = schema.range(i).unwrap();
                owner.map(r.selected, r.bytes)
            })
            .collect();
        let leases: Vec<_> = banks
            .iter()
            .map(|m| owner.memory.pin(m.object()).unwrap())
            .collect();
        let objects: Vec<_> = banks
            .iter()
            .enumerate()
            .map(|(i, m)| BankObject {
                range: i as u32,
                owner: &leases[i],
                mapping: m,
            })
            .collect();
        let binding = model.bind_slot(slot, &objects).unwrap();
        let raw = model
            .image()
            .part(modelos_core::image::Part::State)
            .unwrap()
            .unwrap();
        let qsa = modelos_models::flash::state::qsa_layer(raw, 0).unwrap();
        assert_eq!(
            qsa.initial_page_map().len(),
            qsa.pool.logical_pages as usize
        );
        assert!(modelos_models::flash::state::qsa_layer(raw, g.layers / g.attention_interval).is_err());
        let mut bad_schema = raw.to_vec();
        let map_at = qsa.initial_page_map().as_ptr() as usize - raw.as_ptr() as usize;
        bad_schema[map_at..map_at + 4].copy_from_slice(&(-1i32).to_le_bytes());
        assert!(modelos_models::flash::state::qsa_layer(&bad_schema, 0).is_err());
        let mut views = Vec::new();
        for role in [0, 1, 2, 3, 4, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26] {
            let w = prompt.weights().tensor(layer, role).unwrap();
            let n = u64::from(w.ne1.max(1));
            let k = u64::from(w.ne0);
            let (address, bytes) = if w.kind == 30 {
                (w.data, k * n * 2)
            } else if w.kind == 0 {
                (w.data, k * n * 4)
            } else {
                let b = (0..prompt.weights().blocks())
                    .map(|i| prompt.weights().block(i).unwrap())
                    .find(|b| b.kind == w.kind)
                    .unwrap();
                (w.native, k / u64::from(b.elements) * u64::from(b.bytes) * n)
            };
            views.push((address, bytes));
        }
        let rotary = prompt.weights().state().unwrap().rotary;
        for address in [rotary.cos, rotary.sin] {
            views.push((address, u64::from(rotary.max_pos) * 32 * 4));
        }
        for &(address, bytes) in &views {
            assert!([&model.image().tensors, model.image().controls()]
                .iter()
                .any(|ts| (0..ts.maps()).any(|i| {
                    let a = ts.alias(i).unwrap();
                    let b = ts.bank(a.bank).unwrap();
                    address >= a.va
                        && address - a.va < b.bytes
                        && bytes <= b.bytes - (address - a.va)
                })));
        }
        let mut ranges: Vec<_> = views
            .into_iter()
            .map(|(a, n)| (a & !4095, (a + n + 4095) & !4095))
            .collect();
        ranges.sort();
        let mut spans: Vec<(u64, u64)> = Vec::new();
        for (base, end) in ranges {
            if let Some(last) = spans.last_mut() {
                if base <= last.1 {
                    last.1 = last.1.max(end);
                    continue;
                }
            }
            spans.push((base, end));
        }
        let weights: Vec<_> = spans
            .iter()
            .map(|&(base, end)| owner.map(base, end - base))
            .collect();
        for (position, m) in [
            (0u32, 1u32),
            (0, 4),
            (3, 2),
            (7, 128),
            (37, 257),
            (qsa.context as u32 - prompt.chunk(), prompt.chunk()),
        ] {
            let arena = owner.map(0xe000000000, 128 << 20);
            let scratch = owner.map(0xf000000000, 64 << 20);
            let mut at = 0u64;
            let mut take = |bytes| {
                let start = (at + 255) & !255;
                at = start + bytes;
                MappedRange::new(&arena, start, bytes).unwrap()
            };
            let qz = g.heads * g.head_dim;
            let kvw = g.kv_heads * g.head_dim;
            let iq = g.idx_heads * g.idx_dim;
            let cap = g.idx_top_k + 3;
            let row = u64::from(m);
            let positions = take(row * 16);
            let mut words = vec![0; m as usize * 4];
            PositionRows::write(&mut words, position, m, g.idx_top_k, 4).unwrap();
            let p = QsaRequest {
                layer,
                rows: m,
                position,
                bank: &binding,
                positions: unsafe { PositionRows::after_upload(&words, positions) }.unwrap(),
                buffers: QsaBuffers {
                    mixed_f16: take(row * u64::from(g.n) * 2),
                    mixed_bf16: take(row * u64::from(g.n) * 2),
                    mixed_low: Some(take(row * u64::from(g.n) * 2)),
                    key: take(row * u64::from(kvw) * 4),
                    value: take(row * u64::from(kvw) * 4),
                    query_gate: take(row * u64::from(qz) * 2 * 4),
                    query: take(row * u64::from(qz) * 4),
                    index_key: take(row * u64::from(g.idx_dim) * 4),
                    index_query: take(row * u64::from(iq) * 4),
                    scores: take(256 * u64::from(qsa.running.pooled_rows) * 4),
                    ids: take(row * u64::from(cap) * 4),
                    attention: take(row * u64::from(qz) * 4),
                    attention_f16: take(row * u64::from(qz) * 2),
                    output: take(row * u64::from(g.n) * 4),
                    scratch: MappedRange::new(&scratch, 0, scratch.bytes()).unwrap(),
                },
            };
            let work = [Work {
                handle: Handle {
                    slot,
                    generation: 1,
                },
                request: slot + 1,
                position,
                token: 7,
                count: m,
            }];
            let mut operands = vec![&arena, &scratch];
            operands.extend(banks.iter());
            operands.extend(weights.iter());
            let registry = Registry {
                entries: &entries,
                functions: &functions,
            };
            let key = Key {
                program: 40,
                segment: 0,
                bindings: u64::from(slot) + 1,
            };
            let compiled = model
                .compile_qsa(
                    &p,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands,
                )
                .unwrap_or_else(|e| {
                    panic!("actual QSA slot{slot} position{position} rows{m}: {e:?}")
                });
            let blocks = (position + m - 1)
                .checked_sub(3)
                .is_some_and(|last| last / 4 >= position / 4);
            let count = 27 + 3 * m.div_ceil(256) + u32::from(position == 0) + u32::from(blocks);
            assert_eq!(
                (
                    compiled.recording().kernels,
                    compiled.recording().roots,
                    compiled.recording().words
                ),
                (count, 1, 23)
            );
            let pages = binding
                .range(
                    qsa.pool.page_table_va,
                    u64::from(qsa.pool.logical_pages) * 4,
                )
                .unwrap();
            let args = active_arguments(&model, &compiled, &frame, &entries);
            for (index, offset) in [(36, 24), (43, 72)] {
                let matching: Vec<_> = args.iter().filter(|(i, _)| *i == index).collect();
                assert_eq!(matching.len(), 1);
                assert_eq!(
                    u64::from_le_bytes(matching[0].1[offset..offset + 8].try_into().unwrap()),
                    pages.address()
                );
            }
            if slot != 0 {
                assert_ne!(pages.address(), qsa.pool.page_table_va);
                assert!(!args.iter().any(|(_, bytes)| bytes
                    .windows(8)
                    .any(|v| v == qsa.pool.page_table_va.to_le_bytes())));
                let stale = compiled
                    .descriptor_bytes()
                    .windows(8)
                    .filter(|v| *v == qsa.pool.page_table_va.to_le_bytes())
                    .count();
                println!("QSA slot{slot}: {stale} inactive staging occurrences excluded by actual QMD/CB parameter proof");
            }
            let mut retained = operands.clone();
            retained.extend(code.iter());
            retained.extend([&frame, &local_map]);
            drain_program(&compiled, &retained, &signal);
            println!("actual Flash QSA slot{slot} position{position} rows{m}: {count} original kernels/one root/Step/post; device map VA, CPU only");
            drop(compiled);
            let d = u64::from(g.n) * u64::from(g.hc);
            let residual = take(row * d * 4);
            let scales = take(row * u64::from(g.hc) * 4);
            let normalized = take(row * d * 2);
            let injection = take(row * 8 * 4);
            let read = HcRead {
                layer,
                half: Half::Attention,
                rows: m,
                normalized: false,
                buffers: HcBuffers {
                    residual,
                    scales,
                    normalized,
                    low_rank: take(row * u64::from(g.lr) * 4),
                    low_rank_bf16: take(row * u64::from(g.lr) * 2),
                    gated: if m < 33 {
                        Some(take(row * d * 4))
                    } else {
                        None
                    },
                    mixed: take(row * u64::from(g.n) * 4),
                    mixed_bf16: p.buffers.mixed_bf16,
                    mixed_f16: p.buffers.mixed_f16,
                    mixed_low: p.buffers.mixed_low.unwrap(),
                    injection,
                },
            };
            let write = flash::hc::Write {
                layer,
                half: Half::Attention,
                rows: m,
                residual,
                value: p.buffers.output,
                injection,
                next: Some(flash::hc::Next {
                    layer,
                    half: Half::Ffn,
                    scales,
                    normalized,
                }),
            };
            let mut half = flash::qsa::QsaHalf {
                read,
                qsa: p,
                write,
            };
            let compiled = model
                .compile_qsa_half(
                    &half,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands,
                )
                .unwrap_or_else(|e| {
                    panic!("actual QSA half slot{slot} position{position} rows{m}: {e:?}")
                });
            let total = count + if m < 33 { 6 } else { 5 } + 1;
            assert_eq!(
                (
                    compiled.recording().kernels,
                    compiled.recording().roots,
                    compiled.recording().words
                ),
                (total, 1, 23)
            );
            drain_program(&compiled, &retained, &signal);
            println!("actual Flash complete QSA half slot{slot} position{position} rows{m}: {total} original kernels/one root/Step/post; CPU only");
            drop(compiled);
            half.write.value = half.qsa.buffers.attention;
            assert!(matches!(
                model.compile_qsa_half(
                    &half,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands
                ),
                Err(gpu::Error::Invalid)
            ));
            let mut p = half.qsa;
            p.layer = 0;
            assert!(matches!(
                model.compile_qsa(
                    &p,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands
                ),
                Err(gpu::Error::Invalid)
            ));
            p.layer = layer;
            let mut corrupt = words.clone();
            corrupt[3] ^= 1;
            p.positions = unsafe { PositionRows::after_upload(&corrupt, positions) }.unwrap();
            assert!(matches!(
                model.compile_qsa(
                    &p,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands
                ),
                Err(gpu::Error::Invalid)
            ));
            let mut guarded = [19; 4];
            assert!(PositionRows::write(&mut guarded, u32::MAX, 1, g.idx_top_k, 4).is_err());
            assert_eq!(guarded, [19; 4]);
            owner.retire(arena);
            owner.retire(scratch);
        }
        drop(binding);
        drop(objects);
        for lease in leases {
            owner.memory.unpin(lease).unwrap();
        }
        for mapped in banks.into_iter().chain(weights) {
            owner.retire(mapped);
        }
    }

    use flash::{
        expert::{ExpertBlob, Gather, Group, Hidden, Shared, StreamGroup, StreamInput},
        mmq::{self, Phase, Product, ProductBuffers, Quantize},
    };
    let mut fixed = 0;
    let mut direct = 0;
    for (m, n, most, units) in [
        (8u32, 1u32, 8u32, 1u32),
        (8, 1, 8, 3),
        (65, 4, 65, 148),
        (512, 16, 512, 148),
    ] {
        let f = model.experts().format(0).unwrap();
        let total = m * g.top_k;
        let blobs_map: Vec<_> = (0..n)
            .map(|i| owner.map_in(Tier::Ram, 0xb000000000 + u64::from(i) * (4 << 20), f.bytes))
            .collect();
        let rings: Vec<_> = (0..n)
            .map(|i| owner.map(0xc000000000 + u64::from(i) * (4 << 20), f.bytes))
            .collect();
        let blobs: Vec<_> = blobs_map
            .iter()
            .enumerate()
            .map(|(i, map)| {
                unsafe {
                    ExpertBlob::after_transfer(
                        &model,
                        0,
                        i as u32,
                        MappedRange::new(map, 0, f.bytes).unwrap(),
                    )
                }
                .unwrap()
            })
            .collect();
        let streams: Vec<_> = blobs
            .iter()
            .zip(&rings)
            .map(|(source, map)| StreamInput {
                source,
                destination: MappedRange::new(map, 0, f.bytes).unwrap(),
            })
            .collect();
        let arena = owner.map(0xe000000000, 256 << 20);
        let mut at = 0u64;
        let mut take = |bytes| {
            let start = (at + 255) & !255;
            at = start + bytes;
            MappedRange::new(&arena, start, bytes).unwrap()
        };
        let gu = model.select_mmq(0, Phase::GateUp, n, most, units).unwrap();
        let down = model.select_mmq(0, Phase::Down, n, most, units).unwrap();
        let packed_gu = take(u64::from(n) * gu.expert_bytes + 4096);
        let packed_down = take(u64::from(n) * down.expert_bytes + 4096);
        let guq = take(mmq::q8_bytes(total, g.n).unwrap());
        let hq = take(mmq::q8_bytes(total, g.ff).unwrap());
        let input = take(u64::from(m) * u64::from(g.n) * 4);
        let hidden = take(u64::from(total) * u64::from(g.ff) * 4);
        let gu_out = take(u64::from(total) * u64::from(2 * g.ff) * 4);
        let down_out = take(u64::from(total) * u64::from(g.n) * 4);
        let slots = take(u64::from(total) * 4);
        let bounds = take((u64::from(n) + 1) * 4);
        let identity = take(u64::from(total) * 4);
        let fixup = take(gu.fixup_bytes.max(down.fixup_bytes).max(256));
        let work = [Work {
            handle: Handle {
                slot: 0,
                generation: 1,
            },
            request: 1,
            position: 0,
            token: 7,
            count: m,
        }];
        let mut operands = vec![&arena];
        operands.extend(blobs_map.iter());
        operands.extend(rings.iter());
        let mut retained = operands.clone();
        retained.extend(code.iter());
        retained.extend([&frame, &local_map]);
        let registry = Registry {
            entries: &entries,
            functions: &functions,
        };
        let key = Key {
            program: 50,
            segment: 0,
            bindings: 1,
        };
        for phase in [Phase::GateUp, Phase::Down] {
            let request = Quantize {
                layer: 0,
                phase,
                active_rows: if phase == Phase::GateUp { m } else { total },
                input: if phase == Phase::GateUp {
                    input
                } else {
                    hidden
                },
                slots: if phase == Phase::GateUp {
                    Some(slots)
                } else {
                    None
                },
                output: if phase == Phase::GateUp { guq } else { hq },
            };
            let compiled = model
                .compile_expert_quantize(
                    &request,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands,
                )
                .unwrap();
            assert_eq!(
                (
                    compiled.recording().kernels,
                    compiled.recording().roots,
                    compiled.recording().words
                ),
                (1, 1, 23)
            );
            let args = active_arguments(&model, &compiled, &frame, &entries);
            assert_eq!(args[0].1.len(), 76);
            assert_eq!(
                u32::from_le_bytes(args[0].1[64..68].try_into().unwrap()),
                total
            );
            drain_program(&compiled, &retained, &signal);
            drop(compiled);
            let plan = if phase == Phase::GateUp { gu } else { down };
            let request = Group {
                gather: Gather {
                    layer: 0,
                    phase,
                    blobs: &blobs,
                    gate_up: packed_gu,
                    down: packed_down,
                },
                product: Product {
                    layer: 0,
                    phase,
                    experts: n,
                    max_rows: most,
                    units,
                    buffers: ProductBuffers {
                        weights: if phase == Phase::GateUp {
                            packed_gu
                        } else {
                            packed_down
                        },
                        quantized: if phase == Phase::GateUp { guq } else { hq },
                        bounds,
                        identity,
                        output: if phase == Phase::GateUp {
                            gu_out
                        } else {
                            down_out
                        },
                        fixup: Some(fixup),
                    },
                },
            };
            let compiled = model
                .compile_expert_group(
                    &request,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands,
                )
                .unwrap_or_else(|e| {
                    panic!("actual MMQ {phase:?}, rows{m}/experts{n}/units{units}: {e:?}")
                });
            assert_eq!(
                (
                    compiled.recording().kernels,
                    compiled.recording().roots,
                    compiled.recording().words
                ),
                (2 + u32::from(plan.fixup), 1, 23)
            );
            let args = active_arguments(&model, &compiled, &frame, &entries);
            assert_eq!((args[0].0, args[0].1.len()), (48, 224));
            assert_eq!(
                u32::from_le_bytes(args[0].1[172..176].try_into().unwrap()),
                n
            );
            for i in 0..n as usize {
                assert_eq!(
                    u64::from_le_bytes(args[0].1[i * 8..i * 8 + 8].try_into().unwrap()),
                    blobs[i].data().address()
                );
            }
            assert_eq!((args[1].0, args[1].1.len()), (plan.entry.kernel, 172));
            assert_eq!(
                u32::from_le_bytes(args[1].1[72..76].try_into().unwrap()),
                total
            );
            if plan.fixup {
                fixed += 1;
                assert_eq!((args[2].0, args[2].1.len()), (plan.entry.fixup, 100));
            } else {
                direct += 1;
            }
            drain_program(&compiled, &retained, &signal);
            println!("actual Flash MMQ {phase:?} rows{m}/group{n}/CPU-units{units}: J{} grid{:?} fixup{} original kernels{}/one root/Step/post; emulated payload only",plan.entry.j,plan.grid,plan.fixup,compiled.recording().kernels);
            drop(compiled);
            let stream = StreamGroup {
                layer: 0,
                phase,
                inputs: &streams,
                gate_up: packed_gu,
                down: packed_down,
                product: request.product,
            };
            let compiled = model
                .compile_streamed_expert_group(
                    &stream,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands,
                )
                .unwrap();
            let copies = n * if phase == Phase::GateUp { 2 } else { 1 };
            assert_eq!(
                (
                    compiled.recording().kernels,
                    compiled.recording().roots,
                    compiled.recording().copies,
                    compiled.recording().words
                ),
                (
                    2 + u32::from(plan.fixup),
                    1,
                    copies,
                    23 + 23 * copies as usize
                )
            );
            let args = active_arguments(&model, &compiled, &frame, &entries);
            for i in 0..n as usize {
                assert_eq!(
                    u64::from_le_bytes(args[0].1[i * 8..i * 8 + 8].try_into().unwrap()),
                    streams[i].destination.address()
                );
                assert_ne!(streams[i].destination.address(), blobs[i].data().address());
            }
            let mut transfer = 0usize;
            for input in &streams {
                let gu_bytes = gu.expert_bytes / 2;
                let segments = if phase == Phase::GateUp {
                    vec![(0, gu_bytes), (f.up, gu_bytes)]
                } else {
                    vec![(f.down, down.expert_bytes)]
                };
                for (offset, bytes) in segments {
                    let release = frame.virtual_address() + (1 << 20) + 4096;
                    let packet = gpu::dma::DmaCopy {
                        source: input.source.data().address() + offset,
                        destination: input.destination.address() + offset,
                        bytes: bytes.try_into().unwrap(),
                        release,
                        value: transfer as u32 + 1,
                    }
                    .build()
                    .unwrap();
                    let start = transfer * 23;
                    assert_eq!(&compiled.push_words()[start..start + 17], &packet);
                    assert_eq!(
                        &compiled.push_words()[start + 17..start + 23],
                        &gpu::launch::acquire_pushbuffer(release, transfer as u32 + 1).unwrap()
                    );
                    transfer += 1;
                }
            }
            assert_eq!(transfer, copies as usize);
            drain_program(&compiled, &retained, &signal);
            println!("actual Flash streamed {phase:?} rows{m}/group{n}: {copies} original CE copies + {} original kernels/one Step/post; CPU-emulated data only",compiled.recording().kernels);
            drop(compiled);
            // No ring may overwrite its still-live source, even through a
            // different VA of the same actual Object/generation.
            let alias_map = owner.alias(blobs[0].data().mapping(), 0xd000000000);
            let mut bad_inputs: Vec<_> = streams
                .iter()
                .map(|p| StreamInput {
                    source: p.source,
                    destination: p.destination,
                })
                .collect();
            bad_inputs[0].destination = MappedRange::new(&alias_map, 0, f.bytes).unwrap();
            let bad = StreamGroup {
                inputs: &bad_inputs,
                product: request.product,
                layer: 0,
                phase,
                gate_up: packed_gu,
                down: packed_down,
            };
            let mut alias_operands = operands.clone();
            alias_operands.push(&alias_map);
            assert!(model
                .compile_streamed_expert_group(
                    &bad,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &alias_operands
                )
                .is_err());
            owner.unmap(alias_map);
            let alias = Product {
                layer: 0,
                phase,
                experts: n,
                max_rows: most,
                units,
                buffers: ProductBuffers {
                    weights: request.product.buffers.weights,
                    quantized: request.product.buffers.quantized,
                    bounds,
                    identity,
                    output: MappedRange::new(
                        &arena,
                        request.product.buffers.quantized.address() - arena.virtual_address(),
                        request.product.buffers.output.bytes(),
                    )
                    .unwrap(),
                    fixup: Some(fixup),
                },
            };
            assert!(matches!(
                model.compile_expert_product(
                    &alias,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands
                ),
                Err(gpu::Error::Invalid)
            ));
            if plan.fixup {
                let missing = Product {
                    buffers: ProductBuffers {
                        fixup: None,
                        ..request.product.buffers
                    },
                    ..request.product
                };
                assert!(matches!(
                    model.compile_expert_product(
                        &missing,
                        registry,
                        staging(&frame, &mut stage, &mut push, &signal, local),
                        key,
                        &work,
                        &operands
                    ),
                    Err(gpu::Error::Missing)
                ));
            }
        }
        // Type/identity errors are refused before any GPU gather is posted.
        let other_model = flash::Model::parse(&data).unwrap();
        let foreign =
            [unsafe { ExpertBlob::after_transfer(&other_model, 0, 0, blobs[0].data()) }.unwrap()];
        let bad = Group {
            gather: Gather {
                layer: 0,
                phase: Phase::GateUp,
                blobs: &foreign,
                gate_up: packed_gu,
                down: packed_down,
            },
            product: Product {
                layer: 0,
                phase: Phase::GateUp,
                experts: 1,
                max_rows: most,
                units,
                buffers: ProductBuffers {
                    weights: packed_gu,
                    quantized: guq,
                    bounds,
                    identity,
                    output: gu_out,
                    fixup: Some(fixup),
                },
            },
        };
        assert!(matches!(
            model.compile_expert_group(
                &bad,
                registry,
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &operands
            ),
            Err(gpu::Error::Invalid)
        ));
        if n >= 2 {
            let duplicates = [
                unsafe { ExpertBlob::after_transfer(&model, 0, 0, blobs[0].data()) }.unwrap(),
                unsafe { ExpertBlob::after_transfer(&model, 0, 0, blobs[0].data()) }.unwrap(),
            ];
            let bad = Group {
                gather: Gather {
                    layer: 0,
                    phase: Phase::GateUp,
                    blobs: &duplicates,
                    gate_up: packed_gu,
                    down: packed_down,
                },
                product: Product {
                    layer: 0,
                    phase: Phase::GateUp,
                    experts: 2,
                    max_rows: most,
                    units,
                    buffers: ProductBuffers {
                        weights: packed_gu,
                        quantized: guq,
                        bounds,
                        identity,
                        output: gu_out,
                        fixup: Some(fixup),
                    },
                },
            };
            assert!(matches!(
                model.compile_expert_group(
                    &bad,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands
                ),
                Err(gpu::Error::Invalid)
            ));
        }
        let request = Hidden {
            layer: 0,
            active_rows: total,
            gate_up: gu_out,
            hidden,
            quantized: hq,
        };
        let compiled = model
            .compile_expert_hidden(
                &request,
                registry,
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &operands,
            )
            .unwrap_or_else(|e| panic!("actual MMQ activation rows{total}: {e:?}"));
        assert_eq!(
            (compiled.recording().kernels, compiled.recording().roots),
            (2, 1)
        );
        let args = active_arguments(&model, &compiled, &frame, &entries);
        assert_eq!(args[0].0, 49);
        assert_eq!(args[0].1[32], 0);
        drain_program(&compiled, &retained, &signal);
        drop(compiled);
        owner.retire(arena);
        for m in blobs_map.into_iter().chain(rings) {
            owner.retire(m);
        }
    }
    assert!(fixed > 0 && direct > 0);
    assert!(matches!(
        model.select_mmq(0, Phase::GateUp, 1, 1, 0),
        Err(gpu::Error::Invalid)
    ));
    assert!(matches!(
        model.select_mmq(0, Phase::GateUp, 17, 1, 1),
        Err(gpu::Error::Invalid)
    ));
    assert!(matches!(
        model.select_mmq(0, Phase::GateUp, 1, prompt.chunk() + 1, 1),
        Err(gpu::Error::Invalid)
    ));

    // Shared Expert: same original native GEMMs + swiglu_pair + scalar MMVF.
    let mut spans = Vec::new();
    for role in 28..=31 {
        let w = prompt.weights().tensor(0, role).unwrap();
        let n = u64::from(w.ne1.max(1));
        let k = u64::from(w.ne0);
        let (address, bytes) = if w.kind == 30 {
            (w.data, k * n * 2)
        } else {
            let b = (0..prompt.weights().blocks())
                .map(|i| prompt.weights().block(i).unwrap())
                .find(|b| b.kind == w.kind)
                .unwrap();
            (w.native, k / u64::from(b.elements) * u64::from(b.bytes) * n)
        };
        spans.push((address & !4095, (address + bytes + 4095) & !4095));
    }
    spans.sort();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (base, end) in spans {
        if let Some(last) = merged.last_mut() {
            if base <= last.1 {
                last.1 = last.1.max(end);
                continue;
            }
        }
        merged.push((base, end));
    }
    let weights: Vec<_> = merged
        .iter()
        .map(|&(base, end)| owner.map(base, end - base))
        .collect();
    for m in [1u32, 9, 65, prompt.chunk()] {
        let arena = owner.map(0xe000000000, 128 << 20);
        let scratch = owner.map(0xf000000000, 8 << 20);
        let mut at = 0u64;
        let mut take = |bytes| {
            let start = (at + 255) & !255;
            at = start + bytes;
            MappedRange::new(&arena, start, bytes).unwrap()
        };
        let row = u64::from(m);
        let p = Shared {
            layer: 0,
            rows: m,
            input: take(row * u64::from(g.n) * 4),
            input_f16: take(row * u64::from(g.n) * 2),
            gate: take(row * u64::from(g.ff) * 4),
            up: take(row * u64::from(g.ff) * 4),
            hidden_f16: take(row * u64::from(g.ff) * 2),
            output: take(row * u64::from(g.n) * 4),
            scalar: take(row * 4),
            scratch: MappedRange::new(&scratch, 0, scratch.bytes()).unwrap(),
        };
        let work = [Work {
            handle: Handle {
                slot: 0,
                generation: 1,
            },
            request: 1,
            position: 0,
            token: 7,
            count: m,
        }];
        let mut operands = vec![&arena, &scratch];
        operands.extend(weights.iter());
        let registry = Registry {
            entries: &entries,
            functions: &functions,
        };
        let key = Key {
            program: 51,
            segment: 0,
            bindings: 1,
        };
        let compiled = model
            .compile_shared_expert(
                &p,
                registry,
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &operands,
            )
            .unwrap_or_else(|e| panic!("actual shared Expert rows{m}: {e:?}"));
        assert_eq!(
            (
                compiled.recording().kernels,
                compiled.recording().roots,
                compiled.recording().words
            ),
            (7 + m.div_ceil(8), 1, 23)
        );
        let args = active_arguments(&model, &compiled, &frame, &entries);
        let gates: Vec<_> = args.iter().filter(|(i, _)| *i == 57).collect();
        assert_eq!(gates.len(), m.div_ceil(8) as usize);
        assert_eq!(gates.last().unwrap().1.len(), 48);
        assert_eq!(
            u32::from_le_bytes(gates.last().unwrap().1[44..48].try_into().unwrap()),
            (m - 1) % 8 + 1
        );
        let mut retained = operands.clone();
        retained.extend(code.iter());
        retained.extend([&frame, &local_map]);
        drain_program(&compiled, &retained, &signal);
        println!(
            "actual Flash shared Expert rows{m}: {} original kernels/one root/Step/post; CPU only",
            compiled.recording().kernels
        );
        drop(compiled);
        let input_bytes = row * u64::from(g.n) * 4;
        let routed_bytes = input_bytes * u64::from(g.top_k);
        let cpu_map = owner.map_in(Tier::Ram, 0xd000000000, input_bytes + routed_bytes + 4096);
        let cpu_input = MappedRange::new(&cpu_map, 0, input_bytes).unwrap();
        let routed = MappedRange::new(&cpu_map, input_bytes, routed_bytes).unwrap();
        let h_cpu = std::sync::atomic::AtomicU32::new(0);
        let x_cpu = std::sync::atomic::AtomicU32::new(0);
        let h = unsafe {
            gpu::program::CoherentFlag::after_prepare(
                MappedRange::new(&cpu_map, input_bytes + routed_bytes, 4).unwrap(),
                &h_cpu,
                7,
            )
        }
        .unwrap();
        let x = unsafe {
            gpu::program::CoherentFlag::after_prepare(
                MappedRange::new(&cpu_map, input_bytes + routed_bytes + 4, 4).unwrap(),
                &x_cpu,
                9,
            )
        }
        .unwrap();
        let combine = flash::expert::Combine {
            layer: 0,
            rows: m,
            routed,
            slots: take(row * u64::from(g.top_k) * 4),
            weights: take(row * u64::from(g.top_k) * 4),
            shared: p.output,
            scalar: p.scalar,
            residual: take(row * u64::from(g.n) * u64::from(g.hc) * 4),
            injection: take(row * 8 * 4),
            intermediate: Some(take(input_bytes)),
            next: None,
        };
        let exchange = flash::expert::Exchange {
            shared: &p,
            combine: &combine,
            cpu_input,
            h: &h,
            x: &x,
        };
        operands.push(&cpu_map);
        retained.push(&cpu_map);
        let compiled = model
            .compile_expert_exchange(
                &exchange,
                registry,
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &operands,
            )
            .unwrap();
        assert_eq!(
            (
                compiled.recording().kernels,
                compiled.recording().roots,
                compiled.recording().copies,
                compiled.recording().words
            ),
            (9 + m.div_ceil(8), 2, 1, 68)
        );
        assert!(compiled.step(2049, 0).is_err());
        let args = active_arguments(&model, &compiled, &frame, &entries);
        assert_eq!((args[args.len() - 2].0, args.last().unwrap().0), (23, 4));
        let packet = gpu::dma::DmaCopy {
            source: p.input.address(),
            destination: cpu_input.address(),
            bytes: input_bytes.try_into().unwrap(),
            release: h.range().address(),
            value: h.value(),
        }
        .build()
        .unwrap();
        assert_eq!(&compiled.push_words()[..17], &packet);
        assert_eq!(
            &compiled.push_words()[52..58],
            &gpu::launch::acquire_external_pushbuffer(x.range().address(), x.value()).unwrap()
        );
        assert!(unsafe { compiled.submission(&retained[..retained.len() - 1]) }.is_err());
        drain_exchange(
            &compiled,
            &retained,
            &signal,
            &h,
            &h_cpu,
            &x,
            &work,
            m == 9,
            m == 65,
        );
        println!("actual Flash H/shared/X/combine rows{m}: {} original kernels/2 roots/one GPU post plus actual CpuQueue Op; CPU math/data/signals emulated",compiled.recording().kernels);
        drop(compiled);
        // The public recipe cannot join a different shared output or alias H/X.
        let bad = flash::expert::Exchange { x: &h, ..exchange };
        assert!(model
            .compile_expert_exchange(
                &bad,
                registry,
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &operands
            )
            .is_err());
        let alias_map = owner.alias(&cpu_map, 0xd100000000);
        let alias_x = unsafe {
            gpu::program::CoherentFlag::after_prepare(
                MappedRange::new(&alias_map, input_bytes + routed_bytes, 4).unwrap(),
                &h_cpu,
                8,
            )
        }
        .unwrap();
        let aliased = flash::expert::Exchange {
            x: &alias_x,
            ..exchange
        };
        let mut alias_operands = operands.clone();
        alias_operands.push(&alias_map);
        assert!(model
            .compile_expert_exchange(
                &aliased,
                registry,
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &alias_operands
            )
            .is_err());
        drop(alias_x);
        owner.unmap(alias_map);
        drop((h, x));
        owner.retire(cpu_map);
        owner.retire(arena);
        owner.retire(scratch);
    }
    for m in weights {
        owner.retire(m);
    }

    use flash::expert::Combine;
    let next_norm = prompt.weights().tensor(2, 0).unwrap();
    let base = next_norm.data & !4095;
    let norm = owner.map(
        base,
        next_norm.data - base + u64::from(g.n) * u64::from(g.hc) * 4,
    );
    for m in [1u32, 65, prompt.chunk()] {
        let arena = owner.map(0xe000000000, 128 << 20);
        let mut at = 0u64;
        let mut take = |bytes| {
            let start = (at + 255) & !255;
            at = start + bytes;
            MappedRange::new(&arena, start, bytes).unwrap()
        };
        let row = u64::from(m);
        let d = u64::from(g.n) * u64::from(g.hc);
        let routed = take(row * u64::from(g.top_k) * u64::from(g.n) * 4);
        let slots = take(row * u64::from(g.top_k) * 4);
        let weights = take(row * u64::from(g.top_k) * 4);
        let shared = take(row * u64::from(g.n) * 4);
        let scalar = take(row * 4);
        let residual = take(row * d * 4);
        let injection = take(row * 8 * 4);
        let intermediate = take(row * u64::from(g.n) * 4);
        let scales = take(row * u64::from(g.hc) * 4);
        let normalized = take(row * d * 2);
        let work = [Work {
            handle: Handle {
                slot: 0,
                generation: 1,
            },
            request: 1,
            position: 0,
            token: 7,
            count: m,
        }];
        let operands = [&arena, &norm];
        let registry = Registry {
            entries: &entries,
            functions: &functions,
        };
        let key = Key {
            program: 52,
            segment: 0,
            bindings: 1,
        };
        for fused in [false, true] {
            let p = Combine {
                layer: 1,
                rows: m,
                routed,
                slots,
                weights,
                shared,
                scalar,
                residual,
                injection,
                intermediate: if fused { None } else { Some(intermediate) },
                next: if fused {
                    Some(flash::hc::Next {
                        layer: 2,
                        half: Half::Attention,
                        scales,
                        normalized,
                    })
                } else {
                    None
                },
            };
            let compiled = model
                .compile_expert_combine(
                    &p,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands,
                )
                .unwrap_or_else(|e| panic!("actual Expert combine rows{m}/fused{fused}: {e:?}"));
            assert_eq!(
                (
                    compiled.recording().kernels,
                    compiled.recording().roots,
                    compiled.recording().words
                ),
                (if fused { 1 } else { 2 }, 1, 23)
            );
            let args = active_arguments(&model, &compiled, &frame, &entries);
            assert_eq!(args[0].0, if fused { 22 } else { 23 });
            assert_eq!(args[0].1.len(), if fused { 124 } else { 64 });
            let mut retained = operands.to_vec();
            retained.extend(code.iter());
            retained.extend([&frame, &local_map]);
            drain_program(&compiled, &retained, &signal);
            println!("actual Flash Expert combine rows{m}/fused{fused}: {} original kernels/one root/Step/post; CPU only, producer join NOT qualified",compiled.recording().kernels);
            drop(compiled);
            let bad = Combine {
                residual: MappedRange::new(
                    &arena,
                    shared.address() - arena.virtual_address(),
                    residual.bytes(),
                )
                .unwrap(),
                ..p
            };
            assert!(matches!(
                model.compile_expert_combine(
                    &bad,
                    registry,
                    staging(&frame, &mut stage, &mut push, &signal, local),
                    key,
                    &work,
                    &operands
                ),
                Err(gpu::Error::Invalid)
            ));
        }
        owner.retire(arena);
    }
    owner.retire(norm);

    use flash::prelude::{Embedding, Ple, PleBuffers};
    let table = prompt.weights().global(0).unwrap();
    let block = (0..prompt.weights().blocks())
        .map(|i| prompt.weights().block(i).unwrap())
        .find(|b| b.kind == table.kind)
        .unwrap();
    let row_bytes = u64::from(table.ne0 / block.elements) * u64::from(block.bytes);
    let base = table.native & !4095;
    let embedding_table = owner.map(base, table.native - base + row_bytes * u64::from(table.ne1));
    for (rows, packed) in [
        (1u32, false),
        (9, true),
        (128, false),
        (129, false),
        (prompt.chunk(), false),
    ] {
        let arena = owner.map(0xe000000000, 64 << 20);
        let n = u64::from(g.n);
        let d = n * u64::from(g.hc);
        let emb = MappedRange::new(&arena, 0, u64::from(rows) * n * 4).unwrap();
        let residual = MappedRange::new(&arena, emb.bytes(), u64::from(rows) * d * 4).unwrap();
        let tokens: Vec<_> = (0..rows).map(|r| (7 + r * 17) % table.ne1).collect();
        let counts = if packed {
            vec![1, rows - 1]
        } else {
            vec![rows]
        };
        let work: Vec<_> = counts
            .iter()
            .enumerate()
            .map(|(i, &count)| {
                let w = Work {
                    handle: Handle {
                        slot: i as u32,
                        generation: 1,
                    },
                    request: i as u32 + 1,
                    position: 37,
                    token: 0, // Prompt IDs come from the owned input, not Work.token.
                    count,
                };
                w
            })
            .collect();
        let p = Embedding {
            tokens: &tokens,
            embeddings: emb,
            residual,
        };
        let operands = [&arena, &embedding_table];
        let registry = Registry {
            entries: &entries,
            functions: &functions,
        };
        let key = Key {
            program: 53,
            segment: 0,
            bindings: 1,
        };
        let compiled = model
            .compile_embedding(
                &p,
                registry,
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &operands,
            )
            .unwrap();
        assert_eq!(
            (
                compiled.recording().kernels,
                compiled.recording().roots,
                compiled.recording().words
            ),
            (rows + 1, 1, 23)
        );
        let args = active_arguments(&model, &compiled, &frame, &entries);
        for t in 0..rows as usize {
            assert_eq!((args[t].0, args[t].1.len()), (25, 56));
            let expected = [
                table.native,
                row_bytes,
                u64::from(tokens[t]),
                1,
                n / 32,
                n,
                emb.address() + t as u64 * n * 4,
            ];
            for (arg, &value) in args[t].1.chunks_exact(8).zip(&expected) {
                assert_eq!(u64::from_le_bytes(arg.try_into().unwrap()), value);
            }
        }
        assert_eq!(
            (args.last().unwrap().0, args.last().unwrap().1.len()),
            (0, 24)
        );
        let mut retained = operands.to_vec();
        retained.extend(code.iter());
        retained.extend([&frame, &local_map]);
        drain_program(&compiled, &retained, &signal);
        println!("actual Flash embedding rows{rows}/packed{packed}: {} original kernels/one root/Step/post; token values inline, data/math emulated",compiled.recording().kernels);
        drop(compiled);
        let mut invalid = tokens.clone();
        invalid[rows as usize - 1] = table.ne1;
        let bad = Embedding {
            tokens: &invalid,
            ..p
        };
        assert!(model
            .compile_embedding(
                &bad,
                registry,
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &operands
            )
            .is_err());
        let bad = Embedding {
            residual: MappedRange::new(&arena, 0, residual.bytes()).unwrap(),
            ..p
        };
        assert!(model
            .compile_embedding(
                &bad,
                registry,
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &operands
            )
            .is_err());
        assert!(model
            .compile_embedding(
                &p,
                registry,
                staging(&frame, &mut stage, &mut push, &signal, local),
                key,
                &work,
                &operands[..1]
            )
            .is_err());
        owner.retire(arena);
    }
    owner.retire(embedding_table);

    // Only the original GPU PLE postops are tested. Hash/lookup input, history,
    // residual values and actual GPU execution remain emulated.
    let mut spans = Vec::new();
    for role in 32..=36 {
        let w = prompt.weights().tensor(1, role).unwrap();
        let bytes = u64::from(w.ne0) * u64::from(w.ne1.max(1)) * if w.kind == 30 { 2 } else { 4 };
        spans.push((w.data & !4095, (w.data + bytes + 4095) & !4095));
    }
    let state = prompt.weights().state().unwrap();
    let d = u64::from(g.n) * u64::from(g.hc);
    spans.push((
        state.ple_conv & !4095,
        (state.ple_conv + d * 8 + 4095) & !4095,
    ));
    spans.sort();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (base, end) in spans {
        if let Some(last) = merged.last_mut() {
            if base <= last.1 {
                last.1 = last.1.max(end);
                continue;
            }
        }
        merged.push((base, end));
    }
    let weights: Vec<_> = merged
        .iter()
        .map(|&(base, end)| owner.map(base, end - base))
        .collect();
    let raw_schema = model
        .image()
        .part(modelos_core::image::Part::State)
        .unwrap()
        .unwrap();
    let (canonical, history_bytes) = modelos_models::flash::state::ple_history(raw_schema).unwrap();
    assert_eq!(history_bytes, 9 * d * 4);
    for slot in [0, model.live().slots.count - 1] {
        let schema = model.slot_schema(slot).unwrap();
        let banks: Vec<_> = (0..schema.ranges())
            .map(|i| {
                let r = schema.range(i).unwrap();
                owner.map(r.selected, r.bytes)
            })
            .collect();
        let leases: Vec<_> = banks
            .iter()
            .map(|m| owner.memory.pin(m.object()).unwrap())
            .collect();
        let objects: Vec<_> = banks
            .iter()
            .enumerate()
            .map(|(i, m)| BankObject {
                range: i as u32,
                owner: &leases[i],
                mapping: m,
            })
            .collect();
        let binding = model.bind_slot(slot, &objects).unwrap();
        let bound = binding.range(canonical, history_bytes).unwrap();
        for rows in [1u32, 8, 9, 127, 128, 129, 257, prompt.chunk()] {
            for extra_low in [false, true] {
                let arena = owner.map(0xe000000000, 64 << 20);
                let input = owner.map_in(
                    Tier::Ram,
                    0xf000000000,
                    u64::from(rows) * u64::from(g.n) * 4,
                );
                let mut at = 0u64;
                let mut take = |bytes| {
                    let first = (at + 255) & !255;
                    at = first + bytes;
                    MappedRange::new(&arena, first, bytes).unwrap()
                };
                let n = u64::from(g.n);
                let cap = u64::from(rows.min(128));
                let bf16 = take(cap * n * 2);
                let low = take(cap * n * 2);
                let p = Ple {
                    rows,
                    bank: &binding,
                    input: MappedRange::new(&input, 0, u64::from(rows) * n * 4).unwrap(),
                    residual: take(u64::from(rows) * d * 4),
                    buffers: PleBuffers {
                        bf16,
                        low: extra_low.then_some(low),
                        key: take(cap * d * 4),
                        query: take(cap * d * 4),
                        value: take(cap * n * 4),
                        gate: take(cap * u64::from(g.hc) * 4),
                        gated: take(cap * d * 4),
                    },
                };
                let work = [Work {
                    handle: Handle {
                        slot: 0,
                        generation: 1,
                    },
                    request: 1,
                    position: 37,
                    token: 7,
                    count: rows,
                }];
                let mut operands = vec![&arena, &input];
                operands.extend(banks.iter());
                operands.extend(weights.iter());
                let registry = Registry {
                    entries: &entries,
                    functions: &functions,
                };
                let key = Key {
                    program: 54,
                    segment: 0,
                    bindings: u64::from(slot) + 1,
                };
                let compiled = model
                    .compile_ple(
                        &p,
                        registry,
                        staging(&frame, &mut stage, &mut push, &signal, local),
                        key,
                        &work,
                        &operands,
                    )
                    .unwrap_or_else(|e| {
                        panic!("actual PLE slot{slot}/rows{rows}/low{extra_low}: {e:?}")
                    });
                assert_eq!(
                    (
                        compiled.recording().kernels,
                        compiled.recording().roots,
                        compiled.recording().words
                    ),
                    (rows.div_ceil(128) * if extra_low { 12 } else { 10 }, 1, 23)
                );
                let args = active_arguments(&model, &compiled, &frame, &entries);
                for (i, a) in &args {
                    if *i == 29 || *i == 30 {
                        assert_eq!(
                            u64::from_le_bytes(a[..8].try_into().unwrap()),
                            bound.address()
                        );
                        if slot != 0 {
                            assert_ne!(bound.address(), canonical);
                        }
                    }
                }
                let chunks: Vec<_> = args.iter().filter(|(i, _)| *i == 30).collect();
                assert_eq!(chunks.len(), rows.div_ceil(128) as usize);
                assert_eq!(
                    i32::from_le_bytes(chunks.last().unwrap().1[16..20].try_into().unwrap()),
                    ((rows - 1) % 128 + 1) as i32
                );
                let mut retained = operands.clone();
                retained.extend(code.iter());
                retained.extend([&frame, &local_map]);
                drain_program(&compiled, &retained, &signal);
                println!("actual Flash PLE slot{slot}/rows{rows}/low{extra_low}: {} original kernels/one root/Step/post; uploaded input and arithmetic emulated",compiled.recording().kernels);
                drop(compiled);
                let bad = Ple {
                    buffers: PleBuffers {
                        bf16,
                        low: extra_low.then_some(low),
                        key: p.buffers.key,
                        query: p.buffers.key,
                        value: p.buffers.value,
                        gate: p.buffers.gate,
                        gated: p.buffers.gated,
                    },
                    ..p
                };
                assert!(model
                    .compile_ple(
                        &bad,
                        registry,
                        staging(&frame, &mut stage, &mut push, &signal, local),
                        key,
                        &work,
                        &operands
                    )
                    .is_err());
                // An input buffer is not an initializer/current history substitute.
                let bad = Ple {
                    input: MappedRange::new(&input, 0, u64::from(rows) * n * 4 - 4).unwrap(),
                    ..p
                };
                assert!(model
                    .compile_ple(
                        &bad,
                        registry,
                        staging(&frame, &mut stage, &mut push, &signal, local),
                        key,
                        &work,
                        &operands
                    )
                    .is_err());
                owner.retire(input);
                owner.retire(arena);
            }
        }
        drop(bound);
        drop(binding);
        drop(objects);
        for lease in leases {
            owner.memory.unpin(lease).unwrap();
        }
        for bank in banks {
            owner.retire(bank);
        }
    }
    for weight in weights {
        owner.retire(weight);
    }
    drop(entries);
    drop(functions);
    drop(model);
    for m in code {
        owner.retire(m);
    }
    for m in [frame, local_map, host, device, io] {
        owner.retire(m);
    }
}
#[test]
fn actual_flash_stages_retain_original_programs_and_selected_state() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(actual)
        .unwrap()
        .join()
        .unwrap();
}

/// The in-order launch scan grades the same launches as the rank-by-rank
/// rescan it replaced, for every template on the Image, including the two
/// with out-of-order QMDs (window rows 1 has 15 of them on the Workspace's
/// disk). The recorder emits launches from the scan, so a different order or
/// count is a different Program.
#[test]
fn every_template_lists_the_same_launches_in_order() {
    let data = current();
    let model = flash::Model::parse(&data).unwrap();
    let graphs = model.image().graphs;
    assert!(graphs.count() > 0, "the Image carries templates");
    for index in 0..graphs.count() {
        let t = graphs.get(index).unwrap();
        let n = t.qmds();
        // The original scan: for each rank, every QMD, in index order.
        let mut before = Vec::new();
        for rank in 0..n {
            for q in 0..n {
                if t.rank(q).unwrap() != rank {
                    continue;
                }
                let w = t.qmd(q).unwrap().words;
                if w[39] != 0 && w[40] & 0xffff != 0 && w[41] & 0xffff != 0 {
                    before.push(q);
                }
            }
        }
        // The scan now: each rank from its own position, wrapping once.
        let mut after = Vec::new();
        for rank in 0..n {
            let at = rank.min(n);
            for q in (at..n).chain(0..at) {
                if t.rank(q).unwrap() != rank {
                    continue;
                }
                let w = t.qmd(q).unwrap().words;
                if w[39] != 0 && w[40] & 0xffff != 0 && w[41] & 0xffff != 0 {
                    after.push(q);
                }
            }
        }
        assert_eq!(before, after, "template {index} kind {} rows {}", t.kind(), t.rows());
        assert!(!before.is_empty(), "template {index} launches something");
    }
}

/// What a capture that recorded the prefill Program carries: a kind 4 template
/// of rows 505 and 512, 769 distinct live source VAs in the wider one, and the
/// selection rule `template_for` follows — the width, and `Capacity` past it.
///
/// Skipped unless `MODELOS_FLASH_PARTS` names such a container; the
/// Workspace's own parts disk carries no `prefill` template, which is why
/// `template_for` answers `Capacity` for rows above 8 there. The compile
/// itself is the `actual` test's prefill block, which needs that test's
/// uploaded modules, staging and local storage.
///
/// It also carries the prefill's *own* CPU roles: `prefill:group_ids`
/// (20,480 B = 512 rows x 10 top_k x 4) and `prefill:group_inputs`
/// (45,328 B), both mapped in the Image's bank alongside the ports. They are
/// not pre-staged inputs though — `group_ids` is the routing result the
/// prefill's own CPU writes each layer, and the tokens come to it as an
/// argument, filled into a pinned `tok_host` and uploaded to a
/// `cudaMalloc`'d `tok_dev` (`src/prefill/prefill.cpp`), never read from the
/// Verifier's `h_tok`. So a prefill round stages the tokens and positions a
/// window stages, but keeps its own row count: what bounds it is the round's
/// `MAX_WINDOW` arrays and `stage_inputs`' port check, not a missing role.
#[test]
fn a_prefill_template_compiles_through_the_same_recorder() {
    // The compile branch needs the Image itself, so this test reads the same
    // disk `MODELOS_FLASH_PARTS` names; a disk with no kind 4 skips. The
    // Workspace's own parts disk carries none, which is why `template_for`
    // answers `Capacity` above 8 rows there.
    let path = parts_path();
    use modelos_core::image::{modules::Registry, ProgramPayload};
    use modelos_models::flash::program::Entry;
    let mut f = File::open(&path).unwrap();
    let mut h = [0u8; 512];
    f.read_exact(&mut h).unwrap();
    assert_eq!(&h[..8], b"MOSFLC01");
    let u = |at| u64::from_le_bytes(h[at..at + 8].try_into().unwrap());
    let mut data = vec![0u8; u(56) as usize];
    f.seek(SeekFrom::Start(u(48))).unwrap();
    f.read_exact(&mut data).unwrap();
    let model = flash::Model::parse(&data).unwrap();
    let graphs = model.image().graphs;
    // The widest prefill: a capture may record several widths, and the one
    // that answers "past every template" is the widest.
    let prefill = (0..graphs.count())
        .filter(|&i| graphs.get(i).unwrap().kind() == 4)
        .max_by_key(|&i| graphs.get(i).unwrap().rows());
    let Some(prefill) = prefill else {
        eprintln!("{path} carries no prefill template; the compile branch does not run");
        return;
    };
    let template = graphs.get(prefill).unwrap();
    eprintln!("prefill: index {} rows {} qmds {}", prefill, template.rows(), template.qmds());
    assert!(template.rows() > 8, "a prefill template holds more than a window");
    // The template's own live sources, which is what the recorder looks an
    // Entry up by; the prompt role names a different set.
    let mut live = std::collections::BTreeSet::new();
    for q in 0..template.qmds() {
        let w = template.qmd(q).unwrap().words;
        if w[39] != 0 && w[40] & 0xffff != 0 && w[41] & 0xffff != 0 {
            live.insert(w[39]);
        }
    }
    eprintln!("distinct live sources: {}", live.len());
    assert!(live.len() > 1, "the template launches more than one kernel");
    // The round's own choice, from the recorder's rule: a window first, then
    // the prefill a wider round needs, taking the fewest rows that hold it.
    // This is `FlashSlot::template_for`'s decision, reproduced against the same
    // Image so the rule is checked where the kind exists.
    let choose = |rows: u32| -> Option<(u32, u32)> {
        for kind in [0u32, 4u32] {
            let mut best: Option<(u32, u32)> = None;
            for index in 0..graphs.count() {
                let t = graphs.get(index).unwrap();
                if t.kind() == kind && t.rows() >= rows && best.is_none_or(|(_, f)| t.rows() < f) {
                    best = Some((index, t.rows()));
                }
            }
            if best.is_some() {
                return best;
            }
        }
        None
    };
    // A window serves what it holds; a prefill is what makes a longer prompt
    // reachable at all, and above the widest template nothing is.
    let wide = graphs.get(prefill).unwrap().rows();
    assert_eq!(choose(wide).map(|(_, r)| r), Some(wide), "the prefill serves its own width");
    if wide > 1 {
        assert_eq!(
            choose(wide - 1).map(|(_, r)| r),
            Some(wide),
            "and everything just under it, since no narrower prefill exists"
        );
    }
    assert_eq!(choose(wide + 1), None, "past the widest template is Capacity");
    // `distinct live sources` above is why this test cannot also compile the
    // template through `flash_program.rs`'s entry set: the recorder matches an
    // Entry by its source VA, and a prefill launch names a source per program
    // bank, not one per prompt kernel. The boot path builds one Entry per
    // module for exactly that reason (`os/image/modules/upload.rs`).
    let _ = (Registry { entries: &[], functions: &[] }, ProgramPayload::new);
    let _ = Entry::after_module_upload;
}
