// SPDX-License-Identifier: MIT
//! Real Rust Mapping pins and encoders; CPU-emulated aliases/releases only.
use modelos_core::memory::state::transfer::MappedRange;
#[path = "support/gpu_program.rs"]
mod support;
use modelos_core::resources::{Producer, Release};
use modelos_core::{
    gpu::{
        entry::{DriverWindows, Prepared},
        launch::{self, ConstantBank, LocalStorage},
        program::{CoherentFlag, CopyOperands, Sequence},
    },
    memory::{self, Tier},
};
use std::sync::atomic::AtomicU32;
#[repr(align(256))]
struct Stage([u8; 8192]);
fn qmd(stage: &Stage, at: usize) -> [u32; 96] {
    std::array::from_fn(|i| {
        u32::from_le_bytes(stage.0[at + 4 * i..at + 4 * i + 4].try_into().unwrap())
    })
}
fn entry() -> Prepared {
    let mut constants = [ConstantBank::default(); 8];
    constants[0] = ConstantBank {
        address: 64,
        bytes: 0x388,
    };
    Prepared {
        program: 0x400008000,
        image_bytes: 8192,
        constant0_bytes: 0x388,
        code_bytes: 8192,
        registers: 32,
        barriers: 1,
        shared_section_bytes: 16384,
        local_bytes: 0,
        parameter_base: 0x380,
        parameter_bytes: 8,
        constants,
    }
}
fn windows() -> DriverWindows {
    DriverWindows {
        shared: 0x5000000000,
        local: 0x6000000000,
    }
}
fn local() -> LocalStorage {
    LocalStorage {
        address: 0x700000000,
        bytes: LocalStorage::requirements(256, 512).unwrap().1,
        bytes_per_thread: 256,
        tpc_slots: 512,
    }
}
#[test]
fn compute_h_external_x_and_tail_ticket_are_distinct_in_one_pushbuffer() {
    let mut owner = support::Owner::new();
    let flags = owner.map_in(Tier::Ram, 0x1fff00001000, 4096);
    let h_cpu = AtomicU32::new(0);
    let x_cpu = AtomicU32::new(2);
    // The exact CPU alias is emulated, not hardware-qualified by this fixture.
    let h =
        unsafe { CoherentFlag::after_prepare(MappedRange::new(&flags, 0, 4), 7) };
    let x =
        unsafe { CoherentFlag::after_prepare(MappedRange::new(&flags, 4, 4), 9) };
    assert_eq!(owner.memory.free(flags.object()), Err(memory::Error::Busy));
    let mut stage = Stage([0; 8192]);
    let mut push = [0u32; 128];
    let w = windows();
    let local = local();
    let p = entry();
    let template = [0; 0x388];
    let workers = [h, x];
    let mut relocation_slots = [core::mem::MaybeUninit::uninit(); 32];
    let mut seq = Sequence::new(
        &mut stage.0, 0x500000000, &mut push,
        &w, &local, 0x60000a000, 91, true,
        modelos_core::gpu::program::RelocationSlot::initialize(&mut relocation_slots), &workers, None, None,
    );
    seq.kernel(&p, &template, &[0; 8], [1, 1, 1], [256, 1, 1], 0, None, None)
        .unwrap();
    seq.publish(&workers[0]).unwrap();
    // Independent GPU work remains before the CPU producer's X wait.
    seq.kernel(&p, &template, &[0; 8], [2, 1, 1], [256, 1, 1], 0, None, None)
        .unwrap();
    seq.wait_external(&workers[1]).unwrap();
    seq.kernel(&p, &template, &[0; 8], [3, 1, 1], [256, 1, 1], 0, None, None)
        .unwrap();
    let done = seq.finish_template().map(|program| program.recording).unwrap();
    assert_eq!(
        (done.kernels, done.roots, done.copies, done.words),
        (3, 3, 0, 61)
    );
    let first = qmd(&stage, 1024);
    let middle = qmd(&stage, 2560);
    let tail = qmd(&stage, 4096);
    assert_eq!(first[9], 11 | (11 << 16));
    assert_eq!(
        &first[24..28],
        &[
            workers[0].range().address() as u32,
            (workers[0].range().address() >> 32) as u32,
            7,
            0
        ]
    );
    assert_eq!((first[17], middle[17], tail[17]), (1, 2, 91));
    assert_eq!(tail[9], 11);
    assert_eq!(middle[9], 11);
    assert_eq!(
        &push[23..29],
        &launch::acquire_words(0x60000a000, 1, false)
    );
    assert_eq!(
        &push[39..45],
        &launch::acquire_words(0x60000a000, 2, false)
    );
    assert_eq!(
        &push[45..51],
        &launch::acquire_words(workers[1].range().address(), 9, true)
    );
    assert_eq!((push[28], push[50]), (0, 3 | (1 << 12)));
    assert_eq!(&push[51..61], &launch::pushbuffer(0x500001000));
    // New roots retain SYS CWD barriers and data invalidations after waits.
    for q in [first, middle, tail] {
        assert_eq!(q[19] >> 16 & 3, 1);
        assert_eq!(q[14] >> 24 & 63, 63);
        assert_eq!(q[10] & (1 << 16), 0);
    }
    // The worker sees the exact flags through CPU aliases of the GPU words.
    let producer = unsafe { Producer::after_prepare(&h_cpu, 7) };
    let release = unsafe { Release::after_prepare(&x_cpu, 9) };
    assert!(!producer.is_none());
    assert!(!release.is_none());
    drop(workers);
    owner.retire(flags);
}
#[test]
fn copy_h_uses_actual_ce_sys_release_and_closed_runs_finish() {
    let mut owner = support::Owner::new();
    let flags = owner.map_in(Tier::Ram, 0x1fff00001000, 4096);
    let collision = owner.map_in(Tier::Ram, 0x60000a000, 4096);
    let flag =
        unsafe { CoherentFlag::after_prepare(MappedRange::new(&flags, 0, 4), 7) };
    let mut stage = Stage([0; 8192]);
    let mut push = [0; 128];
    let w = windows();
    let local = local();
    let p = entry();
    let template = [0; 0x388];
    let workers = core::slice::from_ref(&flag);
    let mut relocation_slots = [core::mem::MaybeUninit::uninit(); 32];
    let mut seq = Sequence::new(
        &mut stage.0, 0x500000000, &mut push,
        &w, &local, 0x60000a000, 91, true,
        modelos_core::gpu::program::RelocationSlot::initialize(&mut relocation_slots), workers, None, None,
    );
    seq.kernel(&p, &template, &[0; 8], [1, 1, 1], [256, 1, 1], 0, None, None)
        .unwrap();
    seq.copy(0x600020000, 0x600030000, 4096, Some(&flag))
        .unwrap();
    seq.kernel(&p, &template, &[0; 8], [1, 1, 1], [256, 1, 1], 0, None, None)
        .unwrap();
    assert_eq!(seq.finish_template().map(|program| program.recording).unwrap().words, 62);
    let mut packet = [0u32; 17];
    modelos_core::gpu::dma::encode_batch(
        [modelos_core::gpu::dma::DmaCopy {
        source: 0x600020000,
        destination: 0x600030000,
        bytes: 4096,
        release: flag.range().address(),
        value: 7,
        }].into_iter(),
        false,
        &mut packet,
    )
    .unwrap();
    assert_eq!(&push[29..46], &packet);
    assert_eq!(
        &push[46..52],
        &launch::acquire_words(flag.range().address(), 7, true)
    );
    assert_eq!(qmd(&stage, 1024)[17], 1);
    assert_eq!(qmd(&stage, 2560)[17], 91);
    for case in 0..4 {
        let mut relocation_slots = [core::mem::MaybeUninit::uninit(); 32];
        let mut seq = Sequence::new(
            &mut stage.0, 0x500000000, &mut push,
            &w, &local, 0x60000a000, 91, false,
            modelos_core::gpu::program::RelocationSlot::initialize(&mut relocation_slots), workers, None, None,
        );
        seq.kernel(&p, &template, &[0; 8], [1, 1, 1], [256, 1, 1], 0, None, None)
            .unwrap();
        match case {
            0 => {
                seq.publish(&flag).unwrap();
            } // No compute tail after publish.
            1 => {
                seq.wait_external(&flag).unwrap();
            } // Same for final FE wait.
            2 => {
                seq.copy(0x600020000, 0x600030000, 4096, Some(&flag))
                    .unwrap();
            }
            _ => {
                seq.publish(&flag).unwrap();
                seq.wait_external(&flag).unwrap();
            }
        }
        // 7b857101 changed this guard from `list.count == 0` to `kernels == 0`:
        // a staged kernel run that publish()/wait_external() terminated, or that
        // an acquired COPY closed, is a complete Program. A run left with no
        // kernel, packet or copy, and a state a hook already failed, is unterminated.
        let terminated = true;
        assert_eq!(seq.finish_template().map(|program| program.recording).is_err(), !terminated, "case {case}");
    }
    drop(flag);
    owner.retire(flags);
    owner.retire(collision);
}

#[test]
fn resident_descriptors_publish_before_one_dependent_root() {
    let mut stage = Stage([0; 8192]);
    let mut push = [0u32; 128];
    let (w, local, p) = (windows(), local(), entry());
    let mut relocation_slots = [core::mem::MaybeUninit::uninit(); 32];
    let mut seq = Sequence::new(
        &mut stage.0, 0x500000000, &mut push,
        &w, &local, 0x60000a000, 91, true,
        modelos_core::gpu::program::RelocationSlot::initialize(&mut relocation_slots), &[], Some(0x400000000), None,
    );

    for _ in 0..2 {
        seq.kernel(&p, &[0; 0x388], &[0; 8], [1, 1, 1], [256, 1, 1], 0, None, None)
            .unwrap();
    }
    let done = seq.finish_template().map(|program| program.recording).unwrap();
    assert_eq!(
        (done.kernels, done.roots, done.copies, done.words),
        (2, 1, 1, 46)
    );
    let mut copy = [0u32; 17];
    modelos_core::gpu::dma::encode_batch(
        [modelos_core::gpu::dma::DmaCopy {
        source: 0x400000000,
        destination: 0x500000000,
        bytes: done.bytes as u32,
        release: 0x60000a000,
        value: 1,
        }].into_iter(),
        false,
        &mut copy,
    )
    .unwrap();
    assert_eq!(&push[..17], &copy);
    assert_eq!(
        &push[17..23],
        &launch::acquire_words(0x60000a000, 1, false)
    );
    // One original root follows the CE's device-side dependency, not a CPU
    // completion. The dependent tail alone publishes the Step's value91.
    let first = qmd(&stage, 1024);
    let tail = qmd(&stage, 2560);
    assert_eq!(first[17], 2);
    assert_eq!(tail[17], 91);
    assert_eq!(
        &push[30..46],
        &launch::pushbuffer_with_windows(done.first_root, w.local, w.shared).unwrap()
    );
}

#[test]
fn program_storage_charges_timing_and_descriptor_upload_words() {
    use core::cell::UnsafeCell;
    use modelos_core::gpu::program::Storage;
    let mut owner = support::Owner::new();
    let source = owner.map_in(Tier::Ram, 0x400000000, 8192);
    let target = owner.map(0x700000000, 8192);
    let command = owner.map_in(Tier::Ram, 0x600000000, 4096);
    let mut stage = Stage([0; 8192]);
    let mut push = [0u32; 128];
    let signal = UnsafeCell::new(0);
    let mut storage = Storage {
        descriptors: MappedRange::new(&target, 0, 8192),
        descriptor_source: Some(MappedRange::new(&source, 0, 8192)),
        descriptor_bytes: &mut stage.0,
        push: MappedRange::new(&command, 0, 512),
        push_words: &mut push,
        signal: MappedRange::new(&command, 512, 4),
        signal_cpu: &signal,
        value: 91,
        windows: windows(),
        local: local(),
        timing: None,
        initialize_context: true,
    };
    assert_eq!(storage.ranges().count(), 4);
    #[repr(align(16))]
    struct Reports([UnsafeCell<u64>; 4]);
    let reports = Reports(std::array::from_fn(|_| UnsafeCell::new(0)));
    storage.timing = Some(
        unsafe {
            modelos_core::gpu::program::Timing::after_mapping(
                MappedRange::new(&command, 528, 32),
                &reports.0,
            )
        },
    );
    assert_eq!(storage.ranges().count(), 5);
    let mut sites = [core::mem::MaybeUninit::uninit(); 16];
    let mut sequence = storage.record(modelos_core::gpu::program::RelocationSlot::initialize(&mut sites), &[]);
    sequence.kernel(&entry(), &[0; 0x388], &[0; 8], [1; 3], [256, 1, 1], 0, None, None).unwrap();
    let done = sequence.finish_template().map(|program| program.recording).unwrap();
    assert_eq!((done.roots, done.copies), (1, 1));
    assert_eq!(done.words, 23 + (17 + 6) + 2 * (8 + 8 + 6));
}

#[test]
fn refreshing_operand_copy_preserves_root_and_completion_dependency() {
    use core::{cell::UnsafeCell, mem::MaybeUninit};
    use modelos_core::{
        gpu::program::{RelocationSlot, Storage, TemplateStorage},
        model::{program::{self, BindingSlots, SlotStorage}},
    };
    let mut owner = support::Owner::new();
    let frame = owner.map_in(Tier::Ram, 0x500000000, 16384);
    let source = owner.map_in(Tier::Ram, 0x400000000, 16384);
    let destination = owner.map(0x700000000, 16384);
    let range = |offset, bytes| MappedRange::new(&frame, offset, bytes);
    let areas = SlotStorage {
        rows: range(8716, 4),
        descriptors: range(0, 8192),
        descriptor_source: None,
        push: range(8192, 512),
        signal: range(8704, 4),
        readback: range(8712, 4),
        extra: None,
    };
    let slots = BindingSlots::new(support::preparation(areas), None);
    let lease = slots.reserve().unwrap();
    let mut stage = Stage([0; 8192]);
    let mut push = [0u32; 128];
    let mut sites = [MaybeUninit::uninit(); 8];
    let (w, local, p) = (windows(), local(), entry());
    let mut seq = Sequence::new(
        &mut stage.0, 0x500000000, &mut push,
        &w, &local, areas.signal.address(), 91, true,
        RelocationSlot::initialize(&mut sites), &[], None, None,
    );
    let slot = seq.copy(0x400000000, 0x700000000, 4096, None).unwrap();
    seq.kernel(&p, &[0; 0x388], &[0; 8], [1, 1, 1], [256, 1, 1], 0, None, None)
        .unwrap();
    let recorded = seq.finish_template().unwrap();
    let mut retained = Stage([0; 8192]);
    let mut retained_push = [0; 128];
    let mut retained_sites = [MaybeUninit::uninit(); 8];
    let installed = modelos_core::gpu::program::ProgramTemplate::retain(
        &recorded,
        &[slot],
        TemplateStorage {
            descriptors: &mut retained.0,
            push_words: &mut retained_push,
            relocations: RelocationSlot::initialize(&mut retained_sites),
        },
    );
    drop(recorded);
    let commands = push;
    let descriptors = stage.0;
    let operands = CopyOperands {
        source: 0x400001000,
        destination: 0x700002000,
        bytes: 8192,
    };
    let mut expected = [0u32; 17];
    modelos_core::gpu::dma::encode_batch(
        [modelos_core::gpu::dma::DmaCopy {
        source: 0x400001000,
        destination: 0x700002000,
        bytes: 8192,
        release: areas.signal.address(),
        value: 1,
        }].into_iter(),
        false,
        &mut expected,
    )
    .unwrap();
    let signal_cpu = UnsafeCell::new(0);
    drop(lease);
    for _ in 0..2 {
        let storage = Storage {
            timing: None,
            descriptors: areas.descriptors,
            descriptor_source: None,
            descriptor_bytes: &mut stage.0,
            push: areas.push,
            push_words: &mut push,
            signal: areas.signal,
            signal_cpu: &signal_cpu,
            value: 91,
            windows: w,
            local,
            initialize_context: true,
        };
        let bound = unsafe {
            program::bind(&installed, slots.reserve().unwrap(), storage, (&[operands], &|port| [][port]), &[])
        }.unwrap();
        let mappings = [&frame, &source, &destination];
        unsafe { bound.submission(&mappings) };
        drop(bound);
        assert_eq!(&push[..17], &expected);
        assert_eq!(&push[17..39], &commands[17..39]);
        assert_eq!(stage.0, descriptors);
    }
}

#[test]
fn timestamp_reports_are_fenced_by_the_same_single_root_program() {
    let mut stage = Stage([0; 8192]);
    let mut push = [0u32; 256];
    let (w, l, e) = (windows(), local(), entry());
    let signal = 0x60000a000;
    let reports = 0x60000b000;
    let mut relocation_slots = [core::mem::MaybeUninit::uninit(); 32];
    let mut seq = Sequence::new(
        &mut stage.0, 0x500000000, &mut push,
        &w, &l, signal, 91, false,
        modelos_core::gpu::program::RelocationSlot::initialize(&mut relocation_slots), &[], None, Some(reports),
    );

    seq.kernel(&e, &[0; 0x388], &[0; 8], [1, 1, 1], [256, 1, 1], 0, None, None)
        .unwrap();
    let done = seq.finish_template().map(|program| program.recording).unwrap();
    assert_eq!((done.roots, done.kernels, done.copies), (1, 1, 0));
    // One compute root, plus report, release and acquire on each side.
    assert_eq!(done.words, 10 + 2 * (8 + 8 + 6));
    let tail = qmd(&stage, (done.first_root - 0x500000000) as usize);
    assert_ne!(
        tail[17], 91,
        "QMD is an intermediate dependency, not the ticket release"
    );
    assert_eq!(
        &push[..8],
        &modelos_core::gpu::dma::semaphore(reports, 0, true)
    );
    assert_eq!(
        &push[16..22],
        &launch::acquire_words(signal, 1, false)
    );
    assert_eq!(
        &push[done.words - 22..done.words - 16],
        &launch::acquire_words(signal, tail[17], false)
    );
    assert_eq!(
        &push[done.words - 16..done.words - 8],
        &modelos_core::gpu::dma::semaphore(reports + 16, 0, true)
    );
    assert_eq!(
        &push[done.words - 8..done.words],
        &modelos_core::gpu::dma::semaphore(signal, 91, false)
    );
    // Original CAB5 fields: SYS flush, timestamp report versus one-word
    // release; no transfer or replacement code.
    assert_eq!(push[7], (1 << 26) | (1 << 2) | (2 << 3));
    assert_eq!(push[done.words - 1], (1 << 26) | (1 << 2) | (1 << 3));
}

#[test]
#[ignore = "retained original CUTLASS CUBIN; host descriptor construction only"]
fn original_cutlass_entry_keeps_all_eight_named_barriers_in_the_sequence() {
    use modelos_core::gpu::{entry, Cubin};
    let (path, name) = include_str!("fixtures/qwen35-fp4-module.txt")
        .trim()
        .split_once('\t')
        .unwrap();
    let raw = std::fs::read(path).unwrap();
    let module = Cubin::parse(&raw).unwrap();
    let requirements = entry::requirements(module, module.kernel(name).unwrap(), module.image_bytes().unwrap()).unwrap();
    assert_eq!(requirements.barriers, 8);
    let mut bank = vec![0; requirements.constant0_bytes];
    let windows = windows();
    let prototype =
        entry::template(module.kernel(name).unwrap(), &requirements, 0x400000000, 0x500000000, &mut bank, &windows).unwrap();
    let mut stage = Stage([0; 8192]);
    let mut push = [0; 64];
    let local = local();
    let mut relocation_slots = [core::mem::MaybeUninit::uninit(); 32];
    let mut sequence = Sequence::new(
        &mut stage.0, 0x500000000, &mut push,
        &windows, &local, 0x60000a000, 91, true,
        modelos_core::gpu::program::RelocationSlot::initialize(&mut relocation_slots), &[], None, None,
    );
    // The original entry's production geometry; zero argument bytes are only
    // unpublished host input here. No device launch or numerical claim.
    sequence
        .kernel(
            &prototype,
            &bank,
            &[0; 2304],
            [170, 1, 1],
            [384, 1, 1],
            83968,
            None, None,
        )
        .unwrap();
    let encoded = sequence.finish_template().map(|program| program.recording).unwrap();
    assert_eq!(encoded.kernels, 1);
    let root = (encoded.first_root - 0x500000000) as usize;
    let qmd = qmd(&stage, root);
    // Original EIATTR_NUM_BARRIERS is 8; SASS uses named BAR.SYNC ids 0,1,7.
    assert_eq!((qmd[35] >> 17) & 31, 8);
}
