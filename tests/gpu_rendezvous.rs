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
        program::{CoherentFlag, CopyOperands, CopySlot, Sequence},
        Error,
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
        unsafe { CoherentFlag::after_prepare(MappedRange::new(&flags, 0, 4).unwrap(), &h_cpu, 7) }
            .unwrap();
    let x =
        unsafe { CoherentFlag::after_prepare(MappedRange::new(&flags, 4, 4).unwrap(), &x_cpu, 9) }
            .unwrap();
    assert_eq!(owner.memory.free(flags.object()), Err(memory::Error::Busy));
    let mut stage = Stage([0; 8192]);
    let mut push = [0u32; 128];
    let w = windows();
    let local = local();
    let p = entry();
    let template = [0; 0x388];
    let mut seq = Sequence::new(
        &mut stage.0,
        0x500000000,
        &mut push,
        &w,
        &local,
        0x60000a000,
        91,
        true,
    )
    .unwrap();
    seq.kernel(&p, &template, &[0; 8], [1, 1, 1], [256, 1, 1], 0, None)
        .unwrap();
    seq.publish(&h).unwrap();
    // Independent GPU work remains before the CPU producer's X wait.
    seq.kernel(&p, &template, &[0; 8], [2, 1, 1], [256, 1, 1], 0, None)
        .unwrap();
    seq.wait_external(&x).unwrap();
    seq.kernel(&p, &template, &[0; 8], [3, 1, 1], [256, 1, 1], 0, None)
        .unwrap();
    let done = seq.finish().unwrap();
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
            h.range().address() as u32,
            (h.range().address() >> 32) as u32,
            7,
            0
        ]
    );
    assert_eq!((first[17], middle[17], tail[17]), (1, 2, 91));
    assert_eq!(tail[9], 11);
    assert_eq!(middle[9], 11);
    assert_eq!(
        &push[23..29],
        &launch::acquire_pushbuffer(0x60000a000, 1).unwrap()
    );
    assert_eq!(
        &push[39..45],
        &launch::acquire_pushbuffer(0x60000a000, 2).unwrap()
    );
    assert_eq!(
        &push[45..51],
        &launch::acquire_external_pushbuffer(x.range().address(), 9).unwrap()
    );
    assert_eq!((push[28], push[50]), (0, 3 | (1 << 12)));
    assert!(launch::acquire_pushbuffer(0x60000a000, 1 << 31).is_ok());
    assert!(launch::acquire_external_pushbuffer(x.range().address(), 1 << 31).is_err());
    assert_eq!(&push[51..61], &launch::pushbuffer(0x500001000).unwrap());
    // New roots retain SYS CWD barriers and data invalidations after waits.
    for q in [first, middle, tail] {
        assert_eq!(q[19] >> 16 & 3, 1);
        assert_eq!(q[14] >> 24 & 63, 63);
        assert_eq!(q[10] & (1 << 16), 0);
    }
    // The worker sees the exact flags through CPU aliases of the GPU words.
    assert_eq!(unsafe { h.cpu_producer() }, unsafe {
        Producer::after_prepare(&h_cpu, 7)
    });
    assert_eq!(unsafe { x.cpu_release() }, unsafe {
        Release::after_prepare(&x_cpu, 9)
    });
    drop((h, x));
    owner.retire(flags);
}
#[test]
fn copy_h_uses_actual_ce_sys_release_and_invalid_recipes_never_finish() {
    let mut owner = support::Owner::new();
    let flags = owner.map_in(Tier::Ram, 0x1fff00001000, 4096);
    let collision = owner.map_in(Tier::Ram, 0x60000a000, 4096);
    let cpu = AtomicU32::new(0);
    let flag =
        unsafe { CoherentFlag::after_prepare(MappedRange::new(&flags, 0, 4).unwrap(), &cpu, 7) }
            .unwrap();
    let mut stage = Stage([0; 8192]);
    let mut push = [0; 128];
    let w = windows();
    let local = local();
    let p = entry();
    let template = [0; 0x388];
    let mut seq = Sequence::new(
        &mut stage.0,
        0x500000000,
        &mut push,
        &w,
        &local,
        0x60000a000,
        91,
        true,
    )
    .unwrap();
    seq.kernel(&p, &template, &[0; 8], [1, 1, 1], [256, 1, 1], 0, None)
        .unwrap();
    seq.copy(0x600020000, 0x600030000, 4096, Some(&flag))
        .unwrap();
    seq.kernel(&p, &template, &[0; 8], [1, 1, 1], [256, 1, 1], 0, None)
        .unwrap();
    assert_eq!(seq.finish().unwrap().words, 62);
    let packet = modelos_core::gpu::dma::DmaCopy {
        source: 0x600020000,
        destination: 0x600030000,
        bytes: 4096,
        release: flag.range().address(),
        value: 7,
    }
    .build()
    .unwrap();
    assert_eq!(&push[29..46], &packet);
    assert_eq!(
        &push[46..52],
        &launch::acquire_external_pushbuffer(flag.range().address(), 7).unwrap()
    );
    assert_eq!(qmd(&stage, 1024)[17], 1);
    assert_eq!(qmd(&stage, 2560)[17], 91);
    for case in 0..5 {
        let mut seq = Sequence::new(
            &mut stage.0,
            0x500000000,
            &mut push,
            &w,
            &local,
            0x60000a000,
            91,
            false,
        )
        .unwrap();
        seq.kernel(&p, &template, &[0; 8], [1, 1, 1], [256, 1, 1], 0, None)
            .unwrap();
        match case {
            0 => {
                seq.publish(&flag).unwrap();
            } // No compute tail after publish.
            1 => {
                seq.wait_external(&flag).unwrap();
            } // Same for final FE wait.
            2 => {
                assert!(seq
                    .copy(flag.range().address(), 0x600030000, 4, Some(&flag))
                    .is_err());
            }
            3 => {
                seq.copy(0x600020000, 0x600030000, 4096, Some(&flag))
                    .unwrap();
            }
            _ => {
                let alias = unsafe {
                    CoherentFlag::after_prepare(
                        MappedRange::new(&collision, 0, 4).unwrap(),
                        &cpu,
                        7,
                    )
                }
                .unwrap();
                assert!(seq.publish(&alias).is_err());
            }
        }
        // 7b857101 changed this guard from `list.count == 0` to `kernels == 0`:
        // a staged kernel run that publish()/wait_external() terminated, or that
        // an acquired COPY closed, is a complete Program. A run left with no
        // kernel, packet or copy, and a state a hook already failed, is unterminated.
        let terminated = matches!(case, 0 | 1 | 3);
        assert_eq!(seq.finish().is_err(), !terminated, "case {case}");
    }
    for (bytes, value, initial) in [
        (8, 7, 0),
        (4, 0, 0),
        (4, 1 << 31, 0),
        (4, 7, 7),
        (4, 7, 8),
        (4, 7, 1 << 31),
    ] {
        let word = AtomicU32::new(initial);
        assert!(unsafe {
            CoherentFlag::after_prepare(MappedRange::new(&flags, 0, bytes).unwrap(), &word, value)
        }
        .is_err());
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
    let mut seq = Sequence::new(
        &mut stage.0,
        0x500000000,
        &mut push,
        &w,
        &local,
        0x60000a000,
        91,
        true,
    )
    .unwrap();
    seq.upload_descriptors(0x400000000).unwrap();
    for _ in 0..2 {
        seq.kernel(&p, &[0; 0x388], &[0; 8], [1, 1, 1], [256, 1, 1], 0, None)
            .unwrap();
    }
    let done = seq.finish().unwrap();
    assert_eq!(
        (done.kernels, done.roots, done.copies, done.words),
        (2, 1, 1, 46)
    );
    let copy = modelos_core::gpu::dma::DmaCopy {
        source: 0x400000000,
        destination: 0x500000000,
        bytes: done.bytes as u32,
        release: 0x60000a000,
        value: 1,
    }
    .build()
    .unwrap();
    assert_eq!(&push[..17], &copy);
    assert_eq!(
        &push[17..23],
        &launch::acquire_pushbuffer(0x60000a000, 1).unwrap()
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
fn descriptor_upload_refusal_cannot_publish_a_partial_program() {
    let mut stage = Stage([0; 8192]);
    let mut push = [0u32; 128];
    let (w, local, p) = (windows(), local(), entry());
    let mut seq = Sequence::new(
        &mut stage.0,
        0x500000000,
        &mut push,
        &w,
        &local,
        0x60000a000,
        91,
        true,
    )
    .unwrap();
    assert_eq!(seq.upload_descriptors(0x500000100), Err(Error::Invalid));
    assert_eq!(
        seq.kernel(&p, &[0; 0x388], &[0; 8], [1, 1, 1], [256, 1, 1], 0, None),
        Err(Error::Invalid)
    );
    assert_eq!(seq.finish(), Err(Error::Invalid));
}

#[test]
fn descriptor_source_checks_actual_object_alias_and_extent() {
    use core::cell::UnsafeCell;
    use modelos_core::gpu::program::Storage;
    let mut owner = support::Owner::new();
    let source = owner.map_in(Tier::Ram, 0x400000000, 8192);
    let alias = owner.alias(&source, 0x500000000);
    let target = owner.map(0x700000000, 8192);
    let command = owner.map_in(Tier::Ram, 0x600000000, 4096);
    let mut stage = Stage([0; 8192]);
    let mut push = [0u32; 128];
    let signal = UnsafeCell::new(0);
    let mut storage = Storage {
        descriptors: MappedRange::new(&target, 0, 8192).unwrap(),
        descriptor_source: Some(MappedRange::new(&source, 0, 8192).unwrap()),
        descriptor_bytes: &mut stage.0,
        push: MappedRange::new(&command, 0, 512).unwrap(),
        push_words: &mut push,
        signal: MappedRange::new(&command, 512, 4).unwrap(),
        signal_cpu: &signal,
        value: 91,
        windows: windows(),
        local: local(),
        timing: None,
        initialize_context: true,
    };
    assert_eq!(storage.validate(), Ok(()));
    storage.descriptors = MappedRange::new(&alias, 0, 8192).unwrap();
    assert_eq!(storage.validate(), Err(Error::Invalid));
    storage.descriptors = MappedRange::new(&target, 0, 8192).unwrap();
    storage.descriptor_source = Some(MappedRange::new(&source, 0, 4096).unwrap());
    assert_eq!(storage.validate(), Err(Error::Invalid));
    storage.descriptor_source = Some(MappedRange::new(&source, 0, 8192).unwrap());
    #[repr(align(16))]
    struct Reports([UnsafeCell<u64>; 4]);
    let reports = Reports(std::array::from_fn(|_| UnsafeCell::new(0)));
    storage.timing = Some(
        unsafe {
            modelos_core::gpu::program::Timing::after_mapping(
                MappedRange::new(&command, 512, 32).unwrap(),
                &reports.0,
            )
        }
        .unwrap(),
    );
    assert_eq!(
        storage.validate(),
        Err(Error::Invalid),
        "reports may not overwrite the actual signal"
    );
    storage.timing = Some(
        unsafe {
            modelos_core::gpu::program::Timing::after_mapping(
                MappedRange::new(&command, 528, 32).unwrap(),
                &reports.0,
            )
        }
        .unwrap(),
    );
    // Context setup, final release, descriptor COPY/acquire, and two timing groups.
    let words = 13 + 8 + (17 + 6) + 2 * (8 + 8 + 6);
    storage.push_words = &mut storage.push_words[..words];
    assert_eq!(storage.validate(), Ok(()));
    storage.push_words = &mut storage.push_words[..words - 1];
    assert_eq!(storage.validate(), Err(Error::Bounds));
}

#[test]
fn refreshing_operand_copy_preserves_root_and_completion_dependency() {
    let mut stage = Stage([0; 8192]);
    let mut push = [0u32; 128];
    let (w, local, p) = (windows(), local(), entry());
    let mut seq = Sequence::new(
        &mut stage.0,
        0x500000000,
        &mut push,
        &w,
        &local,
        0x60000a000,
        91,
        true,
    )
    .unwrap();
    let slot = seq.copy(0x400000000, 0x700000000, 4096, None).unwrap();
    seq.kernel(&p, &[0; 0x388], &[0; 8], [1, 1, 1], [256, 1, 1], 0, None)
        .unwrap();
    let done = seq.finish().unwrap();
    let commands = push;
    let descriptors = stage.0;
    let operands = CopyOperands {
        source: 0x400001000,
        destination: 0x700002000,
        bytes: 8192,
    };
    CopySlot::patch(&[(slot, operands)], &mut push).unwrap();
    let expected = modelos_core::gpu::dma::DmaCopy {
        source: 0x400001000,
        destination: 0x700002000,
        bytes: 8192,
        release: 0x60000a000,
        value: 1,
    }
    .build()
    .unwrap();
    assert_eq!(&push[..17], &expected);
    assert_eq!(&push[17..done.words], &commands[17..done.words]);
    assert_eq!(stage.0, descriptors);
    assert_eq!((done.roots, done.copies), (1, 1));
    let updated = push;
    assert_eq!(
        CopySlot::patch(
            &[(
                slot,
                CopyOperands {
                    destination: 0x400001010,
                    ..operands
                },
            )],
            &mut push,
        ),
        Err(Error::Invalid)
    );
    assert_eq!(push, updated, "a refused update changes no command");
    assert_eq!(
        CopySlot::patch(&[(slot, operands)], &mut push[..22]),
        Err(Error::Bounds)
    );
    assert_eq!(push, updated);
}

#[test]
fn timestamp_reports_are_fenced_by_the_same_single_root_program() {
    let mut stage = Stage([0; 8192]);
    let mut push = [0u32; 256];
    let (w, l, e) = (windows(), local(), entry());
    let signal = 0x60000a000;
    let reports = 0x60000b000;
    let mut seq = Sequence::new(
        &mut stage.0,
        0x500000000,
        &mut push,
        &w,
        &l,
        signal,
        91,
        false,
    )
    .unwrap();
    seq.time_interval(reports).unwrap();
    seq.kernel(&e, &[0; 0x388], &[0; 8], [1, 1, 1], [256, 1, 1], 0, None)
        .unwrap();
    let done = seq.finish().unwrap();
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
        &modelos_core::gpu::dma::semaphore(reports, 0, true).unwrap()
    );
    assert_eq!(
        &push[16..22],
        &launch::acquire_pushbuffer(signal, 1).unwrap()
    );
    assert_eq!(
        &push[done.words - 22..done.words - 16],
        &launch::acquire_pushbuffer(signal, tail[17]).unwrap()
    );
    assert_eq!(
        &push[done.words - 16..done.words - 8],
        &modelos_core::gpu::dma::semaphore(reports + 16, 0, true).unwrap()
    );
    assert_eq!(
        &push[done.words - 8..done.words],
        &modelos_core::gpu::dma::semaphore(signal, 91, false).unwrap()
    );
    // Original CAB5 fields: SYS flush, timestamp report versus one-word
    // release; no transfer or replacement code. Misalignment is refused.
    assert_eq!(push[7], (1 << 26) | (1 << 2) | (2 << 3));
    assert_eq!(push[done.words - 1], (1 << 26) | (1 << 2) | (1 << 3));
    assert!(modelos_core::gpu::dma::semaphore(reports + 4, 0, true).is_err());
}

#[test]
fn a_refused_timestamp_range_cannot_leave_an_untimed_recording() {
    let mut stage = Stage([0; 8192]);
    let mut push = [0u32; 256];
    let (w, l, e) = (windows(), local(), entry());
    let mut seq = Sequence::new(
        &mut stage.0,
        0x500000000,
        &mut push,
        &w,
        &l,
        0x60000a000,
        91,
        false,
    )
    .unwrap();
    assert_eq!(seq.time_interval(0), Err(Error::Invalid));
    assert_eq!(
        seq.kernel(&e, &[0; 0x388], &[0; 8], [1, 1, 1], [256, 1, 1], 0, None),
        Err(Error::Invalid)
    );
    assert!(seq.finish().is_err());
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
    let requirements = entry::requirements(module, name).unwrap();
    assert_eq!(requirements.barriers, 8);
    let mut bank = vec![0; requirements.constant0_bytes];
    let windows = windows();
    let prototype =
        entry::template(module, name, 0x400000000, 0x500000000, &mut bank, &windows).unwrap();
    let mut stage = Stage([0; 8192]);
    let mut push = [0; 64];
    let local = local();
    let mut sequence = Sequence::new(
        &mut stage.0,
        0x500000000,
        &mut push,
        &windows,
        &local,
        0x60000a000,
        91,
        true,
    )
    .unwrap();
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
            None,
        )
        .unwrap();
    let encoded = sequence.finish().unwrap();
    assert_eq!(encoded.kernels, 1);
    let root = (encoded.first_root - 0x500000000) as usize;
    let qmd = qmd(&stage, root);
    // Original EIATTR_NUM_BARRIERS is 8; SASS uses named BAR.SYNC ids 0,1,7.
    assert_eq!((qmd[35] >> 17) & 31, 8);
}
