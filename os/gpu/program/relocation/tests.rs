// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use std::vec;

const SLOT: SlotAddresses = SlotAddresses {
    descriptors: 0x10_0000_0000,
    descriptor_source: Some(0x20_0000_0000),
    signal: 0x3_0000_1000,
    reports: Some(0x4_0000_0000),
};

fn word(bytes: &[u8], index: usize) -> u32 {
    u32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap())
}

#[test]
fn a_descriptor_address_is_the_slot_base_plus_the_offset() {
    assert_eq!(SLOT.descriptor(0x40), 0x10_0000_0040);
}

#[test]
fn the_descriptor_upload_copies_the_source_copy_over_the_slot() {
    let copy = SLOT.descriptor_upload(768);
    assert_eq!(copy.source, 0x20_0000_0000);
    assert_eq!(copy.destination, 0x10_0000_0000);
    assert_eq!(copy.bytes, 768);
}

#[test]
fn timing_reports_sit_sixteen_bytes_apart() {
    assert_eq!(SLOT.report(false), 0x4_0000_0000);
    assert_eq!(SLOT.report(true), 0x4_0000_0010);
}

#[test]
fn patching_a_qmd_points_its_release_at_the_signal_and_keeps_other_bits() {
    let mut bytes = vec![0u8; 512];
    bytes[16 * 4..16 * 4 + 4].copy_from_slice(&0xfe00_0000u32.to_le_bytes());
    patch_qmd(&mut bytes, 0, SLOT, None, None);
    assert_eq!(word(&bytes, 15), SLOT.signal as u32);
    assert_eq!(word(&bytes, 16), 0xfe00_0000 | (SLOT.signal >> 32) as u32);
    // Without a bank or successor the constant buffer and chain words stay.
    assert_eq!(word(&bytes, 12), 0);
    assert_eq!(word(&bytes, 42), 0);
    assert_eq!(word(&bytes, 43), 0);
}

#[test]
fn patching_a_qmd_writes_the_bank_and_successor_when_given() {
    let mut bytes = vec![0u8; 1024];
    let bank = 0x12_3456_7000u64;
    bytes[256 + 43 * 4..256 + 43 * 4 + 4].copy_from_slice(&0xfff8_0000u32.to_le_bytes());
    patch_qmd(&mut bytes[..], 256, SLOT, Some(bank), NonZeroUsize::new(0x200));
    let qmd = &bytes[256..];
    assert_eq!(word(qmd, 42), (bank >> 6) as u32);
    assert_eq!(word(qmd, 43), 0xfff8_0000 | (bank >> 38) as u32);
    assert_eq!(word(qmd, 12), (SLOT.descriptor(0x200) >> 8) as u32);
    // Nothing outside the 384-byte descriptor is touched.
    assert!(bytes[..256].iter().all(|byte| *byte == 0));
    assert!(bytes[256 + 384..].iter().all(|byte| *byte == 0));
}

#[test]
fn relocating_a_kernel_rewrites_its_bank_pointers_and_qmd() {
    let mut bytes = vec![0u8; 2048];
    let site = KernelSite {
        bank: 512,
        bank_bytes: 1024,
        start: 1024,
        bytes: 96,
        qmd: 0,
        next: None,
    };
    kernel(site, SLOT, &mut bytes);
    let at = |offset: usize| u64::from_le_bytes(bytes[512 + offset..512 + offset + 8].try_into().unwrap());
    assert_eq!(at(0x110), SLOT.descriptor(512));
    assert_eq!(at(0x348), SLOT.descriptor(1024));
    assert_eq!(at(0x350), SLOT.descriptor(1024 + 96));
    let bank = SLOT.descriptor(512);
    assert_eq!(word(&bytes, 42), (bank >> 6) as u32);
    assert_eq!(word(&bytes, 15), SLOT.signal as u32);
}

#[test]
fn only_the_launch_and_semaphore_commands_are_pushed_directly() {
    let flags: [&CoherentFlag<'_>; 0] = [];
    let (shared, local) = (
        DriverWindows { shared: 0xb_0000_0000, local: 0xa_0000_0000 },
        LocalStorage { address: 0, bytes: 0, bytes_per_thread: 0, tpc_slots: 0 },
    );
    let windows = (&shared, &local);
    let mut got = None;
    RelocationSite::Release { words: 7, value: 9 }
        .push_command(SLOT, windows, &flags, |at, words| {
            got = Some((at, words.to_vec()));
        })
        .unwrap();
    let (at, words) = got.unwrap();
    assert_eq!(at, 7);
    assert_eq!(words, dma::semaphore(SLOT.signal, 9, false));
    let patched = RelocationSite::Argument { parameter: 0, port: 0, offset: 0 };
    assert!(patched.push_command(SLOT, windows, &flags, |_, _| {}).is_err());
    let missing = RelocationSite::WorkerAcquire { words: 0, port: 3 };
    assert!(missing.push_command(SLOT, windows, &flags, |_, _| {}).is_err());
}

#[test]
fn a_copy_only_recording_keeps_no_compute_root_in_another_window() {
    use crate::gpu::program::{Sequence, RelocationSlot};
    use crate::memory::{state::transfer::MappedRange, Tier};
    use core::cell::UnsafeCell;
    let mut owner = crate::model::program::test_support::Owner::new();
    let mapping = owner.map_in(Tier::Ram, 0x500000000, 32768);
    let windows = DriverWindows { shared: 0x5000000000, local: 0x5800000000 };
    let local = LocalStorage { address: 0, bytes: 0, bytes_per_thread: 0, tpc_slots: 0 };
    let mut source_bytes = [0; 256];
    let mut source_push = [0; 128];
    let mut sites = [MaybeUninit::uninit(); 16];
    let mut sequence = Sequence::new(&mut source_bytes, mapping.virtual_address(),
        &mut source_push, &windows, &local, mapping.virtual_address() + 8192, 1, false)
        .with_relocations(RelocationSlot::initialize(&mut sites), &[]);
    sequence.copy(0x100000, 0x200000, 64, None).unwrap();
    let recorded = sequence.finish_template().unwrap();
    let mut bytes = [0; 256];
    let mut push = [0; 128];
    let signal = UnsafeCell::new(0);
    let mut target = Storage {
        timing: None,
        descriptors: MappedRange::new(&mapping, 512, 256),
        descriptor_source: None, descriptor_bytes: &mut bytes,
        push: MappedRange::new(&mapping, 4096 + 64, 512), push_words: &mut push,
        signal: MappedRange::new(&mapping, 8192, 4), signal_cpu: &signal,
        value: 1, windows, local, initialize_context: false,
    };
    let addresses = SlotAddresses::for_storage(&target);
    let done = apply(&recorded, &mut target, addresses, (&[], &[]),
        recorded.relocations, &[], true, false, None).unwrap();
    assert_eq!((done.kernels, done.roots, done.first_root), (0, 0, 0));
    assert!(done.words > 0);
    assert!(target.push_words.windows(6).any(|p|
        p[..4] == [0, 0x100000, 0, 0x200000] && p[5] == 64));
}
