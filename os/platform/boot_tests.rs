// SPDX-License-Identifier: MIT
//! The boot: stages in order, and the Instance the image stage builds.
extern crate std;

use super::*;

#[test]
fn the_stages_run_forward_and_only_forward() {
    let mut boot = Boot::new(1000);
    // A boot has run no stage yet, so the first one of `Stage::ALL` is the
    // one it takes; starting "in" it would make that stage impossible.
    assert_eq!(boot.stage, None);
    boot.enter(Stage::ImageMetadata, 1100).unwrap();
    assert_eq!(boot.stage, Some(Stage::ImageMetadata));
    boot.enter(Stage::GpuBootRestore, 1200).unwrap();
    boot.enter(Stage::NativeAcceptance, 1500).unwrap();
    boot.enter(Stage::TextOwner, 1900).unwrap();
    // Re-entering the stage already running, or an earlier one, is a bug: the
    // work would run twice over live state.
    assert_eq!(
        boot.enter(Stage::TextOwner, 2000),
        Err(BootError::OutOfOrder {
            from: Stage::TextOwner,
            to: Stage::TextOwner
        })
    );
    assert_eq!(
        boot.enter(Stage::ImageMetadata, 2000),
        Err(BootError::OutOfOrder {
            from: Stage::TextOwner,
            to: Stage::ImageMetadata
        })
    );
}

#[test]
fn every_stage_of_a_boot_can_be_taken_in_the_order_they_are_listed() {
    // The entry walks `Stage::ALL` and enters each one. If construction sat
    // "in" the first stage, that first stage could never be entered and the
    // Image would never be read.
    let mut boot = Boot::new(0);
    for (at, stage) in Stage::ALL.into_iter().enumerate() {
        boot.enter(stage, at as u64 + 1)
            .unwrap_or_else(|_| panic!("{stage:?} refused after {at} stages"));
        assert_eq!(boot.stage, Some(stage));
    }
}

#[test]
fn an_elapsed_figure_is_measured_from_its_own_stage_and_from_the_boot() {
    let mut boot = Boot::new(1000);
    boot.enter(Stage::GpuBootRestore, 1500).unwrap();
    assert_eq!(boot.elapsed(1900), 400, "400 ns into this stage");
    assert_eq!(boot.total(1900), 900, "900 ns since the boot began");
}

#[test]
fn a_failure_names_the_stage_and_stops_later_ones() {
    let mut boot = Boot::new(0);
    boot.enter(Stage::ImageMetadata, 5).unwrap();
    boot.enter(Stage::GpuBootRestore, 10).unwrap();
    boot.enter(Stage::NativeAcceptance, 20).unwrap();
    assert_eq!(boot.fail(30), Stage::NativeAcceptance);
    assert_eq!(boot.stopped(), Some(Stage::NativeAcceptance));
    assert_eq!(boot.elapsed(60), 30, "the clock restarts at the failure");
    assert_eq!(
        boot.enter(Stage::TextOwner, 40),
        Err(BootError::AlreadyFailed)
    );
}

#[test]
fn a_successful_boot_reports_no_stopped_stage() {
    let boot = Boot::new(0);
    assert_eq!(boot.stopped(), None);
}

#[test]
fn the_reported_names_are_the_ones_the_c_boot_printed() {
    // An existing log reader greps these; renaming one breaks it silently.
    assert_eq!(Stage::ImageMetadata.name(), "image_metadata");
    assert_eq!(Stage::GpuBootRestore.name(), "gpu_boot_restore");
    assert_eq!(Stage::NativeAcceptance.name(), "native_acceptance");
    assert_eq!(Stage::TextOwner.name(), "text_owner");
}

#[test]
fn the_owner_takes_the_first_core_and_the_workers_the_rest() {
    let cores = Cores::new(20, 4).unwrap();
    assert_eq!(cores.owner(), 20);
    let workers = cores.workers();
    assert_eq!(workers.first, 21);
    assert_eq!(workers.count, 3);
    // The owner's core is never one of the workers'.
    for index in 0..workers.count {
        assert_ne!(workers.at(index), Some(cores.owner()));
    }
    assert!(cores.holds(23));
    assert!(!cores.holds(24));
    assert!(!cores.holds(19));
}

#[test]
fn a_single_core_set_has_no_workers_and_does_not_underflow() {
    let cores = Cores::new(7, 1).unwrap();
    assert_eq!(cores.owner(), 7);
    assert_eq!(cores.workers().count, 0);
}

#[test]
fn an_empty_or_overflowing_core_set_is_refused() {
    assert_eq!(Cores::new(0, 0), Err(CoreError::None));
    assert_eq!(Cores::new(u32::MAX, 1), Err(CoreError::Overflow));
    assert!(Cores::new(u32::MAX - 1, 1).is_ok());
}

#[test]
fn a_core_ordinal_past_the_set_is_absent() {
    let cores = Cores::new(20, 4).unwrap();
    assert_eq!(cores.at(3), Some(23));
    assert_eq!(cores.at(4), None);
    assert_eq!(cores.at(0), Some(20));
}

#[test]
fn the_fixtures_report_their_core_counts_and_names() {
    for (name, fixture) in [
        ("small", Fixture::Small),
        ("offload", Fixture::Offload),
        ("cpu-only", Fixture::CpuOnly),
    ] {
        assert_eq!(Fixture::named(name), Some(fixture));
        assert_eq!(fixture.name(), name);
        assert!(fixture.cores() > 1, "a fixture has an owner and workers");
    }
    assert_eq!(Fixture::named("elsewhere"), None);
    assert_eq!(Fixture::Offload.cores(), 20);
}
// The `image_metadata` stage end to end: a real Image page and its directory
// in, one registered Instance out. Everything the stage needs is on the disk,
// so this proves the image_metadata stage without a machine.
mod image_stage {
    extern crate std;
    use std::vec;
    use std::vec::Vec;

    // The Instance registry is one process-wide list and the allocator port
    // behind it is shared, so two stages that create an Instance cannot run
    // at once: whoever finishes last would find the other's Entry.
    /// The pool AND the owner registry are one process-wide state: an
    /// Instance this test registers is visible to `registry_tests` and to
    /// `platform::objects`, so all three take the pool's lock.
    use crate::platform::objects::SERIAL;

    // An isolated boot test must supply its own RAM, rather than depend on
    // a registry test having happened to provision this process first. The
    // canonical test pool retains the range, so its host backing stays live.
    fn provision_ram() {
        let bytes = std::boxed::Box::leak(vec![0u64; (16 << 20) / 8].into_boxed_slice());
        unsafe {
            crate::platform::objects::add_ram(crate::memory::Range {
                address: bytes.as_mut_ptr() as u64,
                bytes: (bytes.len() * 8) as u64,
            })
            .unwrap();
        }
    }

    fn put_u32(at: usize, v: u32, out: &mut [u8]) {
        out[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn put_u64(at: usize, v: u64, out: &mut [u8]) {
        out[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }

    /// A page the Image parser admits, plus the directory it names.
    /// Offsets are the C layouts: `ModelHeader` is 216 bytes and its locator
    /// sits directly after it; `Header` is 144 bytes.
    fn image_page() -> (&'static [u8; 4096], &'static [u8], u64) {
        const DISK: u64 = 24576;
        // The directory starts at the aligned end of the program range and
        // runs to the end of the disk, so the trailing space is zero.
        const DIRECTORY: u64 = 16384;
        let mut page = [0u8; 4096];
        page[0..8].copy_from_slice(b"MOSNAT01");
        put_u32(8, 3, &mut page);
        put_u32(12, 4096, &mut page);
        put_u64(16, DISK, &mut page);
        put_u64(24, 4096, &mut page); // weights offset
        put_u64(32, 4096, &mut page); // weights bytes
        put_u64(40, 8192, &mut page); // rope offset
        put_u64(48, 4096, &mut page); // rope bytes
        put_u64(56, 12288, &mut page); // programs offset
        put_u64(64, 4096, &mut page); // programs bytes
        put_u32(168, 1, &mut page); // tensors
        put_u32(172, 1, &mut page); // programs
        put_u32(176, 2, &mut page); // attention_backend
        put_u32(180, 4, &mut page); // attention_maximum
        let locator = 216usize;
        page[locator..locator + 8].copy_from_slice(b"MOSDESC1");
        put_u64(locator + 8, DIRECTORY, &mut page);
        put_u64(locator + 16, 8192, &mut page); // directory file length
        put_u32(locator + 24, 1, &mut page);

        let mut directory: &'static mut [u8] =
            std::boxed::Box::leak(vec![0u8; 8192].into_boxed_slice());
        directory[0..8].copy_from_slice(b"MOSNDS01");
        put_u32(8, 1, &mut directory);
        put_u32(12, 120, &mut directory); // Header size
        put_u64(16, 8192, &mut directory);
        put_u64(24, 77, &mut directory); // key
        put_u32(32, 1, &mut directory); // family
        put_u32(36, 8, &mut directory); // layers
        put_u32(40, 512, &mut directory); // hidden
        put_u32(44, 1024, &mut directory); // intermediate
        put_u32(48, 8, &mut directory); // query_heads
        put_u32(52, 2, &mut directory); // kv_heads
        put_u32(56, 64, &mut directory); // head_dim
        put_u32(60, 1000, &mut directory); // vocab
        put_u32(64, 0x3f80_0000, &mut directory); // epsilon 1.0
        put_u32(68, 32, &mut directory); // sequence
        put_u32(72, 16, &mut directory); // output
        put_u32(76, 2, &mut directory); // batch
        put_u32(80, 4, &mut directory); // rows
        put_u32(84, 17, &mut directory); // kv_slots
        put_u32(88, 2, &mut directory); // attention_backend
        put_u32(92, 4, &mut directory); // attention_maximum
                                        // The last six Header words: name, the two counts, then the three
                                        // table offsets.
        put_u32(96, 216, &mut directory); // name: a string in the blob
        put_u32(100, 1, &mut directory); // tensor_count
        put_u32(104, 1, &mut directory); // program_count
        put_u32(108, 120, &mut directory); // tensors: == Header size
        put_u32(112, 160, &mut directory); // programs table
        put_u32(116, 208, &mut directory); // strings
                                           // One tensor in the weights range: 32x64 at two bytes each.
        put_u32(120, 226, &mut directory); // name
        put_u64(128, 4096, &mut directory); // offset
        put_u64(136, 4096, &mut directory); // bytes
        put_u32(144, 32, &mut directory); // rows
        put_u32(148, 64, &mut directory); // columns
                                          // One program over the programs range.
        put_u32(160, 230, &mut directory); // role
        put_u32(164, 234, &mut directory); // entry
        put_u64(176, 12288, &mut directory); // offset
        put_u64(184, 4096, &mut directory); // bytes
        put_u32(192, 1, &mut directory); // max_sequences
                                         // The string blob, NUL terminated. Its first byte must be NUL (the
                                         // parser checks that offset) and no string may start there.
        directory[208] = 0;
        directory[216..222].copy_from_slice(b"model\0");
        directory[222..226].copy_from_slice(b"fwd\0");
        directory[226..228].copy_from_slice(b"w\0");
        directory[230..234].copy_from_slice(b"run\0");
        directory[234..239].copy_from_slice(b"main\0");
        (
            std::boxed::Box::leak(std::boxed::Box::new(page)),
            directory,
            DISK,
        )
    }

    /// A disk that is exactly one Image: the page at 0 and the directory at
    /// its declared offset. It records each read, so the test can prove the
    /// stage asks for the page first and then for what the page names.
    struct OneImage {
        page: &'static [u8; 4096],
        directory: &'static [u8],
        offset: u64,
        disk: u64,
        reads: Vec<(u64, usize)>,
    }
    impl super::super::ImageSource for OneImage {
        fn capacity(&self) -> u64 {
            self.disk
        }
        fn read(&mut self, offset: u64, out: &mut [u8]) -> crate::Result<()> {
            self.reads.push((offset, out.len()));
            // Anything past the two regions is the Image's own zero tail.
            let (start, bytes) = if offset < 4096 {
                (self.page.as_ptr(), 4096usize)
            } else if offset >= self.offset {
                (self.directory.as_ptr(), self.directory.len())
            } else {
                return Err(crate::Error::Invalid);
            };
            let skip = (offset as usize)
                - if offset < 4096 {
                    0
                } else {
                    self.offset as usize
                };
            if skip + out.len() > bytes {
                return Err(crate::Error::Invalid);
            }
            unsafe { core::ptr::copy_nonoverlapping(start.add(skip), out.as_mut_ptr(), out.len()) };
            Ok(())
        }
    }

    // The image_metadata stage as the engine runs it, which the platform
    // boot no longer carries: parse the header page, bind its directory
    // and register the Instance through the engine's owner.
    /// The `image_metadata` stage over a disk: read the header page, then the
    /// directory it names, then create the Instance.
    ///
    /// The header page is the first 4 KiB of the disk, and the directory is
    /// wherever the header says it is; both are read into caller storage, which
    /// is why this takes the two buffers. The Image's own words are then the
    /// only input: no context, no measurement.
    ///
    /// # Safety
    /// `page` is at least 4096 bytes and both buffers stay live through the
    /// call; `create_image` keeps nothing past it.
    unsafe fn create_image_from<S: super::super::ImageSource>(
        source: &mut S,
        page: &mut [u8; super::super::PAGE_BYTES],
        directory: &mut [u8],
    ) -> crate::Result<(u64, [u8; 256])> {
        let disk_bytes = source.capacity();
        source.read(0, page)?;
        // The header names the directory's offset and length; those are the only
        // words needed to read it.
        let header =
            crate::image::NativeHeader::parse(page, disk_bytes).map_err(crate::Error::from)?;
        let range = header.directory();
        if range.bytes as usize > directory.len() {
            return Err(crate::Error::Capacity);
        }
        source.read(range.offset, &mut directory[..range.bytes as usize])?;
        create_image(
            page,
            &directory[..range.bytes as usize],
            disk_bytes,
            crate::Policy::Deadline,
        )
    }

    /// The `image_metadata` stage: what one Image says about itself, and the
    /// Instance the boot creates from it.
    ///
    /// The boot reads three things from the disk - the header page, the
    /// directory it names, and the disk's own length - and those are every word
    /// an Instance needs. No context is created and nothing is measured: the
    /// envelope, the name and the format are the Image's own declarations.
    ///
    /// # Safety
    /// `page` and `directory` are the live, mapped bytes the disk read filled,
    /// and they stay readable through the call.
    unsafe fn create_image(
        page: &[u8],
        directory: &[u8],
        disk_bytes: u64,
        policy: crate::Policy,
    ) -> crate::Result<(u64, [u8; 256])> {
        let header =
            crate::image::NativeHeader::parse(page, disk_bytes).map_err(crate::Error::from)?;
        let bound = header.bind(directory).map_err(crate::Error::from)?;
        let envelope = bound.envelope().map_err(crate::Error::from)?;
        let name = bound.name().map_err(crate::Error::from)?;
        // The server's text binding is initialized in one place, by the
        // server root port the startup owner calls, which
        // runs for the Image a boot actually selects. A second copy here would
        // rebind the same component over the first, and only for the Images this
        // function happens to parse.
        let id = crate::engine::owner::create_from_image(
            crate::engine::owner::Header::Native(&envelope),
            name,
            disk_bytes,
            policy,
        )
        .map_err(|_| crate::Error::Invalid)?;
        let mut recorded = [0u8; 256];
        recorded[..name.len()].copy_from_slice(name);
        Ok((id, recorded))
    }

    #[test]
    fn the_stage_reads_the_page_then_the_directory_it_names() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        provision_ram();
        let (page, directory, disk) = image_page();
        let mut source = OneImage {
            page,
            directory,
            offset: 16384,
            disk,
            reads: Vec::new(),
        };
        let mut header = [0u8; super::super::PAGE_BYTES];
        let mut body = vec![0u8; 8192];
        unsafe {
            let (id, name) = create_image_from(&mut source, &mut header, &mut body)
                .expect("a disk holding one Image is enough");
            assert_eq!(&name[..5], b"model");
            assert_eq!(source.reads, vec![(0, 4096), (16384, 8192)]);
            let instance = crate::engine::owner::registry::get(id).expect("it is registered");
            assert_eq!(instance.image().identity().layout, 77);
            instance.quiesce().unwrap();
            instance.retire().unwrap();
            crate::engine::owner::registry::destroy(id).unwrap();
        }
    }

    #[test]
    fn the_boot_creates_an_instance_from_a_page_and_a_directory() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        provision_ram();
        let (page, directory, disk) = image_page();
        unsafe {
            let (id, name) = create_image(page, directory, disk, crate::Policy::Deadline)
                .expect("a page and its directory are all the boot has");
            // Registered and named by the Image rather than by the caller -
            // and not yet ready: this stage parses and binds, while readiness
            // follows the activation Step that copies the weights and opens
            // the channel.
            let instance = crate::engine::owner::registry::get(id).expect("it is registered");
            assert_eq!(&name[..5], b"model");
            assert_eq!(instance.image().identity().layout, 77);
            assert_eq!(instance.image().bounds().max_batch, 2);
            assert_eq!(instance.policy(), crate::Policy::Deadline);
            assert_eq!(
                instance.state(),
                crate::engine::objects::InstanceState::Activating
            );
            // The fence that publishes readiness must be a real completion;
            // a pending or absent one keeps the Instance closed.
            struct Step(crate::engine::objects::ActivationState);
            impl crate::engine::objects::ActivationStep for Step {
                fn activation_id(&self) -> u64 {
                    1
                }
                fn activation_batch_empty(&self) -> bool {
                    true
                }
                fn activation_state(&self) -> crate::engine::objects::ActivationState {
                    self.0
                }
            }
            use crate::engine::objects::ActivationState;
            assert_eq!(
                instance.complete_activation(&Step(ActivationState::Pending)),
                Err(crate::Error::State),
                "a pending fence must not publish readiness"
            );
            assert_eq!(
                instance.state(),
                crate::engine::objects::InstanceState::Activating
            );
            let instance = crate::engine::owner::registry::get(id).unwrap();
            instance
                .complete_activation(&Step(ActivationState::Complete))
                .unwrap();
            assert_eq!(
                instance.state(),
                crate::engine::objects::InstanceState::Ready
            );
            instance.quiesce().unwrap();
            instance.retire().unwrap();
            crate::engine::owner::registry::destroy(id).unwrap();
            assert!(crate::engine::owner::registry::next(0).unwrap().is_none());
        }
    }
}
