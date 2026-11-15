// SPDX-License-Identifier: MIT
extern crate std;

use super::*;

#[test]
fn the_stages_run_forward_and_only_forward() {
    let mut boot = Boot::new(1000);
    assert_eq!(boot.stage, Stage::ImageMetadata);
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
fn an_elapsed_figure_is_measured_from_its_own_stage_and_from_the_boot() {
    let mut boot = Boot::new(1000);
    boot.enter(Stage::GpuBootRestore, 1500).unwrap();
    assert_eq!(boot.elapsed(1900), 400, "400 ns into this stage");
    assert_eq!(boot.total(1900), 900, "900 ns since the boot began");
}

#[test]
fn a_failure_names_the_stage_and_stops_later_ones() {
    let mut boot = Boot::new(0);
    boot.enter(Stage::GpuBootRestore, 10).unwrap();
    boot.enter(Stage::NativeAcceptance, 20).unwrap();
    assert_eq!(boot.fail(30), Stage::NativeAcceptance);
    assert_eq!(boot.stopped(), Some(Stage::NativeAcceptance));
    assert_eq!(boot.elapsed(60), 30, "the clock restarts at the failure");
    assert_eq!(boot.enter(Stage::TextOwner, 40), Err(BootError::AlreadyFailed));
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