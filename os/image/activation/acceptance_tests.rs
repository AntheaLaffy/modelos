// SPDX-License-Identifier: MIT
//! Actual Binding/Instance handoff and unload lifecycle. Device work and the
//! completed activation fence are emulated; no GPU or MMU completion is claimed.
use super::*;

pub(super) fn preparation_fixture(started: u64) -> Acceptance {
    // Only the source-preparation gate is exercised. These empty storage
    // fields grant no MMU/device capability and are never dereferenced.
    Acceptance {
        metadata: None,
        arguments: 0,
        slots: ptr::null_mut(),
        refs: ptr::null_mut(),
        compute_units: 0,
        mapped: 0,
        map: Default::default(),
        prepare_mappings: 0,
        preparation_initialized: false,
        upstream: &[],
        execution: ExecutionLayout {
            frame: core::alloc::Layout::new::<()>(),
            workspace_bytes: 0,
        },
        binding: None,
        refused_channel: None,
        failed: None,
        instance: 1,
        image_key: 1,
        image_object: crate::memory::ObjectId {
            namespace: 11,
            slot: 2,
        },
        done: false,
        started,
        weights_done: false,
        weights_waited: false,
        input: None,
        input_va: None,
    }
}
#[test]
fn weight_preparation_fences_precede_acceptance_and_do_not_extend_an_active_watchdog() {
    let mut stage = preparation_fixture(7);
    let now = 240_000_000_000;
    for at in [now, now + 1] {
        assert_eq!(stage.prepare_weights(at, || Ok(false)), Ok(false));
        assert_eq!(stage.mapped, 0);
        assert!(!stage.is_prepared());
        assert!(matches!(stage.take_binding(), Err(Error::State)));
        assert_eq!(stage.started, 7, "no acceptance device work has begun");
    }
    assert_eq!(stage.prepare_weights(now + 2, || Ok(true)), Ok(true));
    assert_eq!(stage.started, now + 2);
    assert!(
        !stage.is_prepared(),
        "source completion is not a model binding"
    );
    // Once MMU progression may start, the source is not polled again and
    // its original watchdog cannot slide with subsequent owner passes.
    stage.mapped = 1;
    assert_eq!(
        stage.prepare_weights(now + 3, || panic!("source already fenced")),
        Ok(true)
    );
    assert_eq!(stage.started, now + 2);
}
