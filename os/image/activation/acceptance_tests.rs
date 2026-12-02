// SPDX-License-Identifier: MIT
//! Actual Binding/Instance handoff and unload lifecycle. Device work and the
//! completed activation fence are emulated; no GPU or MMU completion is claimed.
use super::*;
use crate::gpu::program::StagingLayout;
use crate::gpu::execution::GpuDevice;
use crate::memory::Version;
use crate::model::runtime::{Binding as ModelBinding, Runtime};
use crate::{
    Envelope, Identity, Image, Instance, InstanceState,
    InstanceWorkspace, InstanceWorkspaceLayout, Phase, Policy, Work,
};
extern crate std;
use std::{boxed::Box, cell::Cell, vec};

pub(super) fn preparation_fixture(started: u64) -> Acceptance {
    let layout = StagingLayout {
        descriptors: 0,
        push_words: 0,
        kernels: 0,
    };
    // Only the source-preparation gate is exercised. These empty storage
    // fields grant no MMU/device capability and are never dereferenced.
    Acceptance {
        metadata: None,
        arguments: 0,
        arenas: [const { None }; MAPS],
        slots: ptr::null_mut(),
        refs: ptr::null_mut(),
        flights: ptr::null_mut(),
        depth: 0,
        compute_units: 0,
        mapped: 0,
        map: Default::default(),
        prepare_mappings: 0,
        preparation_initialized: false,
        upstream: &[],
        execution: ExecutionLayout {
            staging: Some(layout),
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




struct Port<'a>(
    &'a Cell<u32>,
    Option<crate::Channel<'static>>,
    &'a Cell<bool>,
);
impl<'a> Runtime<'a> for Port<'_> {
    fn load(&mut self, _: &Image) -> Result<()> {
        self.0.set(self.0.get() + 1);
        Ok(())
    }
    fn queue_id(&self) -> u32 {
        0
    }
    fn device_mut(&mut self) -> &mut GpuDevice<'a, 'a> {
        panic!("no device work in lifecycle fixture")
    }
    fn reserve(&mut self, _: Work, _: &[u32], _: u32) -> Result<()> {
        Err(Error::State)
    }
    fn prompt(&self, _: Work) -> Result<&[u32]> {
        Err(Error::State)
    }
    fn release(&mut self, _: Work) -> Result<()> {
        Err(Error::State)
    }
    fn normalize(&self, _: &mut [Work], _: u32) -> Result<()> {
        Err(Error::State)
    }
    fn mixed(&self) -> bool {
        false
    }
    fn prepare(
        &mut self,
        _: Phase,
        _: &'a [Work],
        _: u64,
        _: &mut [crate::step::Node<'static>],
        _: &mut dyn FnMut() -> Option<crate::gpu::copy::Lease<'a>>,
    ) -> Result<usize> {
        Err(Error::State)
    }
    fn retire(&mut self, _: crate::model::program::CompletedStep<'_>, _: &mut [u32]) -> Result<()> {
        Err(Error::State)
    }
    unsafe fn restore(
        &mut self,
        _: Work,
        _: &Version,
        _: &crate::model::program::CompletedStep<'_>,
    ) -> Result<()> {
        Err(Error::State)
    }
    fn version(&self, _: Work) -> Result<Version> {
        Err(Error::State)
    }
    fn detach(&mut self) -> Result<crate::Channel<'a>> {
        if !self.2.get() {
            return Err(Error::State);
        }
        self.1.take().ok_or(Error::State)
    }
    fn is_idle(&self) -> bool {
        true
    }
}

// The prefill Image carries a 515,178,496-byte descriptor Object. A whole
// 4 KiB-aligned source/destination needs one new small-leaf table per 2 MiB;
// an aligned body and small tail need only the original bounded directory
// path. Exercise the real ObjectMemory/PageTables and its actual fence.

impl Acceptance {
    pub(crate) unsafe fn joined_fixture(
        resources: &mut Resources<'static>,
        storage: Storage<'static>,
        maps: &'static [&'static Mapping],
        scratch: MappedRange<'static>,
    ) -> Self {
        let mut stage = preparation_fixture(0);
        stage.instance = resources.instance();
        stage.depth = resources.channel_depth();
        stage.flights =
            alloc::boxed::Box::leak(alloc::boxed::Box::new([Flight::FREE; 7])).as_mut_ptr();
        assert!(stage.depth <= 7);
        stage.image_object = maps[0].object();
        assert_eq!(
            stage.bind_prepared(resources, Some(storage), maps, scratch),
            Ok(true)
        );
        stage
    }
}

#[test]
fn pages_round_up_to_four_kib_and_refuse_overflow() {
    assert_eq!(pages(0), Ok(0));
    assert_eq!(pages(1), Ok(4096));
    assert_eq!(pages(4096), Ok(4096));
    assert_eq!(pages(4097), Ok(8192));
    assert_eq!(pages(usize::MAX), Err(Error::Capacity));
}

#[test]
fn descriptor_alignment_uses_the_granule_only_for_full_granules() {
    let granule = crate::gpu::page_tables::backing_geometry().granule as usize;
    assert_eq!(descriptor_alignment(granule - 1), 4096);
    assert_eq!(descriptor_alignment(granule), granule);
    assert_eq!(descriptor_alignment(granule * 3), granule);
}

#[test]
fn device_bytes_request_workspace_and_page_rounded_descriptors() {
    let granule = crate::gpu::page_tables::backing_geometry().granule;
    let execution = ExecutionLayout {
        staging: Some(StagingLayout { descriptors: 5000, push_words: 0, kernels: 0 }),
        frame: Layout::from_size_align(8, 8).unwrap(),
        workspace_bytes: 1,
    };
    let [workspace, descriptors] = Acceptance::device_bytes(execution).unwrap();
    let workspace = workspace.unwrap();
    assert_eq!(workspace.1, 2 << 20);
    assert!(workspace.0 >= 1);
    assert_eq!(descriptors, Some((8192, 4096)));
    let big = ExecutionLayout {
        staging: Some(StagingLayout { descriptors: granule as usize, push_words: 0, kernels: 0 }),
        ..execution
    };
    assert_eq!(Acceptance::device_bytes(big).unwrap()[1], Some((granule, granule)));
    let prepared = ExecutionLayout { staging: None, ..execution };
    assert_eq!(Acceptance::device_bytes(prepared).unwrap(), [Some(workspace), None]);
}

#[test]
fn metadata_layout_orders_regions_and_rounds_to_pages() {
    let execution = ExecutionLayout {
        staging: None,
        frame: Layout::from_size_align(24, 16).unwrap(),
        workspace_bytes: 0,
    };
    let layout = Acceptance::metadata_layout(execution, 2, 3, 4).unwrap();
    assert_eq!(layout.slots, 0);
    assert!(layout.refs >= MAPS * size_of::<Allocation>());
    assert!(layout.flights >= layout.refs + (2 + MAPS + 3) * size_of::<&Mapping>());
    assert!(layout.arguments >= layout.flights + 4 * size_of::<Flight>());
    assert_eq!(layout.arguments % 16, 0);
    assert_eq!(layout.allocation.size() % 4096, 0);
    assert!(layout.allocation.size() >= layout.arguments + 24);
    assert!(layout.allocation.align() >= 16);
    assert_eq!(
        Acceptance::metadata_layout(execution, usize::MAX, 1, 1).err(),
        Some(Error::Capacity)
    );
}
