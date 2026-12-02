// SPDX-License-Identifier: MIT
//! Actual Binding/Instance handoff and unload lifecycle. Device work and the
//! completed activation fence are emulated; no GPU or MMU completion is claimed.
use super::*;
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
        layout,
        execution: ExecutionLayout {
            staging: layout,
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

#[test]
fn ready_instance_keeps_handed_off_acceptance_until_engine_unload() {
    // Acceptance retains its runtime for the boot lifetime. These tiny host
    // fixtures have the same stable lifetime; no device resources are leaked.
    let loads = Box::leak(Box::new(Cell::new(0)));
    let stopped = Box::leak(Box::new(Cell::new(true)));
    // The inherited idle channel has real ownership, but no device post is
    // made: all lifecycle activation/unmap fences below are emulated.
    struct ChannelMemory {
        fifo: [u64; 8],
        userd: [u32; 36],
        doorbell: [u32; 37],
        pending: [crate::gpu::channel::Pending; 7],
    }
    let memory = Box::leak(Box::new(ChannelMemory {
        fifo: [0; 8],
        userd: [0; 36],
        doorbell: [0; 37],
        pending: [crate::gpu::channel::Pending::FREE; 7],
    }));
    let channel = unsafe {
        crate::Channel::inherit_fenced(
            crate::gpu::channel::Aliases {
                fifo: memory.fifo.as_mut_ptr(),
                entries: 8,
                userd: memory.userd.as_mut_ptr(),
                userd_bytes: 144,
                doorbell: memory.doorbell.as_mut_ptr(),
                doorbell_bytes: 148,
                token: 7,
            },
            crate::resources::table::Table::from_raw_parts(memory.pending.as_mut_ptr(), 7),
        )
        .unwrap()
    };
    let port = Box::leak(Box::new(Port(loads, Some(channel), stopped)));
    let binding = ModelBinding::after_retention(port);
    let layout = StagingLayout {
        descriptors: 0,
        push_words: 0,
        kernels: 0,
    };
    // Metadata-only prepared stage: the exact Binding is transferred below.
    // No storage/MMU capability is fabricated or dereferenced by this fixture.
    let mut stage = Acceptance {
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
        layout,
        execution: ExecutionLayout {
            staging: layout,
            frame: core::alloc::Layout::new::<()>(),
            workspace_bytes: 0,
        },
        binding: Some(binding),
        refused_channel: None,
        failed: None,
        instance: 1,
        image_key: 1,
        image_object: crate::memory::ObjectId {
            namespace: 11,
            slot: 2,
        },
        done: true,
        started: 0,
        weights_done: true,
        weights_waited: false,
    };
    let identity = Identity {
        weights: [1; 32],
        code: [2; 32],
        layout: 1,
        platform: 120,
        adapter: 0,
    };
    assert_eq!(stage.image_key(), 1);
    let mut image = Image::candidate(
        identity,
        Envelope {
            host: 100,
            device: 100,
            weights_host: 20,
            weights_device: 20,
            request_host: 10,
            request_device: 10,
            max_prompt: 16,
            max_output: 16,
            max_sequence: 32,
            vocab: 100,
            max_batch: 1,
            prefill_quantum: 64,
        },
    );
    let workspace = InstanceWorkspaceLayout::for_image(&image).unwrap();
    let mut arena = vec![0u64; workspace.bytes.div_ceil(8)].into_boxed_slice();
    let mut slot = Box::<Instance<'_>>::new_uninit();
    let mut instance = unsafe {
        let workspace =
            InstanceWorkspace::bind(&image, arena.as_mut_ptr().cast(), arena.len() * 8).unwrap();
        let mut engine = crate::engine::Gpu::new();
        engine.load(&image).unwrap();
        let loaded = Box::new(
            crate::engine::policy::loaded::Policy::new(crate::engine::policy::loaded::DEFAULT)
                .unwrap(),
        );
        Instance::loaded_into(
            slot.as_mut_ptr(),
            1,
            image,
            engine,
            Policy::RoundRobin,
            loaded,
            workspace,
        );
        slot.assume_init()
    };
    crate::engine::image_activation::bind_to(
        &mut instance,
        crate::image::activation::registration::PreparedBinding {
            acceptance: &mut stage,
            step: 1,
            reactivation: None,
        },
    )
    .unwrap_or_else(|_| panic!("Engine consumes original prepared binding"));
    assert_eq!(instance.state(), InstanceState::Ready);
    assert_eq!(loads.get(), 1);
    assert!(stage.is_prepared());
    assert!(!stage.has_binding());
    assert!(
        instance.engine.native.is_some(),
        "the binding moved to the Engine"
    );
    for _ in 0..3 {
        assert!(
            !crate::engine::image_activation::Completed::recycled_acceptance(
                &stage,
                &instance.engine
            ),
            "normal owner passes must keep the Ready Instance's stages"
        );
    }
    instance.quiesce().unwrap();
    assert_eq!(instance.state(), InstanceState::Drained);
    assert!(
        !crate::engine::image_activation::Completed::recycled_acceptance(&stage, &instance.engine),
        "draining alone has not released the Engine's binding"
    );
    // Buffered growth demand drives the SAME park/reactivate handshake as
    // Completed::poll. No new Instance or copied Binding is substituted.
    instance.set_pending_state_tokens(0x8000);
    assert_eq!(instance.pending_state_tokens(), 0x8000);
    instance.park().unwrap();
    let ticket = instance.placement_request().unwrap().ticket;
    let channel = instance.detach_placement_channel().unwrap();
    assert!(
        crate::engine::image_activation::Completed::recycled_acceptance(&stage, &instance.engine)
    );
    instance.complete_model_park(ticket + 1).unwrap();
    assert_eq!(instance.state(), InstanceState::Retained);
    instance.activate().unwrap();
    let ticket = instance.placement_request().unwrap().ticket;
    assert_eq!(instance.state(), InstanceState::Restoring);
    let port = Box::leak(Box::new(Port(loads, Some(channel), stopped)));
    stage.binding = Some(ModelBinding::after_retention(port));
    crate::engine::image_activation::bind_to(
        &mut instance,
        crate::image::activation::registration::PreparedBinding {
            acceptance: &mut stage,
            step: ticket + 1,
            reactivation: Some(ticket),
        },
    )
    .unwrap_or_else(|_| panic!("Engine consumes same Instance rebuilt binding"));
    assert_eq!(instance.state(), InstanceState::Ready);
    assert_eq!(loads.get(), 2);
    for _ in 0..3 {
        assert!(
            !crate::engine::image_activation::Completed::recycled_acceptance(
                &stage,
                &instance.engine
            ),
            "a completed growth reactivation must keep its newly mapped command stages"
        );
    }
    // A resource owner keeps the real Object/lease while a model borrows its
    // metadata. Clearing that private view must precede physical retirement.
    let mut objects = crate::memory::ObjectMemory::<4, 8>::new(119);
    objects
        .add_range(
            Tier::Ram,
            crate::memory::Range {
                address: 0x100000,
                bytes: 4096,
            },
        )
        .unwrap();
    let backing = objects
        .allocate(Kind::Program, Tier::Ram, 4096, 4096)
        .unwrap();
    let pin = objects.pin(backing).unwrap();
    let model_view = Cell::new(Some(backing));
    let retire_calls = Cell::new(0);
    let mut retiring = false;
    instance.quiesce().unwrap();
    instance.retire().unwrap();
    assert_eq!(instance.state(), InstanceState::Retired);
    assert!(instance.engine.native.is_none());
    assert!(
        crate::engine::image_activation::Completed::recycled_acceptance(&stage, &instance.engine)
    );
    crate::engine::image_activation::Completed::begin_retirement(&mut retiring, || {
        assert_eq!(model_view.take(), Some(backing));
        retire_calls.set(retire_calls.get() + 1);
    });
    assert!(retiring);
    assert_eq!(model_view.get(), None);
    assert_eq!(objects.free(backing), Err(crate::memory::Error::Busy));
    instance.activate().unwrap();
    assert_eq!(instance.state(), InstanceState::Restoring);
    assert!(instance.placement_request().unwrap().resident);
    assert!(
        crate::engine::image_activation::Completed::recycled_acceptance(&stage, &instance.engine),
        "load after unload must rebuild the handed-off stages"
    );
    // Retirement of an earlier stage may clear Acceptance::done while a new
    // load has already changed Instance state. The latched pass must not use
    // the model pointer that Code retirement removed, or retire it twice.
    stage.done = false;
    for _ in 0..3 {
        crate::engine::image_activation::Completed::begin_retirement(&mut retiring, || {
            panic!("retirement retry must not consult an already retired model");
        });
    }
    assert_eq!(retire_calls.get(), 1);
    objects.unpin(pin).unwrap();
    objects.free(backing).unwrap();
    assert_eq!(model_view.get(), None);
    // A stale placement reply must return the SAME original Binding and its
    // channel to Acceptance; no extra runtime load or Ready transition occurs.
    let ticket = instance.placement_request().unwrap().ticket;
    let channel = instance.engine.released.take().unwrap();
    let put = channel.put();
    stopped.set(false);
    let port = Box::leak(Box::new(Port(loads, Some(channel), stopped)));
    stage.binding = Some(ModelBinding::after_retention(port));
    stage.done = true;
    let error = crate::engine::image_activation::bind_to(
        &mut instance,
        crate::image::activation::registration::PreparedBinding {
            acceptance: &mut stage,
            step: ticket + 1,
            reactivation: Some(ticket + 1),
        },
    );
    assert_eq!(error, Err(Error::State));
    assert!(
        stage.has_binding(),
        "refusal retains original runtime/channel owner"
    );
    assert!(
        !stage.is_prepared(),
        "refused stage cannot emit another Ready result"
    );
    assert!(stage.detach_refused_binding().is_none());
    stopped.set(true);
    assert_eq!(stage.detach_refused_binding().unwrap().put(), put);
    assert!(stage.detach_refused_binding().is_none() && !stage.has_binding());
    assert!(!stage.is_prepared());
    assert_eq!(instance.state(), InstanceState::Restoring);
    assert!(instance.engine.native.is_none());
    assert_eq!(loads.get(), 2);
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
            stage.bind_prepared(resources, storage, maps, scratch),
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
        staging: StagingLayout { descriptors: 5000, push_words: 0, kernels: 0 },
        frame: Layout::from_size_align(8, 8).unwrap(),
        workspace_bytes: 1,
    };
    let [workspace, descriptors] = Acceptance::device_bytes(execution).unwrap();
    assert_eq!(workspace.1, 2 << 20);
    assert!(workspace.0 >= 1);
    assert_eq!(descriptors, (8192, 4096));
    let big = ExecutionLayout {
        staging: StagingLayout { descriptors: granule as usize, push_words: 0, kernels: 0 },
        ..execution
    };
    assert_eq!(Acceptance::device_bytes(big).unwrap()[1], (granule, granule));
}

#[test]
fn metadata_layout_orders_regions_and_rounds_to_pages() {
    let execution = ExecutionLayout {
        staging: StagingLayout { descriptors: 0, push_words: 0, kernels: 0 },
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
