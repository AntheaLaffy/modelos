// SPDX-License-Identifier: MIT
//! Actual Binding/Instance handoff and unload lifecycle. Device work and the
//! completed activation fence are emulated; no GPU or MMU completion is claimed.
use super::*;
use crate::gpu::execution::GpuDevice;
use crate::memory::Version;
use crate::model::runtime::{Binding as ModelBinding, ProgramInfo, Round, Runtime};
use crate::{
    ActivationState, ActivationStep, Envelope, Identity, Image, Instance, InstanceState,
    InstanceWorkspace, InstanceWorkspaceLayout, Phase, Policy, Work,
};
extern crate std;
use std::{boxed::Box, cell::Cell, vec};

fn preparation_fixture(started: u64) -> Acceptance {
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
        bind_step: c"prepare",
        mmu_error: None,
        instance: 1,
        image_key: 1,
        image_object: crate::memory::ObjectId {
            namespace: 11,
            slot: 2,
            generation: 3,
        },
        instance_object: crate::memory::ObjectId {
            namespace: 12,
            slot: 4,
            generation: 5,
        },
        done: false,
        started,
        weights_done: false,
        weights_waited: false,
    }
}

#[test]
fn preparation_mapping_count_is_validated_before_raw_reference_publication() {
    let mappings: [Option<&Mapping>; 0] = [];
    assert_eq!(
        Acceptance::validate_preparation_mapping_count(&mappings, 0),
        Ok(())
    );
    assert_eq!(
        Acceptance::validate_preparation_mapping_count(&mappings, 1),
        Err(Error::State)
    );
}

#[test]
fn program_binding_identity_keeps_every_owner_capability() {
    use crate::model::program::BindingDomain;

    let stage = preparation_fixture(7);
    let space = crate::memory::ObjectId {
        namespace: 21,
        slot: 6,
        generation: 7,
    };
    let context = crate::memory::ObjectId {
        namespace: 22,
        slot: 8,
        generation: 9,
    };
    let channel = crate::memory::ObjectId {
        namespace: 23,
        slot: 10,
        generation: 11,
    };
    let identity = stage
        .program_binding_identity(13, space, context, channel)
        .unwrap();
    let image = crate::memory::ObjectId {
        namespace: 11,
        slot: 2,
        generation: 3,
    };
    let instance = crate::memory::ObjectId {
        namespace: 12,
        slot: 4,
        generation: 5,
    };
    assert_eq!(identity.image(), image);
    assert_eq!(
        identity.domain(),
        BindingDomain::new(13, instance, space, context, channel).unwrap()
    );
    assert_eq!(
        stage.program_binding_identity(0, space, context, channel),
        Err(Error::Invalid)
    );
    assert_eq!(
        stage.program_binding_identity(
            13,
            space,
            crate::memory::ObjectId {
                generation: 0,
                ..context
            },
            channel,
        ),
        Err(Error::Invalid)
    );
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

#[test]
fn immediate_weight_defaults_and_refusals_keep_the_existing_acceptance_origin() {
    let mut immediate = preparation_fixture(7);
    assert_eq!(immediate.prepare_weights(100, || Ok(true)), Ok(true));
    assert_eq!(immediate.started, 7);
    let mut refused = preparation_fixture(7);
    assert_eq!(
        refused.prepare_weights(100, || Err(Error::Engine)),
        Err(Error::Engine)
    );
    assert_eq!(refused.started, 7);
    assert_eq!(refused.bind_step(), c"weights");
    assert!(!refused.weights_done);
    assert!(!refused.is_prepared());
}

#[test]
fn fragmented_acceptance_workspace_waits_for_idle_reclamation_before_any_owner_is_created() {
    // The runtime copy reached Acceptance with enough total free VRAM but
    // no contiguous workspace extent. Use its actual requested geometry;
    // all physical Objects below are canonical Memory, not a GPU Ready proof.
    let execution = ExecutionLayout {
        staging: StagingLayout {
            descriptors: 0x12de00,
            push_words: 0x2668,
            kernels: 0,
        },
        frame: core::alloc::Layout::new::<()>(),
        workspace_bytes: 0x28798800,
    };
    let mut memory = crate::memory::ObjectMemory::<16, 16>::new(94);
    memory
        .add_range(
            Tier::Vram,
            crate::memory::Range {
                address: 2 << 20,
                bytes: 2 << 30,
            },
        )
        .unwrap();
    let mut blocks = [None; 4];
    for block in &mut blocks {
        *block = Some(
            memory
                .allocate(Kind::Tensor, Tier::Vram, 512 << 20, 2 << 20)
                .unwrap(),
        );
    }
    memory.free(blocks[0].take().unwrap()).unwrap();
    memory.free(blocks[2].take().unwrap()).unwrap();
    let requests = Acceptance::device_bytes(execution).unwrap();
    assert_eq!(requests[0], (0x28800000, 2 << 20));
    assert!(memory.stats(Tier::Vram).free_bytes >= requests[0].0 + requests[1].0);
    assert_eq!(
        memory.allocate(Kind::Tensor, Tier::Vram, requests[0].0, requests[0].1),
        Err(crate::memory::Error::NoSpace)
    );
    let before = memory.stats(Tier::Vram);
    assert!(Acceptance::needs_room_in(execution, &memory).unwrap());
    assert_eq!(
        memory.stats(Tier::Vram),
        before,
        "preflight allocates no command backing or mapping"
    );
    // An actually retired idle victim returns its SAME original Object.
    memory.free(blocks[1].take().unwrap()).unwrap();
    assert!(!Acceptance::needs_room_in(execution, &memory).unwrap());
    let workspace = memory
        .allocate(Kind::Tensor, Tier::Vram, requests[0].0, requests[0].1)
        .unwrap();
    let descriptors = memory
        .allocate(Kind::Program, Tier::Vram, requests[1].0, requests[1].1)
        .unwrap();
    memory.free(descriptors).unwrap();
    memory.free(workspace).unwrap();
    for block in blocks.into_iter().flatten() {
        memory.free(block).unwrap();
    }
    assert_eq!(memory.stats(Tier::Vram).free_bytes, 2 << 30);
}

#[test]
fn acceptance_preflight_includes_ram_commands_even_without_a_model_argument_frame() {
    let execution = ExecutionLayout {
        staging: StagingLayout {
            descriptors: 4096,
            push_words: 64,
            kernels: 0,
        },
        frame: core::alloc::Layout::new::<()>(),
        workspace_bytes: 2 << 20,
    };
    let mut memory = crate::memory::ObjectMemory::<8, 16>::new(99);
    for tier in [Tier::Ram, Tier::Vram] {
        memory
            .add_range(
                tier,
                crate::memory::Range {
                    address: 2 << 20,
                    bytes: 64 << 20,
                },
            )
            .unwrap();
    }
    let mut retained = vec![];
    for _ in 0..4 {
        retained.push(
            memory
                .allocate(Kind::Tensor, Tier::Ram, 4096, 4096)
                .unwrap(),
        );
    }
    let before = memory.stats(Tier::Vram);
    assert!(Acceptance::needs_room_in(execution, &memory).unwrap());
    assert_eq!(memory.occupancy(), (4, 4));
    assert_eq!(memory.stats(Tier::Vram), before);
    memory.free(retained.pop().unwrap()).unwrap();
    assert!(!Acceptance::needs_room_in(execution, &memory).unwrap());
    for id in retained {
        memory.free(id).unwrap();
    }
}

struct Fenced(u64);
impl ActivationStep for Fenced {
    fn activation_id(&self) -> u64 {
        self.0
    }
    fn activation_batch_empty(&self) -> bool {
        true
    }
    fn activation_state(&self) -> ActivationState {
        ActivationState::Complete
    }
}
struct Port<'a>(
    &'a Cell<u32>,
    u64,
    Option<crate::Channel<'static>>,
    &'a Cell<bool>,
);
impl<'a> Runtime<'a> for Port<'_> {
    fn activation_id(&self) -> u64 {
        self.1
    }
    fn load(&mut self, _: &Image) -> Result<()> {
        self.0.set(self.0.get() + 1);
        Ok(())
    }
    fn retain_binding(&mut self, _: u64) {}
    fn queue_id(&self) -> u32 {
        0
    }
    fn device_mut(&mut self) -> &mut GpuDevice<'a, 'a> {
        panic!("no device work in lifecycle fixture")
    }
    unsafe fn queue(&mut self, _: Round<'_, 'a>) -> Result<()> {
        Err(Error::State)
    }
    fn validate_image(&self, _: &Image) -> Result<()> {
        Ok(())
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
    ) -> Result<usize> {
        Err(Error::State)
    }
    fn retire(&mut self, _: crate::model::program::RetiredStep<'_>, _: &mut [u32]) -> Result<()> {
        Err(Error::State)
    }
    unsafe fn restore(
        &self,
        _: Work,
        _: &Version,
        _: &crate::model::program::CompletedStep<'_>,
    ) -> Result<()> {
        Err(Error::State)
    }
    fn version(&self, _: Work) -> Result<Version> {
        Err(Error::State)
    }
    fn info(&self) -> Option<ProgramInfo> {
        None
    }
    fn descriptors(&self) -> Option<&[u8]> {
        None
    }
    fn detach(&mut self) -> Result<crate::Channel<'a>> {
        if !self.3.get() {
            return Err(Error::State);
        }
        self.2.take().ok_or(Error::State)
    }
    fn is_idle(&self) -> bool {
        true
    }
}

fn ready_resource_facts(
    instance: u64,
    activation: u64,
) -> crate::image::activation::resources::ReadyFacts {
    use crate::image::activation::resources::{
        Dependencies, ReadyFacts, RequirementIdentity, Requirements, ResourceGrant,
        ResourcePlanIdentity,
    };
    let empty = crate::memory::Ask {
        bytes: 0,
        alignment: 1,
        pieces: false,
    };
    let identity = RequirementIdentity::new(activation).unwrap();
    let requirements = Requirements::new(identity, [empty; 7], [empty; 3]);
    ReadyFacts {
        instance,
        instance_generation: instance,
        activation_generation: activation,
        grant: Some(ResourceGrant {
            identity: activation,
            plan: ResourcePlanIdentity {
                requirements: identity,
                budget_generation: 0,
            },
            requirements,
        }),
        unmet: Dependencies::NONE,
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
    let port = Box::leak(Box::new(Port(loads, 1, Some(channel), stopped)));
    let binding = ModelBinding::after_retention(port).unwrap();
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
        bind_step: c"prepare",
        mmu_error: None,
        instance: 1,
        image_key: 1,
        image_object: crate::memory::ObjectId {
            namespace: 11,
            slot: 2,
            generation: 3,
        },
        instance_object: crate::memory::ObjectId {
            namespace: 12,
            slot: 4,
            generation: 5,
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
    image.validate(identity).unwrap();
    let workspace = InstanceWorkspaceLayout::for_image(&image).unwrap();
    let mut arena = vec![0u64; workspace.bytes.div_ceil(8)].into_boxed_slice();
    let mut slot = Box::<Instance<crate::engine::ModelGpu<'_>>>::new_uninit();
    let mut instance = unsafe {
        let workspace =
            InstanceWorkspace::bind(&image, arena.as_mut_ptr().cast(), arena.len() * 8).unwrap();
        Instance::load_into(
            slot.as_mut_ptr(),
            image,
            crate::engine::ModelGpu::new(),
            Policy::RoundRobin,
            workspace,
        )
        .unwrap();
        slot.assume_init()
    };
    crate::engine::image_activation::bind_to(
        &mut instance,
        crate::image::activation::registration::PreparedBinding {
            acceptance: &mut stage,
            step: &Fenced(1),
            resource_facts: ready_resource_facts(1, 1),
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
    let channel = instance.detach_placement_channel(ticket).unwrap();
    assert!(
        crate::engine::image_activation::Completed::recycled_acceptance(&stage, &instance.engine)
    );
    instance
        .complete_model_park(ticket, &Fenced(ticket + 1))
        .unwrap();
    assert_eq!(instance.state(), InstanceState::Retained);
    instance.activate().unwrap();
    let ticket = instance.placement_request().unwrap().ticket;
    assert_eq!(instance.state(), InstanceState::Restoring);
    let port = Box::leak(Box::new(Port(loads, ticket + 1, Some(channel), stopped)));
    stage.binding = Some(ModelBinding::after_retention(port).unwrap());
    crate::engine::image_activation::bind_to(
        &mut instance,
        crate::image::activation::registration::PreparedBinding {
            acceptance: &mut stage,
            step: &Fenced(ticket + 1),
            resource_facts: ready_resource_facts(1, ticket + 1),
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
    let port = Box::leak(Box::new(Port(loads, ticket + 1, Some(channel), stopped)));
    stage.binding = Some(ModelBinding::after_retention(port).unwrap());
    stage.done = true;
    let error = crate::engine::image_activation::bind_to(
        &mut instance,
        crate::image::activation::registration::PreparedBinding {
            acceptance: &mut stage,
            step: &Fenced(ticket + 1),
            resource_facts: ready_resource_facts(1, ticket + 1),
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
    assert_eq!(stage.binding.as_ref().unwrap().activation_id(), ticket + 1);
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
#[test]
fn prefill_descriptor_backing_maps_without_one_table_object_per_two_mib() {
    use crate::gpu::page_tables::{Hardware, PageTables, Quiescent};
    use crate::memory::{self, Location, ObjectMemory, Range};
    use std::collections::BTreeMap;
    struct Mmu {
        words: BTreeMap<(u32, u64), u64>,
        ready: bool,
    }
    impl Hardware for Mmu {
        type Fence = u64;
        fn read(&mut self, p: Location) -> memory::Result<u64> {
            Ok(*self.words.get(&(p.tier as u32, p.address)).unwrap_or(&0))
        }
        fn write(&mut self, p: Location, v: u64) -> memory::Result<()> {
            self.words.insert((p.tier as u32, p.address), v);
            Ok(())
        }
        fn flush(&mut self) -> memory::Result<()> {
            Ok(())
        }
        fn invalidate(&mut self, _: Location) -> memory::Result<u64> {
            Ok(1)
        }
        fn completed(&mut self, _: &u64) -> memory::Result<bool> {
            Ok(self.ready)
        }
    }
    let descriptor_bytes = pages(515_177_472).unwrap();
    assert_eq!(descriptor_bytes, 515_178_496);
    let alignment = descriptor_alignment(descriptor_bytes) as u64;
    let mut memory = ObjectMemory::<64, 128>::new(19);
    // Deliberately start after a small allocation's page so old PAGE
    // alignment cannot accidentally receive an aligned 2 MiB allocation.
    for (tier, address) in [(Tier::Ram, 0x1_0000_1000), (Tier::Vram, 0x20_1000)] {
        memory
            .add_range(
                tier,
                Range {
                    address,
                    bytes: 2 << 30,
                },
            )
            .unwrap();
    }
    let mut tables = PageTables::<32>::new(
        Location {
            tier: Tier::Vram,
            address: 0x80000,
        },
        Range {
            address: 0x40_0000_0000,
            bytes: 4 << 30,
        },
    )
    .unwrap();
    let mut mmu = Mmu {
        words: BTreeMap::new(),
        ready: false,
    };
    let quiet = unsafe { Quiescent::after_work_fence() };
    let before = memory.objects().count();
    let arguments = Acceptance::metadata_layout(
        ExecutionLayout {
            staging: StagingLayout {
                descriptors: 4096,
                push_words: 64,
                kernels: 0,
            },
            frame: core::alloc::Layout::from_size_align((512 << 20) + 4096, 4096).unwrap(),
            workspace_bytes: 2 << 20,
        },
        55,
        0,
        128,
    )
    .unwrap();
    assert!(arguments.slots < arguments.refs);
    assert!(arguments.refs < arguments.flights);
    assert!(arguments.flights < arguments.arguments);
    assert_eq!(arguments.arguments % 4096, 0);
    assert_eq!(
        arguments.allocation.size(),
        arguments.arguments + (512 << 20) + 4096,
        "only the original page tail is charged"
    );
    // The model's coherent argument frame uses the same original MMU path
    // as descriptors. Nonempty owner metadata precedes its large payload.
    for (tier, base, bytes, alignment) in [
        (Tier::Ram, 0x40_0000_1000u64, descriptor_bytes, alignment),
        (Tier::Vram, 0x40_8000_1000, descriptor_bytes, alignment),
        (
            Tier::Ram,
            0x40_c000_1000,
            arguments.allocation.size(),
            arguments.allocation.align() as u64,
        ),
    ] {
        let id = memory
            .allocate(Kind::Program, tier, bytes as u64, alignment)
            .unwrap();
        let va = (base + alignment - 1) & !(alignment - 1);
        let pending = tables
            .map(&mut memory, &mut mmu, id, va, &quiet)
            .unwrap_or_else(|e| panic!("descriptor map must fit original table records: {e:?}"));
        let pending = match pending.finish(&mut tables, &mut mmu) {
            Err((memory::Error::Busy, pending)) => pending,
            _ => panic!("a submitted MMU update grants no Mapping before its fence"),
        };
        mmu.ready = true;
        let mapping = pending.finish(&mut tables, &mut mmu).ok().unwrap();
        assert_eq!(mapping.bytes(), bytes as u64);
        assert_eq!(mapping.virtual_address(), va);
        assert_eq!(mapping.granule_bytes(), 2 << 20);
        mmu.ready = false;
        // Keep both mappings pinned, as Acceptance does until model drainage.
    }
    assert!(
        memory.objects().count() - before <= 16,
        "mapping metadata must follow aligned body plus tail"
    );
    assert!(!tables.uncertain());
    assert_eq!(
        descriptor_alignment(4096),
        4096,
        "small native descriptors keep page alignment"
    );
}

#[test]
fn completed_maps_do_not_mislabel_a_later_binding_failure() {
    let mut stage = preparation_fixture(1);
    stage.mapped = stage.map_count();
    stage.bind_step = c"take_channel";
    stage.failed = Some(Error::State);
    assert_eq!(stage.errors().0, stage.map_count());
    assert_eq!(stage.bind_step(), c"take_channel");
    assert!(!stage.is_prepared());
    assert!(!stage.has_binding());
}
