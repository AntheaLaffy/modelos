// SPDX-License-Identifier: MIT
//! Actual Binding/Instance handoff and unload lifecycle. Device work and the
//! completed activation fence are emulated; no GPU or MMU completion is claimed.
use super::*;
use crate::gpu::execution::GpuDevice;
use crate::memory::Version;
use crate::model::runtime::{Binding as ModelBinding, DrainedStep, ProgramInfo, Round, Runtime};
use crate::{
    ActivationState, ActivationStep, Envelope, Identity, Image, Instance, InstanceState,
    InstanceWorkspace, InstanceWorkspaceLayout, Phase, Policy, Work,
};
extern crate std;
use std::{boxed::Box, cell::Cell, vec};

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
struct Port<'a>(&'a Cell<u32>, u64, Option<crate::Channel<'static>>);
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
    fn retire(&mut self, _: &dyn DrainedStep, _: &mut [u32], _: bool) -> Result<()> {
        Err(Error::State)
    }
    unsafe fn restore(&self, _: Work, _: &Version, _: &dyn ActivationStep) -> Result<()> {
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
        self.2.take().ok_or(Error::State)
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
    // The inherited idle channel has real ownership, but no device post is
    // made: all lifecycle activation/unmap fences below are emulated.
    struct ChannelMemory {fifo:[u64;8],userd:[u32;36],doorbell:[u32;37],pending:[crate::gpu::channel::Pending;7]}
    let memory=Box::leak(Box::new(ChannelMemory{fifo:[0;8],userd:[0;36],doorbell:[0;37],pending:[crate::gpu::channel::Pending::FREE;7]}));
    let channel=unsafe{crate::Channel::inherit_fenced(crate::gpu::channel::Aliases{
        fifo:memory.fifo.as_mut_ptr(),entries:8,userd:memory.userd.as_mut_ptr(),userd_bytes:144,
        doorbell:memory.doorbell.as_mut_ptr(),doorbell_bytes:148,token:7},
        crate::resources::table::Table::from_raw_parts(memory.pending.as_mut_ptr(),7)).unwrap()};
    let port = Box::leak(Box::new(Port(loads,1,Some(channel))));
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
        arenas: [None, None, None, None],
        slots: ptr::null_mut(),
        refs: ptr::null_mut(),
        flights: ptr::null_mut(),
        depth: 0,
        compute_units: 0,
        mapped: 0,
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
        mmu_error: None,
        instance: 1,
        image_key: 1,
        done: true,
        started: 0,
    };
    let identity = Identity {
        weights: [1; 32],
        code: [2; 32],
        layout: 1,
        platform: 120,
        adapter: 0,
    };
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
    let binding = stage.take_binding().unwrap();
    instance
        .bind_model_activation(binding, &Fenced(1))
        .unwrap_or_else(|_| panic!("binding handoff"));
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
            !crate::engine::Completed::recycled_acceptance(&stage, &instance.engine),
            "normal owner passes must keep the Ready Instance's stages"
        );
    }
    instance.quiesce().unwrap();
    assert_eq!(instance.state(), InstanceState::Drained);
    assert!(
        !crate::engine::Completed::recycled_acceptance(&stage, &instance.engine),
        "draining alone has not released the Engine's binding"
    );
    // Buffered growth demand drives the SAME park/reactivate handshake as
    // Completed::poll. No new Instance or copied Binding is substituted.
    instance.set_pending_state_tokens(0x8000);
    assert_eq!(instance.pending_state_tokens(),0x8000);
    instance.park().unwrap();let ticket=instance.placement_request().unwrap().ticket;
    let channel=instance.detach_placement_channel(ticket).unwrap();
    assert!(crate::engine::Completed::recycled_acceptance(&stage,&instance.engine));
    instance.complete_model_park(ticket,&Fenced(ticket+1)).unwrap();
    assert_eq!(instance.state(),InstanceState::Retained);
    instance.activate().unwrap();let ticket=instance.placement_request().unwrap().ticket;
    assert_eq!(instance.state(),InstanceState::Restoring);
    let port=Box::leak(Box::new(Port(loads,ticket+1,Some(channel))));
    stage.binding=Some(ModelBinding::after_retention(port).unwrap());
    let binding=stage.take_binding().unwrap();
    instance.bind_model_reactivation(binding,&Fenced(ticket+1),ticket)
        .unwrap_or_else(|_|panic!("same Instance rebuilt binding"));
    assert_eq!(instance.state(),InstanceState::Ready);assert_eq!(loads.get(),2);
    for _ in 0..3{assert!(!crate::engine::Completed::recycled_acceptance(&stage,&instance.engine),
        "a completed growth reactivation must keep its newly mapped command stages");}
    instance.quiesce().unwrap();
    instance.retire().unwrap();
    assert_eq!(instance.state(), InstanceState::Retired);
    assert!(instance.engine.native.is_none());
    assert!(crate::engine::Completed::recycled_acceptance(
        &stage,
        &instance.engine
    ));
    instance.activate().unwrap();
    assert_eq!(instance.state(), InstanceState::Restoring);
    assert!(instance.placement_request().unwrap().resident);
    assert!(
        crate::engine::Completed::recycled_acceptance(&stage, &instance.engine),
        "load after unload must rebuild the handed-off stages"
    );
}
