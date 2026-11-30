// SPDX-License-Identifier: MIT
//! Joined native Body -> actual Acceptance binding -> retained first request.
//! Object/MMU/loader/Channel/Step protocols execute; DMA payloads and hardware
//! SYS releases are explicitly emulated. No model arithmetic is claimed.
extern crate std;
use super::{acceptance::Acceptance, body::Body, resources::Resources, ParsedParts, Parts};
use crate::image::modules::Registry;
use crate::model::program::test_support as support;
use crate::{
    gpu::{
        self,
        channel::{Aliases, Channel, Pending},
        execution::{Flight, GpuDevice, Key, Submission},
        page_tables::Mapping,
        program::Storage,
    },
    image::{Header, ProgramPayload, Programs},
    memory::state::transfer::MappedRange,
    memory::{self, ReservationSource, Tier},
    model::activation::*,
    model::runtime::Binding,
    ActivationStep, Result,
};
use core::cell::{RefCell, UnsafeCell};
use std::{boxed::Box, vec::Vec};
#[path = "../../../tests/support/model_modules.rs"]
mod model_modules;
mod paths {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tests/support/paths.rs"
    ));
}
type Bind = Box<
    dyn FnOnce(
        &dyn ActivationStep,
        Channel<'static>,
        &'static mut [Flight],
        Storage<'static>,
    ) -> core::result::Result<Binding<'static>, BindFailure<'static>>,
>;
struct NativeModel {
    header: Header,
    bind: RefCell<Option<Bind>>,
}
impl Model<'static> for NativeModel {
    fn facts(&self) -> Header {
        self.header
    }
    fn execution_graph(
        &self,
        _shape: crate::model::graph::ShapeClassId,
    ) -> crate::gpu::Result<crate::model::ModelGraphBinding<'_>> {
        unreachable!("only the mapped Acceptance handoff is exercised")
    }
    fn state_contract(&self) -> crate::model::StateContract {
        unreachable!("only the mapped Acceptance handoff is exercised")
    }
    fn validate_registry(&self, _registry: Registry<'_>) -> crate::gpu::Result<()> {
        unreachable!("only the mapped Acceptance handoff is exercised")
    }
    fn state_layout(&self) -> Result<StateLayout> {
        unreachable!("only the mapped Acceptance handoff is exercised")
    }
    fn execution_layout(&self, _registry: Registry<'_>) -> Result<ExecutionLayout> {
        unreachable!("only the mapped Acceptance handoff is exercised")
    }
    fn preparation_layout(
        &self,
        _shape: crate::model::graph::ShapeClassId,
        __registry: Registry<'_>,
        _state: StateLayout,
        _compute_units: u32,
    ) -> Result<Option<PreparationLayout>> {
        unreachable!("only the mapped Acceptance handoff is exercised")
    }
    fn preparation_layout_before_code(
        &self,
        _shape: crate::model::graph::ShapeClassId,
        _state: StateLayout,
        _bank: usize,
        _compute_units: u32,
    ) -> Result<Option<PreparationLayout>> {
        unreachable!("only the mapped Acceptance handoff is exercised")
    }
    fn eager_preparation_shape(&self) -> Option<crate::model::graph::ShapeClassId> {
        unreachable!("only the mapped Acceptance handoff is exercised")
    }
    unsafe fn initialize_inputs(
        &self,
        _range: MappedRange<'static>,
        _words: &'static mut [u64],
        _source: &'static mut dyn ReservationSource,
    ) -> Result<()> {
        unreachable!("only the mapped Acceptance handoff is exercised")
    }
    unsafe fn initialize_metadata(
        &self,
        _source: MappedRange<'static>,
        _cpu: &'static [UnsafeCell<u8>],
        _destination: MappedRange<'static>,
        _kv: MappedRange<'static>,
    ) -> Result<()> {
        unreachable!("only the mapped Acceptance handoff is exercised")
    }
    unsafe fn initialize_output(
        &self,
        _range: MappedRange<'static>,
        _cpu: &'static [UnsafeCell<i64>],
    ) -> Result<()> {
        unreachable!("only the mapped Acceptance handoff is exercised")
    }
    unsafe fn initialize_arguments(
        &self,
        _registry: Registry<'static>,
        _frame: &'static mut [u8],
        _kv: MappedRange<'static>,
        _stride: u64,
    ) -> Result<()> {
        unreachable!("only the mapped Acceptance handoff is exercised")
    }
    unsafe fn retire(&self) {
        unreachable!("only the mapped Acceptance handoff is exercised")
    }
    unsafe fn initialize_program_preparation(
        &self,
        _owner: u64,
        _preparation: crate::model::PreparationBinding<'static>,
    ) -> Result<()> {
        unreachable!("only the mapped Acceptance handoff is exercised")
    }
    unsafe fn bind_execution(
        &'static self,
        activation: &dyn ActivationStep,
        channel: Channel<'static>,
        _queue_id: u32,
        flights: &'static mut [Flight],
        _registry: Registry<'static>,
        storage: Storage<'static>,
        _mappings: &'static [&'static Mapping],
        _scratch: MappedRange<'static>,
        _kv_slots: u32,
        _compute_units: u32,
    ) -> core::result::Result<Binding<'static>, BindFailure<'static>> {
        (self.bind.borrow_mut().take().expect("one actual handoff"))(
            activation, channel, flights, storage,
        )
    }
}
pub(crate) struct Joined {
    pub resources: Resources<'static>,
    pub acceptance: Acceptance,
    body: Body,
    _host: crate::platform::objects::HostPool,
    source: &'static memory::Lease,
}
impl Joined {
    pub(crate) unsafe fn retire_source(&mut self) {
        assert!(self.body.retire().unwrap());
        let source = core::ptr::read(self.source);
        let id = source.object();
        crate::platform::objects::with_memory(|m| m.unpin(source)).unwrap();
        crate::platform::objects::with_memory(|m| m.free(id)).unwrap();
    }
}
pub(crate) unsafe fn accept(
    bind: Bind,
    storage: Storage<'static>,
    maps: &'static [&'static gpu::page_tables::Mapping],
    scratch: MappedRange<'static>,
) -> Joined {
    let host = crate::platform::objects::HostPool::new(32 << 20);
    let path = paths::present(paths::native_image("0.6b"));
    let (header, directory, payload) = support::current(&path);
    let directory = header
        .bind(Box::leak(directory.into_boxed_slice()))
        .unwrap();
    let payload =
        ProgramPayload::new(header.programs(), Box::leak(payload.into_boxed_slice())).unwrap();
    let programs = Programs::Native(directory);
    let owner = Box::leak(Box::new(support::Owner::new()));
    let mut code = Vec::new();
    let mut indices = Vec::new();
    let mut va = 0x2000000000;
    for (i, program) in programs.iter().enumerate() {
        let previous = crate::image::modules::upload::owner(&programs, i).unwrap();
        if previous != i {
            indices.push(indices[previous]);
            continue;
        }
        let cubin = gpu::Cubin::parse(payload.module(program.unwrap()).unwrap()).unwrap();
        let mapping = owner.map(va, cubin.image_bytes().unwrap() as u64);
        va += (mapping.bytes() + 0x1fffff) & !0x1fffff;
        indices.push(code.len());
        code.push(Box::leak(Box::new(mapping)) as &'static _);
    }
    let code_refs = Box::leak(
        indices
            .iter()
            .map(|&i| code[i])
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    );
    let modules =
        crate::image::modules::upload::Modules::new(programs, payload, code_refs).unwrap();
    let uploaded = Box::leak(Box::new(model_modules::upload(owner, modules)));
    let model = Box::leak(Box::new(NativeModel {
        header: directory.header,
        bind: RefCell::new(Some(bind)),
    }));
    let disk_bytes = std::fs::metadata(&path).unwrap().len();
    let source = crate::platform::objects::with_memory(|m| {
        m.add_range(
            Tier::Disk,
            memory::Range {
                address: 0,
                bytes: disk_bytes,
            },
        )?;
        let id = m.allocate(memory::Kind::Tensor, Tier::Disk, disk_bytes, 512)?;
        m.pin(id)
    })
    .unwrap();
    let source = Box::leak(Box::new(source));
    let parts = Parts {
        disk: crate::disk::weights::SourceDisk::without_io_fixture(disk_bytes),
        source,
        directory: ParsedParts::Native(header, directory),
        graph: None,
        next_step: 7,
        instance: 11,
    };
    let fifo = Box::leak(Box::new([0u64; 8]));
    let userd = Box::leak(Box::new([0u32; 36]));
    let bell = Box::leak(Box::new([0u32; 37]));
    let pending = Box::leak(Box::new([Pending::FREE; 7]));
    let channel = Channel::inherit_fenced(
        Aliases {
            fifo: fifo.as_mut_ptr(),
            entries: 8,
            userd: userd.as_mut_ptr(),
            userd_bytes: 144,
            doorbell: bell.as_mut_ptr(),
            doorbell_bytes: 148,
            token: 7,
        },
        memory::table::Table::from_raw_parts(pending.as_mut_ptr(), 7),
    )
    .unwrap();
    let flights = Box::leak(Box::new([Flight::FREE; 7]));
    let device = GpuDevice::new(channel, &[], flights).ok().unwrap();
    let command = Box::leak(Box::new(owner.map_in(Tier::Ram, 0xe900000000, 4096)));
    let commands = Box::leak(Box::new([0u32; 128]));
    let signal = Box::leak(Box::new(UnsafeCell::new(0u32)));
    let command_maps = Box::leak(Box::new([command as &'static _]));
    let key = Key {
        program: directory.header.key,
        segment: 0,
        bindings: 8,
    };
    let submission =
        Submission::copy(key, command.virtual_address(), 4, signal, 1, command_maps).unwrap();
    let mover = crate::gpu::device::mover::Mover::new(
        device,
        command_maps,
        commands,
        command.virtual_address(),
        signal,
        command.virtual_address() + 1024,
        Box::leak(Box::new([gpu::dma::DmaCopy {
            source: 0,
            destination: 0,
            bytes: 0,
            release: 0,
            value: 0,
        }])),
        key,
        4096,
    )
    .ok()
    .unwrap();
    let mut body = Body::joined_acceptance_fixture(parts, mover, submission, key, signal, 1);
    let mut resources = Resources::joined_acceptance_fixture(&mut body, model, uploaded);
    let acceptance = Acceptance::joined_fixture(&mut resources, storage, maps, scratch);
    Joined {
        resources,
        acceptance,
        body,
        source,
        _host: host,
    }
}
