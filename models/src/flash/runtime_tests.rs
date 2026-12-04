// SPDX-License-Identifier: MIT
//! Flash's OS runtime slot: requests it retains, and the round it publishes.
use super::*;
use modelos_core::Handle;

extern crate std;
#[path = "../../../tests/support/preparation.rs"]
mod preparation_support;

/// Read the retained original capture for ABI tests without writing an Image.
pub(crate) fn original_capture(query: &str) -> serde_json::Value {
    let setup = r#"
import json
from pathlib import Path
from kernels.capture.offload.prefill_state import OriginalPrograms
r=Path('/workspaces/modelos/jobs/item9-flash-agent-8k-20261123')
recipe=json.loads(Path('kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-live8/flash-parts.json']['offload_data']
a=OriginalPrograms(recipe['prefill_executable'],r/'capture-linked',r/'family/programs',r/'family/controls',kernel_modules=recipe['prefill_kernel_modules'])
"#;
    let output = std::process::Command::new("python3")
        .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap())
        .arg("-c").arg(std::format!("{setup}\n{query}"))
        .output().unwrap();
    assert!(output.status.success(), "{}", std::string::String::from_utf8_lossy(&output.stderr));
    serde_json::from_slice(&output.stdout).unwrap()
}

fn work(handle: u32, request: u32) -> Work {
    Work {
        handle: Handle {
            slot: handle,
        },
        request,
        position: 0,
        token: 1,
        count: 1,
    }
}

impl<'a> FlashSlot<'a> {
    /// Production model, frame, cache and workers; only hardware is absent.
    pub(crate) fn device_less(
        model: &'a Model<'a>,
        composition: &'a Composition<'a>,
        native_execution: &'a NativeExecutionFrame<'a>,
        filler: &'a crate::flash::walk::Filler,
    ) -> Self {
        use core::cell::UnsafeCell;
        use modelos_core::model::Factory;
        use std::{alloc::{alloc, Layout}, boxed::Box};
        let layout = Layout::new::<crate::activation::FlashContext<'a>>();
        let context = unsafe { alloc(layout) };
        assert!(!context.is_null());
        // Use the existing Factory and its real worker registrations. The
        // test process retains these context frames for every borrowed slot.
        unsafe { crate::activation::FACTORY.bind_graph(model.image(),
            core::slice::from_raw_parts_mut(context, layout.size())) }.unwrap();
        let workers = unsafe { &*context.cast::<crate::activation::FlashContext<'a>>() };
        // The hardware seam supplies one ledger/backing; reservations, pins,
        // logical capacity and Versions use the production owner unchanged.
        use modelos_core::memory::{KvBacking, KvPool, ObjectMemory, Range, Tier};
        let memory = Box::leak(Box::new(ObjectMemory::new(901)));
        memory.add_range(Tier::Ram, Range { address: 4096, bytes: 4096 }).unwrap();
        let context = native_execution.layout().sequence_capacity;
        let backing = KvBacking::reserve(memory, Tier::Ram, 4096, 4096,
            context * native_execution.layout().banks, context).unwrap();
        let pool = Box::leak(Box::new(KvPool::from_backing(backing).unwrap()));
        unsafe { modelos_core::model::Model::initialize_inputs(workers, native_execution.host, &mut [], pool, memory) }.unwrap();
        let residency = Box::leak((0..model.experts().layers() * model.experts().experts())
            .map(|_| UnsafeCell::new(-1)).collect::<std::vec::Vec<_>>().into_boxed_slice());
        let resident = unsafe { ResidentSources::after_activation(model.live().plan.cache_base, model.experts().experts(), residency, &[], 0) };
        unsafe { PromptBody::bind(model, composition, resident) };
        Self {
            composition,
            native_execution,
            state_banks: [None; MAX_REQUESTS],
            model,
            device: None, #[cfg(target_os = "linux")] vendor: None,
            queue_id: 0,
            requests: [const { None }; MAX_REQUESTS],
            registry: modelos_core::image::modules::Registry { entries: &[] },
            windows: DriverWindows { shared: 0x5000000000, local: 0x5800000000 },
            local: LocalStorage { address: 0, bytes: 0, bytes_per_thread: 0, tpc_slots: 0 },
            mappings: &[],
            native: None,
            draft_outcome: None,
            lookup: None,
            prefill: false,
            alone_windows: 0,
            cpu: None,
            copy_lease: None,
            workers,
            filler,
        }
    }
}

#[test]
fn a_request_is_retained_by_value_and_released_by_handle() {
    std::thread::Builder::new().stack_size(32 << 20).spawn(|| {
        use modelos_core::model::Runtime as _;
        let data = physical_parts().unwrap();
        let model = Model::parse(&data).unwrap();
        let mut live = *model.live();
        live.slots.count = 2;
        model.native_live.set(&live);
        with_committed_slot(&model, |slot| {
            let prompt = [5u32, 6, 7];
            let w = work(1, 2);
            slot.reserve(w, &prompt, 16).unwrap();
            let reservation = &slot.requests[1].as_ref().unwrap().reservation;
            assert_eq!(reservation.capacity(), 19);
            let (_, memory) = slot.workers.reservations.get();
            assert_eq!(unsafe { &mut *memory }.free(reservation.object()), Err(modelos_core::memory::Error::Busy));
            let retained = slot.requests[1].as_ref().unwrap().prompt.as_ptr();
            assert_eq!(slot.prompt(w).unwrap(), &prompt[..], "the retained copy");
            // A second admitted request owns a distinct retained token slice.
            slot.reserve(work(0, 4), &[8, 9], 16).unwrap();
            assert_eq!(slot.prompt(w).unwrap(), &prompt[..]);
            assert_eq!(slot.prompt(work(0, 4)).unwrap(), &[8, 9]);
            slot.release(work(0, 4)).unwrap();
            slot.release(w).unwrap();
            assert!(
                slot.prompt(w).is_err(),
                "a released request is not readable"
            );
            assert!(slot.release(w).is_err());
            let reused = work(w.handle.slot, 99);
            slot.reserve(reused, &[42], 1).unwrap();
            assert_eq!(slot.requests[1].as_ref().unwrap().prompt.as_ptr(), retained);
            assert_eq!(slot.prompt(reused).unwrap(), &[42]);
            slot.release(reused).unwrap();
        });
        model.native_live.set(core::ptr::null());

    }).unwrap().join().unwrap();
}

/// The parts of the build's `MOSFLC01` container: the directory bytes the
/// graph Image parses. `None` when this host has no model disk.
mod paths {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tests/support/paths.rs"
    ));
    extern crate std;

}

pub(crate) fn physical_parts() -> Option<std::vec::Vec<u8>> {
    // `MODELOS_FLASH_PARTS` selects another disk, as the integration tests
    // do; the default is the one `paths.toml` names.
    let path = std::env::var("MODELOS_FLASH_PARTS")
        .unwrap_or_else(|_| paths::flash_parts().to_string_lossy().into_owned());
    physical_parts_from(path)
}

pub(crate) fn physical_parts_from(path: impl AsRef<std::path::Path>) -> Option<std::vec::Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let path = path.as_ref();
    let mut file = std::fs::File::open(path).ok()?;
    let lease = paths::image_lease();
    let capacity = file.metadata().ok()?.len();
    let mut header = [0u8; 512];
    file.read_exact(&mut header).ok()?;
    let at = |at: usize| u64::from_le_bytes(header[at..at + 8].try_into().unwrap());
    let (directory, bytes) = (at(48), at(56));
    if &header[..8] != b"MOSFLC01" || directory > capacity || bytes > capacity - directory {
        return None;
    }
    let mut input = std::vec![0; usize::try_from(bytes).ok()?];
    file.seek(SeekFrom::Start(directory)).ok()?;
    file.read_exact(&mut input).ok()?;
    drop(lease);
    architecture::declare(&mut input, path);
    catalogue::attach(&mut input);
    Some(input)
}

#[path = "../../../tests/support/flash_arch.rs"]
mod architecture;

#[path = "../../../tests/support/gpu_program.rs"]
mod support;

/// Real host MMU mappings for the selected declaration's Tensor aliases.
pub(crate) fn mapped_aliases(aliases: impl IntoIterator<Item = (u64, u64)>)
    -> (std::boxed::Box<support::Owner>, std::vec::Vec<Mapping>)
{
    let aliases: std::vec::Vec<_> = aliases.into_iter().collect();
    std::thread::Builder::new().stack_size(32 << 20).spawn(move || {
        let mut owner = std::boxed::Box::new(support::Owner::new());
        let maps = aliases.into_iter().enumerate().map(|(i, (va, bytes))| {
            owner.map(if va == 0 { 0x200000000000 + i as u64 * 0x1000000000 } else { va }, bytes)
        }).collect();
        (owner, maps)
    }).unwrap().join().unwrap()
}
pub(crate) fn mapped_weights(model: &Model<'_>)
    -> (std::boxed::Box<support::Owner>, std::vec::Vec<Mapping>)
{
    let source = &model.image().tensors;
    mapped_aliases((0..source.maps()).map(|i| {
        let alias = source.alias(i);
        (alias.va, source.bank(alias.bank).bytes)
    }))
}

pub(super) fn metadata_step() -> Step<'static> {
    let mut step = Step::open(1, &[]);
    step.seal();
    step
}
pub(super) fn restore_version(request: &Request<'_>, version: Version) {
    let step = metadata_step();
    unsafe { request.reservation.restore_after_fence(&step.retirement().unwrap(), &version); }
}

// Use the production charged frame and Version for publication-facing tests.
fn with_committed_slot(model: &Model<'_>, test: impl FnOnce(&mut FlashSlot<'_>)) {
    use modelos_core::{
        memory::state::transfer::MappedRange,
        memory::{Kind, Range, Tier},
    };
    use std::alloc::{alloc, dealloc, Layout};
    let graph = modelos_core::model::graph::Graph::parse(model.architecture(0).unwrap()).unwrap();
    let composition = CompositionLayout::new(model, &graph, 170, 2048).unwrap();
    let layout = NativeExecutionLayout::new(model, composition).unwrap();
    let allocation =
        Layout::from_size_align(layout.frame.size().next_multiple_of(4096), 4096).unwrap();
    let cpu = unsafe { alloc(allocation) };
    assert!(!cpu.is_null());
    let mut owner = support::Owner::new();
    let physical = Range {
        address: cpu as u64,
        bytes: allocation.size() as u64,
    };
    owner.memory.add_range(Tier::Ram, physical).unwrap();
    let object = owner
        .memory
        .import(Kind::Program, Tier::Ram, physical)
        .unwrap();
    let host = owner.map_object(object, 0xb300000000);
    let device = owner.map(0xb400000000, layout.workspace.size() as u64);
    let preparation_layout = NativeExecutionLayout::preparation_layout(layout.composition.staging).unwrap();
    let preparation_map = owner.map(0xc000000000, preparation_support::capacity(preparation_layout));
    let mut preparation_cpu = std::vec![0; preparation_map.bytes() as usize + preparation_support::alignment(preparation_layout)];
    let (handoff, _, _, _) = unsafe { preparation_support::handoff(preparation_layout, &preparation_map, &mut preparation_cpu) };
    let preparation = crate::activation::preparation::Preparation::new(handoff).unwrap();
    let mut arguments = unsafe {
        NativeExecutionArguments::initialize(
            &layout,
            model,
            core::slice::from_raw_parts_mut(cpu, layout.frame.size()),
        )
    }
    .unwrap();
    arguments.host = Some(MappedRange::new(&host, 0, host.bytes()));
    let (composition, frame) = arguments
        .finish(graph, MappedRange::new(&device, 0, device.bytes()), &preparation)
        .unwrap();
    let frame_owner = std::boxed::Box::into_raw(std::boxed::Box::new(frame));
    let frame = unsafe { &*frame_owner };
    let filler = crate::flash::walk::Filler::new();
    let mut slot = FlashSlot::device_less(model, &composition, frame, &filler);
    test(&mut slot);
    drop(slot);
    unsafe { drop(std::boxed::Box::from_raw(frame_owner)) };
    owner.retire(device);
    owner.retire(host);
    unsafe { dealloc(cpu, allocation) };
}

#[test]
fn final_prompt_cell_uses_the_exact_one_row_window_after_composed_prefix() {
    std::thread::Builder::new().stack_size(32 << 20).spawn(|| {
        let data = physical_parts().expect("Workspace Flash parts");
        let model = crate::flash::Model::parse(&data).unwrap();
        with_committed_slot(&model, |slot| {
            if model.draft_input.is_some() {
                assert!(
                    model.facts().rows >= model.prompt().chunk(),
                    "v5 admission charges the graph's widest supported prompt"
                );
            }
            assert_eq!(slot.program_capacity(), (2 * MAX_WINDOW, 2));
            // The already committed row is answered from the retained sequence.
            let cached = Work {
                position: 3,
                token: 17,
                count: 1,
                ..work(0, 1)
            };
            slot.reserve(cached, &[5, 6, 7], 4).unwrap();
            let request = slot.requests[0].as_mut().unwrap();
            restore_version(request, Version { position: 4, valid: 1, ..Version::default() });
            request.prompt[3..5].copy_from_slice(&[17, 18]);
            assert_eq!(slot.committed_output(cached), Ok(Some(18)));
        });

    }).unwrap().join().unwrap();
}

#[test]
fn the_runtime_hands_the_policy_one_outcome_and_retains_its_lookup_drafts() {
    std::thread::Builder::new().stack_size(32 << 20).spawn(|| {
        let data = physical_parts().unwrap();
        let model = Model::parse(&data).unwrap();
        with_committed_slot(&model, |slot| {
            let w = work(0, 1);
            slot.reserve(w, &[5, 6, 7], 16).unwrap();
            let request = slot.requests[0].as_mut().unwrap();
            restore_version(request, Version { position: 3, valid: 1, ..Version::default() });
            request.prompt[3] = 17;
            slot.draft_outcome = Some(modelos_core::engine::policy::DraftOutcome {
                rows: 3,
                accepted: 2,
                ..Default::default()
            });
            let next = Work { position: 3, token: 17, ..w };
            let drafts = slot.drafts(next);
            assert_eq!(drafts.outcome.accepted, 2);
            assert_eq!(slot.drafts(next).outcome.rows, 0);
            assert_eq!(unsafe { core::slice::from_raw_parts(drafts.history, drafts.history_len as usize) }, &[5, 6, 7, 17]);
            assert_eq!(drafts.mtp_len, 0);
            assert_eq!(drafts.widest, (MAX_WINDOW - 1) as u32);
            slot.set_lookup(next, &[19, 23], 3);
            let lookup = slot.lookup.unwrap();
            assert_eq!(
                (lookup.request, lookup.at, lookup.count, lookup.matched),
                (0, 3, 2, 3)
            );
            assert_eq!(&lookup.tokens[..2], &[19, 23]);
        });

    }).unwrap().join().unwrap();
}

#[test]
fn flash_declares_and_retains_the_c7_preparation_handoff() {
    std::thread::Builder::new().stack_size(32 << 20).spawn(|| {
        use modelos_core::model::Factory;
        let data = physical_parts().unwrap();
        let model = Model::parse(&data).unwrap();
        let factory = &crate::activation::FACTORY;
        let layout = factory.graph_layout(model.image()).unwrap();
        let cpu = unsafe { std::alloc::alloc(layout) };
        assert!(!cpu.is_null());
        let context = unsafe { factory.bind_graph(model.image(),
            core::slice::from_raw_parts_mut(cpu, layout.size())) }.unwrap();
        let shape = context.eager_preparation_shape().unwrap();
        assert_eq!(shape, crate::flash::arch::EXECUTION_CLASS);
        let state = context.state_layout().unwrap();
        assert!(context.preparation_layout(modelos_core::model::graph::ShapeClassId(shape.0 + 100), state, 2048).unwrap().is_none());
        let preparation_layout = context.preparation_layout(shape, state, 2048).unwrap().unwrap();
        for slot in preparation_layout.slots.map(Option::unwrap) {
            assert_eq!((slot.descriptor_source, slot.descriptors, slot.push),
                (preparation_layout.template_descriptors, preparation_layout.template_descriptors, preparation_layout.template_push));
        }
        let mut owner = support::Owner::new();
        let mapping = owner.map(0xc000000000, preparation_support::capacity(preparation_layout));
        let mut bytes = std::vec![0; mapping.bytes() as usize + preparation_support::alignment(preparation_layout)];
        let (handoff, _, _, _) = unsafe { preparation_support::handoff(preparation_layout, &mapping, &mut bytes) };
        assert_eq!((handoff.slots[0].as_ref().unwrap().storage.rows.bytes(), handoff.slots[0].as_ref().unwrap().storage.readback.bytes()), (0, 0));
        let sources = handoff.template.clone();
        unsafe { (&mut *sources.cache.get()).push((modelos_core::model::graph::TemplateKey { shape, mask: 0, dimensions: [0; 20] }, modelos_core::image::activation::resources::ProgramImage::Vendor(std::vec::Vec::new()))); }
        unsafe { context.initialize_program_preparation(1, handoff) }.unwrap();
        unsafe { context.retire(); std::alloc::dealloc(cpu, layout); }
        assert_eq!(unsafe { &*sources.cache.get() }.len(), 1, "C7 retains the recorded source after model views retire");
        owner.retire(mapping);
    }).unwrap().join().unwrap();
}

use crate::flash;
#[path = "../../../tests/support/gpu_program.rs"]
mod entry_support;
use entry_support::Owner;
#[path = "../../../tests/support/flash_registry.rs"]
mod entry_registry;
pub(crate) use entry_registry::with_all as with_entries;
pub(crate) fn call_index(model: &Model<'_>, call: &crate::flash::program::Command<'_>) -> u32 {
    let crate::flash::program::Command::Kernel { role: (entry, ..), .. } = call else { panic!("kernel") };
    (0..model.prompt().kernels()).find(|&i| model.prompt().kernel(i).unwrap().is_some_and(|k| model.graph_program(k.module, false, k.name.as_bytes()).unwrap() == entry.source())).unwrap()
}

#[path = "../../../tests/support/flash_catalogue.rs"]
pub(crate) mod catalogue;
pub(crate) fn kernel_name(index: u32) -> &'static str {
    crate::flash::Prompt::parse(catalogue::load()).unwrap().kernel(index).unwrap().unwrap().name
}

pub(crate) struct ObservedCall {
    pub role: u32,
    pub bytes: std::vec::Vec<u8>,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
    pub cluster: Option<modelos_core::gpu::launch::Cluster>,
}
pub(crate) fn observe_call(model: &Model<'_>, call: crate::flash::program::Command<'_>) -> ObservedCall {
    let role = call_index(model, &call);
    let crate::flash::program::Command::Kernel { role: (_, cluster, ..), parameters, grid, block, shared } = call else { panic!("kernel") };
    ObservedCall { role, bytes: parameters.to_vec(), grid, block, shared, cluster }
}
