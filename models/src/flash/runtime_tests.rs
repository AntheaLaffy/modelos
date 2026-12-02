// SPDX-License-Identifier: MIT
//! Flash's OS runtime slot: requests it retains, and the round it publishes.
use super::*;
use modelos_core::engine::step::{
    Completion, Device, Op, Posted, Rows, Status, Step, Ticket,
};
use modelos_core::Handle;

extern crate std;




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
        let residency = Box::leak((0..model.experts().layers() * model.experts().experts())
            .map(|_| UnsafeCell::new(-1)).collect::<std::vec::Vec<_>>().into_boxed_slice());
        let resident = unsafe { ResidentSources::after_activation(model, residency, &[], 0, &[]) }.unwrap();
        // Retain a real command Object for each slot. Its CPU aliases and
        // Mapping are disjoint from the frame and from other test Instances.
        use modelos_core::memory::{Kind, Range, Tier, state::transfer::MappedRange};
        let owner = Box::leak(Box::new(support::Owner::new()));
        let memory = unsafe { std::alloc::alloc_zeroed(Layout::from_size_align(4096, 4096).unwrap()) };
        assert!(!memory.is_null());
        let physical = Range { address: memory as u64, bytes: 4096 };
        owner.memory.add_range(Tier::Ram, physical).unwrap();
        let object = owner.memory.import(Kind::Program, Tier::Ram, physical).unwrap();
        let mapping = Box::leak(Box::new(owner.map_object(object, 0xb800000000)));
        let commands = MappedRange::new(mapping, 0, 4096);
        let storage = Storage {
            descriptors: commands.sub(0, 1024).unwrap(), descriptor_source: None,
            descriptor_bytes: unsafe { core::slice::from_raw_parts_mut(memory, 1024) },
            push: commands.sub(1024, 1024).unwrap(),
            push_words: unsafe { core::slice::from_raw_parts_mut(memory.add(1024).cast(), 256) },
            signal: commands.sub(2048, 4).unwrap(),
            signal_cpu: unsafe { &*memory.add(2048).cast() },
            value: 1, timing: None,
            windows: modelos_core::gpu::entry::DriverWindows { shared: 0x5000000000, local: 0x5800000000 },
            local: modelos_core::gpu::launch::LocalStorage { address: 0, bytes: 0, bytes_per_thread: 0, tpc_slots: 0 },
            initialize_context: false,
        };
        Self {
            composition,
            native_execution,
            state_banks: [None; MAX_REQUESTS],
            resident,
            model,
            device: None,
            queue_id: 0,
            requests: [const { None }; MAX_REQUESTS],
            sequences: core::array::from_fn(|index| {
                (index < native_execution.layout().banks as usize)
                    .then(|| unsafe { native_execution.request_sequence(index) })
            }),
            request_capacity: MAX_REQUESTS,
            serial: 0,
            registry: modelos_core::image::modules::Registry { entries: &[], functions: &[] },
            storage,
            mappings: &[],
            program: None,
            native: None,
            draft_outcome: None,
            lookup: None,
            planned: modelos_core::engine::policy::StepRound::Window,
            planned_rows: 1,
            prefill: false,
            alone_windows: 0,
            cpu: None,
            copy: None,
            copy_lease: None,
            workers,
            walk_round: 0,
            filler: None,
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
        unsafe { model.bind_native_live(&live) };
        with_committed_slot(&model, 0, |slot| {
            let prompt = [5u32, 6, 7];
            let w = work(1, 2);
            slot.reserve(w, &prompt, 16).unwrap();
            assert_eq!(slot.prompt(w).unwrap(), &prompt[..], "the retained copy");
            // A second admitted request owns a distinct retained token slice.
            slot.reserve(work(3, 4), &[8, 9], 16).unwrap();
            assert_eq!(slot.prompt(w).unwrap(), &prompt[..]);
            assert_eq!(slot.prompt(work(3, 4)).unwrap(), &[8, 9]);
            slot.release(work(3, 4)).unwrap();
            slot.release(w).unwrap();
            assert!(
                slot.prompt(w).is_err(),
                "a released request is not readable"
            );
            assert!(slot.release(w).is_err());
        });
        unsafe { model.release_native_live() };

    }).unwrap().join().unwrap();
}





struct One {
    ticket: Option<Ticket>,
}
impl Device for One {
    fn post(&mut self, ticket: Ticket, _: &Op<'_>, _: &[Work]) -> Result<Posted> {
        self.ticket = Some(ticket);
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> Result<Option<Completion>> {
        Ok(self.ticket.take().map(|ticket| Completion {
            ticket,
            result: Ok(()),
            busy_ns: 0,
        }))
    }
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
    architecture::declare(&mut input, path);
    Some(input)
}

#[path = "../../../tests/support/flash_arch.rs"]
mod architecture;

/// The G2 probe build, when this host has it: the one Image family with
/// `prefill` templates (505 and 512 rows) and no window wider than 8.





/// Several Requests run one slot round: each gets a state slot of its own,
/// its own row of the window, and - for a Request that has not run yet - a
/// reset of that slot. This is design piece B's "several requests share one
/// Program": the slot port and the window-slots template are the Image's,
/// and the assignment is `FlashSlot::slot_rows`.

#[path = "../../../tests/support/gpu_program.rs"]
mod support;

// Use the production charged frame and Version for publication-facing tests.
fn with_committed_slot(model: &Model<'_>, position: u64, test: impl FnOnce(&mut FlashSlot<'_>)) {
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
    let mut arguments = unsafe {
        NativeExecutionArguments::initialize(
            layout,
            model,
            core::slice::from_raw_parts_mut(cpu, layout.frame.size()),
        )
    }
    .unwrap();
    unsafe { arguments.bind_mapping(MappedRange::new(&host, 0, host.bytes())) }.unwrap();
    let (composition, frame) = arguments
        .finish(graph, MappedRange::new(&device, 0, device.bytes()))
        .unwrap();
    let frame_owner = std::boxed::Box::into_raw(std::boxed::Box::new(frame));
    let frame = unsafe { &*frame_owner };
    unsafe {
        modelos_core::memory::state::copy_version(
            frame.version_record(0),
            &Version {
                position,
                valid: 1,
                ..Version::default()
            },
        )
    };
    let mut slot = FlashSlot::device_less(model, &composition, frame);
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
        with_committed_slot(&model, 4, |slot| {
            slot.planned = modelos_core::engine::policy::StepRound::Prefill;
            if model.draft_input().unwrap().is_some() {
                assert!(
                    model.facts().rows >= model.prompt().chunk(),
                    "v5 admission charges the graph's widest supported prompt"
                );
            }
            assert_eq!(slot.program_pass_count(), 2 * MAX_WINDOW);
            // The already committed row is answered from the retained sequence.
            let cached = Work {
                position: 3,
                token: 17,
                count: 1,
                ..work(1, 1)
            };
            slot.reserve(cached, &[5, 6, 7], 4).unwrap();
            let request = slot.requests[0].as_mut().unwrap();
            request.bank = Some(0);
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
        with_committed_slot(&model, 3, |slot| {
            let w = work(1, 1);
            slot.reserve(w, &[5, 6, 7], 16).unwrap();
            let request = slot.requests[0].as_mut().unwrap();
            request.bank = Some(0);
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
