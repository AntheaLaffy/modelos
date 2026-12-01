// SPDX-License-Identifier: MIT
//! Metadata/lifetime fixture for the actual Code park transition. The module
//! allocation is real ObjectMemory; upload completion is CPU-emulated, and no
//! executable module, MMU completion, GPU DMA or Ready capability is claimed.
use super::*;
use crate::engine::{Device, Step};
use crate::resources::{Completion, Posted, Ticket};
mod paths {
    extern crate std;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tests/support/paths.rs"
    ));
}


struct FactoryNeverCalled;
impl Factory for FactoryNeverCalled {
    fn native_layout(&self, _: &NativeDirectory<'_>) -> Result<core::alloc::Layout> {
        panic!("park must not reparse/rebind the model")
    }
    unsafe fn bind_native<'a>(
        &self,
        _: NativeBinding<'a>,
        _: &'a mut [u8],
    ) -> Result<&'a dyn Model<'a>> {
        panic!("park must not bind against old tensors")
    }
}
static FACTORY: FactoryNeverCalled = FactoryNeverCalled;
struct Fence;
impl Device for Fence {
    fn post(&mut self, _: Ticket, _: &crate::engine::Op<'_>, _: &[crate::Work]) -> Result<Posted> {
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> Result<Option<Completion>> {
        Ok(None)
    }
}
#[test]
fn parked_native_modules_keep_owners_and_original_fence_without_old_tensor_access() {
    unsafe {
        let mut memory = crate::memory::ObjectMemory::<8, 16>::new(71);
        memory
            .add_range(
                Tier::Vram,
                crate::memory::Range {
                    address: 0x100000,
                    bytes: 1 << 20,
                },
            )
            .unwrap();
        let object = memory
            .allocate(Kind::Program, Tier::Vram, 4096, 4096)
            .unwrap();
        let mut allocation = Allocation::new();
        allocation.id = Some(object);
        // Only primitive checked-directory metadata is used by this fixture; it
        // is never parsed as an executable Image or handed to a model factory.
        let mut header: crate::image::Header = core::mem::zeroed();
        header.key = 9;
        let directory = NativeDirectory {
            header,
            disk_bytes: 0,
            data: &[],
            strings_end: 0,
        };
        let node = [crate::engine::Node {
            device: 0,
            op: crate::engine::Op::Gpu {
                program: 9,
                segment: 0,
                bindings: 7,
            },
            gated: false,
        }];
        let mut code = Code {
            metadata: None,
            source: None,
            command: None,
            model: None,
            factory: &FACTORY,
            programs: crate::image::Programs::Native(directory),
            native: Some(directory),
            slots: &mut allocation,
            refs: ptr::null_mut(),
            prepared: ptr::null_mut(),
            uploaded: ptr::null_mut(),
            payload: ProgramPayload::new(
                crate::image::FileRange {
                    offset: 0,
                    bytes: 1,
                },
                &[0],
            )
            .unwrap(),
            parts: None,
            operands: &[],
            layout: core::mem::zeroed(),
            mapped: 1,
            depth: 0,
            id: 7,
            queue: 3,
            instance: 11,
            rm_handle: 5,
            compute: None,
            device: None,
            storage: None,
            failed: None,
            done: false,
            tensors_step: 0,
            node: 0,
            appended: false,
            fence: Some(7),
        };
        let slots = code.slots;
        let free = memory.stats(Tier::Vram).free_bytes;
        assert_eq!(
            code.park(),
            Err(Error::State),
            "an unfinished original upload cannot be reused"
        );
        let mut step = Step::new(7, &node, &[]).unwrap();
        step.post_ready(&mut [&mut Fence]).unwrap();
        step.complete(
            0,
            Completion {
                ticket: Ticket { step: 7, op: 0 },
                result: Ok(()),
                busy_ns: 0,
            },
        )
        .unwrap();
        code.done = true;
        code.park().unwrap();
        code.park().unwrap();
        assert!(code.parked());
        assert!(code.model().is_err());
        assert!(code.tensors().is_empty());
        assert_eq!(
            code.completed_step().unwrap(),
            7,
            "keep the real original proof, not a new empty fence"
        );
        assert_eq!(code.slots, slots);
        assert_eq!((*code.slots).id, Some(object));
        assert_eq!(memory.get(object).unwrap().location.tier, Tier::Vram);
        assert_eq!(
            memory.stats(Tier::Vram).free_bytes,
            free,
            "park does not retire/reallocate the module"
        );
        assert!(
            code.model().is_err(),
            "a parked model cannot hand a channel to new Resources"
        );
        // Emulate the later tensor-upload handoff serial. The original module
        // fence remains 7, but new Resources must follow THIS upload, not reuse 8.
        code.tensors_step = 77;
        assert_eq!(code.next_step_id(), Ok(78));
        assert_eq!(code.completed_step().unwrap(), 7);
        code.failed = Some(Error::Engine);
        assert_eq!(code.park(), Err(Error::State));
        memory.free(object).unwrap();
    }
}

fn first_program(
    f: impl FnOnce(&[crate::image::Program<'_>; 2], ProgramPayload<'_>, &[u8]),
) {
    extern crate std;
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(paths::present(paths::native_image("0.6b"))).unwrap();
    let mut page = [0; 4096];
    file.read_exact(&mut page).unwrap();
    let header = crate::image::NativeHeader::parse(&page, file.metadata().unwrap().len()).unwrap();
    let span = header.directory();
    let mut directory = std::vec![0; span.bytes as usize];
    file.seek(SeekFrom::Start(span.offset)).unwrap();
    file.read_exact(&mut directory).unwrap();
    let directory = header.bind(&directory).unwrap();
    let program = directory.program(0).unwrap();
    let mut bytes = std::vec![0; program.bytes as usize];
    file.seek(SeekFrom::Start(program.offset)).unwrap();
    file.read_exact(&mut bytes).unwrap();
    let payload = ProgramPayload::new(
        crate::image::FileRange {
            offset: program.offset,
            bytes: program.bytes,
        },
        &bytes,
    )
    .unwrap();
    f(&[program, program], payload, &bytes);
}

#[test]
fn two_entries_of_one_module_ask_for_one_original_cubin_sized_allocation() {
    first_program(|programs, payload, bytes| {
        let module = large(gpu::Cubin::parse(bytes).unwrap().image_bytes().unwrap() as u64).unwrap();
        let mut requests = [memory::Ask::from((0, 0)); 4];
        let (count, _) = Code::device_requests(
            crate::image::Programs::Bound { list: programs, key: 9 },
            payload,
            &mut requests,
        )
        .unwrap();
        assert_eq!(count, 1);
        assert_eq!(requests[0], memory::Ask::from((module, 2 << 20)));
        let mut none = [];
        assert_eq!(
            Code::device_requests(
                crate::image::Programs::Bound { list: programs, key: 9 },
                payload,
                &mut none,
            ),
            Err(Error::Capacity)
        );
    });
}

#[test]
fn largest_bank_before_code_matches_the_registry_constant0() {
    first_program(|programs, payload, bytes| {
        let program = programs[0];
        let bank = Code::largest_constant_bank(
            crate::image::Programs::Bound { list: programs, key: 9 },
            payload,
        )
        .unwrap();
        // The registry's own path: the entry template Code binds after upload,
        // at aligned program and constant addresses as an upload gives them.
        let cubin = gpu::Cubin::parse(bytes).unwrap();
        let name = core::str::from_utf8(program.entry).unwrap();
        let mut template = std::vec![0u8; 1 << 16];
        let windows = gpu::entry::DriverWindows { shared: 0, local: 0 };
        let prepared =
            gpu::entry::template(cubin, name, 1 << 20, 2 << 20, &mut template, &windows).unwrap();
        assert_eq!(bank, prepared.constant0_bytes);
        assert!(bank > 0);
    });
}

#[test]
fn registry_finds_one_entry_and_refuses_missing_or_differently_bound_aliases() {
    use crate::{
        gpu::{
            page_tables::{PageTables, Quiescent},
            simulated::Mmu,
        },
        image::modules::{Entry, Function, Registry},
        memory::{Location, ObjectMemory, Range},
    };
    first_program(|programs, payload, _| {
        let mut memory = ObjectMemory::<128, 128>::new(97);
        memory
            .add_range(Tier::Ram, Range { address: 2 << 20, bytes: 64 << 20 })
            .unwrap();
        let mut tables = PageTables::<128>::new_in(
            Location { tier: Tier::Ram, address: 0x1000 },
            Range { address: 4 << 30, bytes: 16 << 30 },
            Tier::Ram,
        );
        let mut hw = Mmu::default();
        let mut map = |va: u64| {
            let id = memory.allocate(Kind::Tensor, Tier::Ram, 4096, 4096).unwrap();
            let quiet = unsafe { Quiescent::after_work_fence() };
            tables
                .map(&mut memory, &mut hw, id, va, &quiet)
                .unwrap()
                .finish(&mut tables, &mut hw)
                .ok()
                .unwrap()
        };
        let (code_a, code_b) = (map(4 << 30), map((4 << 30) + (1 << 20)));
        let windows = gpu::entry::DriverWindows { shared: 0, local: 0 };
        let (mut t0, mut t1, mut t2, mut t3) =
            (std::vec![0u8; 1 << 16], std::vec![0u8; 1 << 16], std::vec![0u8; 1 << 16], std::vec![0u8; 1 << 16]);
        let template_va = 6 << 30;
        let program = programs[0];
        let same_a = unsafe { Entry::after_module_upload(program, payload, &code_a, &mut t0, template_va, &windows) }
            .ok()
            .unwrap();
        let same_b = unsafe { Entry::after_module_upload(program, payload, &code_a, &mut t1, template_va, &windows) }
            .ok()
            .unwrap();
        let other = unsafe { Entry::after_module_upload(program, payload, &code_b, &mut t2, template_va, &windows) }
            .ok()
            .unwrap();
        assert!(same_a.resources().constant0_bytes > 0);
        assert_eq!(same_a.template(), same_b.template());

        // A function-only source is not an Entry, and an Entry source is not a Function.
        let mut helper = programs[0];
        helper.function_only = true;
        assert_eq!(
            unsafe { Entry::after_module_upload(helper, payload, &code_a, &mut t3, template_va, &windows) }
                .err(),
            Some(gpu::Error::Unsupported)
        );
        assert_eq!(
            unsafe { Function::after_module_upload(programs[0], payload, &code_a) }.err(),
            Some(gpu::Error::Unsupported)
        );

        let entries = [same_a, same_b, other];
        let registry = Registry { entries: &entries[..2], functions: &[] };
        let found = registry.find(|_| true).ok().unwrap();
        assert!(core::ptr::eq(found.code(), &code_a));
        assert_eq!(registry.find(|_| false).err(), Some(gpu::Error::Missing));
        assert_eq!(registry.code_mappings().count(), 2);
        assert_eq!(registry.largest_constant_bank(), Some(found.resources().constant0_bytes));

        let registry = Registry { entries: &entries[1..], functions: &[] };
        assert_eq!(registry.find(|_| true).err(), Some(gpu::Error::Arguments));
        assert_eq!(Registry { entries: &[], functions: &[] }.largest_constant_bank(), None);
    });
}

#[test]
fn graph_program_layout_places_programs_then_requests_after_the_bindings() {
    let layout = GraphProgramLayout::new(3).unwrap();
    let bindings = core::mem::size_of::<crate::image::KernelBinding<'_>>() * 3;
    assert!(layout.programs >= bindings);
    assert_eq!(layout.programs % core::mem::align_of::<crate::image::Program<'_>>(), 0);
    assert!(
        layout.requests
            >= layout.programs + core::mem::size_of::<crate::image::Program<'_>>() * 3
    );
    assert_eq!(layout.requests % core::mem::align_of::<memory::Ask>(), 0);
    // One code allocation per Program plus state, local and Acceptance's two.
    assert_eq!(layout.request_count, 8);
    assert!(
        layout.layout.size()
            >= layout.requests + core::mem::size_of::<memory::Ask>() * layout.request_count
    );
    assert_eq!(layout.layout.size() % layout.layout.align(), 0);
}

#[test]
fn graph_program_layout_refuses_a_count_that_overflows() {
    assert!(matches!(
        GraphProgramLayout::new(usize::MAX),
        Err(Error::Capacity)
    ));
}

#[test]
fn only_missing_room_is_capacity_and_other_memory_refusals_are_engine() {
    assert!(matches!(room(memory::Error::NoSpace), Error::Capacity));
    assert!(matches!(room(memory::Error::Capacity), Error::Capacity));
    assert!(matches!(room(memory::Error::Invalid), Error::Engine));
}
