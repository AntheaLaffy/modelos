// SPDX-License-Identifier: MIT
//! Metadata/lifetime fixture for the actual Code park transition. The module
//! allocation is real ObjectMemory; upload completion is CPU-emulated, and no
//! executable module, MMU completion, GPU DMA or Ready capability is claimed.
use super::*;
use crate::resources::{Completion, Posted, Ticket};
mod paths {
    extern crate std;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tests/support/paths.rs"
    ));
}
#[test]
fn module_preflight_uses_original_cubin_sizes_and_canonical_physical_ranges() {
    extern crate std;
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(paths::present(paths::native_image("0.6b"))).unwrap();
    let mut page = [0; 4096];
    file.read_exact(&mut page).unwrap();
    let header = crate::image::NativeHeader::parse(&page, file.metadata().unwrap().len()).unwrap();
    let span = header.directory();
    let mut directory = std::vec![0;span.bytes as usize];
    file.seek(SeekFrom::Start(span.offset)).unwrap();
    file.read_exact(&mut directory).unwrap();
    let directory = header.bind(&directory).unwrap();
    let program = directory.program(0).unwrap();
    let mut bytes = std::vec![0;program.bytes as usize];
    file.seek(SeekFrom::Start(program.offset)).unwrap();
    file.read_exact(&mut bytes).unwrap();
    let cubin = gpu::Cubin::parse(&bytes).unwrap();
    let module = large(cubin.image_bytes().unwrap() as u64).unwrap();
    let payload = ProgramPayload::new(
        crate::image::FileRange {
            offset: program.offset,
            bytes: program.bytes,
        },
        &bytes,
    )
    .unwrap();
    let programs = [program, program];
    let mut requests = [memory::Ask::from((0, 0)); 4];
    let (count, _) = Code::device_requests(
        crate::image::Programs::Bound {
            list: &programs,
            key: 9,
        },
        payload,
        &mut requests,
    )
    .unwrap();
    assert_eq!(
        count, 1,
        "two entries of one module own one actual code allocation"
    );
    assert_eq!(requests[0], memory::Ask::from((module, 2 << 20)));
    let layout = Layout::for_image(
        &crate::image::Programs::Bound {
            list: &programs,
            key: 9,
        },
        payload,
    )
    .unwrap();
    let ram = RamLayout::new(layout, core::alloc::Layout::new::<u64>(), 8).unwrap();
    let mut memory = memory::ObjectMemory::<16, 16>::new(97);
    memory
        .add_range(
            Tier::Vram,
            memory::Range {
                address: 2 << 20,
                bytes: module,
            },
        )
        .unwrap();
    memory
        .add_range(
            Tier::Ram,
            memory::Range {
                address: 2 << 20,
                bytes: ram.asks.iter().map(|a| a.0 + a.1).sum::<u64>() + (1 << 20),
            },
        )
        .unwrap();
    let blocker = memory
        .allocate(Kind::Tensor, Tier::Vram, 4096, 4096)
        .unwrap();
    let before = memory.stats(Tier::Vram);
    assert!(Code::needs_room_in(
        crate::image::Programs::Bound {
            list: &programs,
            key: 9
        },
        payload,
        &ram,
        &memory
    )
    .unwrap());
    assert_eq!(memory.stats(Tier::Vram), before);
    memory.free(blocker).unwrap();
    let cache = memory
        .allocate(Kind::Tensor, Tier::Ram, ram.asks[1].0, 2 << 20)
        .unwrap();
    assert!(
        Code::needs_room_in(
            crate::image::Programs::Bound {
                list: &programs,
                key: 9
            },
            payload,
            &ram,
            &memory
        )
        .unwrap(),
        "VRAM fits, but the original Code staging RAM is still held by a prefix"
    );
    memory.free(cache).unwrap();
    assert!(!Code::needs_room_in(
        crate::image::Programs::Bound {
            list: &programs,
            key: 9
        },
        payload,
        &ram,
        &memory
    )
    .unwrap());

    let mut retained = std::vec::Vec::new();
    for _ in 0..13 {
        retained.push(
            memory
                .allocate(Kind::Tensor, Tier::Ram, 4096, 4096)
                .unwrap(),
        );
    }
    assert_eq!(memory.occupancy(), (13, 3));
    let programs = crate::image::Programs::Bound {
        list: &programs,
        key: 9,
    };
    let before = memory.stats(Tier::Vram);
    assert!(
        Code::needs_room_in(programs, payload, &ram, &memory).unwrap(),
        "the unique module also needs metadata/source/command RAM records"
    );
    assert_eq!(memory.occupancy(), (13, 3));
    assert_eq!(memory.stats(Tier::Vram), before);
    memory.free(retained.pop().unwrap()).unwrap();
    assert!(
        !Code::needs_room_in(programs, payload, &ram, &memory).unwrap(),
        "two entries share one module: three RAM records plus one code record"
    );
    let a = memory
        .allocate(Kind::Program, Tier::Vram, module, 2 << 20)
        .unwrap();
    memory.free(a).unwrap();
    for object in retained {
        memory.free(object).unwrap();
    }
}

#[test]
fn declared_graph_programs_keep_binding_program_and_demand_storage_disjoint() {
    extern crate std;
    use crate::image::{KernelBinding, Program};
    // The source catalogue's 527 kernel entries and three callable imports
    // exceed the former owner-stack array, independently of module sharing.
    let count = 530;
    let layout = GraphProgramLayout::new(count).unwrap();
    let mut bytes = std::vec![0u8;layout.layout.size()+layout.layout.align()];
    let offset = bytes.as_mut_ptr().align_offset(layout.layout.align());
    let base = unsafe { bytes.as_mut_ptr().add(offset) };
    unsafe {
        let bindings = base.cast::<KernelBinding<'_>>();
        let programs = base.add(layout.programs).cast::<Program<'_>>();
        let requests = base.add(layout.requests).cast::<(u64, u64)>();
        for i in 0..count {
            bindings.add(i).write(KernelBinding {
                bank: i as u32,
                offset: i as u64 * 4096,
                bytes: 4096,
                function_only: i >= count - 3,
                symbol: b"original-entry",
            });
            programs.add(i).write((*bindings.add(i)).program());
        }
        for i in 0..layout.request_count {
            requests.add(i).write((i as u64 * 8192, 4096));
        }
        assert_eq!(layout.request_count, count + 5);
        assert!(layout.programs >= count * size_of::<KernelBinding<'_>>());
        assert!(layout.requests >= layout.programs + count * size_of::<Program<'_>>());
        for i in 0..count {
            assert_eq!((*bindings.add(i)).bank, i as u32);
            assert_eq!((*programs.add(i)), (*bindings.add(i)).program());
        }
        assert_eq!(*requests.add(count + 2), ((count + 2) as u64 * 8192, 4096));
    }
    assert!(GraphProgramLayout::new(usize::MAX).is_err());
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
            after: &[],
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
            flights: ptr::null_mut(),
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
            taken: None,
            device: None,
            step: Some(Step::new(7, &node, &[]).unwrap()),
            storage: None,
            failed: None,
            mmu_error: None,
            module_error: None,
            started: 0,
            done: true,
            parked: false,
            tensors_step: 0,
            joined: false,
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
        let step = code.step.as_mut().unwrap();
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
            code.take_channel().is_err(),
            "a parked model cannot hand a channel to new Resources"
        );
        // Emulate the later tensor-upload handoff serial. The original module
        // fence remains 7, but new Resources must follow THIS upload, not reuse 8.
        code.tensors_step = 77;
        assert_eq!(code.next_step_id(), Ok(78));
        assert_eq!(code.completed_step().unwrap(), 7);
        code.failed = Some(Error::Quarantined);
        assert_eq!(code.park(), Err(Error::State));
        memory.free(object).unwrap();
    }
}

#[test]
fn largest_bank_before_code_matches_the_registry_constant0() {
    extern crate std;
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(paths::present(paths::native_image("0.6b"))).unwrap();
    let mut page = [0; 4096];
    file.read_exact(&mut page).unwrap();
    let header = crate::image::NativeHeader::parse(&page, file.metadata().unwrap().len()).unwrap();
    let span = header.directory();
    let mut directory = std::vec![0;span.bytes as usize];
    file.seek(SeekFrom::Start(span.offset)).unwrap();
    file.read_exact(&mut directory).unwrap();
    let directory = header.bind(&directory).unwrap();
    let program = directory.program(0).unwrap();
    let mut bytes = std::vec![0;program.bytes as usize];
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
    let programs = [program, program];
    let bank = Code::largest_constant_bank(
        crate::image::Programs::Bound {
            list: &programs,
            key: 9,
        },
        payload,
    )
    .unwrap();
    // The registry's own path: the entry template Code binds after upload,
    // at aligned program and constant addresses as an upload gives them.
    let cubin = gpu::Cubin::parse(&bytes).unwrap();
    let name = core::str::from_utf8(program.entry).unwrap();
    let mut template = std::vec![0u8; 1 << 16];
    let windows = gpu::entry::DriverWindows {
        shared: 0,
        local: 0,
    };
    let prepared =
        gpu::entry::template(cubin, name, 1 << 20, 2 << 20, &mut template, &windows).unwrap();
    assert_eq!(bank, prepared.constant0_bytes);
    assert!(bank > 0);
}

#[test]
fn code_ram_refusal_returns_every_unposted_piece_then_retries_after_reclaim() {
    use core::cell::RefCell;
    let memory = RefCell::new(memory::ObjectMemory::<16, 16>::new(611));
    let asks = [(4096, 64), (114 << 20, 2 << 20), (4096, 4096)];
    memory
        .borrow_mut()
        .add_range(
            Tier::Ram,
            memory::Range {
                address: 2 << 20,
                bytes: 128 << 20,
            },
        )
        .unwrap();
    memory
        .borrow_mut()
        .add_range(
            Tier::Vram,
            memory::Range {
                address: 2 << 20,
                bytes: 1 << 30,
            },
        )
        .unwrap();
    let neighbour = memory
        .borrow_mut()
        .allocate(Kind::Tensor, Tier::Ram, 32 << 20, 2 << 20)
        .unwrap();
    let before = (
        memory.borrow().stats(Tier::Ram),
        memory.borrow().occupancy(),
    );
    assert!(memory
        .borrow()
        .needs_room_for_asks(Tier::Ram, asks.into_iter().map(|request| Ok(request.into())))
        .unwrap());
    let mut held = [None, None, None];
    let reserve = |held: &mut [Option<memory::ObjectId>; 3]| {
        reserve_ram(
            held,
            asks,
            |bytes, align| {
                memory
                    .borrow_mut()
                    .allocate(Kind::Tensor, Tier::Ram, bytes, align)
            },
            |owner| {
                if let Some(id) = *owner {
                    memory.borrow_mut().free(id).map_err(|_| Error::Engine)?;
                    *owner = None;
                }
                Ok(())
            },
        )
    };
    assert!(!reserve(&mut held).unwrap());
    assert!(held.iter().all(Option::is_none));
    assert_eq!(
        (
            memory.borrow().stats(Tier::Ram),
            memory.borrow().occupancy()
        ),
        before,
        "the metadata allocated before the staging refusal must go back"
    );
    assert!(memory.borrow().get(neighbour).is_ok());
    memory.borrow_mut().free(neighbour).unwrap();
    assert!(!memory
        .borrow()
        .needs_room_for_asks(Tier::Ram, asks.into_iter().map(|request| Ok(request.into())))
        .unwrap());
    assert!(reserve(&mut held).unwrap());
    for (owner, ask) in held.into_iter().map(Option::unwrap).zip(asks) {
        let object = memory.borrow().get(owner).unwrap();
        assert!(object.bytes >= ask.0);
        assert_eq!(object.location.address % ask.1, 0);
        memory.borrow_mut().free(owner).unwrap();
    }
    assert_eq!(memory.borrow().occupancy().0, 0);
}

#[test]
fn code_reservation_rolls_back_a_command_record_refusal_without_spending_peer_records() {
    use core::cell::RefCell;
    let memory = RefCell::new(memory::ObjectMemory::<16, 32>::new(612));
    memory
        .borrow_mut()
        .add_range(
            Tier::Ram,
            memory::Range {
                address: 2 << 20,
                bytes: 128 << 20,
            },
        )
        .unwrap();
    let peers: alloc::vec::Vec<_> = (0..14)
        .map(|_| {
            memory
                .borrow_mut()
                .allocate(Kind::Tensor, Tier::Ram, 4096, 4096)
                .unwrap()
        })
        .collect();
    let asks = [(4096, 64), (114 << 20, 2 << 20), (4096, 4096)];
    let before = (
        memory.borrow().stats(Tier::Ram),
        memory.borrow().occupancy(),
    );
    let mut held = [None, None, None];
    assert!(!reserve_ram(
        &mut held,
        asks,
        |bytes, align| memory
            .borrow_mut()
            .allocate(Kind::Program, Tier::Ram, bytes, align),
        |owner| {
            if let Some(id) = *owner {
                memory.borrow_mut().free(id).map_err(|_| Error::Engine)?;
                *owner = None;
            }
            Ok(())
        }
    )
    .unwrap());
    assert!(held.iter().all(Option::is_none));
    assert_eq!(
        (
            memory.borrow().stats(Tier::Ram),
            memory.borrow().occupancy()
        ),
        before
    );
    for peer in peers {
        assert!(memory.borrow().get(peer).is_ok());
    }
}

#[test]
fn code_reservation_retains_an_original_owner_if_its_rollback_is_refused() {
    // Exercise the owner-preserving error path with the original ObjectMemory
    // pin, not a fake successful release or a replacement allocation.
    use core::cell::RefCell;
    let memory = RefCell::new(memory::ObjectMemory::<4, 8>::new(613));
    memory
        .borrow_mut()
        .add_range(
            Tier::Ram,
            memory::Range {
                address: 4096,
                bytes: 4096,
            },
        )
        .unwrap();
    let pins = RefCell::new(None);
    let mut held = [None, None, None];
    let result = reserve_ram(
        &mut held,
        [(4096, 4096); 3],
        |bytes, align| {
            let id = memory
                .borrow_mut()
                .allocate(Kind::Program, Tier::Ram, bytes, align)?;
            *pins.borrow_mut() = Some(memory.borrow_mut().pin(id)?);
            Ok(id)
        },
        |owner| {
            if let Some(id) = *owner {
                memory.borrow_mut().free(id).map_err(|_| Error::Engine)?;
                *owner = None;
            }
            Ok(())
        },
    );
    assert_eq!(result, Err(Error::Engine));
    let original = held[0].expect("a Busy rollback keeps the exact original capability");
    assert!(memory.borrow().get(original).is_ok());
    memory
        .borrow_mut()
        .unpin(pins.borrow_mut().take().unwrap())
        .unwrap();
    memory.borrow_mut().free(original).unwrap();
    held[0] = None;
    assert_eq!(memory.borrow().occupancy().0, 0);
}
