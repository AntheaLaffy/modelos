// SPDX-License-Identifier: MIT
//! Disk-to-upload continuation with real mappings and a CPU-emulated CE fence.
extern crate std;
use super::*;
use core::ptr;
use crate::{
    gpu::{
        channel::{Aliases, Channel, Pending},
        page_tables::{PageTables, Quiescent},
        simulated::Mmu,
    },
    memory::{CoherentRam, MemoryRegion, Tier},
    step::{Node, Status, Step},
};

#[test]
fn completed_disk_step_uploads_through_its_own_mapping_and_collects_the_fence() {
    struct Disk(Option<Ticket>);
    impl Device for Disk {
        fn post(&mut self, ticket: Ticket, op: &Op<'_>, _: &[Work]) -> Result<Posted> {
            let Op::Move { plan } = op else {
                unreachable!()
            };
            unsafe {
                ptr::copy_nonoverlapping(
                    plan.object().location.address as *const u8,
                    plan.destination().address as *mut u8,
                    plan.object().bytes as usize,
                );
            }
            self.0 = Some(ticket);
            Ok(Posted::Accepted)
        }
        fn poll(&mut self) -> Result<Option<Completion>> {
            Ok(self.0.take().map(|ticket| Completion {
                ticket,
                result: Ok(()),
                busy_ns: 0,
            }))
        }
    }
    unsafe {
        let _host = objects::HostPool::new(8 << 20);
        let disk_bytes = MemoryRegion::<CoherentRam>::allocate_ram(4, 4096, 4096).unwrap();
        let mut source = MemoryRegion::<CoherentRam>::allocate_ram(4, 4096, 4096).unwrap();
        let mut target = MemoryRegion::<CoherentRam>::allocate_ram(4, 4096, 4096).unwrap();
        let command = MemoryRegion::<CoherentRam>::allocate_ram(4, 4096, 4096).unwrap();
        ptr::write_bytes(disk_bytes.pointer(), 0x5a, 4096);
        let root = Location {
            tier: Tier::Ram,
            address: 0x1000,
        };
        let mut tables = PageTables::<64>::new_in(
            root,
            crate::memory::Range {
                address: 0x10000,
                bytes: 0x100000,
            },
            Tier::Ram,
        );
        let mut mmu = Mmu::default();
        let quiet = Quiescent::after_work_fence();
        let maps = [&source, &target, &command]
            .into_iter()
            .enumerate()
            .map(|(i, region)| {
                objects::with_memory(|memory| {
                    let pending = tables
                        .map(
                            memory,
                            &mut mmu,
                            region.object(),
                            0x10000 + i as u64 * 0x20000,
                            &quiet,
                        )
                        .unwrap();
                    pending.finish(&mut tables, &mut mmu).ok().unwrap()
                })
            })
            .collect::<std::vec::Vec<_>>();
        let live = maps.iter().collect::<std::vec::Vec<_>>();
        let disk_move =
            objects::with_memory(|memory| memory.copy_range(&disk_bytes, &mut source)).unwrap();
        let upload =
            objects::with_memory(|memory| memory.copy_range(&source, &mut target)).unwrap();
        let mut step = Step::open(7, &[]).unwrap();
        step.append(Node {
            device: 0,
            op: Op::Move { plan: &disk_move },
            after: 0,
        })
        .unwrap();
        let mut disk = Disk(None);
        assert_eq!(step.post_ready(&mut [&mut disk]), Ok(1));
        step.complete(0, disk.poll().unwrap().unwrap()).unwrap();
        assert_eq!(*source.pointer(), 0x5a);
        assert_eq!(step.status(), Status::Ready);

        let (mut fifo, mut userd, mut bell, mut pending) =
            ([0u64; 4], [0u32; 36], [0u32; 37], [Pending::FREE; 3]);
        let channel = Channel::inherit_engine(
            Aliases {
                fifo: fifo.as_mut_ptr(),
                entries: 4,
                userd: userd.as_mut_ptr(),
                userd_bytes: 144,
                doorbell: bell.as_mut_ptr(),
                doorbell_bytes: 148,
                token: 7,
            },
            crate::memory::table::Table::from_raw_parts(pending.as_mut_ptr(), 3),
            crate::gpu::channel::Engine::Compute,
        )
        .unwrap();
        let device = GpuDevice::new(channel);
        let commands = core::slice::from_raw_parts_mut(command.pointer().cast::<u32>(), 128);
        let signal = &*command.pointer().add(1024).cast::<UnsafeCell<u32>>();
        let mut copies = [DmaCopy {
            source: 0,
            destination: 0,
            release: 0,
            bytes: 0,
            value: 0,
        }; 4];
        let mut mover = Mover::new(
            device,
            &live,
            commands,
            maps[2].virtual_address(),
            signal,
            maps[2].virtual_address() + 1024,
            &mut copies,
            1024,
        );
        let node = step
            .append(Node {
                device: 1,
                op: Op::Move { plan: &upload },
                after: 0,
            })
            .unwrap();
        step.seal();
        assert_eq!(step.post_ready(&mut [&mut disk, &mut mover]), Ok(1));
        assert!(
            mover.poll().unwrap().is_none(),
            "disk completion cannot stand in for the upload fence"
        );
        // Execute only addresses that the actual CE packet maps. Before the
        // fix the destination aliases the first mapping's unmapped VA gap.
        assert!(core::ptr::eq(mover.push.mapping(), &maps[2]));
        for copy in &mover.copies[..4] {
            let from = mmu.translate(root, copy.source).expect("source VA must be mapped");
            let to = mmu.translate(root, copy.destination).expect("target VA must be mapped");
            assert_eq!(from.address - source.address(), to.address - target.address());
            ptr::copy_nonoverlapping(from.address as *const u8, to.address as *mut u8, copy.bytes as usize);
        }
        assert!(mover.poll().unwrap().is_none(), "all transfers still owe their final SYS release");
        let release = mmu.translate(root, mover.copies[3].release).unwrap();
        (release.address as *mut u32).write_volatile(1);
        mover = mover.into_device().err().unwrap();
        step.complete(1, mover.poll().unwrap().unwrap()).unwrap();
        assert!(step.completed_node(node).is_ok());
        assert_eq!(step.status(), Status::Complete);
        assert_eq!(
            core::slice::from_raw_parts(target.pointer(), 4096),
            core::slice::from_raw_parts(disk_bytes.pointer(), 4096)
        );
        // A stage Program retains its reports and final fence between Moves.
        let key = crate::gpu::execution::Key { program: 7, segment: 1, bindings: 7 };
        let reports = &*command.pointer().add(2048).cast::<[UnsafeCell<u64>; 4]>();
        reports[1].get().write_volatile(100);
        reports[3].get().write_volatile(180);
        let timing = crate::gpu::program::Timing::after_mapping(
            MappedRange::new(&maps[2], 2048, 32), reports,
        );
        mover.prepare_gpu(Submission::copy(
            key, MemoryRegion::mapped(&maps[2], 0, 16), signal, 1, &live,
        ).with_timing(timing));
        let program = Op::Gpu { program: key.program, segment: key.segment, bindings: key.bindings };
        let ticket = Ticket { step: 8, op: 0 };
        assert_eq!(mover.post(ticket, &program, &[]), Ok(Posted::Accepted));
        assert!(mover.poll().unwrap().is_none(), "reports do not complete the Program");
        assert_eq!(mover.post(ticket, &Op::Move { plan: &upload }, &[]), Ok(Posted::Busy));
        signal.get().write_volatile(1);
        let done = mover.poll().unwrap().unwrap();
        assert_eq!((done.ticket, done.busy_ns), (ticket, 80));
        assert!(mover.poll().unwrap().is_none());
        let ticket = Ticket { step: 9, op: 0 };
        assert_eq!(mover.post(ticket, &Op::Move { plan: &upload }, &[]), Ok(Posted::Accepted));
        assert!(mover.poll().unwrap().is_none(), "the previous release was reset");
        signal.get().write_volatile(1);
        let done = mover.poll().unwrap().unwrap();
        assert_eq!((done.ticket, done.busy_ns), (ticket, 0));
        drop(
            mover
                .into_device()
                .ok()
                .unwrap()
                .into_channel()
                .ok()
                .unwrap(),
        );
        for map in maps {
            objects::with_memory(|memory| {
                let pending = tables.unmap(memory, &mut mmu, map, &quiet).ok().unwrap();
                pending.finish(&mut tables, &mut mmu).ok().unwrap().release(memory);
            });
        }
        for region in [command, target, source, disk_bytes] {
            region.retire().ok().unwrap();
        }
    }
}
