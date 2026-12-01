// SPDX-License-Identifier: MIT
//! Disk-to-upload continuation with real mappings and a CPU-emulated CE fence.
extern crate std;
use super::*;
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
        )
        .unwrap();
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
        let mut step = Step::<2>::open(7, &[]).unwrap();
        step.append(Node {
            device: 0,
            op: Op::Move { plan: &disk_move },
            after: &[],
        })
        .unwrap();
        let mut disk = Disk(None);
        assert_eq!(step.post_ready(&mut [&mut disk]), Ok(1));
        step.complete(0, disk.poll().unwrap().unwrap()).unwrap();
        assert_eq!(*source.pointer(), 0x5a);
        assert_eq!(step.status(), Status::Ready);

        let (mut fifo, mut userd, mut bell, mut pending) =
            ([0u64; 4], [0u32; 36], [0u32; 37], [Pending::FREE; 3]);
        let channel = Channel::inherit_fenced(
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
        )
        .unwrap();
        let mut flights = [crate::gpu::execution::Flight::FREE; 3];
        let device = GpuDevice::new(channel, &[], &mut flights).ok().unwrap();
        let commands = core::slice::from_raw_parts_mut(command.pointer().cast::<u32>(), 128);
        let signal = &*command.pointer().add(1024).cast::<UnsafeCell<u32>>();
        let mut copies = [DmaCopy {
            source: 0,
            destination: 0,
            release: 0,
            bytes: 0,
            value: 0,
        }];
        let mut mover = Mover::new(
            device,
            &live,
            commands,
            maps[2].virtual_address(),
            signal,
            maps[2].virtual_address() + 1024,
            &mut copies,
            Key {
                program: 7,
                segment: 0,
                bindings: 7,
            },
            4096,
        )
        .ok()
        .unwrap();
        let node = step
            .append(Node {
                device: 1,
                op: Op::Move { plan: &upload },
                after: &[],
            })
            .unwrap();
        step.seal().unwrap();
        assert_eq!(step.post_ready(&mut [&mut disk, &mut mover]), Ok(1));
        assert!(
            mover.poll().unwrap().is_none(),
            "disk completion cannot stand in for the upload fence"
        );
        // Execute only addresses that the actual CE packet maps. Before the
        // fix the destination aliases the first mapping's unmapped VA gap.
        let copy = mover.copies[0];
        let from = mmu
            .translate(root, copy.source)
            .expect("source VA must be mapped");
        let to = mmu
            .translate(root, copy.destination)
            .expect("upload target VA must be mapped");
        assert_eq!(
            (from.address, to.address),
            (source.address(), target.address())
        );
        assert!(core::ptr::eq(mover.push.mapping(), &maps[2]));
        ptr::copy_nonoverlapping(
            from.address as *const u8,
            to.address as *mut u8,
            copy.bytes as usize,
        );
        let release = mmu.translate(root, copy.release).unwrap();
        (release.address as *mut u32).write_volatile(copy.value);
        step.complete(1, mover.poll().unwrap().unwrap()).unwrap();
        assert!(step.completed_node(node).is_ok());
        assert_eq!(step.status(), Status::Complete);
        assert_eq!(
            core::slice::from_raw_parts(target.pointer(), 4096),
            core::slice::from_raw_parts(disk_bytes.pointer(), 4096)
        );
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
                pending.finish(memory, &mut tables, &mut mmu).ok().unwrap();
            });
        }
        for region in [command, target, source, disk_bytes] {
            region.retire().ok().unwrap();
        }
    }
}
