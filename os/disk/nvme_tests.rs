// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
#[derive(Default)]
struct Bar {
    writes: std::vec::Vec<(u64, u32)>,
    fail: Option<u64>,
}
impl Registers for Bar {
    fn read32(&mut self, _: u64) -> Result<u32> {
        Ok(0)
    }
    fn write32(&mut self, at: u64, value: u32) -> Result<()> {
        self.writes.push((at, value));
        if self.fail == Some(at) {
            Err(Error::Uncertain)
        } else {
            Ok(())
        }
    }
}
fn command() -> Command {
    Command {
        opcode: 2,
        namespace: 7,
        ..Command::default()
    }
}
fn event(cid: u16, status: u16) -> Completion {
    Completion {
        sq_id: 1,
        sq_head: 1,
        cid,
        status,
        ..Completion::default()
    }
}
#[test]
fn depth_cids_out_of_order_and_phase_wrap_are_per_queue() {
    unsafe {
        let mut sq = [Command::default(); 4];
        let mut cq = [Completion::default(); 4];
        let mut slots = [Slot::default(); 4];
        let mut q = Queue::bind(
            1,
            DmaRegion {
                cpu: sq.as_mut_ptr(),
                bus: 0x10000,
                entries: 4,
            },
            DmaRegion {
                cpu: cq.as_mut_ptr(),
                bus: 0x20000,
                entries: 4,
            },
            &mut slots,
            4,
        )
        .unwrap();
        let mut bar = Bar::default();
        for cookie in 1..=3 {
            assert_eq!(
                q.submit(&mut bar, cookie, |_| Ok(command())),
                Ok(Submitted::Accepted)
            );
        }
        assert_eq!(
            q.submit(&mut bar, 4, |_| panic!("Busy accepts nothing")),
            Ok(Submitted::Busy)
        );
        assert_eq!(q.poll(&mut bar), Ok(None));
        ptr::write_volatile(cq.as_mut_ptr(), event(2, 1));
        assert_eq!(q.poll(&mut bar).unwrap().unwrap().cookie, 3);
        let mut metadata_slot = 99;
        assert_eq!(
            q.submit(&mut bar, 4, |slot| {
                metadata_slot = slot;
                Ok(command())
            }),
            Ok(Submitted::Accepted)
        );
        assert_eq!(metadata_slot, 2);
        assert_eq!(sq[3].cid, 3); // Wire CID is not the reused metadata slot.
        for (at, cid, cookie) in [(1, 0, 1), (2, 1, 2), (3, 3, 4)] {
            ptr::write_volatile(cq.as_mut_ptr().add(at), event(cid, 1));
            assert_eq!(q.poll(&mut bar).unwrap().unwrap().cookie, cookie);
        }
        assert_eq!(q.active(), 0);
        assert_eq!(
            q.submit(&mut bar, 5, |_| Ok(command())),
            Ok(Submitted::Accepted)
        );
        assert_eq!(q.poll(&mut bar), Ok(None));
        ptr::write_volatile(cq.as_mut_ptr(), event(4, 0));
        let done = q.poll(&mut bar).unwrap().unwrap();
        assert_eq!(done.cookie, 5);
        assert!(done.succeeded());
        assert_eq!(q.active(), 0);
        assert!(bar
            .writes
            .iter()
            .all(|(at, _)| *at == 0x1008 || *at == 0x100c));
    }
}
#[test]
fn foreign_completion_and_doorbell_uncertainty_retain_commands() {
    unsafe {
        let mut sq = [Command::default(); 2];
        let mut cq = [Completion::default(); 2];
        let mut slots = [Slot::default(); 2];
        let mut q = Queue::bind(
            1,
            DmaRegion {
                cpu: sq.as_mut_ptr(),
                bus: 0x10000,
                entries: 2,
            },
            DmaRegion {
                cpu: cq.as_mut_ptr(),
                bus: 0x20000,
                entries: 2,
            },
            &mut slots,
            4,
        )
        .unwrap();
        let mut bar = Bar::default();
        q.submit(&mut bar, 71, |_| Ok(command())).unwrap();
        ptr::write_volatile(cq.as_mut_ptr(), event(65535, 1));
        assert_eq!(q.poll(&mut bar), Err(Error::Uncertain));
        assert_eq!(q.active(), 1);
        assert_eq!(bar.writes.len(), 1);
        assert_eq!(
            q.submit(&mut bar, 72, |_| Ok(command())),
            Err(Error::Uncertain)
        );
        let mut a = [Command::default(); 2];
        let mut b = [Completion::default(); 2];
        let mut metadata = [Slot::default(); 2];
        let mut other = Queue::bind(
            1,
            DmaRegion {
                cpu: a.as_mut_ptr(),
                bus: 0x30000,
                entries: 2,
            },
            DmaRegion {
                cpu: b.as_mut_ptr(),
                bus: 0x40000,
                entries: 2,
            },
            &mut metadata,
            4,
        )
        .unwrap();
        bar.fail = Some(0x1008);
        assert_eq!(
            other.submit(&mut bar, 81, |_| Ok(command())),
            Err(Error::Uncertain)
        );
        assert_eq!(other.active(), 1);
    }
}
#[test]
fn failed_ack_does_not_publish_or_release_its_live_cookie() {
    unsafe {
        let mut sq = [Command::default(); 2];
        let mut cq = [Completion::default(); 2];
        let mut slots = [Slot::default(); 2];
        let mut q = Queue::bind(
            1,
            DmaRegion {
                cpu: sq.as_mut_ptr(),
                bus: 0x10000,
                entries: 2,
            },
            DmaRegion {
                cpu: cq.as_mut_ptr(),
                bus: 0x20000,
                entries: 2,
            },
            &mut slots,
            4,
        )
        .unwrap();
        let mut bar = Bar::default();
        q.submit(&mut bar, 17, |_| Ok(command())).unwrap();
        ptr::write_volatile(cq.as_mut_ptr(), event(0, 1));
        bar.fail = Some(0x100c);
        assert_eq!(q.poll(&mut bar), Err(Error::Uncertain));
        assert_eq!(q.active(), 1);
        assert!(q.uncertain());
    }
}
#[test]
fn stale_idle_completion_is_not_a_fence_for_a_new_command() {
    unsafe {
        let mut sq = [Command::default(); 2];
        let mut cq = [Completion::default(); 2];
        let mut slots = [Slot::default(); 2];
        let mut q = Queue::bind(
            1,
            DmaRegion {
                cpu: sq.as_mut_ptr(),
                bus: 0x10000,
                entries: 2,
            },
            DmaRegion {
                cpu: cq.as_mut_ptr(),
                bus: 0x20000,
                entries: 2,
            },
            &mut slots,
            4,
        )
        .unwrap();
        ptr::write_volatile(cq.as_mut_ptr(), event(0, 1));
        let mut bar = Bar::default();
        assert_eq!(
            q.submit(&mut bar, 1, |_| Ok(command())),
            Err(Error::Uncertain)
        );
        assert_eq!(q.active(), 0);
        assert!(bar.writes.is_empty());
    }
}
#[test]
fn namespace_permission_alignment_and_full_extent_precede_dma() {
    let source = Namespace::new(9, 1024, 12, 1 << 20, Access::ReadOnly).unwrap();
    assert_eq!(source.validate(0, 4096, false), Ok(()));
    assert_eq!(source.validate(0, 4096, true), Err(Error::Invalid));
    assert!(source.flush().is_err());
    assert_eq!(source.limit(0, 512), 0);
    assert_eq!(
        source.validate(source.capacity() - 4096, 8192, false),
        Err(Error::Invalid)
    );
    let cache = Namespace::new(17, 1024, 9, 1 << 20, Access::ExclusiveCache).unwrap();
    let read = cache
        .command(
            512,
            1024,
            Prp {
                first: 0x50000,
                second: 0,
            },
            false,
        )
        .unwrap();
    assert_eq!(
        (read.opcode, read.namespace, read.words[0], read.words[2]),
        (2, 17, 1, 1)
    );
    assert_eq!(
        cache
            .command(
                512,
                1024,
                Prp {
                    first: 0x50000,
                    second: 0
                },
                true
            )
            .unwrap()
            .opcode,
        1
    );
    assert_eq!(cache.flush().unwrap().opcode, 0);
    assert!(Namespace::new(1, u64::MAX, 12, 4096, Access::ReadOnly).is_err());
}
#[test]
fn prps_keep_bus_addresses_and_disjoint_per_command_lists() {
    unsafe {
        let bytes = PrpLists::storage_bytes(4096, 4).unwrap();
        assert_eq!(bytes, 16384);
        let mut words = std::vec![0u64;(bytes/8) as usize];
        // The former production allocation was just one page for four live slots.
        assert!(PrpLists::bind(
            DmaRegion {
                cpu: words.as_mut_ptr(),
                bus: 0x800000,
                entries: 512
            },
            4096,
            4
        )
        .is_err());
        let mut prps = PrpLists::bind(
            DmaRegion {
                cpu: words.as_mut_ptr(),
                bus: 0x800000,
                entries: words.len(),
            },
            4096,
            4,
        )
        .unwrap();
        assert_eq!(
            prps.prepare(0, 0x2034, 10),
            Ok(Prp {
                first: 0x2034,
                second: 0
            })
        );
        assert_eq!(
            prps.prepare(1, 0x2ffc, 8),
            Ok(Prp {
                first: 0x2ffc,
                second: 0x3000
            })
        );
        assert_eq!(
            prps.prepare(2, 0x2ffc, 8196),
            Ok(Prp {
                first: 0x2ffc,
                second: 0x802000
            })
        );
        assert_eq!(&words[1024..1026], &[0x3000, 0x4000]);
        assert!(words[..1024].iter().all(|w| *w == 0));
        let before = words.clone();
        let too_large = prps.max_bytes(0x2ffc) as u32 + 4;
        assert_eq!(prps.prepare(2, 0x2ffc, too_large), Err(Error::Invalid));
        assert_eq!(words, before);
        let peer_bus = 0x380000000000;
        assert_eq!(
            prps.prepare(3, peer_bus, 4096),
            Ok(Prp {
                first: peer_bus,
                second: 0
            })
        );
        let before = words.clone();
        assert_eq!(
            prps.prepare(3, peer_bus, 12288),
            Ok(Prp {
                first: peer_bus,
                second: 0x803000
            })
        );
        assert_eq!(&words[1536..1538], &[peer_bus + 4096, peer_bus + 8192]);
        assert_eq!(&words[..1536], &before[..1536]);
        assert_eq!(&words[1538..], &before[1538..]);
        assert!(PrpLists::storage_bytes(4096, 0).is_err());
        assert!(PrpLists::storage_bytes(4096, usize::MAX).is_err());
    }
}
#[test]
fn register_access_is_bounded_and_bus_aliases_are_rejected() {
    unsafe {
        let mut registers = [0u32; 0x1010 / 4];
        let mut bar = Mmio::bind(registers.as_mut_ptr().cast(), registers.len() * 4).unwrap();
        bar.write32(0x1008, 31).unwrap();
        assert_eq!(bar.read32(0x1008), Ok(31));
        assert_eq!(bar.write32(2, 0), Err(Error::Invalid));
        assert_eq!(bar.read32(0x1010), Err(Error::Invalid));
        let mut sq = [Command::default(); 2];
        let mut cq = [Completion::default(); 2];
        let mut slots = [Slot::default(); 2];
        assert!(Queue::bind(
            1,
            DmaRegion {
                cpu: sq.as_mut_ptr(),
                bus: 0x10000,
                entries: 2
            },
            DmaRegion {
                cpu: cq.as_mut_ptr(),
                bus: 0x10000,
                entries: 2
            },
            &mut slots,
            4
        )
        .is_err());
    }
}
