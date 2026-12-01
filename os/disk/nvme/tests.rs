// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::resources;
#[derive(Default)]
struct Bar {
    writes: std::vec::Vec<(u64, u32)>,
    fail: Option<u64>,
}
impl Registers for Bar {
    fn read32(&mut self, _: u64) -> resources::Result<u32> {
        Ok(0)
    }
    fn write32(&mut self, at: u64, value: u32) -> resources::Result<()> {
        self.writes.push((at, value));
        if self.fail == Some(at) {
            Err(resources::Error::Uncertain)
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
            MemoryRegion::fixture(sq.as_mut_ptr(), 0x10000, 4),
            MemoryRegion::fixture(cq.as_mut_ptr(), 0x20000, 4),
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
fn prps_keep_bus_addresses_and_disjoint_per_command_lists() {
    unsafe {
        let bytes = PrpLists::storage_bytes(4096, 4).unwrap();
        assert_eq!(bytes, 16384);
        let mut words = std::vec![0u64;(bytes/8) as usize];
        // The former production allocation was just one page for four live slots.
        assert!(PrpLists::bind(
            MemoryRegion::fixture(words.as_mut_ptr(), 0x800000, 512),
            4096,
            4
        )
        .is_err());
        let mut prps = PrpLists::bind(
            MemoryRegion::fixture(words.as_mut_ptr(), 0x800000, words.len()),
            4096,
            4,
        )
        .ok()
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
