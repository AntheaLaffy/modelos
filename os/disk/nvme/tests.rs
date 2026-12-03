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
        let _pool = crate::platform::objects::HostPool::new(1 << 16);
        let sq_region = MemoryRegion::allocate(crate::memory::Kind::Tensor, 4 * size_of::<Command>() as u64, 64).unwrap();
        let cq_region = MemoryRegion::allocate(crate::memory::Kind::Tensor, 4 * size_of::<Completion>() as u64, 64).unwrap();
        let (sq, cq) = (sq_region.pointer().cast::<Command>(), cq_region.pointer().cast::<Completion>());
        let mut slots = [Slot::default(); 4];
        let mut q = Queue::bind(
            1,
            sq_region,
            cq_region,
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
        ptr::write_volatile(cq, event(2, 1));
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
        assert_eq!((*sq.add(3)).cid, 3); // Wire CID is not the reused metadata slot.
        for (at, cid, cookie) in [(1, 0, 1), (2, 1, 2), (3, 3, 4)] {
            ptr::write_volatile(cq.add(at), event(cid, 1));
            assert_eq!(q.poll(&mut bar).unwrap().unwrap().cookie, cookie);
        }
        assert_eq!(q.active(), 0);
        assert_eq!(
            q.submit(&mut bar, 5, |_| Ok(command())),
            Ok(Submitted::Accepted)
        );
        assert_eq!(q.poll(&mut bar), Ok(None));
        ptr::write_volatile(cq, event(4, 0));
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
        let bytes = 4096 * 4;
        assert_eq!(bytes, 16384);
        let _pool = crate::platform::objects::HostPool::new(1 << 16);
        let region = MemoryRegion::allocate(crate::memory::Kind::Tensor, bytes, 4096).unwrap();
        let base = region.physical().address;
        let words = core::slice::from_raw_parts(region.pointer().cast::<u64>(), (bytes / 8) as usize);
        let mut prps = PrpLists::bind(
            region,
            4096,
            4,
        );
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
                second: base + 0x2000
            })
        );
        assert_eq!(&words[1024..1026], &[0x3000, 0x4000]);
        assert!(words[..1024].iter().all(|w| *w == 0));
        let peer_bus = 0x380000000000;
        assert_eq!(
            prps.prepare(3, peer_bus, 4096),
            Ok(Prp {
                first: peer_bus,
                second: 0
            })
        );
        let before = words.to_vec();
        assert_eq!(
            prps.prepare(3, peer_bus, 12288),
            Ok(Prp {
                first: peer_bus,
                second: base + 0x3000
            })
        );
        assert_eq!(&words[1536..1538], &[peer_bus + 4096, peer_bus + 8192]);
        assert_eq!(&words[..1536], &before[..1536]);
        assert_eq!(&words[1538..], &before[1538..]);
    }
}
