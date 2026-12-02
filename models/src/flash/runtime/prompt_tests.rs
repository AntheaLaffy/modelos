// SPDX-License-Identifier: MIT
//! The actual charged prelude and its CPU/GPU dependency, without GPU math.
extern crate std;
use super::*;
use modelos_core::{
    gpu::{entry::DriverWindows, launch::LocalStorage, program::Sequence},
    memory::{Kind, Range, Tier},
    model::graph::Graph,
    step::{Completion, Device, Posted, Step, Ticket},
};
use std::alloc::{alloc, dealloc, Layout};

#[path = "../../../../tests/support/gpu_program.rs"]
mod support;

struct CopyDevice(Option<Ticket>);
impl Device for CopyDevice {
    fn post(&mut self, ticket: Ticket, op: &Op<'_>, _: &[Work]) -> Result<Posted> {
        assert!(matches!(op, Op::Move { .. }));
        self.0 = Some(ticket);
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> Result<Option<Completion>> {
        Ok(self.0.take().map(|ticket| Completion { ticket, result: Ok(()), busy_ns: 0 }))
    }
}

#[test]
fn empty_and_nonempty_preludes_bind_and_reuse_the_same_copy_dependency() {
    std::thread::Builder::new().stack_size(16 << 20).spawn(|| {
        let data = crate::flash::runtime::tests::physical_parts().unwrap();
        let model = Model::parse(&data).unwrap();
        let graph = Graph::parse(model.architecture(0).unwrap()).unwrap();
        let layout = CompositionLayout::new(&model, &graph, 170, 2048).unwrap();
        let allocation = Layout::from_size_align(layout.frame.size().next_multiple_of(4096), 4096).unwrap();
        let cpu = unsafe { alloc(allocation) };
        assert!(!cpu.is_null());
        let mut owner = support::Owner::new();
        let physical = Range { address: cpu as u64, bytes: allocation.size() as u64 };
        owner.memory.add_range(Tier::Ram, physical).unwrap();
        let object = owner.memory.import(Kind::Program, Tier::Ram, physical).unwrap();
        let host = owner.map_object(object, 0xb300000000);
        let workspace = owner.map(0xb400000000, layout.arena_bytes);
        let mut frame = unsafe { CompositionFrame::initialize(layout,
            core::slice::from_raw_parts_mut(cpu, layout.frame.size())) }.unwrap();
        unsafe { frame.bind_mapping(MappedRange::new(&host, 0, layout.frame.size() as u64)) };
        {
            let composition = frame.finish(graph, MappedRange::new(&workspace, 0, layout.arena_bytes)).unwrap();
            // One physical COPY context can serve successive Instances; its
            // accepted Move must be collected before either can return it.
            use modelos_core::gpu::{channel::{Aliases, Channel, Engine, Pending}, copy::{Pool, Taken}};
            let mut fifo = [0; 4];
            let mut userd = [0; 36];
            let mut doorbell = [0; 37];
            let mut pending = [Pending::FREE; 3];
            let channel = unsafe { Channel::inherit_engine(Aliases {
                fifo: fifo.as_mut_ptr(), entries: 4,
                userd: userd.as_mut_ptr(), userd_bytes: 144,
                doorbell: doorbell.as_mut_ptr(), doorbell_bytes: 148, token: 1,
            }, modelos_core::resources::table::Table::from_raw_parts(pending.as_mut_ptr(), 3), Engine::Copy) }.unwrap();
            let pool = Pool::new();
            unsafe { pool.install(Taken { id: 7, rm_handle: 71, compute: None, channel }) };
            let mut slot = FlashSlot::device_less(Some(&model));
            slot.composition = Some(&composition);
            slot.borrow_copy(&mut || unsafe { pool.take(false) }).unwrap();
            assert!(unsafe { pool.take(false) }.is_none());
            let (_, plan) = slot.prelude_copies(&[]).unwrap();
            let nodes = [Node { device: 0, op: Op::Move { plan: unsafe { &*plan } }, after: 0 }];
            let mut step = Step::new(92, &nodes, &[]).unwrap();
            assert_eq!(step.post_ready(&mut [slot.copy.as_mut().unwrap()]), Ok(1));
            assert_eq!(slot.release_copy(), Err(Error::State));
            assert!(unsafe { pool.take(false) }.is_none());
            step.complete(0, slot.copy.as_mut().unwrap().poll().unwrap().unwrap()).unwrap();
            let proof = unsafe { step.retirement() }.unwrap();
            // Even failed publication (no native round here) returns the
            // drained Step's checkout through the actual Runtime hook.
            assert_eq!(slot.retire(proof, &mut []), Err(Error::State));
            assert!(slot.copy.is_none());
            assert!(slot.copy_lease.is_none());
            let mut next = FlashSlot::device_less(Some(&model));
            next.composition = Some(&composition);
            next.borrow_copy(&mut || unsafe { pool.take(false) }).unwrap();
            next.release_copy().unwrap();
            let lease = unsafe { pool.take(false) }.unwrap();
            assert_eq!(lease.id(), 7);
            unsafe { lease.release() }.ok().unwrap();
            let prelude = unsafe { &*composition.host_pointer(HostBuffer::Prelude).cast::<PreludeCopies>() };
            let copies: [_; MAX_COPIES] = core::array::from_fn(|i| CopyOperands {
                source: 0x100000 + i as u64 * 4096,
                destination: 0x200000 + i as u64 * 4096,
                bytes: (1 + i as u32 % 4) * 256,
            });
            for count in [0, 1, MAX_COPIES, 0, 1] {
                let (flag, plan) = slot.prelude_copies(&copies[..count]).unwrap();
                assert_eq!(plan, &prelude.declared as *const Move);
                let list = unsafe { &*prelude.list.get() };
                assert_eq!(list[count].bytes, 0);
                assert_eq!(&list[..count], &copies[..count]);
                assert_eq!(prelude.done.load(core::sync::atomic::Ordering::Acquire), 0);
                let mut descriptors = [];
                let mut push = [0; 6];
                let windows = DriverWindows { shared: 0x5000000000, local: 0x5800000000 };
                let local = LocalStorage { address: 0, bytes: 0, bytes_per_thread: 0, tpc_slots: 0 };
                {
                    let mut sequence = Sequence::new(&mut descriptors, 0, &mut push,
                        &windows, &local, 0, 1, false).unwrap();
                    sequence.wait_external(&flag).unwrap();
                }
                assert_eq!(push, modelos_core::gpu::launch::acquire_words(
                    flag.range().address(), u32::from(count != 0), true));
                if count != 0 {
                    // Only the COPY device boundary is emulated: the actual Step
                    // publishes the dependency after its matching completion.
                    let nodes = [Node { device: 0, op: Op::Move { plan: unsafe { &*plan } }, after: 0 }];
                    let mut step = Step::new(91, &nodes, &[]).unwrap();
                    let mut device = CopyDevice(None);
                    assert_eq!(step.post_ready(&mut [&mut device]), Ok(1));
                    assert_eq!(prelude.done.load(core::sync::atomic::Ordering::Acquire), 0);
                    step.complete(0, device.poll().unwrap().unwrap()).unwrap();
                    assert!(step.is_drained());
                    assert_eq!(prelude.done.load(core::sync::atomic::Ordering::Acquire), 1);
                }
            }
        }
        owner.retire(workspace);
        owner.retire(host);
        unsafe { dealloc(cpu, allocation); }
    }).unwrap().join().unwrap();
}
