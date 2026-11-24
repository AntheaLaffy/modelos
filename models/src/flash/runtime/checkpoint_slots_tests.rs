// SPDX-License-Identifier: MIT
//! Retention protocol on the existing charged two-bank frame and real Steps.
//! Copy payloads and tensor arithmetic are not executed by this metadata port.
use super::*;
extern crate std;
use modelos_core::{
    memory::state::{self, Commit},
    resources::{Completion, Device, Op, Posted, Status, Ticket},
    step::{Node, Step},
    Work,
};
use std::{collections::VecDeque, vec::Vec};

struct Port(VecDeque<Ticket>);
impl Device for Port {
    fn post(&mut self, ticket: Ticket, _: &Op<'_>, _: &[Work]) -> Result<Posted> {
        self.0.push_back(ticket);
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> Result<Option<Completion>> {
        Ok(self.0.pop_front().map(|ticket| Completion {
            ticket,
            result: Ok(()),
            busy_ns: 0,
        }))
    }
}
fn version(tokens: &[u32]) -> Version {
    let mut v = Version::default();
    assert_eq!(unsafe { state::initialize(&mut v) }, 0);
    let c = Commit {
        version: &mut v,
        tokens: tokens.as_ptr().cast(),
        rows: tokens.len() as u32,
        keep: tokens.len() as u32,
        position: 0,
    };
    assert_eq!(unsafe { state::commit_batch(&c, 1) }, 0);
    v
}
fn drain(step: &mut Step<'_, 2>, cancel: bool) {
    let mut port = Port(VecDeque::new());
    assert_eq!(step.post_ready(&mut [&mut port]).unwrap(), 2);
    if cancel {
        step.cancel();
        assert!(!step.is_drained());
    }
    while let Some(c) = port.poll().unwrap() {
        step.complete(0, c).unwrap();
    }
    assert!(step.is_drained());
    assert_eq!(
        step.status(),
        if cancel {
            Status::Cancelled
        } else {
            Status::Complete
        }
    );
}
fn retired<'a>(cache: &mut ConversationCache<'a>, save: ConversationSave<'a>, step: &Step<'_, 2>) {
    let key = save.checkpoint();
    match unsafe { save.retire(step, true) } {
        Ok(Some(completed)) => cache.saved(completed).unwrap(),
        Ok(None) => cache.cancelled(key).unwrap(),
        Err((e, _)) => panic!("save retirement: {e:?}"),
    }
}
pub(in crate::flash::runtime) fn exercise(frame: ConversationFrame<'_>) {
    assert_eq!(frame.layout().banks, 2);
    assert_eq!(frame.layout().slots(), 9);
    let a = [7u32; 64];
    let b = [8u32; 64];
    let nodes = [Node {
        device: 0,
        op: Op::Gpu {
            program: 1,
            segment: 0,
            bindings: 1,
        },
        after: &[],
    }; 2];
    let mut cache = frame.cache();
    cache.rewriting(0, &a, 0);
    for n in [2, 4] {
        let serial = n as u64 + 600;
        let save = unsafe { cache.prepare_save(version(&a[..n]), &a, serial) }
            .unwrap()
            .unwrap();
        let mut step = Step::<2>::new(serial, &nodes, &[]).unwrap();
        drain(&mut step, false);
        retired(&mut cache, save, &step);
    }
    unsafe { cache.record_live(0, version(&a[..6]), &a) }.unwrap();
    cache.rewriting(1, &b, 0);
    let a_turn = cache.retained().find(|k| k.bank == 0).unwrap();
    assert_eq!(a_turn.version.position, 4);
    assert_eq!(unsafe { frame.tokens(a_turn.slot) }.unwrap(), &a[..4]);
    assert_eq!(
        cache.retained().count(),
        1,
        "the sibling keeps ONE best key, not a second six-entry chain"
    );
    assert_eq!(
        cache.resume(0, &[7, 7, 7, 7, 99, 99]),
        Some(CheckpointResume::Snapshot {
            position: 4,
            snapshot: a_turn
        })
    );
    for n in [2, 3] {
        let serial = n as u64 + 610;
        let save = unsafe { cache.prepare_save(version(&b[..n]), &b, serial) }
            .unwrap()
            .unwrap();
        let mut step = Step::<2>::new(serial, &nodes, &[]).unwrap();
        drain(&mut step, false);
        retired(&mut cache, save, &step);
    }
    unsafe { cache.record_live(1, version(&b[..5]), &b) }.unwrap();
    cache.rewriting(0, &a, 4);
    let b_turn = cache.retained().find(|k| k.bank == 1).unwrap();
    assert_eq!(b_turn.version.position, 3);
    assert_eq!(
        cache.resume(0, &[7, 7, 7, 7, 99, 99]),
        Some(CheckpointResume::Snapshot {
            position: 4,
            snapshot: a_turn
        })
    );
    for n in [6, 8, 10, 12, 14, 16, 18] {
        let serial = n as u64 + 620;
        let save = unsafe { cache.prepare_save(version(&a[..n]), &a, serial) }
            .unwrap()
            .unwrap();
        assert_ne!(save.checkpoint().slot, b_turn.slot);
        let mut step = Step::<2>::new(serial, &nodes, &[]).unwrap();
        drain(&mut step, false);
        retired(&mut cache, save, &step);
    }
    assert_eq!(cache.retained().count(), 7);
    assert_eq!(unsafe { frame.tokens(b_turn.slot) }.unwrap(), &b[..3]);
    let old: Vec<_> = cache.retained().collect();
    for (serial, cancel) in [(700, true), (701, false)] {
        unsafe { cache.begin_inputs(0, &a[..18]) }.unwrap();
        unsafe { cache.begin_inputs(1, &b[..5]) }.unwrap();
        let first = unsafe { cache.prepare_window_save(0, version(&a[..20]), &a[18..20], serial) }
            .unwrap()
            .unwrap();
        let second = unsafe { cache.prepare_window_save(1, version(&b[..6]), &b[5..6], serial) }
            .unwrap()
            .unwrap();
        assert_ne!(first.checkpoint().slot, second.checkpoint().slot);
        assert!(old
            .iter()
            .all(|k| k.slot != first.checkpoint().slot && k.slot != second.checkpoint().slot));
        assert_eq!(cache.retained().collect::<Vec<_>>(), old);
        assert_eq!(
            unsafe { frame.tokens(first.checkpoint().slot) }.unwrap(),
            &a[..20]
        );
        assert_eq!(
            unsafe { frame.tokens(second.checkpoint().slot) }.unwrap(),
            &b[..6]
        );
        let mut bad = second.checkpoint();
        bad.slot = first.checkpoint().slot;
        assert_eq!(cache.cancelled(bad), Err(Error::Stale));
        let mut step = Step::<2>::new(serial, &nodes, &[]).unwrap();
        let first = match unsafe { first.retire(&step, true) } {
            Err((Error::State, save)) => save,
            _ => panic!("an undrained Step cannot publish a cut"),
        };
        drain(&mut step, cancel);
        retired(&mut cache, first, &step);
        retired(&mut cache, second, &step);
        if cancel {
            assert_eq!(cache.retained().collect::<Vec<_>>(), old);
        }
    }
    let b_new = cache.retained().find(|k| k.bank == 1).unwrap();
    assert_eq!(b_new.version.position, 6);
    assert_eq!(cache.retained().filter(|k| k.bank == 1).count(), 1);
    assert_eq!(unsafe { frame.tokens(b_new.slot) }.unwrap(), &b[..6]);
    cache.rewriting_slot(0, &[99, 99], 0);
    cache.invalidate(0);
    assert_eq!(
        cache.resume(1, &b[..7]),
        Some(CheckpointResume::Snapshot {
            position: 6,
            snapshot: b_new
        })
    );
    cache.rewriting(1, &b, 6);
    assert_eq!(cache.bank(), Some(1));
    assert_eq!(
        cache.resume(1, &b[..7]),
        Some(CheckpointResume::Snapshot {
            position: 6,
            snapshot: b_new
        })
    );
    cache.rewriting(1, &[8, 8, 99, 99], 2);
    assert_eq!(cache.resume(1, &b[..7]), None);
}
