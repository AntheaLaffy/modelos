//! Mailboxes: a worker core and the owner exchanging words.
use super::*;
use crate::step::{Producer, Release};
use crate::step::{Node, Status, Step};
use core::cell::RefCell;
type Pending = (unsafe extern "C" fn(*mut c_void), usize);
#[derive(Default)]
struct State {
    pending: [Option<Pending>; 3],
    roles: [bool; 3],
    fail_post: bool,
    fail_role: bool,
    fail_poll: bool,
}
struct Mock<'a>(&'a RefCell<State>);
unsafe impl Roles for Mock<'_> {
    fn reconfigure(&mut self, cpu: u32, active: bool, _: u64) -> Result<()> {
        let mut s = self.0.borrow_mut();
        if s.fail_role {
            return Err(Error::Engine);
        }
        assert!(s.pending[cpu as usize].is_none());
        s.roles[cpu as usize] = active;
        Ok(())
    }
    unsafe fn post(
        &mut self,
        cpu: u32,
        run: unsafe extern "C" fn(*mut c_void),
        p: *mut c_void,
        _: u64,
    ) -> Result<()> {
        let mut s = self.0.borrow_mut();
        assert!(s.roles[cpu as usize]);
        assert!(s.pending[cpu as usize].is_none());
        s.pending[cpu as usize] = Some((run, p as usize));
        if s.fail_post {
            Err(Error::Engine)
        } else {
            Ok(())
        }
    }
    fn done(&mut self, cpu: u32) -> Result<bool> {
        let s = self.0.borrow();
        if s.fail_poll {
            Err(Error::Engine)
        } else {
            Ok(s.pending[cpu as usize].is_none())
        }
    }
}
fn finish(s: &RefCell<State>, cpu: usize) {
    let (run, arg) = s.borrow_mut().pending[cpu].take().unwrap();
    unsafe {
        run(arg as *mut c_void);
    }
}
unsafe extern "C" fn kernel(program: u64, args: u64, first: u32, count: u32) -> i32 {
    *(args as *mut u32) += first + count;
    if program == 2 {
        -5
    } else if program == 3 {
        -117
    } else {
        0
    }
}
fn cpu(program: u64, output: &mut u32) -> Op<'static> {
    Op::Cpu {
        kernel: program,
        args: output as *mut u32 as u64,
        rows: Rows { first: 2, count: 1 }, producer: Producer::NONE, release: Release::NONE,
    }
}
#[test]
fn dependencies_backpressure_and_role_fences() {
    let state = RefCell::new(State::default());
    let slots = core::array::from_fn(|_| UnsafeCell::new(Slot::new(kernel)));
    let mut d = unsafe { MailboxDevice::new(Mock(&state), &slots, [1, 2]).unwrap() };
    d.resize(1, 10).unwrap();
    let mut out = [0, 0, 0];
    let nodes = [
        Node {
            device: 0,
            op: cpu(1, &mut out[0]),
            after: &[],
        },
        Node {
            device: 0,
            op: cpu(1, &mut out[1]),
            after: &[],
        },
        Node {
            device: 0,
            op: cpu(1, &mut out[2]),
            after: &[0, 1],
        },
    ];
    let mut step = Step::<3>::new(1, &nodes, &[]).unwrap();
    assert_eq!(step.post_ready(&mut [&mut d]), Ok(1));
    assert_eq!(d.resize(2, 11), Err(Error::State));
    assert!(d.poll().unwrap().is_none());
    finish(&state, 1);
    step.complete(0, d.poll().unwrap().unwrap()).unwrap();
    d.resize(2, 11).unwrap();
    assert_eq!(step.post_ready(&mut [&mut d]), Ok(1));
    finish(&state, 1);
    step.complete(0, d.poll().unwrap().unwrap()).unwrap();
    assert_eq!(step.post_ready(&mut [&mut d]), Ok(1));
    finish(&state, 2);
    step.complete(0, d.poll().unwrap().unwrap()).unwrap();
    assert_eq!(step.status(), Status::Complete);
    assert_eq!(out, [3, 3, 3]);
    d.resize(0, 12).unwrap();
    assert_eq!(state.borrow().roles, [false; 3]);
    assert_eq!(d.resize(1, 11), Err(Error::Invalid));
}
#[test]
fn kernel_failure_drains_other_workers_before_releasing_roles() {
    let state = RefCell::new(State::default());
    let slots = core::array::from_fn(|_| UnsafeCell::new(Slot::new(kernel)));
    let mut d = unsafe { MailboxDevice::new(Mock(&state), &slots, [1, 2]).unwrap() };
    d.resize(2, 1).unwrap();
    let mut out = [0, 0];
    let nodes = [
        Node {
            device: 0,
            op: cpu(2, &mut out[0]),
            after: &[],
        },
        Node {
            device: 0,
            op: cpu(1, &mut out[1]),
            after: &[],
        },
    ];
    let mut step = Step::<2>::new(1, &nodes, &[]).unwrap();
    step.post_ready(&mut [&mut d]).unwrap();
    finish(&state, 1);
    step.complete(0, d.poll().unwrap().unwrap()).unwrap();
    assert_eq!(step.status(), Status::Draining);
    assert_eq!(d.resize(0, 2), Err(Error::State));
    finish(&state, 2);
    step.complete(0, d.poll().unwrap().unwrap()).unwrap();
    assert_eq!(step.status(), Status::Failed(Error::Engine));
    d.resize(0, 2).unwrap();
}
#[test]
fn ambiguous_mailbox_errors_retain_slots_and_roles() {
    for fault in 0..3 {
        let state = RefCell::new(State::default());
        let slots = [UnsafeCell::new(Slot::new(kernel))];
        let mut d = unsafe { MailboxDevice::new(Mock(&state), &slots, [1]).unwrap() };
        if fault == 0 {
            state.borrow_mut().fail_role = true;
            assert_eq!(d.resize(1, 1), Err(Error::Quarantined));
        } else {
            d.resize(1, 1).unwrap();
            state.borrow_mut().fail_post = fault == 1;
            let mut output = 0;
            let result = d.post(Ticket { step: 1, op: 0 }, &cpu(1, &mut output), &[]);
            if fault == 1 {
                assert_eq!(result, Err(Error::Quarantined));
            } else {
                assert_eq!(result, Ok(Posted::Accepted));
                state.borrow_mut().fail_poll = true;
                assert!(matches!(d.poll(), Err(Error::Quarantined)));
            }
            // Simulate recovery fencing the AP before this test's stack drops.
            finish(&state, 1);
        }
        assert!(!d.is_drained());
        assert_eq!(d.resize(0, 2), Err(Error::Quarantined));
    }
}

#[test]
fn uncertain_child_keeps_its_finished_parent_ticket_and_roles() {
    let state = RefCell::new(State::default());
    let slots = [UnsafeCell::new(Slot::new(kernel))];
    let mut device = unsafe { MailboxDevice::new(Mock(&state), &slots, [1]).unwrap() };
    device.resize(1, 1).unwrap();
    let mut output = 0;
    let ticket = Ticket { step: 42, op: 0 };
    assert_eq!(device.post(ticket, &cpu(3, &mut output), &[]), Ok(Posted::Accepted));
    finish(&state, 1);
    assert_eq!(output, 3);
    assert!(matches!(device.poll(), Err(Error::Quarantined)));
    assert_eq!(device.tickets[0], Some(ticket));
    assert!(!device.is_drained());
    assert!(state.borrow().roles[1]);
    assert_eq!(device.resize(0, 2), Err(Error::Quarantined));
    assert!(matches!(device.poll(), Err(Error::Quarantined)));
}
