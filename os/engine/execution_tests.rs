// SPDX-License-Identifier: MIT
use super::*;
#[derive(Default)]
struct Device {
    busy: u32,
    posts: u32,
    post_error: i32,
    no_ticket: bool,
    upload: i32,
    starts: u32,
    start_error: i32,
    run: i32,
    observed: u32,
    observe: i32,
    placement: i32,
    retire_busy: u32,
    retires: u32,
    release_busy: u32,
    releases: u32,
    release_error: i32,
}
unsafe fn device<'a>(o: Owner) -> &'a mut Device {
    &mut *o.cast()
}
unsafe extern "C" fn post(o: Owner, ticket: *mut u64) -> i32 {
    let d = device(o);
    if d.busy != 0 {
        d.busy -= 1;
        return -16;
    }
    d.posts += 1;
    *ticket = if d.no_ticket { 0 } else { 17 };
    d.post_error
}
unsafe extern "C" fn upload(o: Owner, ticket: u64) -> i32 {
    assert_eq!(ticket, 17);
    device(o).upload
}
unsafe extern "C" fn start(o: Owner) -> i32 {
    let d = device(o);
    d.starts += 1;
    d.start_error
}
unsafe extern "C" fn poll(o: Owner) -> i32 {
    device(o).run
}
unsafe extern "C" fn observe(o: Owner) -> i32 {
    let d = device(o);
    d.observed += 1;
    d.observe
}
unsafe extern "C" fn placement(o: Owner) -> i32 {
    device(o).placement
}
unsafe extern "C" fn retire(o: Owner) -> i32 {
    let d = device(o);
    d.retires += 1;
    if d.retire_busy != 0 {
        d.retire_busy -= 1;
        -16
    } else {
        0
    }
}
unsafe extern "C" fn release(o: Owner) -> i32 {
    let d = device(o);
    d.releases += 1;
    if d.release_busy != 0 {
        d.release_busy -= 1;
        -16
    } else {
        d.release_error
    }
}
fn ports(d: &mut Device) -> Ports {
    Ports {
        owner: (d as *mut Device).cast(),
        upload_post: Some(post),
        upload_poll: Some(upload),
        start: Some(start),
        poll: Some(poll),
        observe: Some(observe),
        placement_poll: Some(placement),
        retire: Some(retire),
        release: Some(release),
    }
}
fn state() -> Execution {
    Execution {
        phase: 0,
        error: 0,
        ticket: 0,
        retired: 0,
    }
}
#[test]
fn tails_graph_policy_and_final_retirement_are_separate() {
    unsafe {
        let mut d = Device {
            busy: 1,
            observe: 1,
            retire_busy: 1,
            release_busy: 1,
            ..Device::default()
        };
        let p = ports(&mut d);
        let mut s = state();
        assert_eq!(mos_execution_begin(&mut s), 0);
        assert_eq!(mos_execution_poll(&mut s, &p), 0);
        assert_eq!(d.posts, 0);
        assert_eq!(mos_execution_poll(&mut s, &p), 0);
        assert_eq!(s.ticket, 17);
        assert_eq!(mos_execution_poll(&mut s, &p), 0);
        assert_eq!(d.starts, 0);
        d.upload = 1;
        assert_eq!(mos_execution_poll(&mut s, &p), 0);
        assert_eq!(s.ticket, 0);
        assert_eq!(mos_execution_poll(&mut s, &p), 0);
        assert_eq!(d.starts, 1);
        assert_eq!(mos_execution_poll(&mut s, &p), 0);
        assert_eq!(d.observed, 0);
        d.run = 1;
        assert_eq!(mos_execution_poll(&mut s, &p), 0);
        assert_eq!(d.observed, 1);
        assert_eq!(mos_execution_poll(&mut s, &p), 0);
        d.placement = 1;
        assert_eq!(mos_execution_poll(&mut s, &p), 1);
        assert_eq!(mos_execution_begin(&mut s), -16);
        assert_eq!(mos_execution_retire(&mut s, &p), 0);
        assert_eq!(d.releases, 0);
        assert_eq!(mos_execution_retire(&mut s, &p), 0);
        assert_eq!(s.retired, 1);
        assert_eq!(mos_execution_poll(&mut s, &p), 1);
        assert_eq!(d.observed, 1);
        assert_eq!(mos_execution_retire(&mut s, &p), 1);
        assert_eq!(d.retires, 2);
        assert_eq!(d.releases, 2);
        assert_eq!(s.phase, IDLE);
        assert_eq!(mos_execution_begin(&mut s), 0);
    }
}
#[test]
fn uncertain_post_or_foreign_completion_never_reposts() {
    unsafe {
        for scenario in 0..3 {
            let mut d = Device {
                post_error: if scenario == 0 { -5 } else { 0 },
                no_ticket: scenario == 1,
                upload: -116,
                ..Device::default()
            };
            let p = ports(&mut d);
            let mut s = state();
            assert_eq!(mos_execution_begin(&mut s), 0);
            let rc = mos_execution_poll(&mut s, &p);
            if scenario == 2 {
                assert_eq!(rc, 0);
                assert_eq!(mos_execution_poll(&mut s, &p), -116)
            } else {
                assert_eq!(rc, -117)
            }
            let error = s.error;
            let ticket = s.ticket;
            assert_eq!(mos_execution_poll(&mut s, &p), error);
            assert_eq!(mos_execution_retire(&mut s, &p), error);
            assert_eq!(mos_execution_begin(&mut s), -16);
            assert_eq!(d.posts, 1);
            assert_eq!(s.ticket, ticket);
            assert_eq!(d.releases, 0);
        }
    }
}
#[test]
fn failed_observation_cannot_repeat_effects() {
    unsafe {
        let mut d = Device {
            upload: 1,
            run: 1,
            observe: -61,
            ..Device::default()
        };
        let p = ports(&mut d);
        let mut s = state();
        assert_eq!(mos_execution_begin(&mut s), 0);
        for _ in 0..3 {
            assert_eq!(mos_execution_poll(&mut s, &p), 0)
        }
        assert_eq!(mos_execution_poll(&mut s, &p), -61);
        assert_eq!(mos_execution_poll(&mut s, &p), -61);
        assert_eq!(d.observed, 1);
        assert_eq!(mos_execution_retire(&mut s, &p), -61);
        assert_eq!(d.retires, 0);
    }
}

#[test]
fn synchronous_inputs_have_no_fake_ticket_or_upload_poll() {
    let mut d = Device {
        no_ticket: true,
        post_error: 1,
        run: 1,
        ..Default::default()
    };
    let p = ports(&mut d);
    let mut s: Execution = unsafe { core::mem::zeroed() };
    unsafe {
        assert_eq!(mos_execution_begin(&mut s), 0);
        assert_eq!(mos_execution_poll(&mut s, &p), 0);
        assert_eq!((d.posts, d.starts, s.ticket), (1, 1, 0));
        assert_eq!(mos_execution_poll(&mut s, &p), 1);
        assert_eq!(mos_execution_retire(&mut s, &p), 1);
        assert_eq!((d.observed, d.retires, d.releases), (1, 1, 1));
    }
}

#[test]
fn rejected_start_releases_before_reuse_but_uncertain_start_stays_owned() {
    unsafe {
        for error in [-28, -117] {
            let mut d = Device {
                no_ticket: true,
                post_error: 1,
                start_error: error,
                release_busy: 1,
                ..Default::default()
            };
            let p = ports(&mut d);
            let mut s = state();
            assert_eq!(mos_execution_begin(&mut s), 0);
            assert_eq!(mos_execution_poll(&mut s, &p), error);
            if error == -117 {
                assert_eq!(mos_execution_cancel(&mut s, &p), -16);
                assert_eq!(d.releases, 0);
            } else {
                assert_eq!(mos_execution_cancel(&mut s, &p), 0);
                assert_eq!(mos_execution_begin(&mut s), -16);
                assert_eq!(mos_execution_cancel(&mut s, &p), 1);
                assert_eq!(mos_execution_begin(&mut s), 0);
            }
        }
    }
}

#[test]
fn uncertain_cancellation_release_is_not_repeated() {
    unsafe {
        let mut d = Device {
            no_ticket: true,
            post_error: 1,
            start_error: -28,
            release_error: -5,
            ..Default::default()
        };
        let p = ports(&mut d);
        let mut s = state();
        assert_eq!(mos_execution_begin(&mut s), 0);
        assert_eq!(mos_execution_poll(&mut s, &p), -28);
        assert_eq!(mos_execution_cancel(&mut s, &p), -117);
        assert_eq!(mos_execution_cancel(&mut s, &p), -16);
        assert_eq!(d.releases, 1);
    }
}
