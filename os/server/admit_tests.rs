//! Admission: a decoded Request reaching an Instance.
use super::*;
use crate::engine::objects::tests::instance;

#[test]
fn a_body_admits_whole_in_its_own_order() {
    let mut c = instance(crate::Policy::Deadline, 4);
    let prompt_a = [1u32, 2, 3];
    let prompt_b = [4u32, 5];
    let requests = [
        Request {
            id: 7,
            tokens: 3,
            budget: 4,
            prompt: &prompt_a,
        },
        Request {
            id: 9,
            tokens: 2,
            budget: 6,
            prompt: &prompt_b,
        },
    ];
    let mut handles = [Handle {
        slot: 0,
        generation: 0,
    }; 2];

    let (admitted, failure) = admit(&mut c, 1, 0, None, &requests, &mut handles).unwrap();
    assert_eq!((admitted, failure), (2, None));
    assert_eq!(c.request_counts().0, 2, "both Requests wait for a Step");
    assert_ne!(handles[0], handles[1], "each Request has its own handle");
}

#[test]
fn a_refused_request_names_itself_and_the_admitted_ones_still_run() {
    // Three Requests into an Instance with room for fewer: the body is not
    // all-or-nothing, and the failure says which Request the Instance refused.
    let mut c = instance(crate::Policy::Deadline, 4);
    let prompt = [1u32, 2];
    let requests = [
        Request {
            id: 1,
            tokens: 2,
            budget: 3,
            prompt: &prompt,
        },
        Request {
            id: 2,
            tokens: 2,
            budget: 3,
            prompt: &prompt,
        },
        // The Image's own sequence bound is smaller than this, so the third
        // is refused for validity rather than capacity.
        Request {
            id: 3,
            tokens: 2,
            budget: u32::MAX,
            prompt: &prompt,
        },
    ];
    let mut handles = [Handle {
        slot: 0,
        generation: 0,
    }; 3];

    let (admitted, failure) = admit(&mut c, 1, 0, None, &requests, &mut handles).unwrap();
    assert_eq!(admitted, 2, "the two valid Requests were admitted");
    let (index, error) = failure.expect("the third was refused, not dropped");
    assert_eq!(index, 2, "the refusal names the Request that failed");
    assert!(matches!(error, Error::Invalid | Error::Capacity));
    assert_eq!(c.request_counts().0, 2);
}

#[test]
fn a_short_handle_slice_is_refused_before_anything_is_admitted() {
    let mut c = instance(crate::Policy::Deadline, 4);
    let prompt = [1u32];
    let requests = [
        Request {
            id: 1,
            tokens: 1,
            budget: 1,
            prompt: &prompt,
        },
        Request {
            id: 2,
            tokens: 1,
            budget: 1,
            prompt: &prompt,
        },
    ];
    let mut handles = [Handle {
        slot: 0,
        generation: 0,
    }; 1];

    assert_eq!(
        admit(&mut c, 1, 0, None, &requests, &mut handles),
        Err(Error::Capacity)
    );
    assert_eq!(c.request_counts().0, 0, "a refusal admits nothing");
}

#[test]
fn a_waiting_requests_deadline_reaches_its_instance() {
    // The head's X-Deadline-Ms becomes the connection's deadline on the
    // owner clock, and a request waiting for a parked Instance hands it on:
    // the VRAM budget's wake order reads the earliest.
    let head = b"POST /generate/2 HTTP/1.1\r\nContent-Length: 0\r\nX-Deadline-Ms: 250\r\n\r\n";
    let deadline = crate::server::stage::request_deadline(head, 1_000);
    assert_eq!(deadline, 250_001_000);
    assert_eq!(
        crate::server::stage::request_deadline(
            b"POST /generate/2 HTTP/1.1\r\nContent-Length: 0\r\n\r\n",
            1_000
        ),
        0
    );
    let mut c = instance(crate::Policy::Deadline, 2);
    assert_eq!(c.waiting_deadline(), None);
    c.note_waiting_deadline(0);
    assert_eq!(
        c.waiting_deadline(),
        None,
        "a request without one sets none"
    );
    c.note_waiting_deadline(deadline + 5);
    c.note_waiting_deadline(deadline);
    c.note_waiting_deadline(0);
    c.note_waiting_deadline(deadline + 9);
    assert_eq!(c.waiting_deadline(), Some(deadline), "the earliest stands");
}

#[test]
fn an_admitted_request_starts_with_its_own_deadline() {
    // Two bodies into a deadline-ordered Instance: the later one carries a
    // deadline earlier than the engine's default, so its Request runs first.
    let mut c = instance(crate::Policy::Deadline, 2);
    let long = [1u32; 8];
    let short = [1u32; 2];
    let mut handles = [Handle {
        slot: 0,
        generation: 0,
    }; 1];
    let first = [Request {
        id: 1,
        tokens: 8,
        budget: 2,
        prompt: &long,
    }];
    assert_eq!(
        admit(&mut c, 1, 0, None, &first, &mut handles),
        Ok((1, None))
    );
    let second = [Request {
        id: 2,
        tokens: 2,
        budget: 2,
        prompt: &short,
    }];
    assert_eq!(
        admit(&mut c, 1, 0, Some(5), &second, &mut handles),
        Ok((1, None))
    );
    let mut events = [None; 128];
    assert!(c.submit_step().unwrap());
    assert!(c.poll_step(&mut events).unwrap().unwrap() >= 1);
    assert_eq!(events[0].unwrap().request, 2);
}
