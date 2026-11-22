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

    let (admitted, failure) = admit(&mut c, 1, 0, &requests, &mut handles).unwrap();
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

    let (admitted, failure) = admit(&mut c, 1, 0, &requests, &mut handles).unwrap();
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
        admit(&mut c, 1, 0, &requests, &mut handles),
        Err(Error::Capacity)
    );
    assert_eq!(c.request_counts().0, 0, "a refusal admits nothing");
}
